"""PostgreSQL model directory, admission rules, and explicit verification lifecycle."""
import asyncio
from dataclasses import replace
import json
import re
from datetime import datetime, timedelta
from uuid import UUID, uuid4

from sqlalchemy import bindparam, text
from sqlalchemy.dialects.postgresql import JSONB

from app.services import chat_gateway
from app.services.model_availability import (
    DirectoryError,
    ModelDisableImpactChangedError,
    ModelUnavailableError,
    capability_verification_digest,
    compute_disable_impact,
    evaluate_model_row,
    lifecycle_state_for_row,
    model_policy_digest as policy_digest,
    verification_is_current,
    verification_transport_digest,
)
from app.services.model_registry import (
    ModelError, capability_adapter, embedding_binding_snapshot, fingerprint, provider_model, public_snapshot,
    resolve_snapshot, select_model, verify_capability,
)


# A transport failure or incomplete generation is not a negative capability result.
_INCOMPLETE_PROBE_ERRORS = frozenset({"CHAT_OUTPUT_TRUNCATED", "CHAT_STREAM_INCOMPLETE",
    "PROVIDER_TIMEOUT", "PROVIDER_UNREACHABLE", "VERIFY_REQUEST_CANCELLED", "VERIFY_INTERNAL_ERROR"})
_TEMPORARY_PROVIDER_ERRORS = frozenset({"PROVIDER_HTTP_408", "PROVIDER_HTTP_429", "PROVIDER_HTTP_500",
    "PROVIDER_HTTP_502", "PROVIDER_HTTP_503", "PROVIDER_HTTP_504"})


async def registry_ready(conn) -> bool:
    return (await conn.execute(text("SELECT to_regclass('public.model_registry') IS NOT NULL"))).scalar_one()


async def require_registry(conn) -> None:
    if not (await conn.execute(text("""SELECT to_regclass('public.model_registry') IS NOT NULL
            AND to_regclass('public.model_registry_events') IS NOT NULL"""))).scalar_one():
        raise DirectoryError("MODEL_REGISTRY_MIGRATION_REQUIRED", 503)


async def require_identities(conn):
    if not (await conn.execute(text("SELECT to_regclass('public.model_identities') IS NOT NULL"))).scalar_one():
        raise DirectoryError("MODEL_IDENTITIES_MIGRATION_REQUIRED", 503)


async def identity_row(conn, identity_id, *, lock=False):
    sql = "SELECT * FROM model_identities WHERE id=:id" + (" FOR UPDATE" if lock else "")
    row = (await conn.execute(text(sql), {"id": identity_id})).mappings().one_or_none()
    if row is None:
        raise DirectoryError("MODEL_NOT_FOUND", 404)
    return row


async def identity_capabilities(conn, identity_id, *, lock=False):
    sql = """SELECT *, clock_timestamp() AS db_now FROM model_registry
             WHERE identity_id=:id ORDER BY id""" + (" FOR UPDATE" if lock else "")
    return (await conn.execute(text(sql), {"id": identity_id})).mappings().all()


async def find_model(conn, provider: str, purpose: str, name: str, *, lock=False):
    sql = """SELECT * FROM model_registry
             WHERE provider_id=:provider AND capability=:purpose AND api_model_name=:name"""
    return (await conn.execute(text(sql + (" FOR SHARE" if lock else "")),
                               dict(provider=provider, purpose=purpose, name=name))).mappings().one_or_none()


async def get_model(conn, model_id: UUID, *, lock=False, share=False):
    sql = "SELECT *, clock_timestamp() AS db_now FROM model_registry WHERE id=:id"
    suffix = " FOR UPDATE" if lock else " FOR SHARE" if share else ""
    row = (await conn.execute(text(sql + suffix), {"id": model_id})).mappings().one_or_none()
    if row is None:
        raise DirectoryError("MODEL_NOT_FOUND", 404)
    return row


def to_model(settings, row, *, dimension=None, allow_disabled=False):
    return provider_model(settings, row["provider_id"], row["capability"], row["api_model_name"],
                          registry_id=row["id"], metadata=row["model_metadata"],
                          dimension=row["model_metadata"].get("dimension") if dimension is None else dimension,
                          allow_disabled=allow_disabled)


def require_eligible(settings, row):
    if row.get("verification_status", "verified") != "verified" or row.get("attempt_id"):
        raise DirectoryError("MODEL_VERIFICATION_REQUIRED", 422)
    if row["capability"] == "vlm_caption" and row["model_metadata"].get("vision_removed"):
        raise DirectoryError("MODEL_VISION_REMOVED", 409)
    model = to_model(settings, row)
    if row["semantic_conflict"]:
        raise DirectoryError("MODEL_VECTOR_IDENTITY_CONFLICT")
    if not verification_is_current(row, model):
        raise DirectoryError("MODEL_VERIFICATION_REQUIRED", 422)
    return model


async def select_business(conn, settings, purpose, provider=None, name=None, *, lock=False,
                          legacy_if_unmigrated=False, model_id: UUID | None = None,
                          allow_hidden: bool = False, affected_operation: str | None = None):
    if not await registry_ready(conn):
        # A pinned registry UUID has no meaning in the legacy catalog. Never
        # silently turn an explicit binding into a name/provider default.
        if legacy_if_unmigrated and model_id is None:
            return select_model(settings, purpose, provider or "cloud", name or settings.VLM_MODEL)
        raise DirectoryError("MODEL_REGISTRY_MIGRATION_REQUIRED", 503)
    if model_id is not None:
        suffix = " FOR SHARE" if lock else ""
        row = (await conn.execute(text("SELECT * FROM model_registry WHERE id=:id" + suffix),
                                  {"id": model_id})).mappings().one_or_none()
        if row is None:
            raise DirectoryError("MODEL_NOT_FOUND", 404)
        if row["capability"] != purpose:
            raise DirectoryError("MODEL_NOT_ALLOWED_FOR_PURPOSE", 422)
    elif name is None:
        suffix = " FOR SHARE" if lock else ""
        row = (await conn.execute(text("""SELECT * FROM model_registry WHERE provider_id=:provider
             AND capability=:purpose AND is_default""" + suffix),
             {"provider": provider or "cloud", "purpose": purpose})).mappings().one_or_none()
        if row is None:
            raise DirectoryError("MODEL_DEFAULT_REQUIRED", 422)
    else:
        row = await find_model(conn, provider, purpose, name, lock=lock)
        if row is None:
            raise DirectoryError("MODEL_NOT_ALLOWED_FOR_PURPOSE", 422)
    if affected_operation is not None:
        return evaluate_model_row(
            settings,
            row,
            snapshot=None,
            affected_operation=affected_operation,
            allow_hidden=allow_hidden,
        )
    if not row["enabled"] or (not allow_hidden and not row["visible"]):
        raise DirectoryError("MODEL_NOT_SELECTABLE", 422)
    return require_eligible(settings, row)


async def resolve_locked_model(conn, settings, snapshot, purpose: str, *, lock: bool = False,
                               affected_operation: str = "model_use"):
    if snapshot.get("purpose") != purpose:
        raise ModelError("MODEL_SNAPSHOT_PURPOSE_MISMATCH")
    if not await registry_ready(conn):
        if snapshot.get("registry_id"):
            raise ModelError("MODEL_REGISTRY_MIGRATION_REQUIRED")
        return resolve_snapshot(settings, snapshot, purpose)
    row = await find_model(conn, snapshot.get("provider"), purpose, snapshot.get("model"), lock=lock)
    # A legacy name-only snapshot must never silently attach to a new registration
    # after the original identity was deleted. Explicit UUID snapshots retain the
    # existing strict mismatch check below.
    if not snapshot.get("registry_id") and (await conn.execute(text(
            "SELECT to_regclass('public.model_registry_archive') IS NOT NULL")).scalar_one()):
        archived = (await conn.execute(text("""SELECT EXISTS(SELECT 1 FROM model_registry_archive
            WHERE snapshot->'registry'->>'provider_id'=:provider
              AND snapshot->'registry'->>'capability'=:purpose
              AND snapshot->'registry'->>'api_model_name'=:model)"""),
            {"provider": snapshot.get("provider"), "purpose": purpose, "model": snapshot.get("model")})).scalar_one()
        if archived:
            raise ModelError("MODEL_SNAPSHOT_IDENTITY_MISMATCH")
    if row is None and not snapshot.get("registry_id"):
        # The legacy catalog covers unreconciled V1 compatibility scopes with a known identity.
        return resolve_snapshot(settings, snapshot, purpose)
    if row is None or ("registry_id" in snapshot and snapshot["registry_id"] != str(row["id"])):
        raise ModelError("MODEL_SNAPSHOT_IDENTITY_MISMATCH")
    dimension = snapshot.get("dimension")
    if purpose == "embedding":
        confirmed = row["legacy_dimensions"] or [row["model_metadata"].get("dimension")]
        if confirmed == [None] and not snapshot.get("registry_id"):
            # Still enforce disabled / provider checks on the matched registry row before fallback.
            evaluate_model_row(
                settings,
                row,
                snapshot=snapshot,
                affected_operation=affected_operation,
                allow_hidden=True,
                dimension=dimension,
            )
            return resolve_snapshot(settings, snapshot, purpose)
        if type(dimension) is not int or not 1 <= dimension <= 65536 or dimension not in confirmed:
            raise ModelError("MODEL_SNAPSHOT_CONFIGURATION_CHANGED")
    model = evaluate_model_row(
        settings,
        row,
        snapshot=snapshot,
        affected_operation=affected_operation,
        allow_hidden=True,
        dimension=dimension,
        check_policy=False,
    )
    if snapshot.get("fingerprint_version") == 2:
        expected = embedding_binding_snapshot(model)
    else:
        expected = model.task_snapshot() if snapshot.get("registry_id") else model.snapshot()
    if any(snapshot.get(key) != value for key, value in expected.items()):
        raise ModelError("MODEL_SNAPSHOT_CONFIGURATION_CHANGED")
    if row["enabled"] and not verification_is_current(row, model):
        raise ModelUnavailableError(
            "MODEL_VERIFICATION_REQUIRED",
            model_id=row["id"],
            provider_id=row["provider_id"],
            capability=row["capability"],
            affected_operation=affected_operation,
            status=409,
        )
    return model


def public_verification(row, model, verification_status, verification_error):
    metadata = row["model_metadata"]
    result = metadata.get("capability_verification", {})
    eligible = bool(model and row["verified_at"] and verification_is_current(row, model) and not row["semantic_conflict"])
    stale = bool((row["verified_policy"] is not None and not eligible) or (model and result.get("digest") and
                 result["digest"] != capability_verification_digest(model)))
    status = ("stale" if stale else "verified" if eligible else
              "failed" if verification_status in {"failed", "unavailable"} else verification_status)
    return {"status": status, "checked_at": result.get("checked_at") or row["verified_at"],
            "method": result.get("method"), "error": verification_error, "requires_reverification": stale,
            **({key: result[key] for key in ("probe_version", "request_count") if key in result})}, eligible


def legacy_feature_verification_current(row, model):
    transport = (model.metadata or {}).get("capability_verification", {}).get("success_transport_digest")
    if transport is not None:
        return transport == verification_transport_digest(model)
    return row["verified_policy"] in {None, policy_digest(model)}


def public_features(settings, row, model):
    metadata = row["model_metadata"]
    # Caption is an internal image-probe/legacy execution record, not a second
    # authority for text features. Preserve historical JSONB and audit events.
    if row["capability"] == "vlm_caption":
        attempt = metadata.get("feature_attempt")
        verifying = attempt["feature"] if attempt and datetime.fromisoformat(attempt["deadline"]) > row["db_now"] else None
        return [], {}, verifying, {}
    configured = metadata.get("features", {})
    try:
        _, adapter = capability_adapter(settings, row["provider_id"], row["capability"])
    except ModelError:
        adapter = None
    supported = [feature for feature in sorted(chat_gateway.FEATURES)
                 if chat_gateway.feature_probe_supported(row["capability"], adapter, metadata, feature)]
    effective = chat_gateway.feature_states(model, legacy_current=legacy_feature_verification_current(row, model)) if model else {}
    details = {}
    for name, state in configured.items():
        if state not in chat_gateway.DECLARED_FEATURE_STATES:
            continue
        result = metadata.get("feature_verification", {}).get(name, {})
        stale = state in {"verified", "failed"} and effective.get(name) != state
        details[name] = {"status": "stale" if stale else effective.get(name, "declared"),
                         "checked_at": result.get("checked_at"), "error": (metadata.get("feature_last_attempt", {}).get(name, {}).get("error") or result.get("error")),
                         "method": result.get("method"), "requires_reverification": stale,
                         "can_verify": name in supported,
                         **({key: result[key] for key in ("probe_version", "request_count") if key in result})}
    attempt = metadata.get("feature_attempt")
    verifying = attempt["feature"] if attempt and datetime.fromisoformat(attempt["deadline"]) > row["db_now"] else None
    return ([name for name in supported if name not in details and configured.get(name) != "unsupported"], details, verifying,
            {name: ("declared" if details[name]["status"] == "stale" else details[name]["status"])
             if name in details else state for name, state in configured.items()})


def current_vision_evidence(row, model) -> bool:
    """Reuse only a current successful image probe under its ORIGINAL contract.

    This is not a new digest, nor evidence of a multimodal feature combination.
    Older weak evidence without the full v2 provenance remains pending.
    """
    if (model is None or row["capability"] != "vlm_caption" or
            model.purpose != "vlm_caption" or model.registry_id != row["id"] or
            row["verification_status"] != "verified" or row["semantic_conflict"] or
            row["verified_at"] is None or row["attempt_id"] is not None):
        return False
    evidence = row["model_metadata"].get("capability_verification") or {}
    if (evidence.get("method") != "vlm_caption_probe" or
            evidence.get("probe_version") != "vlm_caption_v2" or
            type(evidence.get("request_count")) is not int or evidence["request_count"] != 1 or
            not evidence.get("checked_at")):
        return False
    try:
        return bool(chat_gateway.supports_vision_input(model) and
                    verification_is_current(row, model) and
                    evidence.get("digest") == capability_verification_digest(model) and
                    evidence.get("success_digest") == capability_verification_digest(model) and
                    evidence.get("success_transport_digest") == verification_transport_digest(model))
    except ModelError:
        return False


async def admit_chat_vision(conn, settings, model):
    """Resolve fresh image evidence for an already selected Chat invocation.

    Read both siblings and identity state in ONE statement. No writes, no
    provider request, and no mutation of the original model or old evidence.
    A result is invocation-local; callers must re-resolve on every invocation.
    """
    if model.purpose != "chat" or model.registry_id is None:
        raise DirectoryError("MODEL_CANONICAL_ID_REQUIRED", 422)
    if not chat_gateway.supports_vision_input(model):
        raise DirectoryError("MODEL_VISION_UNSUPPORTED", 422)
    rows = (await conn.execute(text("""
        SELECT r.*, i.enabled AS global_enabled, i.visible AS identity_visible,
               i.display_name AS identity_display_name
        FROM model_registry r JOIN model_identities i ON i.id=r.identity_id
        WHERE r.identity_id=(SELECT identity_id FROM model_registry WHERE id=:id)
        ORDER BY r.id
    """), {"id": model.registry_id})).mappings().all()
    current, _ = validate_chat_vision_pair(settings, model, rows)
    return replace(current, vision_admission=chat_gateway.chat_vision_admission_digest(current))


def validate_chat_vision_pair(settings, model, rows):
    """Shared evidence and transport checks for invocation and new business binding."""
    if model.purpose != "chat" or model.registry_id is None:
        raise DirectoryError("MODEL_CANONICAL_ID_REQUIRED", 422)
    if not chat_gateway.supports_vision_input(model):
        raise DirectoryError("MODEL_VISION_UNSUPPORTED", 422)
    primary = next((r for r in rows if r["id"] == model.registry_id and r["capability"] == "chat"), None)
    caption = next((r for r in rows if r["capability"] == "vlm_caption"), None)
    if primary is None or caption is None:
        raise DirectoryError("MODEL_VISION_VERIFICATION_REQUIRED", 422)
    if (len(rows) != 2 or any(
            (r["identity_id"], r["provider_id"], r["api_model_name"]) !=
            (primary["identity_id"], model.provider, model.model) or
            r["visible"] != r["identity_visible"] or
            r["display_name"] != r["identity_display_name"] or r["semantic_conflict"]
            for r in rows)):
        raise DirectoryError("MODEL_CANONICAL_ADOPTION_REQUIRED", 409)
    if caption["model_metadata"].get("vision_removed"):
        raise DirectoryError("MODEL_VISION_REMOVED", 409)
    if not all(r["global_enabled"] and r["enabled"] for r in rows):
        raise DirectoryError("MODEL_DISABLED", 409)
    current = to_model(settings, primary)
    source = to_model(settings, caption)
    if (current != model or primary["verification_status"] != "verified" or
            primary["attempt_id"] is not None or not verification_is_current(primary, current)):
        raise DirectoryError("MODEL_VERIFICATION_REQUIRED", 409)
    # Caption evidence does not prove an unrelated endpoint, credential, or
    # deployment. Purpose-specific timeout/retry budgets remain independent.
    if ((current.provider, current.model, current.adapter, current.endpoint,
         current.provider_revision, current.token, (current.metadata or {}).get("model_revision")) !=
        (source.provider, source.model, source.adapter, source.endpoint,
         source.provider_revision, source.token, (source.metadata or {}).get("model_revision"))):
        raise DirectoryError("MODEL_VISION_TRANSPORT_MISMATCH", 409)
    if not current_vision_evidence(caption, source):
        raise DirectoryError("MODEL_VISION_VERIFICATION_REQUIRED", 422)
    return current, caption


def public_model(settings, row) -> dict:
    metadata = row["model_metadata"]
    dimension = metadata.get("dimension")
    if dimension is None and len(row["legacy_dimensions"]) == 1:
        dimension = row["legacy_dimensions"][0]
    connection_error = None
    pair = None
    verification_model = None
    try:
        model = verification_model = to_model(settings, row, dimension=dimension)
        snapshot = public_snapshot(model.snapshot())
        pair = model.paired_reranker
    except ModelError as exc:
        snapshot = {"provider": row["provider_id"], "model": row["api_model_name"], "purpose": row["capability"],
                    "adapter": None, "dimension": dimension, "fingerprint": None}
        connection_error = str(exc)
        if connection_error == "PROVIDER_DISABLED":
            try:
                verification_model = to_model(settings, row, dimension=dimension, allow_disabled=True)
            except ModelError:
                pass
    verification_status = row["verification_status"]
    verification_error = row["verification_error"]
    if verification_status == "verifying" and row["attempt_deadline"] <= row["db_now"]:
        verification_status, verification_error = "uncertain", "VERIFY_ATTEMPT_EXPIRED"
    verification, eligible = public_verification(row, verification_model, verification_status, verification_error)
    status = ("disabled" if connection_error else "verified" if eligible else
              "unavailable" if verification_status in {"failed", "unavailable", "uncertain"} else "unchecked")
    lifecycle_state = lifecycle_state_for_row(row)
    addable, features, verifying, effective_features = public_features(settings, row, verification_model)
    public_metadata = {key: metadata[key] for key in
                       ("dimension", "context_tokens", "model_revision", "vector_contract", "max_output_tokens",
                        "input_modalities", "reasoning_efforts", "generation_parameters") if key in metadata}
    if "features" in metadata and row["capability"] != "vlm_caption":
        public_metadata["features"] = effective_features
    return {**snapshot, "id": row["id"], "identity_id": row.get("identity_id", row["id"]),
            "provider_id": row["provider_id"], "capability": row["capability"],
            "api_model_name": row["api_model_name"], "display_name": row["display_name"],
            "context_tokens": metadata.get("context_tokens"), "paired_reranker": pair,
            "default": row["is_default"] and eligible and not connection_error, "is_default": row["is_default"],
            "enabled": row["enabled"] and row["visible"] and eligible and not connection_error,
            "selectable": row["enabled"] and row["visible"] and eligible and not connection_error,
            "usable_for_existing": bool(row["enabled"] and eligible and not connection_error),
            "lifecycle_state": lifecycle_state,
            "configured_enabled": row["enabled"],
            "global_enabled": row.get("global_enabled", row["enabled"]),
            "visible": row["visible"], "origin": row["origin"], "status": status,
            "error": connection_error or verification_error, "provider_error": connection_error,
            "verification_status": verification_status, "verification_error": verification_error,
            "verified_at": row["verified_at"], "row_version": row["row_version"],
            "verification": verification, "feature_verification": features, "verifying_feature": verifying,
            "addable_features": addable, "model_metadata": public_metadata,
            **({"vision_removed": bool(metadata.get("vision_removed")),
                "vision_evidence_current": current_vision_evidence(row, verification_model),
                "vision_evidence_contract": (f"vision_request_v{metadata.get('capability_verification', {}).get('vision_request_contract_version', 1)}" if
                    "success_vision_request_digest" in metadata.get("capability_verification", {})
                    else "legacy_caption_v2")}
               if row["capability"] == "vlm_caption" else {})}


async def business_choices(conn, settings, *, chat_capabilities=None):
    """Only selectable, verified capabilities from visible, enabled identities."""
    rows = (await conn.execute(text("""
        SELECT r.*, clock_timestamp() AS db_now
        FROM model_registry r JOIN model_identities i ON i.id=r.identity_id
        WHERE r.visible AND r.enabled AND i.visible AND i.enabled
        ORDER BY r.provider_id, r.capability, r.display_name, r.id
    """))).mappings()
    choices = []
    for row in rows:
        try:
            model = require_eligible(settings, row)
        except ModelError:
            continue
        choices.append({
            "id": row["id"], "provider": model.provider, "model": model.model,
            "display_name": row["display_name"], "purpose": row["capability"],
            "dimension": model.dimension, "context_tokens": row["model_metadata"].get("context_tokens"),
            "enabled": True, "default": row["is_default"], "status": "verified",
            "error": None, "paired_reranker": model.paired_reranker,
        })
        if chat_capabilities is not None and model.purpose == "chat":
            choices[-1]["generation_capabilities"] = chat_capabilities(model)
    rankers = {(item["provider"], item["model"]) for item in choices if item["purpose"] == "reranker"}
    for item in choices:
        if (item["provider"], item["paired_reranker"]) not in rankers:
            item["paired_reranker"] = None
    return choices


async def list_models(conn, settings, provider=None, purpose=None, *, include_hidden=False):
    await require_registry(conn)
    has_identities = (await conn.execute(text("SELECT to_regclass('public.model_identities') IS NOT NULL"))).scalar_one()
    identity_projection = ", i.enabled AS global_enabled" if has_identities else ""
    identity_join = "JOIN model_identities i ON i.id=r.identity_id" if has_identities else ""
    rows = (await conn.execute(text(f"""SELECT r.*, clock_timestamp() AS db_now{identity_projection}
        FROM model_registry r {identity_join}
        WHERE (CAST(:provider AS varchar) IS NULL OR r.provider_id=:provider)
        AND (CAST(:purpose AS varchar) IS NULL OR r.capability=:purpose)
        AND (:include_hidden OR r.visible) ORDER BY r.provider_id, r.capability, r.display_name, r.id"""),
        dict(provider=provider, purpose=purpose, include_hidden=include_hidden))).mappings()
    return [public_model(settings, row) for row in rows]


async def record_event(conn, model_id, actor, kind, *, details=None, request_id=None):
    await conn.execute(text("""INSERT INTO model_registry_events(id,model_id,actor,event_type,request_id,details)
        VALUES (:id,:model_id,:actor,:kind,:request_id,:details)""").bindparams(bindparam("details", type_=JSONB)),
        dict(id=uuid4(), model_id=model_id, actor=actor, kind=kind, request_id=request_id or uuid4(),
             details=details or {}))


def require_declarable_features(settings, provider, capability, metadata, features):
    if not features:
        return
    _, adapter = capability_adapter(settings, provider, capability)
    if any(not chat_gateway.feature_probe_supported(capability, adapter, metadata, name) for name in features):
        raise DirectoryError("MODEL_FEATURE_DECLARATION_UNSUPPORTED", 422)


async def create_model(conn, settings, actor, payload, *, dimension=None):
    _, adapter = capability_adapter(settings, payload.provider_id, payload.capability)
    if payload.provider_id == "deepseek" and payload.api_model_name in {
        "deepseek-v4-flash", "deepseek-v4-flash-vision-exp", "deepseek-chat", "deepseek-reasoner",
    }:
        raise DirectoryError("MODEL_DEPRECATED_ALIAS", 422)
    metadata = payload.model_metadata.model_dump(exclude_none=True)
    if dimension is not None:
        if (payload.provider_id not in {"dashscope", "cloud", "siliconflow"}
                or payload.capability != "embedding"):
            raise DirectoryError("MODEL_METADATA_CAPABILITY_MISMATCH", 422)
        metadata["dimension"] = dimension
    if payload.capability == "vlm_caption":
        if metadata.get("features"):
            raise DirectoryError("MODEL_TEXT_FEATURE_REQUIRES_CHAT", 422)
        profile = chat_gateway.adapter_profile(adapter)
        modalities = metadata.get("input_modalities")
        if payload.api_model_name in profile.text_only_models or (modalities is not None and "image" not in modalities):
            raise DirectoryError("MODEL_VISION_UNSUPPORTED", 422)
    require_declarable_features(settings, payload.provider_id, payload.capability, metadata,
                                [name for name, state in metadata.get("features", {}).items() if state == "declared"])
    if payload.capability != "embedding" and "vector_contract" in metadata:
        raise DirectoryError("MODEL_METADATA_CAPABILITY_MISMATCH", 422)
    if payload.capability != "embedding" and "embedding_metric" in metadata:
        raise DirectoryError("MODEL_METADATA_CAPABILITY_MISMATCH", 422)
    identity = None
    if payload.identity_id is not None:
        await require_identities(conn)
        identity = await identity_row(conn, payload.identity_id, lock=True)
        if (identity["provider_id"], identity["api_model_name"]) != (payload.provider_id, payload.api_model_name):
            raise DirectoryError("MODEL_IDENTITY_MISMATCH", 422)
        if not identity["visible"]:
            raise DirectoryError("MODEL_NOT_SELECTABLE", 422)
        # Only non-vector generation capabilities share a provider API identity.
        # Historical embedding/re-ranking identities retain their own transport contracts.
        siblings = await identity_capabilities(conn, payload.identity_id)
        if payload.capability not in {"chat", "vlm_caption"} or any(
            sibling["capability"] not in {"chat", "vlm_caption"} for sibling in siblings
        ):
            raise DirectoryError("MODEL_IDENTITY_CAPABILITY_MISMATCH", 422)
        revisions = {sibling["model_metadata"].get("model_revision") for sibling in siblings}
        if metadata.get("model_revision") is None and len(revisions) == 1:
            revision = next(iter(revisions))
            if revision is not None:
                metadata["model_revision"] = revision
        if revisions != {metadata.get("model_revision")}:
            raise DirectoryError("MODEL_SEMANTIC_IDENTITY_MISMATCH", 422)
    extra_columns = ",identity_id,visible" if identity else ""
    extra_values = ",:identity_id,:visible" if identity else ""
    created = (await conn.execute(text(f"""INSERT INTO model_registry
        (id,provider_id,capability,api_model_name,display_name,origin,model_metadata{extra_columns})
        VALUES (:id,:provider,:capability,:name,:display_name,'user',:metadata{extra_values})
        ON CONFLICT (provider_id,api_model_name,capability) DO NOTHING RETURNING id
        """).bindparams(bindparam("metadata", type_=JSONB)),
        dict(id=uuid4(), provider=payload.provider_id, capability=payload.capability, name=payload.api_model_name,
             display_name=identity["display_name"] if identity else payload.display_name, metadata=metadata,
             **({"identity_id": identity["id"], "visible": identity["visible"]} if identity else {})))).scalar_one_or_none()
    if created is None:
        raise DirectoryError("MODEL_IDENTITY_ALREADY_EXISTS")
    await record_event(conn, created, actor, "registered")
    return public_model(settings, await get_model(conn, created))


async def update_row(conn, model_id, **fields):
    assignments = ", ".join(f"{key}=:{key}" for key in fields)
    statement = text(f"""UPDATE model_registry SET {assignments},
        row_version=row_version+1, updated_at=clock_timestamp() WHERE id=:id""")
    if "model_metadata" in fields:
        statement = statement.bindparams(bindparam("model_metadata", type_=JSONB))
    await conn.execute(statement, {"id": model_id, **fields})


async def interrupt(conn, row, actor, code):
    if row["attempt_id"] is None:
        return
    await update_row(conn, row["id"], attempt_id=None, attempt_deadline=None,
                     verification_status="uncertain", verification_error=code)
    await record_event(conn, row["id"], actor, "verify_interrupted", request_id=row["attempt_id"],
                       details={"status": "uncertain", "error": code})


async def disable_impact(conn, model_id: UUID) -> dict:
    row = await get_model(conn, model_id)
    if row.get("identity_id"):
        identity = await identity_row(conn, row["identity_id"])
        siblings = await identity_capabilities(conn, row["identity_id"])
        impacts = [await compute_disable_impact(conn, sibling) for sibling in siblings]
        impact = next(item for item in impacts if item["model_id"] == str(model_id))
        affected_profiles = (await conn.execute(text("""
            SELECT DISTINCT p.id,p.row_version FROM agent_node_model_profiles p
            LEFT JOIN model_registry r ON r.provider_id=p.default_provider_id AND r.capability=p.capability
                                       AND r.is_default
            WHERE p.identity_id=:id OR r.identity_id=:id ORDER BY p.id
        """), {"id": row["identity_id"]})).all()
        impact["counts"] = {key: sum(item["counts"][key] for item in impacts) for key in impact["counts"]}
        impact["counts"]["agent_node_profiles"] = len(affected_profiles)
        impact["currently_enabled"] = identity["enabled"]
        impact["affected_capabilities"] = [sibling["capability"] for sibling in siblings]
        impact["global_default_slots"] = sorted({slot for item in impacts for slot in item["global_default_slots"]})
        impact["preserved_capabilities"] = sorted({name for item in impacts for name in item["preserved_capabilities"]})
        impact["blocked_capabilities"] = sorted({name for item in impacts for name in item["blocked_capabilities"]})
        impact["warnings"] = list(dict.fromkeys(warning for item in impacts for warning in item["warnings"]))
        impact["impact_digest"] = fingerprint({"identity_version": identity["row_version"],
                                               "capabilities": [item["impact_digest"] for item in impacts],
                                               "profiles": [(str(pid), version) for pid, version in affected_profiles]})
        return impact
    return await compute_disable_impact(conn, row)


async def check_feature_removal(conn, row, removed):
    if not removed or not (await conn.execute(text(
        "SELECT to_regclass('public.agent_node_model_profiles') IS NOT NULL"
    ))).scalar_one():
        return
    from app.services.node_model_profiles import _manifest_requirements

    profiles = (await conn.execute(text("""SELECT * FROM agent_node_model_profiles
        WHERE lifecycle='active' AND (model_id=:id OR
            (:is_default AND default_provider_id=:provider AND capability=:capability))"""),
        {"id": row["id"], "is_default": row["is_default"], "provider": row["provider_id"],
         "capability": row["capability"]})).mappings()
    for profile in profiles:
        try:
            required = set(_manifest_requirements(dict(profile))["required_features"])
        except ModelError:
            # An active binding without a readable manifest cannot be checked safely.
            raise DirectoryError("MODEL_FEATURE_IN_USE", 409) from None
        options = profile["generation_options"]
        if options.get("streaming"):
            required.add("streaming")
        if options.get("thinking") == "enabled" or options.get("reasoning_effort") is not None:
            required.add("reasoning")
        response_type = options.get("response_format", {}).get("type", "text")
        if response_type != "text":
            required.add("json_object")
        if response_type == "json_schema":
            required.add("json_schema")
        if removed & required:
            raise DirectoryError("MODEL_FEATURE_IN_USE", 409)


async def patch_features(conn, settings, row, payload, metadata, updates):
    if row["capability"] == "vlm_caption":
        # Keep legacy evidence intact, including on unrelated metadata edits.
        if "features" in updates or payload.add_feature is not None:
            raise DirectoryError("MODEL_TEXT_FEATURE_REQUIRES_CHAT", 422)
        return
    old = row["model_metadata"].get("features", {})
    if "features" in updates and payload.add_feature is not None:
        raise DirectoryError("MODEL_FEATURE_PATCH_CONFLICT", 422)
    if payload.add_feature is not None:
        if old.get(payload.add_feature) == "unsupported":
            raise DirectoryError("MODEL_FEATURE_DECLARATION_UNSUPPORTED", 422)
        if old.get(payload.add_feature) in chat_gateway.DECLARED_FEATURE_STATES:
            raise DirectoryError("MODEL_FEATURE_ALREADY_DECLARED", 409)
        metadata["features"] = {**old, payload.add_feature: "declared"}
    elif "features" in updates:
        metadata["features"] = {
            name: old[name] if state == "declared" and old.get(name) in chat_gateway.DECLARED_FEATURE_STATES else state
            for name, state in (updates["features"] or {}).items()
        }
    current = metadata.get("features", {})
    declared = {name for name, state in current.items() if state in chat_gateway.DECLARED_FEATURE_STATES}
    previous = {name for name, state in old.items() if state in chat_gateway.DECLARED_FEATURE_STATES}
    require_declarable_features(settings, row["provider_id"], row["capability"], metadata, declared - previous)
    removed = previous - declared
    await check_feature_removal(conn, row, removed)
    if removed and "feature_verification" in metadata:
        metadata["feature_verification"] = {name: result for name, result in metadata["feature_verification"].items()
                                            if name not in removed}


def canonical_caption_can_enable(settings, primary, caption):
    """Evaluate the proposed enabled pair without rewriting its evidence."""
    if caption["model_metadata"].get("vision_removed"):
        return False
    rows = [{**r, "enabled": True, "global_enabled": True,
             "identity_visible": primary["visible"], "identity_display_name": primary["display_name"]}
            for r in (primary, caption)]
    try:
        validate_chat_vision_pair(settings, to_model(settings, rows[0]), rows)
    except ModelError:
        return False
    return True


def invalidate_legacy_vision(settings, row, metadata):
    # A legacy success has no wire digest. Compare the locked before/after
    # configurations while both are still available, leaving evidence intact.
    if (row["capability"] != "vlm_caption" or row["verified_at"] is None or
            "success_vision_request_digest" in metadata.get("capability_verification", {})):
        return
    try:
        before = to_model(settings, row)
        after = to_model(settings, {**row, "model_metadata": metadata})
        if chat_gateway.vision_request_digest(before) == chat_gateway.vision_request_digest(after):
            return
    except ModelError:
        pass
    metadata["legacy_vision_stale"] = True


async def patch_model(conn, settings, model_id, actor, payload, *, strict_canonical_enable=False):
    initial = await get_model(conn, model_id)
    identity = None
    siblings = ()
    if initial.get("identity_id"):
        identity = await identity_row(conn, initial["identity_id"], lock=True)
        siblings = await identity_capabilities(conn, identity["id"], lock=True)
    row = await get_model(conn, model_id, lock=True)
    if row["row_version"] != payload.row_version:
        raise DirectoryError("MODEL_ROW_VERSION_MISMATCH", 412)
    changes = payload.model_dump(
        exclude_unset=True,
        exclude={"row_version", "model_metadata", "add_feature", "confirm_disable", "expected_impact_digest"},
    )
    metadata = dict(row["model_metadata"] or {})
    updates = payload.model_metadata.model_dump(exclude_unset=True) if payload.model_metadata is not None else {}
    for key, value in updates.items():
        if key == "features":
            continue
        if key == "vector_contract" and value is not None and row["capability"] != "embedding":
            raise DirectoryError("MODEL_METADATA_CAPABILITY_MISMATCH", 422)
        if (key in {"model_revision", "vector_contract"} and value != metadata.get(key) and
                (row["verified_at"] is not None or row["origin"] != "user" or row["semantic_conflict"] or
                 len(siblings) > 1)):
            raise DirectoryError("MODEL_SEMANTIC_IDENTITY_IMMUTABLE")
        if value is None:
            metadata.pop(key, None)
        else:
            metadata[key] = value
    await patch_features(conn, settings, row, payload, metadata, updates)
    if updates or payload.add_feature:
        invalidate_legacy_vision(settings, row, metadata)
        await interrupt_changed_feature(conn, settings, row, metadata, actor)
    impact_summary = None
    if payload.enabled is False:
        if payload.confirm_disable is False:
            raise DirectoryError("MODEL_DISABLE_CONFIRMATION_REQUIRED", 422)
        if identity and (payload.confirm_disable is not True or not payload.expected_impact_digest):
            raise DirectoryError("MODEL_DISABLE_CONFIRMATION_REQUIRED", 422)
        live_impact = await disable_impact(conn, model_id)
        if payload.expected_impact_digest is not None and live_impact["impact_digest"] != payload.expected_impact_digest:
            raise ModelDisableImpactChangedError(live_impact)
        impact_summary = live_impact["counts"]
        metadata["admin_disabled"] = True
    elif payload.enabled is True:
        require_eligible(settings, {**row, "model_metadata": metadata})
        metadata.pop("admin_disabled", None)
    if metadata != row["model_metadata"]:
        changes["model_metadata"] = metadata
    changes = {key: value for key, value in changes.items() if row[key] != value}
    if changes.get("enabled") is False or changes.get("visible") is False:
        if row["is_default"]:
            changes["is_default"] = False
    if changes:
        await update_row(conn, model_id, **changes)
        details = {key: value for key, value in changes.items() if key in {"enabled", "visible", "is_default"}}
        if impact_summary is not None:
            details["impact_summary"] = impact_summary
        if payload.add_feature:
            details["feature"] = payload.add_feature
        await record_event(conn, model_id, actor, "updated", details={"fields": sorted(changes), **details})
    if identity:
        global_changes = {key: getattr(payload, key) for key in ("enabled", "visible", "display_name")
                          if key in payload.model_fields_set}
        if global_changes:
            assignments = ", ".join(f"{key}=:{key}" for key in global_changes)
            await conn.execute(text(f"""UPDATE model_identities SET {assignments},
                row_version=row_version+1,updated_at=clock_timestamp() WHERE id=:id"""),
                {"id": identity["id"], **global_changes})
        for sibling in siblings:
            if sibling["id"] == model_id or not global_changes:
                continue
            updates = {key: global_changes[key] for key in ("visible", "display_name") if key in global_changes}
            if payload.enabled is not None:
                sibling_meta = dict(sibling["model_metadata"])
                updates["enabled"] = False
                if payload.enabled:
                    sibling_meta.pop("admin_disabled", None)
                    try:
                        require_eligible(settings, sibling)
                    except ModelError:
                        pass
                    else:
                        updates["enabled"] = sibling["verification_status"] not in {"pending", "legacy", "failed"}
                else:
                    sibling_meta["admin_disabled"] = True
                if sibling["capability"] == "vlm_caption" and sibling_meta.get("vision_removed"):
                    updates["enabled"] = False
                    sibling_meta["admin_disabled"] = True
                if (payload.enabled and strict_canonical_enable and sibling["capability"] == "vlm_caption"
                        and not canonical_caption_can_enable(settings, row, sibling)):
                    updates["enabled"] = False
                updates["model_metadata"] = sibling_meta
            if updates.get("enabled") is False or updates.get("visible") is False:
                updates["is_default"] = False
            await update_row(conn, sibling["id"], **updates)
            await record_event(conn, sibling["id"], actor, "updated", details={"fields": sorted(updates)})
    return public_model(settings, await get_model(conn, model_id))


async def set_default(conn, settings, model_id, actor, *, value, row_version):
    row = await get_model(conn, model_id)
    group = f"cdp:model-default:{row['provider_id']}:{row['capability']}"
    await conn.execute(text("SELECT pg_advisory_xact_lock(hashtextextended(:group,0))"), {"group": group})
    if value and row["capability"] == "vlm_caption":
        from app.services.default_models import resolve_canonical_caption_default

        await resolve_canonical_caption_default(conn, settings, model_id, legacy_caption_id=True)
    row = await get_model(conn, model_id, lock=True)
    if row["row_version"] != row_version:
        raise DirectoryError("MODEL_ROW_VERSION_MISMATCH", 412)
    if row["is_default"] == value:
        return public_model(settings, row)
    if value:
        if not row["enabled"] or not row["visible"]:
            raise DirectoryError("MODEL_NOT_SELECTABLE", 422)
        require_eligible(settings, row)
        old = (await conn.execute(text("""SELECT *, clock_timestamp() AS db_now FROM model_registry
            WHERE provider_id=:provider AND capability=:purpose AND is_default FOR UPDATE"""),
            dict(provider=row["provider_id"], purpose=row["capability"]))).mappings().one_or_none()
        if old is not None:
            await update_row(conn, old["id"], is_default=False)
            await record_event(conn, old["id"], actor, "default_changed", details={"is_default": False})
    await update_row(conn, model_id, is_default=value)
    await record_event(conn, model_id, actor, "default_changed", details={"is_default": value})
    return public_model(settings, await get_model(conn, model_id))


async def read_events(conn, model_id, limit):
    try:
        await get_model(conn, model_id, share=True)
    except DirectoryError as exc:
        if str(exc) != "MODEL_NOT_FOUND" or not (await conn.execute(text(
                "SELECT to_regclass('public.model_registry_archive') IS NOT NULL"))).scalar_one():
            raise
        archive = (await conn.execute(text("SELECT snapshot->'events' FROM model_registry_archive WHERE model_id=:id"),
                                     {"id": model_id})).scalar_one_or_none()
        if archive is None:
            raise
        fields = ("id", "event_type", "actor", "request_id", "details", "created_at")
        return [{key: event[key] for key in fields} for event in reversed(archive[-limit:])]
    rows = (await conn.execute(text("""SELECT id, event_type, actor, request_id, details, created_at
        FROM model_registry_events WHERE model_id=:id ORDER BY created_at DESC,id DESC LIMIT :limit"""),
        {"id": model_id, "limit": limit})).mappings()
    return [dict(row) for row in rows]


async def interrupt_feature(conn, model_id, metadata, actor, code):
    attempt = metadata.pop("feature_attempt")
    result = {"status": "uncertain", "feature": attempt["feature"], "error": code}
    await record_event(conn, model_id, actor, "verify_interrupted", request_id=UUID(attempt["request_id"]), details=result)
    return result


async def interrupt_changed_feature(conn, settings, row, metadata, actor):
    attempt = metadata.get("feature_attempt")
    if not attempt:
        return
    feature = attempt["feature"]
    try:
        model = to_model(settings, {**row, "model_metadata": metadata})
        version = attempt.get("request_contract_version", 1)
        current = (chat_gateway.feature_verification_digest(model, feature, request_version=version)
                   if type(version) is int and version in (1, 2) else None)
    except ModelError:
        current = None
    if current != attempt["digest"] or metadata.get("features", {}).get(feature) not in chat_gateway.DECLARED_FEATURE_STATES:
        await interrupt_feature(conn, row["id"], metadata, actor, "VERIFY_MODEL_CHANGED")


async def start_verification(conn, settings, model_id, actor, request_id, feature=None, *, legacy_target=None,
                             scope_to_identity=False):
    row = await get_model(conn, model_id, lock=True)
    if row["attempt_id"] and row["attempt_deadline"] <= row["db_now"]:
        await interrupt(conn, row, "system:expiry", "VERIFY_ATTEMPT_EXPIRED")
        row = await get_model(conn, model_id)
    metadata = dict(row["model_metadata"])
    feature_attempt = metadata.get("feature_attempt")
    if feature_attempt and datetime.fromisoformat(feature_attempt["deadline"]) <= row["db_now"]:
        await interrupt_feature(conn, model_id, metadata, "system:expiry", "VERIFY_ATTEMPT_EXPIRED")
        await update_row(conn, model_id, model_metadata=metadata)
        row = await get_model(conn, model_id)
    params = dict(id=model_id, request_id=request_id)
    scope = "model_id=:id"
    if scope_to_identity:
        # The caller holds the Identity and Registry locks. Prefer an exact source
        # replay if historical requests already used this ID on both siblings.
        scope = "(model_id=:id OR model_id IN (SELECT id FROM model_registry WHERE identity_id=:identity_id))"
        params["identity_id"] = row["identity_id"]
    previous = (await conn.execute(text(f"""SELECT model_id, details FROM model_registry_events
        WHERE {scope} AND request_id=:request_id AND event_type LIKE 'verify_%'
        ORDER BY (model_id=:id) DESC, (event_type='verify_started'), created_at DESC LIMIT 1"""),
        params)).mappings().one_or_none()
    if previous is not None:
        if (scope_to_identity and previous["model_id"] != model_id) or previous["details"].get("feature") != feature:
            raise DirectoryError("VERIFY_REQUEST_TARGET_MISMATCH", 409)
        return None, previous["details"], None
    # Honor historical idempotent replays above, but never start another text
    # probe on Caption. Keep the original image probe and in-flight completion.
    if feature is not None and row["capability"] == "vlm_caption":
        raise DirectoryError("MODEL_TEXT_FEATURE_REQUIRES_CHAT", 422)
    if row["capability"] == "vlm_caption" and metadata.get("vision_removed"):
        raise DirectoryError("MODEL_VISION_REMOVED", 409)
    if legacy_target is not None:
        # Historical replay was resolved above. New probes use the same
        # target checks as the canonical route; the caller holds identity locks.
        primary_id, capability = legacy_target
        if primary_id is None:
            raise DirectoryError("MODEL_CANONICAL_ADOPTION_REQUIRED", 409)
        target, target_feature = await canonical_verification_target(conn, primary_id, capability)
        if (target, target_feature) != (model_id, feature):
            raise DirectoryError("MODEL_CANONICAL_ADOPTION_REQUIRED", 409)
    if row["attempt_id"] is not None or "feature_attempt" in metadata:
        raise DirectoryError("MODEL_VERIFICATION_IN_PROGRESS")
    if feature and metadata.get("features", {}).get(feature) not in chat_gateway.DECLARED_FEATURE_STATES:
        raise DirectoryError("MODEL_FEATURE_NOT_DECLARED", 422)
    try:
        model = to_model(settings, row)
    except ModelError as exc:
        if feature:
            raise DirectoryError(str(exc), 422) from None
        result = {"status": "unavailable", "error": str(exc)}
        await update_row(conn, model_id, verification_status="unavailable", verification_error=str(exc))
        await record_event(conn, model_id, actor, "verify_unavailable", request_id=request_id, details=result)
        return None, result, None
    model = replace(model, timeout_seconds=min(300, model.timeout_seconds))
    deadline = row["db_now"] + timedelta(seconds=model.timeout_seconds * (2 if feature == "tool_calling" else 1) + 15)
    if feature:
        if not chat_gateway.feature_probe_supported(model.purpose, model.adapter, metadata, feature):
            raise DirectoryError("MODEL_FEATURE_PROBE_UNSUPPORTED", 422)
        metadata["feature_attempt"] = {"request_id": str(request_id), "feature": feature, "deadline": deadline.isoformat(),
                                       "digest": chat_gateway.feature_verification_digest(model, feature, request_version=2),
                                       "request_contract_version": 2}
        await update_row(conn, model_id, model_metadata=metadata)
        await record_event(conn, model_id, actor, "verify_started", request_id=request_id,
                           details={"status": "verifying", "error": None, "feature": feature})
        return model, None, None
    await update_row(conn, model_id, attempt_id=request_id,
                     attempt_deadline=deadline,
                     verification_status="verifying", verification_error=None)
    await record_event(conn, model_id, actor, "verify_started", request_id=request_id,
                       details={"status": "verifying", "error": None})
    return model, None, row["row_version"] + 1


async def finish_feature_verification(conn, settings, row, actor, request_id, feature, error, *, telemetry=None):
    metadata = dict(row["model_metadata"])
    attempt = metadata.get("feature_attempt")
    if not attempt or (attempt["request_id"], attempt["feature"]) != (str(request_id), feature):
        return {"status": "uncertain", "feature": feature, "error": "VERIFY_MODEL_CHANGED"}
    if datetime.fromisoformat(attempt["deadline"]) <= row["db_now"]:
        result = await interrupt_feature(conn, row["id"], metadata, actor, "VERIFY_ATTEMPT_EXPIRED")
    else:
        await interrupt_changed_feature(conn, settings, row, metadata, actor)
        if "feature_attempt" not in metadata:
            result = {"status": "uncertain", "feature": feature, "error": "VERIFY_MODEL_CHANGED"}
        elif error in _INCOMPLETE_PROBE_ERRORS | _TEMPORARY_PROVIDER_ERRORS | {"MODEL_FEATURE_PROBE_UNSUPPORTED"}:
            # Keep prior success/digest/state untouched. A separate attempt summary
            # lets the UI report the interruption without minting verification evidence.
            metadata["feature_last_attempt"] = {**metadata.get("feature_last_attempt", {}),
                feature: {"error": error, "checked_at": row["db_now"].isoformat()}}
            result = await interrupt_feature(conn, row["id"], metadata, actor, error)
        else:
            metadata.pop("feature_attempt")
            if "feature_last_attempt" in metadata:
                metadata["feature_last_attempt"] = {k: v for k, v in metadata["feature_last_attempt"].items() if k != feature}
            status = "verified" if error is None else "failed"
            metadata["features"] = {**metadata["features"], feature: status}
            probe_info = {
                "digest": attempt["digest"],
                "request_contract_version": attempt.get("request_contract_version", 1),
                "checked_at": row["db_now"].isoformat(),
                "error": error,
                "method": chat_gateway.FEATURE_PROBE_METHODS.get(feature, f"{feature}_probe"),
            }
            if isinstance(telemetry, dict):
                for key in ("probe_version", "request_count", "incremental_chunks", "tool_choice_mode", "usage"):
                    if telemetry.get(key) is not None:
                        probe_info[key] = telemetry[key]
            metadata["feature_verification"] = {**metadata.get("feature_verification", {}), feature: probe_info}
            result = {"status": status, "feature": feature, "error": error}
            await record_event(conn, row["id"], actor, "verify_succeeded" if error is None else "verify_failed",
                               request_id=request_id, details=result)
    await update_row(conn, row["id"], model_metadata=metadata)
    return result


async def finish_verification(conn, model, actor, request_id, version, *, dimension=None, error=None, settings=None,
                              telemetry=None):
    row = await get_model(conn, model.registry_id, lock=True)
    if row["attempt_id"] != request_id:
        return {"status": "uncertain", "error": "VERIFY_MODEL_CHANGED"}
    if row["row_version"] != version:
        await interrupt(conn, row, actor, "VERIFY_MODEL_CHANGED")
        return {"status": "uncertain", "error": "VERIFY_MODEL_CHANGED"}
    if settings is not None:
        try:
            current_model = to_model(settings, row)
            current = capability_verification_digest(current_model)
            vision_changed = (model.purpose == "vlm_caption" and
                              chat_gateway.vision_request_digest(current_model, request_version=2) !=
                              chat_gateway.vision_request_digest(model, request_version=2))
        except ModelError:
            current, vision_changed = None, True
        if current != capability_verification_digest(model) or vision_changed:
            await interrupt(conn, row, actor, "VERIFY_MODEL_CHANGED")
            return {"status": "uncertain", "error": "VERIFY_MODEL_CHANGED"}
    if row["attempt_deadline"] <= row["db_now"]:
        await interrupt(conn, row, actor, "VERIFY_ATTEMPT_EXPIRED")
        return {"status": "uncertain", "error": "VERIFY_ATTEMPT_EXPIRED"}
    metadata = dict(row["model_metadata"])
    known = set(row["legacy_dimensions"])
    if "dimension" in metadata:
        known.add(metadata["dimension"])
    if error is None and dimension is not None and known - {dimension}:
        error = "MODEL_VECTOR_IDENTITY_CONFLICT"
    if error in _INCOMPLETE_PROBE_ERRORS | _TEMPORARY_PROVIDER_ERRORS:
        status = "unavailable" if error in _TEMPORARY_PROVIDER_ERRORS else "uncertain"
        # Reuse only existing, still-current proof. Do not promote stale/never verified models.
        prior_current = bool(row.get("verified_at") and not row.get("semantic_conflict")
                             and verification_is_current(row, model))
        await update_row(conn, model.registry_id, attempt_id=None, attempt_deadline=None,
                         verification_status="verified" if prior_current else status,
                         verification_error=error)
        result = {"status": status, "error": error}
        await record_event(conn, model.registry_id, actor,
                           "verify_unavailable" if status == "unavailable" else "verify_interrupted",
                           request_id=request_id, details=result)
        return result
    digest = capability_verification_digest(model)
    result_metadata = {**metadata.get("capability_verification", {}), "digest": digest,
                       "checked_at": row["db_now"].isoformat(), "method": f"{model.purpose}_probe"}
    if isinstance(telemetry, dict):
        for key in ("probe_version", "request_count", "usage"):
            if telemetry.get(key) is not None:
                result_metadata[key] = telemetry[key]
    metadata["capability_verification"] = result_metadata
    changes = {"attempt_id": None, "attempt_deadline": None, "verification_error": error, "model_metadata": metadata}
    if error is None:
        status, kind = "verified", "verify_succeeded"
        if dimension is not None:
            metadata["dimension"] = dimension
        if not legacy_feature_verification_current(row, model):
            historical = {name: {"digest": None} for name, state in metadata.get("features", {}).items()
                          if state in {"verified", "failed"}}
            if historical:
                metadata["feature_verification"] = {**historical, **metadata.get("feature_verification", {})}
        result_metadata["success_digest"] = digest
        result_metadata["success_transport_digest"] = verification_transport_digest(model)
        if (model.purpose == "vlm_caption" and isinstance(telemetry, dict) and
                telemetry.get("probe_version") == "vlm_caption_v2" and
                type(telemetry.get("request_count")) is int and telemetry["request_count"] == 1):
            metadata.pop("legacy_vision_stale", None)
            request_version = telemetry.get("request_contract_version", 1)
            result_metadata["success_vision_request_digest"] = chat_gateway.vision_request_digest(model, request_version=request_version)
            result_metadata["vision_request_contract_version"] = request_version
        changes.update(verified_at=row["db_now"], verified_policy=policy_digest(model),
                       model_metadata=metadata, semantic_conflict=False)
        if row.get("identity_id") and not metadata.get("admin_disabled"):
            parent = await identity_row(conn, row["identity_id"])
            if parent["enabled"]:
                changes["enabled"] = True
    else:
        status, kind = "failed", "verify_failed"
        changes.update(enabled=False, is_default=False, verified_policy=None)
        if error == "MODEL_VECTOR_IDENTITY_CONFLICT":
            changes["semantic_conflict"] = True
    await update_row(conn, model.registry_id, verification_status=status, **changes)
    result = {"status": status, "error": error}
    if error is None and dimension is not None:
        result["dimension"] = dimension
    if row["is_default"] and changes.get("is_default") is False:
        result["default_cleared"] = True
    await record_event(conn, model.registry_id, actor, kind, request_id=request_id, details=result)
    return result


async def canonical_verification_target(conn, model_id, capability):
    """Resolve and lock the public model and its internal probe target.

    The caller holds these locks through start_verification, never over I/O.
    No automatic adoption of foreign identities, no creation during verify.
    """
    initial = await get_model(conn, model_id)
    if initial["capability"] not in {"chat", "embedding", "reranker"}:
        raise DirectoryError("MODEL_CANONICAL_ID_REQUIRED", 422)
    identity = await identity_row(conn, initial["identity_id"], lock=True)
    siblings = await identity_capabilities(conn, identity["id"], lock=True)
    primary = next((r for r in siblings if r["id"] == model_id), None)
    if primary is None or primary["capability"] != initial["capability"]:
        raise DirectoryError("MODEL_CANONICAL_ADOPTION_REQUIRED", 409)
    kind = primary["capability"]
    allowed = {"chat", "vlm_caption"} if kind == "chat" else {kind}
    if (len({r["capability"] for r in siblings}) != len(siblings) or
            any(r["capability"] not in allowed or
                (r["provider_id"], r["api_model_name"], r["display_name"], r["visible"]) !=
                (identity["provider_id"], identity["api_model_name"], identity["display_name"], identity["visible"])
                for r in siblings)):
        raise DirectoryError("MODEL_CANONICAL_ADOPTION_REQUIRED", 409)
    if capability == kind:
        return primary["id"], None
    if kind != "chat" or capability not in {"vision", "reasoning", "tool_calling", "json_object", "streaming"}:
        raise DirectoryError("MODEL_METADATA_CAPABILITY_MISMATCH", 422)
    if capability != "vision":
        return primary["id"], capability
    caption = next((r for r in siblings if r["capability"] == "vlm_caption"), None)
    if caption is None:
        foreign = await find_model(conn, primary["provider_id"], "vlm_caption", primary["api_model_name"])
        if foreign is not None:
            raise DirectoryError("MODEL_CANONICAL_ADOPTION_REQUIRED", 409)
        raise DirectoryError("MODEL_FEATURE_NOT_DECLARED", 422)
    if (primary["semantic_conflict"] or caption["semantic_conflict"] or
            primary["model_metadata"].get("model_revision") != caption["model_metadata"].get("model_revision")):
        raise DirectoryError("MODEL_SEMANTIC_IDENTITY_MISMATCH", 422)
    for row in (primary, caption):
        modalities = row["model_metadata"].get("input_modalities")
        if modalities is not None and "image" not in modalities:
            raise DirectoryError("MODEL_VISION_DECLARATION_CONFLICT", 409)
    return caption["id"], None


async def verify(db, settings, model_id, actor, request_id, feature=None, *, canonical_capability=None, legacy_management=False):
    async with db.engine.begin() as conn:
        await require_registry(conn)
        canonical_id = model_id
        if canonical_capability is not None:
            await require_identities(conn)
            model_id, feature = await canonical_verification_target(conn, model_id, canonical_capability)
        probe_kwargs = {}
        if legacy_management and canonical_capability is None:
            initial = await get_model(conn, model_id)
            kind = initial["capability"]
            # Existing Caption feature requests may only replay history; the
            # original start_verification guard rejects all new such requests.
            if kind != "vlm_caption" or feature is None:
                await require_identities(conn)
                identity = await identity_row(conn, initial["identity_id"], lock=True)
                siblings = await identity_capabilities(conn, identity["id"], lock=True)
                if kind == "vlm_caption":
                    primary = next((r for r in siblings if r["capability"] == "chat"), None)
                    probe_kwargs["legacy_target"] = (primary["id"] if primary else None, "vision")
                else:
                    probe_kwargs["legacy_target"] = (model_id, feature or kind)
        model, result, version = await start_verification(
            conn, settings, model_id, actor, request_id, feature,
            scope_to_identity=canonical_capability is not None or "legacy_target" in probe_kwargs, **probe_kwargs,
        )
    if model is not None:
        dimension, error = None, None
        telemetry: dict = {}
        from app.services.model_calls import call_context
        try:
            with call_context(manager=db, actor_id=actor, logical_id=request_id, verification=True):
                if feature:
                    await chat_gateway.verify_feature(model, feature, request_id=request_id, telemetry=telemetry)
                else:
                    dimension = await verify_capability(model, request_id=request_id, telemetry=telemetry)
        except ModelError as exc:
            error = str(exc) if re.fullmatch(r"[A-Z0-9_]{1,100}", str(exc)) else "MODEL_VERIFY_FAILED"
        except asyncio.CancelledError:
            async with db.engine.begin() as conn:
                await finish_attempt(conn, settings, model, actor, request_id, version, feature, None,
                                     "VERIFY_REQUEST_CANCELLED", telemetry=telemetry)
            raise
        except Exception:
            error = "VERIFY_INTERNAL_ERROR"
        if model.provider_revision is not None:
            from app.schemas.dynamic_configuration import ConfigurationError
            from app.services.provider_configuration import capture_settings

            try:
                latest, _ = await capture_settings(settings)
                if latest._managed_provider_revisions.get(model.provider) != model.provider_revision:
                    error = "MODEL_VERIFY_PROVIDER_CHANGED"
                settings = latest
            except ConfigurationError:
                error = "MODEL_VERIFY_PROVIDER_UNAVAILABLE"
        async with db.engine.begin() as conn:
            result = await finish_attempt(conn, settings, model, actor, request_id, version, feature, dimension, error,
                                          telemetry=telemetry)
        chat_gateway.LOGGER.info(
            "model_probe_outcome %s",
            json.dumps(
                {
                    "provider_id": model.provider,
                    "model_id": str(model.registry_id) if model.registry_id else None,
                    "model": model.model,
                    "capability": model.purpose,
                    "feature": feature,
                    "request_id": str(request_id),
                    "status": result.get("status"),
                    "error_code": result.get("error"),
                    "probe_version": telemetry.get("probe_version"),
                    "request_count": telemetry.get("request_count", 0),
                    "usage": telemetry.get("usage", {}),
                },
                ensure_ascii=False,
                sort_keys=True,
            ),
        )
    if canonical_capability is not None:
        return {"model_id": canonical_id, "capability": canonical_capability,
                "source_registry_id": model_id, "request_id": request_id, "attempt": result}
    async with db.engine.connect() as conn:
        row = public_model(settings, await get_model(conn, model_id))
    return {"model": row, "request_id": request_id, "attempt": result}


async def finish_attempt(conn, settings, model, actor, request_id, version, feature, dimension, error, *,
                         telemetry=None):
    if feature:
        row = await get_model(conn, model.registry_id, lock=True)
        return await finish_feature_verification(conn, settings, row, actor, request_id, feature, error,
                                                 telemetry=telemetry)
    return await finish_verification(conn, model, actor, request_id, version, dimension=dimension, error=error,
                                     settings=settings, telemetry=telemetry)
