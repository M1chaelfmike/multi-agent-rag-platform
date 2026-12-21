"""Global system-level default model presets (Chat, VLM Caption, and KB E/R pair).

Architecture contract:
- Local + Cloud hybrid model presets are managed globally by capability, NOT per Provider.
- Provider only defines service connectivity/auth; Chat, VLM Caption, and Knowledge Base
  defaults may each use different providers independently.
- Embedding and optional reranking have independent provider identities and capability checks.
- Existing Knowledge Bases, Workflow node bindings, and ProcessingRun snapshots keep their
  own persisted model bindings and are NEVER mutated by global default changes.
- Legacy per-provider `model_registry.is_default` remains intact for backward compatibility
  (Workflow `default_provider_id` and pre-F4.3 callers) only when a global slot has not been
  explicitly configured.
"""
from __future__ import annotations

from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import bindparam, text
from sqlalchemy.dialects.postgresql import JSONB

from app.services.model_availability import (
    DirectoryError,
    ModelUnavailableError,
    evaluate_model_row,
    verification_is_current,
)
from app.services import model_directory as directory
from app.services.model_directory import get_model, public_model, select_business
from app.services.model_registry import ModelError, describe_providers, embedding_binding_snapshot

RETRIEVAL_PROVIDERS = frozenset({"local", "cloud"})

_CONSUMER_NOTES: dict[str, str] = {
    "chat": "系统默认文本对话预设（供后续 Agent Runtime 及未显式指定模型的 Chat 调用使用）",
    "vlm_caption": "文档上传与图片理解的默认 VLM 模型（独立于知识库检索 Provider）",
    "knowledge_base": "向量化与重排独立选择，仅影响后续默认选择",
}


async def defaults_schema_ready(conn) -> bool:
    return bool(
        (
            await conn.execute(
                text(
                    """SELECT to_regclass('public.system_default_models') IS NOT NULL
                       AND to_regclass('public.system_default_model_events') IS NOT NULL"""
                )
            )
        ).scalar_one()
    )


async def require_defaults_schema(conn) -> None:
    if not await defaults_schema_ready(conn):
        raise DirectoryError("GLOBAL_DEFAULTS_MIGRATION_REQUIRED", 503)


async def _load_row(conn, *, lock: bool = False):
    await require_defaults_schema(conn)
    sql = "SELECT * FROM system_default_models WHERE singleton" + (" FOR UPDATE" if lock else "")
    row = (await conn.execute(text(sql))).mappings().one_or_none()
    if row is None:
        await conn.execute(
            text("INSERT INTO system_default_models (singleton) VALUES (true) ON CONFLICT (singleton) DO NOTHING")
        )
        row = (await conn.execute(text(sql))).mappings().one()
    return row


async def _record_default_event(
    conn,
    *,
    slot: str,
    actor: str,
    row_version: int,
    previous_binding: dict[str, Any],
    next_binding: dict[str, Any],
) -> None:
    stmt = text(
        """INSERT INTO system_default_model_events
               (id, slot, actor, row_version, previous_binding, next_binding)
           VALUES (:id, :slot, :actor, :row_version, :previous_binding, :next_binding)"""
    ).bindparams(
        bindparam("previous_binding", type_=JSONB),
        bindparam("next_binding", type_=JSONB),
    )
    await conn.execute(
        stmt,
        {
            "id": uuid4(),
            "slot": slot,
            "actor": actor,
            "row_version": row_version,
            "previous_binding": previous_binding,
            "next_binding": next_binding,
        },
    )


async def _ambiguous_provider_defaults(conn) -> dict[str, bool]:
    chat_count = (
        await conn.execute(
            text(
                """SELECT count(*) FROM model_registry
                   WHERE capability = 'chat' AND is_default AND enabled AND visible"""
            )
        )
    ).scalar_one()
    vlm_count = (
        await conn.execute(
            text(
                """SELECT count(*) FROM model_registry
                   WHERE capability = 'vlm_caption' AND is_default AND enabled AND visible"""
            )
        )
    ).scalar_one()
    kb_count = (
        await conn.execute(
            text(
                """SELECT count(*)
                   FROM model_registry e
                   JOIN model_registry r
                     ON r.provider_id = e.provider_id
                    AND r.capability = 'reranker'
                    AND r.is_default AND r.enabled AND r.visible
                   WHERE e.capability = 'embedding'
                     AND e.provider_id IN ('local', 'cloud')
                     AND e.is_default AND e.enabled AND e.visible"""
            )
        )
    ).scalar_one()
    return {
        "chat": int(chat_count) > 1,
        "vlm_caption": int(vlm_count) > 1,
        "knowledge_base": int(kb_count) > 1,
    }


def _evaluate_bound_row(
    settings,
    row,
    *,
    affected_operation: str,
) -> tuple[str, str | None, str]:
    """Evaluate real business usability of a configured default model row.

    Returns (status, code, reason) where status is one of:
    - 'available'   (green):  satisfies all business availability checks.
    - 'warning'     (orange): unverified/stale or hidden (requires admin attention).
    - 'unavailable' (red):    disabled, provider disabled/unconfigured, or semantic conflict.
    """
    try:
        model = evaluate_model_row(
            settings,
            row,
            snapshot=None,
            affected_operation=affected_operation,
            allow_hidden=False,
        )
    except ModelUnavailableError as exc:
        if exc.code == "MODEL_VERIFICATION_REQUIRED":
            return "warning", exc.code, "模型验证已失效或尚未验证，需重新验证后方可用于新任务"
        return "unavailable", exc.code, exc.message
    except DirectoryError as exc:
        code = str(exc)
        if code == "MODEL_NOT_SELECTABLE" and row["enabled"] and not row["visible"]:
            return "warning", "MODEL_HIDDEN", "模型当前已隐藏，新任务无法选择作为默认模型；请恢复显示或更换默认模型"
        return "unavailable", code, f"当前绑定不可用（{code}）"

    if not row["enabled"]:
        if row["verification_status"] in {"pending", "legacy"}:
            return "warning", "MODEL_VERIFICATION_REQUIRED", "模型尚未完成验证与启用，需验证并启用后方可作为默认使用"
        return "unavailable", "MODEL_DISABLED", "模型已停用，无法作为默认模型使用"

    if not verification_is_current(row, model):
        return "warning", "MODEL_VERIFICATION_REQUIRED", "模型配置已变化，当前验证已失效，需重新验证"

    return "available", None, "当前绑定已验证并启用，满足业务可用性要求"


async def _legacy_kb_pair_rows(conn, provider: str):
    if provider not in RETRIEVAL_PROVIDERS:
        return None, None
    embed_row = (
        await conn.execute(
            text(
                """SELECT *, clock_timestamp() AS db_now FROM model_registry
                   WHERE provider_id = :provider AND capability = 'embedding' AND is_default"""
            ),
            {"provider": provider},
        )
    ).mappings().one_or_none()
    ranker_row = (
        await conn.execute(
            text(
                """SELECT *, clock_timestamp() AS db_now FROM model_registry
                   WHERE provider_id = :provider AND capability = 'reranker' AND is_default"""
            ),
            {"provider": provider},
        )
    ).mappings().one_or_none()
    return embed_row, ranker_row


def _provider_display_name(providers: dict[str, dict], provider_id: str | None) -> str | None:
    if not provider_id:
        return None
    info = providers.get(provider_id)
    return info["display_name"] if info else provider_id


async def _serialize_single_slot(
    conn,
    settings,
    providers: dict[str, dict],
    *,
    slot: str,
    model_id: UUID | None,
    explicit: bool,
    ambiguous: bool,
    affected_operation: str,
) -> dict[str, Any]:
    if model_id is None:
        reason = (
            "检测到多个 Provider 均配置了历史默认模型，无法自动继承，请由管理员明确指定全局默认模型"
            if ambiguous and not explicit
            else "尚未配置全局默认模型，请点击编辑选择"
        )
        return {
            "slot": slot,
            "configured": False,
            "source": "unconfigured",
            "status": "warning",
            "code": "AMBIGUOUS_LEGACY_DEFAULTS" if (ambiguous and not explicit) else "UNCONFIGURED",
            "reason": reason,
            "consumer_note": _CONSUMER_NOTES[slot],
            "provider_id": None,
            "provider_display_name": None,
            "model": None,
        }

    row = await get_model(conn, model_id)
    status, code, reason = _evaluate_bound_row(settings, row, affected_operation=affected_operation)
    return {
        "slot": slot,
        "configured": True,
        "source": "global" if explicit else "inherited",
        "status": status,
        "code": code,
        "reason": reason,
        "consumer_note": _CONSUMER_NOTES[slot],
        "provider_id": row["provider_id"],
        "provider_display_name": _provider_display_name(providers, row["provider_id"]),
        "model": public_model(settings, row),
    }


async def _serialize_kb_slot(
    conn,
    settings,
    providers: dict[str, dict],
    *,
    row,
    ambiguous: bool,
) -> dict[str, Any]:
    embed_id = row["kb_embedding_model_id"]
    ranker_id = row["kb_reranker_model_id"]
    explicit = row["kb_explicit"], row.get("kb_reranker_explicit", row["kb_explicit"])
    inherited = (None, None)
    if not all(explicit):
        inherited = await _legacy_kb_pair_rows(conn, getattr(settings, "CDP_RETRIEVAL_DEFAULT_PROVIDER", "cloud"))
    slots = {}
    for n, (kind, mid) in enumerate((("embedding", embed_id), ("reranker", ranker_id))):
        bound = await get_model(conn, mid) if mid else None if explicit[n] else inherited[n]
        if bound is None:
            slots[kind] = None
            continue
        status, code, reason = _evaluate_bound_row(settings, bound, affected_operation="kb_binding")
        slots[kind] = dict(status=status, code=code, reason=reason, model=public_model(settings, bound))
    provider = slots["embedding"]["model"]["provider_id"] if slots["embedding"] else None
    problem = next((item for item in slots.values() if item and item["status"] != "available"), None)
    configured = any(slots.values())
    return dict(slot="knowledge_base", configured=configured,
                source="global" if any(explicit) else "legacy_provider_default" if configured else "unconfigured",
                status=problem["status"] if problem else "available" if configured else "warning",
                code=problem["code"] if problem else None if configured else
                     "AMBIGUOUS_LEGACY_DEFAULTS" if ambiguous and not any(explicit) else "UNCONFIGURED",
                reason=problem["reason"] if problem else "已配置" if configured else "尚未配置",
                consumer_note=_CONSUMER_NOTES["knowledge_base"], provider_id=provider,
                provider_display_name=_provider_display_name(providers, provider), **slots)


async def read_global_defaults(conn, settings) -> dict[str, Any]:
    row = await _load_row(conn, lock=False)
    providers = describe_providers(settings)
    ambiguous = await _ambiguous_provider_defaults(conn)
    chat = await _serialize_single_slot(
        conn,
        settings,
        providers,
        slot="chat",
        model_id=row["chat_model_id"],
        explicit=bool(row["chat_explicit"]),
        ambiguous=ambiguous["chat"],
        affected_operation="chat_default",
    )
    vlm_caption = await _serialize_single_slot(
        conn,
        settings,
        providers,
        slot="vlm_caption",
        model_id=row["vlm_caption_model_id"],
        explicit=bool(row["vlm_caption_explicit"]),
        ambiguous=ambiguous["vlm_caption"],
        affected_operation="upload_caption",
    )
    knowledge_base = await _serialize_kb_slot(
        conn,
        settings,
        providers,
        row=row,
        ambiguous=ambiguous["knowledge_base"],
    )
    return {
        "row_version": int(row["row_version"]),
        "updated_by": row["updated_by"],
        "updated_at": row["updated_at"],
        "chat": chat,
        "vlm_caption": vlm_caption,
        "knowledge_base": knowledge_base,
        "legacy_compatibility": {
            "retrieval_default_provider_id": getattr(settings, "CDP_RETRIEVAL_DEFAULT_PROVIDER", "cloud"),
            "has_ambiguous_provider_defaults": ambiguous,
        },
    }


# Canonical default selection is additive: the legacy slot, foreign keys and
# event payloads continue to use the actual execution Registry ID.
async def _canonical_rows(conn):
    await directory.require_identities(conn)
    return (await conn.execute(text("""
        SELECT r.*, clock_timestamp() AS db_now, i.enabled AS global_enabled,
               i.visible AS identity_visible, i.display_name AS identity_display_name
        FROM model_registry r JOIN model_identities i ON i.id=r.identity_id
        ORDER BY r.id
    """))).mappings().all()


def _canonical_selection_model(settings, row, operation):
    if (not row["global_enabled"] or not row["enabled"] or not row["visible"] or
            not row["identity_visible"] or row["display_name"] != row["identity_display_name"]):
        raise DirectoryError("MODEL_NOT_SELECTABLE", 422)
    if row["verification_status"] != "verified" or row["attempt_id"] is not None:
        raise DirectoryError("MODEL_VERIFICATION_REQUIRED", 422)
    model = evaluate_model_row(settings, row, affected_operation=operation, allow_hidden=False)
    if not verification_is_current(row, model):
        raise DirectoryError("MODEL_VERIFICATION_REQUIRED", 422)
    return model


def _caption_execution_row(settings, primary, siblings):
    if primary["capability"] != "chat":
        raise DirectoryError("MODEL_CANONICAL_ID_REQUIRED", 422)
    model = _canonical_selection_model(settings, primary, "chat_default")
    _, caption = directory.validate_chat_vision_pair(settings, model, siblings)
    _canonical_selection_model(settings, caption, "upload_caption")
    return caption


async def resolve_canonical_caption_default(conn, settings, model_id, *, legacy_caption_id=False):
    """Lock Identity then its Registry siblings, in the existing edit order.

    Caller holds the global default singleton lock and owns the transaction.
    Never adopt or merge a legacy orphan by matching a model name.
    """
    initial = await get_model(conn, model_id)
    expected_kind = "vlm_caption" if legacy_caption_id else "chat"
    if initial["capability"] != expected_kind:
        raise DirectoryError("MODEL_CANONICAL_ID_REQUIRED", 422)
    identity = await directory.identity_row(conn, initial["identity_id"], lock=True)
    raw = await directory.identity_capabilities(conn, identity["id"], lock=True)
    siblings = [{**row, "global_enabled": identity["enabled"],
                 "identity_visible": identity["visible"],
                 "identity_display_name": identity["display_name"]} for row in raw]
    primary = next((r for r in siblings if r["capability"] == "chat" and
                    (legacy_caption_id or r["id"] == model_id)), None)
    if primary is None:
        raise DirectoryError("MODEL_CANONICAL_ADOPTION_REQUIRED", 409)
    caption_id = _caption_execution_row(settings, primary, siblings)["id"]
    if legacy_caption_id and caption_id != model_id:
        raise DirectoryError("MODEL_CANONICAL_ADOPTION_REQUIRED", 409)
    return caption_id


def _candidate(row):
    return {"model_id": row["id"], "identity_id": row["identity_id"],
            "model_type": row["capability"], "provider_id": row["provider_id"],
            "api_model_name": row["api_model_name"], "display_name": row["display_name"]}


def canonical_defaults_view(settings, legacy, rows):
    """Project current bindings separately from currently selectable candidates.

    An unavailable or Caption-only historical binding is not cleared or silently
    replaced. The legacy slot status remains the original business diagnostic.
    """
    by_id = {row["id"]: row for row in rows}
    by_identity = {}
    for row in rows:
        by_identity.setdefault(row["identity_id"], []).append(row)
    candidates = {key: [] for key in ("chat", "vlm_caption", "embedding", "reranker")}
    operations = {"chat": "chat_default", "embedding": "kb_binding", "reranker": "kb_binding"}
    for row in rows:
        kind = row["capability"]
        if kind not in operations or (kind != "chat" and row["provider_id"] not in RETRIEVAL_PROVIDERS):
            continue
        try:
            _canonical_selection_model(settings, row, operations[kind])
        except ModelError:
            continue
        candidates[kind].append(_candidate(row))
        if kind == "chat":
            try:
                _caption_execution_row(settings, row, by_identity[row["identity_id"]])
            except ModelError:
                continue
            candidates["vlm_caption"].append(_candidate(row))
    for items in candidates.values():
        items.sort(key=lambda item: (item["provider_id"], item["display_name"], str(item["model_id"])))

    def binding(slot, kind):
        bound = slot.get("model")
        canonical = bound.get("id") if bound is not None else None
        code = None
        if canonical is not None and kind == "vlm_caption":
            caption = by_id.get(canonical)
            siblings = by_identity.get(caption["identity_id"], []) if caption else []
            primary = next((r for r in siblings if r["capability"] == "chat"), None)
            if (primary is None or caption["capability"] != "vlm_caption" or len(siblings) != 2 or
                    (primary["provider_id"], primary["api_model_name"]) !=
                    (caption["provider_id"], caption["api_model_name"])):
                canonical = None
                code = "MODEL_CANONICAL_ADOPTION_REQUIRED"
            else:
                canonical = primary["id"]
        selectable = canonical is not None and any(c["model_id"] == canonical for c in candidates[kind])
        if canonical is not None and not selectable:
            code = "MODEL_NOT_SELECTABLE"
        return {**slot, "canonical_model_id": canonical,
                "canonical_selectable": selectable, "canonical_selection_code": code}

    kb = legacy["knowledge_base"]
    return {**legacy, "chat": binding(legacy["chat"], "chat"),
            "vlm_caption": binding(legacy["vlm_caption"], "vlm_caption"),
            "knowledge_base": {**kb, **{kind: binding(kb[kind], kind) if kb[kind] else None
                                      for kind in ("embedding", "reranker")}},
            "candidates": candidates}


async def read_canonical_defaults(conn, settings):
    return canonical_defaults_view(settings, await read_global_defaults(conn, settings),
                                   await _canonical_rows(conn))


async def set_canonical_caption_default(conn, settings, actor, *, model_id, row_version):
    legacy = await _set_single_default(
        conn, settings, actor, slot="vlm_caption", capability="vlm_caption",
        affected_operation="upload_caption", model_id=model_id, row_version=row_version,
        canonical_caption=True,
    )
    return canonical_defaults_view(settings, legacy, await _canonical_rows(conn))


async def _set_single_default(
    conn,
    settings,
    actor: str,
    *,
    slot: str,
    capability: str,
    affected_operation: str,
    model_id: UUID | None,
    row_version: int,
    canonical_caption: bool = False,
) -> dict[str, Any]:
    row = await _load_row(conn, lock=True)
    if int(row["row_version"]) != row_version:
        raise DirectoryError("DEFAULT_MODELS_ROW_VERSION_MISMATCH", 412)

    id_col = f"{slot}_model_id"
    prov_col = f"{slot}_provider_id"
    exp_col = f"{slot}_explicit"

    previous = {
        "model_id": str(row[id_col]) if row[id_col] else None,
        "provider_id": row[prov_col],
        "explicit": bool(row[exp_col]),
    }

    target_provider: str | None = None
    if model_id is not None:
        if canonical_caption:
            if slot != "vlm_caption" or capability != "vlm_caption":
                raise DirectoryError("MODEL_NOT_ALLOWED_FOR_PURPOSE", 422)
            model_id = await resolve_canonical_caption_default(conn, settings, model_id)
        elif capability == "vlm_caption":
            model_id = await resolve_canonical_caption_default(conn, settings, model_id, legacy_caption_id=True)
        selected = await select_business(
            conn,
            settings,
            capability,
            model_id=model_id,
            lock=True,
            allow_hidden=False,
            affected_operation=affected_operation,
        )
        # Re-check strict selectability (must be explicitly enabled, visible, verified).
        target_row = await get_model(conn, model_id, share=True)
        if (target_row.get("verification_status", "verified") != "verified" or target_row.get("attempt_id")
                or not target_row["enabled"] or not target_row["visible"]):
            raise DirectoryError("MODEL_NOT_SELECTABLE", 422)
        if not verification_is_current(target_row, selected):
            raise DirectoryError("MODEL_VERIFICATION_REQUIRED", 422)
        target_provider = selected.provider

    next_version = int(row["row_version"]) + 1
    await conn.execute(
        text(
            f"""UPDATE system_default_models
                SET {id_col} = :model_id,
                    {prov_col} = :provider_id,
                    {exp_col} = true,
                    row_version = :next_version,
                    updated_by = :actor,
                    updated_at = clock_timestamp()
                WHERE singleton"""
        ),
        {
            "model_id": model_id,
            "provider_id": target_provider,
            "next_version": next_version,
            "actor": actor,
        },
    )
    await _record_default_event(
        conn,
        slot=slot,
        actor=actor,
        row_version=next_version,
        previous_binding=previous,
        next_binding={
            "model_id": str(model_id) if model_id else None,
            "provider_id": target_provider,
            "explicit": True,
        },
    )
    return await read_global_defaults(conn, settings)


async def set_chat_default(conn, settings, actor: str, *, model_id: UUID | None, row_version: int) -> dict[str, Any]:
    return await _set_single_default(
        conn,
        settings,
        actor,
        slot="chat",
        capability="chat",
        affected_operation="chat_default",
        model_id=model_id,
        row_version=row_version,
    )


async def set_vlm_caption_default(
    conn, settings, actor: str, *, model_id: UUID | None, row_version: int
) -> dict[str, Any]:
    return await _set_single_default(
        conn,
        settings,
        actor,
        slot="vlm_caption",
        capability="vlm_caption",
        affected_operation="upload_caption",
        model_id=model_id,
        row_version=row_version,
    )


async def set_knowledge_base_default(
    conn,
    settings,
    actor: str,
    *,
    embedding_model_id: UUID | None,
    reranker_model_id: UUID | None,
    row_version: int,
    changed=None,
) -> dict[str, Any]:
    changed = changed if changed is not None else {"embedding_model_id", "reranker_model_id"}
    row = await _load_row(conn, lock=True)
    if int(row["row_version"]) != row_version:
        raise DirectoryError("DEFAULT_MODELS_ROW_VERSION_MISMATCH", 412)

    previous = {
        "provider_id": row["kb_provider_id"],
        "embedding_model_id": str(row["kb_embedding_model_id"]) if row["kb_embedding_model_id"] else None,
        "reranker_model_id": str(row["kb_reranker_model_id"]) if row["kb_reranker_model_id"] else None,
        "explicit": bool(row["kb_explicit"]),
        "reranker_explicit": row.get("kb_reranker_explicit", row["kb_explicit"]),
    }

    ids = {"embedding": embedding_model_id, "reranker": reranker_model_id}
    providers = {"embedding": row["kb_provider_id"], "reranker": row.get("kb_reranker_provider_id")}
    for kind in sorted(ids, key=lambda k: str(ids[k])):
        if kind + "_model_id" not in changed:
            ids[kind] = row["kb_" + kind + "_model_id"]
            continue
        mid = ids[kind]
        providers[kind] = None
        if mid is None:
            continue
        initial = await get_model(conn, mid)
        parent = await directory.identity_row(conn, initial["identity_id"], lock=True)
        bound = await get_model(conn, mid, share=True)
        if bound["identity_id"] != parent["id"]:
            raise DirectoryError("MODEL_NOT_SELECTABLE", 422)
        if not (parent["visible"] and parent["enabled"] and parent["display_name"] == bound["display_name"]
                and bound["verification_status"] == "verified" and bound["attempt_id"] is None):
            raise DirectoryError("MODEL_NOT_SELECTABLE", 422)
        if bound["capability"] != kind or bound["provider_id"] not in RETRIEVAL_PROVIDERS:
            raise DirectoryError("MODEL_NOT_ALLOWED_FOR_PURPOSE", 422)
        model = await select_business(conn, settings, kind, model_id=mid, lock=True,
                                      allow_hidden=False, affected_operation="kb_binding")
        if not bound["enabled"] or not bound["visible"] or not verification_is_current(bound, model):
            raise DirectoryError("MODEL_VERIFICATION_REQUIRED", 422)
        providers[kind] = model.provider
    embedding_model_id, reranker_model_id = ids.values()
    target_provider = providers["embedding"]
    embed_explicit = "embedding_model_id" in changed or row["kb_explicit"]
    rank_explicit = "reranker_model_id" in changed or row.get("kb_reranker_explicit", row["kb_explicit"])
    next_version = int(row["row_version"]) + 1
    await conn.execute(
        text(
            """UPDATE system_default_models
               SET kb_provider_id = :provider_id,
                   kb_embedding_model_id = :embedding_model_id,
                   kb_reranker_model_id = :reranker_model_id,
                   kb_reranker_provider_id = :rank_provider,
                   kb_explicit = :embed_explicit, kb_reranker_explicit = :rank_explicit,
                   row_version = :next_version,
                   updated_by = :actor,
                   updated_at = clock_timestamp()
               WHERE singleton"""
        ),
        {
            "provider_id": target_provider,
            "embedding_model_id": embedding_model_id,
            "rank_provider": providers["reranker"], "embed_explicit": embed_explicit,
            "rank_explicit": rank_explicit,
            "reranker_model_id": reranker_model_id,
            "next_version": next_version,
            "actor": actor,
        },
    )
    await _record_default_event(
        conn,
        slot="knowledge_base",
        actor=actor,
        row_version=next_version,
        previous_binding=previous,
        next_binding={
            "provider_id": target_provider,
            "embedding_model_id": str(embedding_model_id) if embedding_model_id else None,
            "reranker_model_id": str(reranker_model_id) if reranker_model_id else None,
            "explicit": embed_explicit, "reranker_explicit": rank_explicit,
        },
    )
    return await read_global_defaults(conn, settings)


async def read_default_events(conn, limit: int = 50) -> list[dict[str, Any]]:
    await require_defaults_schema(conn)
    rows = (
        await conn.execute(
            text(
                """SELECT id, slot, actor, row_version, previous_binding, next_binding, created_at
                   FROM system_default_model_events
                   ORDER BY created_at DESC, id DESC
                   LIMIT :limit"""
            ),
            {"limit": limit},
        )
    ).mappings().all()
    return [dict(row) for row in rows]


async def global_default_slots_for_model(conn, model_id: UUID) -> list[str]:
    """Return which global default slots currently point to model_id (for disable-impact preflight)."""
    if not await defaults_schema_ready(conn):
        return []
    row = (await conn.execute(text("SELECT * FROM system_default_models WHERE singleton"))).mappings().one_or_none()
    if row is None:
        return []
    slots: list[str] = []
    if row["chat_model_id"] == model_id:
        slots.append("chat")
    if row["vlm_caption_model_id"] == model_id:
        slots.append("vlm_caption")
    if row["kb_embedding_model_id"] == model_id:
        slots.append("kb_embedding")
    if row["kb_reranker_model_id"] == model_id:
        slots.append("kb_reranker")
    return slots


async def resolve_global_default_chat(conn, settings, *, lock: bool = False):
    """Resolve global default Chat model (fail-closed, never silently switches providers)."""
    if not await defaults_schema_ready(conn):
        raise DirectoryError("GLOBAL_DEFAULTS_MIGRATION_REQUIRED", 503)
    row = await _load_row(conn, lock=False)
    if row["chat_model_id"] is None:
        raise DirectoryError("MODEL_DEFAULT_REQUIRED", 422)
    model = await select_business(
        conn,
        settings,
        "chat",
        model_id=row["chat_model_id"],
        lock=lock,
        allow_hidden=False,
        affected_operation="chat_default",
    )
    target_row = await get_model(conn, row["chat_model_id"])
    if not target_row["enabled"]:
        raise ModelUnavailableError(
            "MODEL_DISABLED",
            model_id=target_row["id"],
            provider_id=target_row["provider_id"],
            capability="chat",
            affected_operation="chat_default",
            status=409,
        )
    return model


async def resolve_global_default_vlm(conn, settings, *, lock: bool = False, legacy_if_unmigrated: bool = True,
                                     allow_parser_only: bool = False):
    """Resolve global default VLM Caption model for uploads without explicit vlm_config.

    Priority:
    1. If `system_default_models` has `vlm_caption_model_id`, use that exact model (any provider).
       If it is disabled/hidden/stale/provider-disabled, fail closed with structured error.
    2. If `vlm_caption_explicit` is true and model_id is NULL, fail closed (`MODEL_DEFAULT_REQUIRED`).
    3. Legacy compatibility (only before F4.3 explicit configuration): fall back to `'cloud'`
       provider default only when there are no ambiguous multi-provider defaults.
    4. Return None only for managed parser-only admission with no global choice
       and no Provider default at all. Errors never imply permission to defer.
    """
    # Parser-only is an explicit caller policy, not an exception handler for any
    # missing/invalid default. Require the current schema before allowing it.
    schema_ready = await defaults_schema_ready(conn)
    if allow_parser_only:
        if not schema_ready:
            raise DirectoryError("GLOBAL_DEFAULTS_MIGRATION_REQUIRED", 503)
        if not await directory.registry_ready(conn):
            raise DirectoryError("MODEL_REGISTRY_MIGRATION_REQUIRED", 503)
    if schema_ready:
        row = await _load_row(conn, lock=lock)
        if row["vlm_caption_model_id"] is not None:
            model = await select_business(
                conn,
                settings,
                "vlm_caption",
                model_id=row["vlm_caption_model_id"],
                lock=lock,
                allow_hidden=False,
                affected_operation="upload_caption",
            )
            target_row = await get_model(conn, row["vlm_caption_model_id"])
            if not target_row["enabled"]:
                raise ModelUnavailableError(
                    "MODEL_DISABLED",
                    model_id=target_row["id"],
                    provider_id=target_row["provider_id"],
                    capability="vlm_caption",
                    affected_operation="upload_caption",
                    status=409,
                )
            return model
        if row["vlm_caption_explicit"]:
            raise DirectoryError("MODEL_DEFAULT_REQUIRED", 422)
        ambiguous = await _ambiguous_provider_defaults(conn)
        if ambiguous["vlm_caption"]:
            raise DirectoryError("MODEL_DEFAULT_REQUIRED", 422)
    if allow_parser_only:
        # Even a non-cloud or unusable legacy default represents a configured
        # choice. Do not reinterpret it as permission to defer captions.
        configured = (await conn.execute(text("""
            SELECT EXISTS (SELECT 1 FROM model_registry
                           WHERE capability='vlm_caption' AND is_default)
        """))).scalar_one()
        if not configured:
            return None
    return await select_business(
        conn,
        settings,
        "vlm_caption",
        "cloud",
        lock=lock,
        legacy_if_unmigrated=legacy_if_unmigrated and not allow_parser_only,
        affected_operation="upload_caption",
    )


async def global_kb_default_ids_for_provider(conn, provider: str) -> tuple[UUID | None, UUID | None]:
    if not await defaults_schema_ready(conn):
        return None, None
    row = (await conn.execute(text("SELECT * FROM system_default_models WHERE singleton"))).mappings().one_or_none()
    if row is None:
        return None, None
    return row["kb_embedding_model_id"], row["kb_reranker_model_id"]


async def resolve_global_default_kb_pair(conn, settings, *, lock: bool = False):
    """Resolve global default Knowledge Base E/R pair if explicitly or unambiguously configured.

    Returns:
    - `(snapshot, ranker, provider_id)` when global KB default is bound and usable.
    - `None` ONLY when `system_default_models` does not exist OR `kb_embedding_model_id IS NULL`
      and `kb_explicit` is false (signaling caller to apply legacy `CDP_RETRIEVAL_DEFAULT_PROVIDER`
      compatibility).
    - Raises `DirectoryError` / `ModelUnavailableError` fail-closed when a bound global default
      is unavailable OR when an admin explicitly cleared the global KB default (`kb_explicit=true`).
    """
    if not await defaults_schema_ready(conn):
        return None
    row = await _load_row(conn, lock=False)
    embed_id = row["kb_embedding_model_id"]
    ranker_id = row["kb_reranker_model_id"]
    if embed_id is not None and ranker_id is None and not row.get("kb_reranker_explicit", row["kb_explicit"]):
        _, inherited = await _legacy_kb_pair_rows(conn, getattr(settings, "CDP_RETRIEVAL_DEFAULT_PROVIDER", "cloud"))
        ranker_id = inherited["id"] if inherited else None
    if embed_id is None:
        if row["kb_explicit"]:
            raise DirectoryError("KB_RETRIEVAL_DEFAULT_INVALID:none:MODEL_DEFAULT_REQUIRED", 422)
        return None

    provider = row["kb_provider_id"]
    if provider not in RETRIEVAL_PROVIDERS:
        raise DirectoryError(f"KB_RETRIEVAL_DEFAULT_INVALID:{provider}:RETRIEVAL_PROVIDER_UNSUPPORTED", 422)
    try:
        embed = await select_business(
            conn,
            settings,
            "embedding",
            model_id=embed_id,
            lock=lock,
            allow_hidden=False,
            affected_operation="kb_binding",
        )
        embed_row = await get_model(conn, embed_id)
        if not embed_row["enabled"]:
            raise ModelUnavailableError(
                "MODEL_DISABLED",
                model_id=embed_row["id"],
                provider_id=embed_row["provider_id"],
                capability="embedding",
                affected_operation="kb_binding",
                status=409,
            )
        if ranker_id is None:
            return embedding_binding_snapshot(embed), None, provider
        ranker = await select_business(
            conn,
            settings,
            "reranker",
            model_id=ranker_id,
            lock=lock,
            allow_hidden=False,
            affected_operation="kb_binding",
        )
        ranker_row = await get_model(conn, ranker_id)
        if not ranker_row["enabled"]:
            raise ModelUnavailableError(
                "MODEL_DISABLED",
                model_id=ranker_row["id"],
                provider_id=ranker_row["provider_id"],
                capability="reranker",
                affected_operation="kb_binding",
                status=409,
            )
        if ranker.provider not in RETRIEVAL_PROVIDERS or embed.provider != provider:
            raise DirectoryError("RETRIEVAL_PROVIDER_MISMATCH", 409)
    except ModelUnavailableError as exc:
        raise DirectoryError(f"KB_RETRIEVAL_DEFAULT_INVALID:{provider}:{exc.code}", 422) from None
    except DirectoryError as exc:
        raise DirectoryError(f"KB_RETRIEVAL_DEFAULT_INVALID:{provider}:{exc}", 422) from None
    return embedding_binding_snapshot(embed), ranker, provider
