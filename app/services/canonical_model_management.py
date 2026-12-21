"""Canonical registration, editing and lifecycle management.

The caller owns one transaction; these operations never call a Provider.
Legacy write APIs remain until cutover.
"""
from sqlalchemy import text

from pydantic import ValidationError

from app.schemas.model_dispatch import CanonicalModelDraft, ModelDraft, ModelMetadata
from app.services import model_directory as directory
from app.services.model_availability import DirectoryError, ModelDisableImpactChangedError
from app.services.model_capability_projection import project_registry


async def register(conn, settings, actor, payload: CanonicalModelDraft):
    metadata = payload.model_metadata.model_dump(exclude_none=True)
    wants_vision = payload.model_type == "chat" and "image" in (metadata.get("input_modalities") or [])
    if payload.model_type == "chat":
        if await directory.find_model(conn, payload.provider_id, "chat", payload.api_model_name):
            raise DirectoryError("MODEL_IDENTITY_ALREADY_EXISTS", 409)
        # Do not auto-merge a historical Caption-only model or silently claim
        # its name. A later migration/adoption operation will handle it.
        if await directory.find_model(conn, payload.provider_id, "vlm_caption", payload.api_model_name):
            raise DirectoryError("MODEL_CANONICAL_ADOPTION_REQUIRED", 409)
    common = dict(provider_id=payload.provider_id, api_model_name=payload.api_model_name,
                  display_name=payload.display_name)
    primary = await directory.create_model(conn, settings, actor, ModelDraft(
        **common, capability=payload.model_type, model_metadata=payload.model_metadata),
        **({"dimension": payload.dimension} if payload.dimension is not None else {}))
    rows = [primary]
    if wants_vision:
        # Caption needs the same semantic revision and protocol declarations,
        # but is NOT a second owner of the text feature declarations/results.
        caption_metadata = {k: v for k, v in metadata.items() if k != "features"}
        caption = await directory.create_model(conn, settings, actor, ModelDraft(
            **common, capability="vlm_caption", identity_id=primary["identity_id"],
            model_metadata=ModelMetadata(**caption_metadata)))
        rows.append(caption)
    # Projection is still a preview until Vision verification cutover.
    return project_registry(rows)["models"][0]


async def _locked_canonical(conn, model_id, row_version):
    """Same identity -> sibling row lock order as the legacy patch service."""
    initial = await directory.get_model(conn, model_id)
    if initial["capability"] not in {"chat", "embedding", "reranker"}:
        raise DirectoryError("MODEL_CANONICAL_ID_REQUIRED", 422)
    identity = await directory.identity_row(conn, initial["identity_id"], lock=True)
    siblings = await directory.identity_capabilities(conn, identity["id"], lock=True)
    row = next((r for r in siblings if r["id"] == model_id), None)
    if row is None:
        raise DirectoryError("MODEL_NOT_FOUND", 404)
    if row["row_version"] != row_version:
        raise DirectoryError("MODEL_ROW_VERSION_MISMATCH", 412)
    allowed = {"chat", "vlm_caption"} if row["capability"] == "chat" else {row["capability"]}
    if (any(r["capability"] not in allowed or
            (r["provider_id"], r["api_model_name"], r["display_name"], r["visible"]) !=
            (identity["provider_id"], identity["api_model_name"], identity["display_name"], identity["visible"])
            for r in siblings) or len({r["capability"] for r in siblings}) != len(siblings)):
        raise DirectoryError("MODEL_CANONICAL_ADOPTION_REQUIRED", 409)
    if any(r["attempt_id"] is not None or r["model_metadata"].get("feature_attempt") for r in siblings):
        # A changed row_version can invalidate an outstanding base probe even
        # when the actual request contract is unchanged. Do not interrupt it.
        raise DirectoryError("MODEL_VERIFICATION_IN_PROGRESS", 409)
    caption = None
    if row["capability"] == "chat":
        caption = await directory.find_model(conn, row["provider_id"], "vlm_caption", row["api_model_name"])
        if caption is not None and (caption["identity_id"] != identity["id"] or
                not any(r["id"] == caption["id"] for r in siblings)):
            raise DirectoryError("MODEL_CANONICAL_ADOPTION_REQUIRED", 409)
        if caption is not None and (caption["model_metadata"].get("model_revision") !=
                                    row["model_metadata"].get("model_revision")):
            raise DirectoryError("MODEL_SEMANTIC_IDENTITY_MISMATCH", 422)
    return identity, row, caption


async def _declare_vision(conn, settings, actor, identity, row, caption):
    metadata = dict(row["model_metadata"])
    modalities = metadata.get("input_modalities")
    if caption is not None and (
        (modalities is not None and "image" not in modalities) or
        (caption["model_metadata"].get("input_modalities") is not None and
         "image" not in caption["model_metadata"]["input_modalities"])
    ):
        # Do not silently repair conflicting legacy declarations or evidence.
        raise DirectoryError("MODEL_VISION_DECLARATION_CONFLICT", 409)
    if row["semantic_conflict"] or (caption is not None and caption["semantic_conflict"]):
        raise DirectoryError("MODEL_SEMANTIC_IDENTITY_MISMATCH", 422)
    _, adapter = directory.capability_adapter(settings, row["provider_id"], "vlm_caption")
    profile = directory.chat_gateway.adapter_profile(adapter)
    if row["api_model_name"] in profile.text_only_models:
        raise DirectoryError("MODEL_VISION_UNSUPPORTED", 422)
    if caption is not None and caption["model_metadata"].get("vision_removed"):
        restored = dict(caption["model_metadata"])
        restored.pop("vision_removed", None)
        # Restore declaration independently of execution. Preserve the old
        # probe evidence; only reactivate when the CURRENT pair qualifies.
        if identity["enabled"]:
            restored.pop("admin_disabled", None)
        enabled = bool(identity["enabled"] and row["enabled"] and
                       directory.canonical_caption_can_enable(settings, row,
                           {**caption, "model_metadata": restored}))
        await directory.update_row(conn, caption["id"], model_metadata=restored,
                                   enabled=enabled, is_default=False)
        await directory.record_event(conn, caption["id"], actor, "updated",
                                     details={"feature": "vision", "action": "restored", "enabled": enabled})
        # Advance the public resource version exactly once, even if the
        # previous modalities were already explicit.
        metadata["input_modalities"] = ["text", "image"]
        await directory.update_row(conn, row["id"], model_metadata=metadata)
        await directory.record_event(conn, row["id"], actor, "updated",
                                     details={"feature": "vision", "action": "restored"})
        return
    if caption is None:
        # Only public request configuration may be copied. Never copy Chat
        # verification, attempts, text feature flags or credential material.
        keys = ("context_tokens", "model_revision", "max_output_tokens",
                "reasoning_efforts", "generation_parameters")
        caption_metadata = {key: metadata[key] for key in keys if key in metadata}
        caption_metadata["input_modalities"] = ["text", "image"]
        await directory.create_model(conn, settings, actor, ModelDraft(
            provider_id=row["provider_id"], api_model_name=row["api_model_name"],
            display_name=identity["display_name"], capability="vlm_caption", identity_id=identity["id"],
            model_metadata=ModelMetadata(**caption_metadata)))
    if modalities != ["text", "image"] and modalities != ["image", "text"]:
        # input_modalities is not an input of the current Chat base/text
        # feature digests. Keep the original evidence byte-for-byte.
        metadata["input_modalities"] = ["text", "image"]
        await directory.update_row(conn, row["id"], model_metadata=metadata)
        await directory.record_event(conn, row["id"], actor, "updated",
                                     details={"fields": ["model_metadata"], "feature": "vision"})
    elif caption is None:
        # Even if modalities were declared earlier, creation changes the
        # canonical resource. Advance its optimistic version atomically.
        await directory.update_row(conn, row["id"], model_metadata=metadata)
        await directory.record_event(conn, row["id"], actor, "updated",
                                     details={"fields": ["model_metadata"], "feature": "vision"})


async def edit(conn, settings, model_id, actor, payload):
    """One explicit canonical edit, with no probes and one caller transaction."""
    from app.schemas.model_dispatch import ModelPatch

    identity, row, caption = await _locked_canonical(conn, model_id, payload.row_version)
    if payload.add_feature is not None and row["capability"] != "chat":
        raise DirectoryError("MODEL_METADATA_CAPABILITY_MISMATCH", 422)
    if payload.add_feature == "vision":
        await _declare_vision(conn, settings, actor, identity, row, caption)
    elif payload.model_metadata is not None or payload.vision_metadata is not None:
        await _edit_configuration(conn, settings, actor, row, caption, payload)
    else:
        # Reuse the existing metadata/feature validation and name propagation.
        await directory.patch_model(conn, settings, model_id, actor, ModelPatch(**payload.model_dump(exclude_unset=True)))
    return await _project_current(conn, settings, identity["id"])


async def _project_current(conn, settings, identity_id):
    current_identity = await directory.identity_row(conn, identity_id)
    rows = await directory.identity_capabilities(conn, identity_id)
    public = [directory.public_model(settings, {**r, "global_enabled": current_identity["enabled"]}) for r in rows]
    return project_registry(public)["models"][0]


async def lifecycle_impact(conn, model_id):
    row = await directory.get_model(conn, model_id)
    if row["capability"] not in {"chat", "embedding", "reranker"}:
        raise DirectoryError("MODEL_CANONICAL_ID_REQUIRED", 422)
    impact = await directory.disable_impact(conn, model_id)
    counts = dict(impact["counts"])
    refs = {key: counts.pop(key) for key in ("documents", "embedding_builds", "index_versions") if key in counts}
    refs["profiles"] = counts.get("agent_node_profiles", 0)
    if refs["profiles"]:
        refs["workflows"] = (await conn.execute(text("""
            SELECT count(DISTINCT p.graph_key) FROM agent_node_model_profiles p
            LEFT JOIN model_registry r ON r.provider_id=p.default_provider_id
                AND r.capability=p.capability AND r.is_default
            WHERE p.identity_id=:identity OR r.identity_id=:identity
        """), {"identity": row["identity_id"]})).scalar_one()
    return {**impact, "counts": counts, "references": refs}


async def set_lifecycle(conn, settings, model_id, actor, payload):
    """Reuse legacy identity-wide mutations under the same row locks.

    Hiding is not enabling: never silently reactivate a disabled model or a
    pending Caption. Explicit re-enable requires current base evidence.
    """
    from app.schemas.model_dispatch import ModelPatch

    identity, row, _ = await _locked_canonical(conn, model_id, payload.row_version)
    configured = bool(identity["enabled"] and row["enabled"])
    fields = {"row_version": payload.row_version}
    reenable = False
    if payload.state == "disabled":
        fields.update(enabled=False, confirm_disable=payload.confirm_disable,
                      expected_impact_digest=payload.expected_impact_digest)
    elif payload.state == "hidden":
        if not configured:
            raise DirectoryError("MODEL_ENABLE_BEFORE_HIDE", 409)
        if row["visible"]:
            fields["visible"] = False
    elif configured:
        if not row["visible"]:
            fields["visible"] = True
    else:
        if row["verification_status"] != "verified" or row["semantic_conflict"]:
            raise DirectoryError("MODEL_VERIFICATION_REQUIRED", 422)
        fields.update(enabled=True, visible=True)
        reenable = True
    if len(fields) > 1:
        await directory.patch_model(conn, settings, model_id, actor, ModelPatch(**fields),
                                    strict_canonical_enable=reenable)
    return await _project_current(conn, settings, identity["id"])


async def _vision_pair(conn, model_id, row_version):
    identity, primary, caption = await _locked_canonical(conn, model_id, row_version)
    if primary["capability"] != "chat" or caption is None:
        raise DirectoryError("MODEL_FEATURE_NOT_DECLARED", 422)
    return identity, primary, caption


async def _vision_removal_impact(conn, identity, primary, caption):
    # Reuse Caption-specific impact, NOT the identity-wide disable operation.
    # An active Chat profile can accept images at runtime; current manifests
    # do not declare Vision separately, so report those profiles conservatively.
    impact = await directory.compute_disable_impact(conn, caption)
    profiles = (await conn.execute(text("""
        SELECT DISTINCT p.id,p.row_version,p.capability
        FROM agent_node_model_profiles p
        WHERE p.lifecycle='active' AND (
            p.model_id IN (:chat_id,:caption_id) OR p.identity_id=:identity_id OR
            (p.default_provider_id=:provider AND
             ((p.capability='chat' AND :chat_default) OR
              (p.capability='vlm_caption' AND :caption_default))))
        ORDER BY p.id
    """), {"chat_id": primary["id"], "caption_id": caption["id"],
             "identity_id": identity["id"], "provider": primary["provider_id"],
             "chat_default": bool(primary["is_default"]), "caption_default": bool(caption["is_default"])})).all()
    counts = {**impact["counts"],
              "agent_node_profiles": sum(kind == "vlm_caption" for _, _, kind in profiles),
              "potential_chat_vision_profiles": sum(kind == "chat" for _, _, kind in profiles)}
    return {**impact, "model_id": str(primary["id"]), "row_version": primary["row_version"],
            "capability": "vision", "counts": counts,
            "vision_removed": bool(caption["model_metadata"].get("vision_removed")),
            "preserved_capabilities": sorted(set(impact["preserved_capabilities"]) | {"chat"}),
            "warnings": [*impact["warnings"], "文本 Chat 不受影响；已有绑定保留，图片请求将不可用。"],
            "impact_digest": directory.fingerprint({"operation": "remove_vision_v1",
                "identity_version": identity["row_version"], "chat_version": primary["row_version"],
                "caption_impact": impact["impact_digest"],
                "profiles": [(str(pid), version, kind) for pid, version, kind in profiles]})}


async def vision_removal_impact(conn, model_id):
    primary = await directory.get_model(conn, model_id)
    identity, primary, caption = await _vision_pair(conn, model_id, primary["row_version"])
    return await _vision_removal_impact(conn, identity, primary, caption)


async def remove_vision(conn, settings, model_id, actor, payload):
    identity, primary, caption = await _vision_pair(conn, model_id, payload.row_version)
    impact = await _vision_removal_impact(conn, identity, primary, caption)
    if impact["impact_digest"] != payload.expected_impact_digest:
        raise ModelDisableImpactChangedError(impact)
    if not caption["model_metadata"].get("vision_removed"):
        metadata = {**caption["model_metadata"], "vision_removed": True, "admin_disabled": True}
        await directory.update_row(conn, caption["id"], enabled=False, is_default=False, model_metadata=metadata)
        await directory.record_event(conn, caption["id"], actor, "updated", details={
            "feature": "vision", "action": "removed", "impact_summary": impact["counts"]})
        # No change to Chat's execution configuration or verification digests.
        await directory.update_row(conn, primary["id"], model_metadata=primary["model_metadata"])
        await directory.record_event(conn, primary["id"], actor, "updated",
                                     details={"feature": "vision", "action": "removed"})
    return await _project_current(conn, settings, identity["id"])


async def _edit_configuration(conn, settings, actor, row, caption, payload):
    from app.schemas.model_dispatch import ModelPatch

    vision = payload.vision_metadata is not None
    config = payload.vision_metadata if vision else payload.model_metadata
    values = config.model_dump(exclude_unset=True)
    target = row
    if vision:
        if row["capability"] != "chat" or caption is None or caption["model_metadata"].get("vision_removed"):
            raise DirectoryError("MODEL_FEATURE_NOT_DECLARED", 422)
        if {"model_revision", "vector_contract", "embedding_metric", "reasoning_efforts"} & values.keys():
            raise DirectoryError("MODEL_METADATA_CAPABILITY_MISMATCH", 422)
        target = caption
    elif row["capability"] != "chat" and {"max_output_tokens", "reasoning_efforts", "generation_parameters"} & values.keys():
        raise DirectoryError("MODEL_METADATA_CAPABILITY_MISMATCH", 422)
    if row["capability"] != "embedding" and "vector_contract" in values:
        raise DirectoryError("MODEL_METADATA_CAPABILITY_MISMATCH", 422)
    if row["capability"] != "embedding" and "embedding_metric" in values:
        raise DirectoryError("MODEL_METADATA_CAPABILITY_MISMATCH", 422)
    if all(target["model_metadata"].get(key) == value for key, value in values.items()):
        return
    await directory.patch_model(conn, settings, target["id"], actor, ModelPatch(
        row_version=target["row_version"], model_metadata=ModelMetadata(**values)))
    if vision:
        # Changes to the internal projection also advance the public version.
        await directory.update_row(conn, row["id"], model_metadata=row["model_metadata"])
        await directory.record_event(conn, row["id"], actor, "updated",
                                     details={"feature": "vision", "fields": sorted(values)})


async def register_legacy(conn, settings, actor, payload):
    """Keep the old response, but never create an orphan Caption or second identity."""
    if payload.capability == "vlm_caption":
        if payload.identity_id is None or payload.model_metadata.model_dump(exclude_none=True):
            raise DirectoryError("MODEL_CANONICAL_REGISTRATION_REQUIRED", 422)
        primary = await directory.find_model(conn, payload.provider_id, "chat", payload.api_model_name)
        if primary is None or primary["identity_id"] != payload.identity_id:
            raise DirectoryError("MODEL_CANONICAL_ADOPTION_REQUIRED", 409)
        identity, row, caption = await _locked_canonical(conn, primary["id"], primary["row_version"])
        if caption is not None:
            raise DirectoryError("MODEL_IDENTITY_ALREADY_EXISTS", 409)
        await _declare_vision(conn, settings, actor, identity, row, caption)
        created = await directory.find_model(conn, payload.provider_id, "vlm_caption", payload.api_model_name)
        created = await directory.get_model(conn, created["id"])
        return directory.public_model(settings, {**created, "global_enabled": identity["enabled"]})
    if payload.identity_id is not None:
        raise DirectoryError("MODEL_CANONICAL_REGISTRATION_REQUIRED", 422)
    try:
        draft = CanonicalModelDraft(provider_id=payload.provider_id, model_type=payload.capability,
                                    api_model_name=payload.api_model_name, display_name=payload.display_name,
                                    model_metadata=payload.model_metadata)
    except ValidationError:
        raise DirectoryError("MODEL_CANONICAL_REGISTRATION_REQUIRED", 422) from None
    result = await register(conn, settings, actor, draft)
    row = await directory.get_model(conn, result["id"])
    return directory.public_model(settings, row)


async def list_registry(conn, settings):
    """Management view based on the same rows for evidence and runtime admission."""
    from app.services.default_models import _canonical_rows
    from app.services.model_registry import ModelError

    rows = await _canonical_rows(conn)
    public = [directory.public_model(settings, row) for row in rows]
    view = project_registry(public)
    by_id = {r["id"]: r for r in rows}
    public_by_id = {r["id"]: r for r in public}
    grouped = {}
    for row in rows:
        grouped.setdefault(row["identity_id"], []).append(row)
    config_keys = {"context_tokens", "model_revision", "vector_contract", "embedding_metric", "dimension",
                   "max_output_tokens", "input_modalities", "reasoning_efforts", "generation_parameters"}

    def configuration(row):
        return {k: v for k, v in (row.get("model_metadata") or {}).items() if k in config_keys}

    for item in view["models"]:
        primary = public_by_id.get(item["id"], {})
        caption = public_by_id.get(item["legacy_caption_registry_id"], {})
        current_primary = bool(primary and primary.get("global_enabled") and
                               item["base_verification"]["status"] == "verified")
        item.update(configuration=configuration(primary), origin=primary.get("origin"),
                    configured_enabled=bool(primary.get("configured_enabled")),
                    selectable=bool(current_primary and primary.get("selectable") and not item["migration_issues"]),
                    usable_for_existing=bool(current_primary and primary.get("usable_for_existing") and not item["migration_issues"]),
                    provider_error=primary.get("provider_error"),
                    addable_features=[f for f in primary.get("addable_features", []) if f in {"reasoning", "tool_calling", "json_object", "streaming"}])
        item["base_verification"]["error"] = (primary.get("verification") or {}).get("error")
        if item["model_type"] != "chat":
            continue
        for name, entry in item["features"].items():
            if name != "vision":
                evidence = (primary.get("feature_verification") or {}).get(name, {})
                entry.update(can_verify=bool(evidence.get("can_verify")), error=evidence.get("error"))
        feature = item["features"]["vision"]
        feature.update(configuration=configuration(caption), usable_for_existing=False, selectable=False,
                       error=(caption.get("verification") or {}).get("error"))
        if primary and caption and not item["migration_issues"]:
            try:
                directory.validate_chat_vision_pair(settings, directory.to_model(settings, by_id[item["id"]]),
                                                     grouped[item["identity_id"]])
            except ModelError as exc:
                feature["availability_code"] = str(exc)
            else:
                feature["usable_for_existing"] = True
                feature["selectable"] = bool(item["selectable"] and caption.get("selectable"))
        feature["source_usable_for_existing"] = feature["usable_for_existing"]
        if primary and not item["migration_issues"] and (not caption or feature["status"] == "removed"):
            try:
                _, adapter = directory.capability_adapter(settings, item["provider_id"], "vlm_caption")
                profile = directory.chat_gateway.adapter_profile(adapter)
                if item["api_model_name"] not in profile.text_only_models:
                    item["addable_features"].insert(0, "vision")
            except ModelError:
                pass
    return {**view, "preview_only": False}


async def patch_legacy(conn, settings, model_id, actor, payload):
    """Translate safe single-scope legacy writes; never mutate a projection directly."""
    from app.schemas.model_dispatch import CanonicalModelEdit, CanonicalModelLifecycle

    identity, row, _ = await _locked_canonical(conn, model_id, payload.row_version)
    fields = payload.model_fields_set - {"row_version"}
    lifecycle_fields = {"enabled", "visible", "confirm_disable", "expected_impact_digest"}
    if fields and fields <= lifecycle_fields:
        if payload.enabled is False:
            if payload.visible is not None:
                raise DirectoryError("MODEL_CANONICAL_SINGLE_EDIT_REQUIRED", 422)
            if payload.confirm_disable is not True or not payload.expected_impact_digest:
                raise DirectoryError("MODEL_DISABLE_CONFIRMATION_REQUIRED", 422)
            args = {"state": "disabled", "confirm_disable": True,
                    "expected_impact_digest": payload.expected_impact_digest}
        else:
            if fields & {"confirm_disable", "expected_impact_digest"} or not fields & {"enabled", "visible"}:
                raise DirectoryError("MODEL_CANONICAL_SINGLE_EDIT_REQUIRED", 422)
            if payload.enabled is True and payload.visible is False:
                raise DirectoryError("MODEL_CANONICAL_SINGLE_EDIT_REQUIRED", 422)
            if payload.enabled is None and not (identity["enabled"] and row["enabled"]):
                raise DirectoryError("MODEL_ENABLE_BEFORE_HIDE", 409)
            args = {"state": "hidden" if payload.visible is False else "enabled"}
        await set_lifecycle(conn, settings, model_id, actor,
                            CanonicalModelLifecycle(row_version=payload.row_version, **args))
    else:
        if len(fields) != 1 or not fields <= {"display_name", "model_metadata", "add_feature"}:
            raise DirectoryError("MODEL_CANONICAL_SINGLE_EDIT_REQUIRED", 422)
        try:
            edit_payload = CanonicalModelEdit(**payload.model_dump(exclude_unset=True))
        except ValidationError:
            raise DirectoryError("MODEL_CANONICAL_EDIT_REQUIRED", 422) from None
        await edit(conn, settings, model_id, actor, edit_payload)
    current = await directory.get_model(conn, model_id)
    current_identity = await directory.identity_row(conn, identity["id"])
    return directory.public_model(settings, {**current, "global_enabled": current_identity["enabled"]})
