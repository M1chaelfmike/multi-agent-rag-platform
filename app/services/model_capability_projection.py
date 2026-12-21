"""V4.1.2 read-only Model Type/Capability projection (migration preview).

This module never grants runtime admission or writes verification evidence.
The legacy registry remains authoritative until the write/migration stages.
Only rows belonging to the same identity can contribute evidence to a model.
"""
from collections import defaultdict
from typing import Iterable, Mapping

MODEL_TYPES = ("chat", "embedding", "reranker")
CHAT_FEATURES = ("vision", "reasoning", "tool_calling", "json_object", "streaming")
_GENERATION_PURPOSES = frozenset({"chat", "vlm_caption"})


def _metadata(row):
    return row.get("model_metadata") or {}


def _base_evidence(row):
    if row is None:
        return {"status": "unknown", "source_registry_id": None}
    evidence = row.get("verification") or {}
    state = evidence.get("status", "unknown")
    # The legacy public projection may report an old success as current even
    # while a newer base attempt is pending, failed, or uncertain.
    persisted = row.get("verification_status", "unknown")
    if state == "verified" and persisted != "verified":
        state = persisted
    return {"status": state, "source_registry_id": row["id"],
            "checked_at": evidence.get("checked_at"), "method": evidence.get("method"),
            "probe_version": evidence.get("probe_version"),
            "requires_reverification": bool(evidence.get("requires_reverification"))}


def _feature_evidence(row, name):
    if row is None:
        return {"status": "unknown", "source_registry_id": None}
    evidence = (row.get("feature_verification") or {}).get(name) or {}
    declared = (_metadata(row).get("features") or {}).get(name, "unknown")
    state = evidence.get("status", declared)
    # No bare metadata flag may manufacture verified evidence.
    if state == "verified" and not evidence:
        state = "declared"
    if row.get("verifying_feature") == name:
        state = "verifying"
    return {"status": state, "source_registry_id": row["id"],
            "checked_at": evidence.get("checked_at"), "method": evidence.get("method"),
            "probe_version": evidence.get("probe_version"),
            "requires_reverification": bool(evidence.get("requires_reverification"))}


def project_registry(rows: Iterable[Mapping]) -> dict:
    """Project public legacy rows, without mutating them or merging identities.

    A verified Vision source is merely a migration candidate, NOT a newly
    verified Chat feature. No raw metadata, digests, endpoints or keys leave
    this function. An absent Chat row remains a pending migration case.
    """
    groups = defaultdict(list)
    generation_identities = defaultdict(set)
    for row in rows:
        purpose = row["capability"]
        model_type = "chat" if purpose in _GENERATION_PURPOSES else purpose
        if model_type not in MODEL_TYPES:
            raise ValueError("UNKNOWN_REGISTRY_CAPABILITY")
        identity = row["identity_id"]
        groups[(identity, model_type)].append(row)
        if model_type == "chat":
            generation_identities[(row["provider_id"], row["api_model_name"])].add(identity)

    models = []
    for (identity, model_type), members in groups.items():
        by_purpose = {r["capability"]: r for r in members}
        if len(by_purpose) != len(members):
            raise ValueError("DUPLICATE_IDENTITY_CAPABILITY")
        canonical = by_purpose.get(model_type)
        caption = by_purpose.get("vlm_caption") if model_type == "chat" else None
        primary = canonical if canonical is not None else caption
        key = (primary["provider_id"], primary["api_model_name"])
        issues = []
        if canonical is None:
            issues.append("CHAT_RECORD_REQUIRED")
        if model_type == "chat" and len(generation_identities[key]) > 1:
            issues.append("GENERATION_IDENTITY_CONFLICT")
        if any((r["provider_id"], r["api_model_name"]) != key for r in members):
            issues.append("IDENTITY_TRANSPORT_CONFLICT")
        if caption is not None and canonical is not None:
            if _metadata(canonical).get("model_revision") != _metadata(caption).get("model_revision"):
                issues.append("MODEL_REVISION_CONFLICT")
            if any(canonical.get(k) != caption.get(k) for k in ("global_enabled", "visible", "display_name")):
                issues.append("IDENTITY_LIFECYCLE_CONFLICT")
        features = {}
        if model_type == "chat":
            vision_source = _base_evidence(caption)
            modalities = _metadata(canonical or {}).get("input_modalities")
            explicit_text_only = modalities is not None and "image" not in modalities
            if explicit_text_only and caption is not None:
                issues.append("VISION_DECLARATION_CONFLICT")
            if caption is not None:
                vision_current = (vision_source["status"] == "verified" and
                                  caption.get("vision_evidence_current") is True and not issues)
                vision_status = ("verified" if vision_current else "migration_pending"
                                 if vision_source["status"] == "verified" else vision_source["status"])
            else:
                vision_status = ("unsupported" if explicit_text_only else
                                 "declared" if modalities is not None and "image" in modalities else "unknown")
            removed = bool(caption and caption.get("vision_removed"))
            features["vision"] = {
                **vision_source,
                "status": "conflict" if issues else "removed" if removed else vision_status,
                "source_status": vision_source["status"],
                "scope": "image_input",
                "migration_required": caption is not None and not removed and vision_status != "verified",
                "evidence_contract": (caption.get("vision_evidence_contract", "legacy_caption_v2")
                                      if vision_status == "verified" else None),
                "source_usable_for_existing": bool(not removed and vision_status == "verified" and not issues and
                                                   caption.get("usable_for_existing") and
                                                   canonical and canonical.get("global_enabled")),
            }
            for feature in CHAT_FEATURES[1:]:
                features[feature] = {**_feature_evidence(canonical, feature), "scope": "text_input"}
        models.append({
            "identity_id": identity,
            "id": canonical["id"] if canonical is not None else None,
            "model_type": model_type,
            "provider_id": key[0], "api_model_name": key[1],
            "display_name": primary["display_name"],
            "visible": primary.get("visible", False),
            "lifecycle_state": primary.get("lifecycle_state"),
            "row_version": canonical.get("row_version") if canonical is not None else None,
            "base_verification": _base_evidence(canonical),
            "features": features,
            "legacy_caption_registry_id": caption["id"] if caption is not None else None,
            "migration_issues": issues,
        })
    models.sort(key=lambda r: (r["provider_id"], r["model_type"], r["api_model_name"], str(r["identity_id"])))
    return {"schema_version": 1, "preview_only": True, "models": models}
