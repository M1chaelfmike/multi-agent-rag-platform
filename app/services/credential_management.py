"""Secure credential metadata, action validation, sanitized diff, and non-sensitive audit.

Never stores, logs, echoes, or exports plaintext secrets. Secret values remain
strictly in short-lived memory for authorized connection probes or are written
only via the host-controlled atomic apply script (`scripts/v4_1_apply_settings.py`).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import hmac
import json
import logging
import os
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from pydantic import Field, SecretStr

from app.schemas.chat import Contract
from app.services.model_availability import DirectoryError

logger = logging.getLogger(__name__)

_FIXED_MASK_SENTINELS = frozenset({
    "••••••••",
    "********",
    "••••••••••••",
    "************",
    "***",
})
_MAX_SECRET_LENGTH = 4096
_MAX_AUDIT_MEMORY = 200
_AUDIT_EVENTS: deque[dict[str, Any]] = deque(maxlen=_MAX_AUDIT_MEMORY)


class SecretAction(Contract):
    """Typed credential update action used during draft connection probing."""

    action: Literal["unchanged", "replace", "clear"] = "unchanged"
    value: SecretStr | None = None
    confirm_clear: bool = False


class SecretPlanAction(Contract):
    """Metadata-only credential intent used in preview/diff/export (NEVER carries raw secret values)."""

    action: Literal["unchanged", "replace", "clear"] = "unchanged"
    confirm_clear: bool = False


@dataclass(frozen=True)
class CredentialSpec:
    logical_name: str
    section: Literal["infrastructure", "providers"]
    service: str
    target: str
    field_key: str
    label: str
    secret_ref: str
    legacy_secret_ref: str
    configured: bool
    source_kind: str
    source_name: str
    required: bool
    allow_clear: bool
    advanced: bool = False
    pair_group: str | None = None

    def to_public_dict(self) -> dict[str, Any]:
        source_hints = {
            "env": f"环境变量（{self.source_name}）",
            "file": f"凭据文件引用（{self.source_name}）",
            "secrets_dir": f"Secret 目录（CDP_SECRETS_DIR/{self.source_name}）",
            "override": "临时运行时覆盖",
            "unset": f"未配置（目标引用：{self.secret_ref}）",
        }
        return {
            "logical_name": self.logical_name,
            "service": self.service,
            "target": self.target,
            "field_key": self.field_key,
            "label": self.label,
            "secret_ref": self.secret_ref,
            "legacy_secret_ref": self.legacy_secret_ref,
            "configured": self.configured,
            "source_kind": self.source_kind,
            "source_name": self.source_name,
            "required": self.required,
            "allow_clear": self.allow_clear,
            "advanced": self.advanced,
            "pair_group": self.pair_group,
            "storage_hint": source_hints.get(self.source_kind, self.secret_ref),
        }


def describe_credentials(bundle, section: str | None = None) -> list[CredentialSpec]:
    """Return non-sensitive credential metadata strictly matching real service capabilities.

    MinerU is intentionally omitted because MinerUClient has no authentication support.
    """
    if bundle.v4_config is None:
        return []
    v4 = bundle.v4_config
    statuses = bundle.secret_statuses
    specs: list[CredentialSpec] = []

    def _status(logical_name: str, default_ref: str) -> tuple[bool, str, str]:
        st = statuses.get(logical_name)
        if st is None:
            return False, "unset", default_ref
        return bool(st.configured), str(st.source_kind), str(st.source_name or default_ref)

    if section in (None, "infrastructure"):
        infra = v4.infrastructure
        # PostgreSQL password (required)
        c, sk, sn = _status("infrastructure.database.password", infra.database.password_secret_ref)
        specs.append(CredentialSpec(
            logical_name="infrastructure.database.password",
            section="infrastructure", service="database", target="database",
            field_key="password", label="Password",
            secret_ref=infra.database.password_secret_ref, legacy_secret_ref="",
            configured=c, source_kind=sk, source_name=sn,
            required=True, allow_clear=False, advanced=False,
        ))
        # MinIO Access Key & Secret Key (required pair)
        c, sk, sn = _status("infrastructure.minio.access_key", infra.minio.access_key_secret_ref)
        specs.append(CredentialSpec(
            logical_name="infrastructure.minio.access_key",
            section="infrastructure", service="minio", target="minio",
            field_key="access_key", label="Access Key",
            secret_ref=infra.minio.access_key_secret_ref, legacy_secret_ref="",
            configured=c, source_kind=sk, source_name=sn,
            required=True, allow_clear=False, advanced=False, pair_group="minio_credentials",
        ))
        c, sk, sn = _status("infrastructure.minio.secret_key", infra.minio.secret_key_secret_ref)
        specs.append(CredentialSpec(
            logical_name="infrastructure.minio.secret_key",
            section="infrastructure", service="minio", target="minio",
            field_key="secret_key", label="Secret Key",
            secret_ref=infra.minio.secret_key_secret_ref, legacy_secret_ref="",
            configured=c, source_kind=sk, source_name=sn,
            required=True, allow_clear=False, advanced=False, pair_group="minio_credentials",
        ))
        # Milvus Token (optional; supports empty token or token/user:password string per pymilvus SDK)
        if infra.milvus.token_secret_ref:
            c, sk, sn = _status("infrastructure.milvus.token", infra.milvus.token_secret_ref)
            specs.append(CredentialSpec(
                logical_name="infrastructure.milvus.token",
                section="infrastructure", service="milvus", target="milvus",
                field_key="token", label="Token",
                secret_ref=infra.milvus.token_secret_ref, legacy_secret_ref="",
                configured=c, source_kind=sk, source_name=sn,
                required=False, allow_clear=True, advanced=False,
            ))

    if section in (None, "providers"):
        for pid, entry in v4.providers.providers.items():
            # Primary provider API key
            lname = f"providers.{pid}.auth"
            c, sk, sn = _status(lname, entry.auth.secret_ref)
            allow_clear = bool(entry.auth.optional)
            specs.append(CredentialSpec(
                logical_name=lname,
                section="providers", service=pid, target=f"provider.{pid}",
                field_key="auth", label="API Key",
                secret_ref=entry.auth.secret_ref, legacy_secret_ref=entry.auth.legacy_secret_ref,
                configured=c, source_kind=sk, source_name=sn,
                required=not allow_clear, allow_clear=allow_clear, advanced=False,
            ))
            # Independent embedding auth (e.g. Local provider independent embedding key)
            if entry.auth.embedding_secret_ref:
                ename = f"providers.{pid}.embedding_auth"
                ec, esk, esn = _status(ename, entry.auth.embedding_secret_ref)
                specs.append(CredentialSpec(
                    logical_name=ename,
                    section="providers", service=pid, target=f"provider.{pid}",
                    field_key="embedding_auth", label="Embedding API Key",
                    secret_ref=entry.auth.embedding_secret_ref, legacy_secret_ref="",
                    configured=ec, source_kind=esk, source_name=esn,
                    required=False, allow_clear=True, advanced=True,
                ))
            # Independent retrieval override auth (e.g. SiliconFlow Retrieval API Key)
            if entry.retrieval_override and entry.retrieval_override.auth_secret_ref:
                rname = f"providers.{pid}.retrieval_override.auth"
                rc, rsk, rsn = _status(rname, entry.retrieval_override.auth_secret_ref)
                has_retrieval_url = bool(entry.retrieval_override.base_url)
                r_allow_clear = bool(entry.auth.optional or not has_retrieval_url)
                specs.append(CredentialSpec(
                    logical_name=rname,
                    section="providers", service=pid, target=f"provider.{pid}.retrieval",
                    field_key="retrieval_auth", label="Retrieval API Key",
                    secret_ref=entry.retrieval_override.auth_secret_ref, legacy_secret_ref="",
                    configured=rc, source_kind=rsk, source_name=rsn,
                    required=not r_allow_clear, allow_clear=r_allow_clear, advanced=True,
                ))
    return specs


def _bundle_secret_values(bundle) -> dict[str, str]:
    """Extract resolved secret strings in memory strictly for constant-time comparison."""
    if bundle.v4_config is None:
        return {}
    s = bundle.settings
    db = bundle.database_settings
    out: dict[str, str] = {
        "infrastructure.database.password": db.DATABASE_PASSWORD.get_secret_value(),
        "infrastructure.minio.access_key": s.MINIO_ACCESS_KEY.get_secret_value(),
        "infrastructure.minio.secret_key": s.MINIO_SECRET_KEY.get_secret_value(),
        "infrastructure.milvus.token": s.CDP_MILVUS_TOKEN.get_secret_value(),
    }
    for name, sec in getattr(s, "_provider_secrets", {}).items():
        out[name] = sec.get_secret_value()
    return out


def secrets_match(runtime_bundle, disk_bundle) -> bool:
    """Constant-time in-memory comparison to detect on-disk secret rotation requiring restart."""
    a = _bundle_secret_values(runtime_bundle)
    b = _bundle_secret_values(disk_bundle)
    if set(a.keys()) != set(b.keys()):
        return False
    matched = True
    for key in sorted(a.keys()):
        if not hmac.compare_digest(a[key].encode("utf-8"), b[key].encode("utf-8")):
            matched = False
    return matched


def secret_metadata_revision(bundle, *, secrets_dir: Path | None = None) -> str:
    """Opaque revision over non-secret metadata (ref names, source kinds, file mtime_ns).

    Contains ZERO bits of secret content (never hashes passwords).
    """
    digest = sha256(f"v4.1-secret-meta:{bundle.profile}".encode("utf-8"))
    if secrets_dir is None:
        secrets_dir_raw = os.environ.get("CDP_SECRETS_DIR", "").strip()
        secrets_dir = Path(secrets_dir_raw) if secrets_dir_raw else None
    for spec in sorted(describe_credentials(bundle), key=lambda item: item.logical_name):
        mtime = ""
        if spec.source_kind == "secrets_dir" and secrets_dir is not None:
            path = secrets_dir / spec.source_name
            if path.is_file():
                try:
                    mtime = str(path.stat().st_mtime_ns)
                except OSError:
                    mtime = "err"
        elif spec.source_kind == "file":
            file_raw = os.environ.get(spec.source_name, "").strip()
            if file_raw:
                path = Path(file_raw)
                if path.is_file():
                    try:
                        mtime = str(path.stat().st_mtime_ns)
                    except OSError:
                        mtime = "err"
        digest.update(
            f"{spec.logical_name}|{spec.secret_ref}|{spec.configured}|{spec.source_kind}|{mtime}\n".encode("utf-8")
        )
    return digest.hexdigest()


def _validate_replacement_secret(secret: SecretStr | None) -> str:
    if secret is None:
        raise DirectoryError("SETTINGS_SECRET_VALUE_REQUIRED", 422)
    raw = secret.get_secret_value()
    if not raw or not raw.strip():
        raise DirectoryError("SETTINGS_SECRET_VALUE_REQUIRED", 422)
    if len(raw) > _MAX_SECRET_LENGTH:
        raise DirectoryError("SETTINGS_SECRET_TOO_LONG", 422)
    if any(ch in raw for ch in ("\x00", "\r", "\n")):
        raise DirectoryError("SETTINGS_SECRET_INVALID_CHARACTERS", 422)
    if raw.strip() in _FIXED_MASK_SENTINELS:
        raise DirectoryError("SETTINGS_SECRET_MASK_REJECTED", 422)
    return raw


def _check_minio_pair_integrity(
    spec_map: dict[str, CredentialSpec],
    actions: dict[str, Literal["unchanged", "replace", "clear"]],
    *,
    endpoint_changed: bool = False,
) -> None:
    ak_act = actions.get("infrastructure.minio.access_key", "unchanged")
    sk_act = actions.get("infrastructure.minio.secret_key", "unchanged")
    if ak_act == "unchanged" and sk_act == "unchanged":
        return
    ak_spec = spec_map.get("infrastructure.minio.access_key")
    sk_spec = spec_map.get("infrastructure.minio.secret_key")
    if ak_spec is None or sk_spec is None:
        return
    # Replacing only one key when the sibling is unset OR when moving to a new MinIO endpoint is incomplete.
    if ak_act == "replace" and sk_act == "unchanged" and (not sk_spec.configured or endpoint_changed):
        raise DirectoryError("SETTINGS_MINIO_CREDENTIAL_PAIR_INCOMPLETE", 422)
    if sk_act == "replace" and ak_act == "unchanged" and (not ak_spec.configured or endpoint_changed):
        raise DirectoryError("SETTINGS_MINIO_CREDENTIAL_PAIR_INCOMPLETE", 422)


def validate_secret_actions_for_probe(
    candidate_bundle,
    *,
    target: str,
    credential_mode: Literal["existing", "replacement"],
    credentials: dict[str, SecretAction],
    destination_changed: bool = False,
) -> tuple[dict[str, SecretStr], dict[str, Literal["unchanged", "replace", "clear"]]]:
    """Validate candidate credential actions for a target probe and build in-memory overrides."""
    all_specs = {spec.logical_name: spec for spec in describe_credentials(candidate_bundle)}
    # Determine which logical credential names belong to this probe target.
    allowed_targets = {target}
    if target == "provider.cloud.retrieval":
        allowed_targets.add("provider.cloud")

    overrides: dict[str, SecretStr] = {}
    action_summary: dict[str, Literal["unchanged", "replace", "clear"]] = {}
    has_non_unchanged = False

    for logical_name, entry in credentials.items():
        spec = all_specs.get(logical_name)
        if spec is None:
            raise DirectoryError("SETTINGS_CREDENTIAL_UNKNOWN", 422)
        if spec.target not in allowed_targets:
            raise DirectoryError("SETTINGS_CREDENTIAL_TARGET_MISMATCH", 422)
        if entry.action == "unchanged":
            if entry.value is not None:
                raise DirectoryError("SETTINGS_SECRET_UNEXPECTED_VALUE", 422)
            action_summary[logical_name] = "unchanged"
        elif entry.action == "replace":
            has_non_unchanged = True
            raw = _validate_replacement_secret(entry.value)
            overrides[logical_name] = SecretStr(raw)
            action_summary[logical_name] = "replace"
        elif entry.action == "clear":
            has_non_unchanged = True
            if entry.value is not None:
                raise DirectoryError("SETTINGS_SECRET_UNEXPECTED_VALUE", 422)
            if not spec.allow_clear:
                raise DirectoryError("SETTINGS_SECRET_CLEAR_NOT_ALLOWED", 422)
            if not entry.confirm_clear:
                raise DirectoryError("SETTINGS_SECRET_CLEAR_CONFIRMATION_REQUIRED", 422)
            overrides[logical_name] = SecretStr("")
            action_summary[logical_name] = "clear"

    if credential_mode == "existing" and has_non_unchanged:
        raise DirectoryError("SETTINGS_CREDENTIAL_MODE_MISMATCH", 422)
    if credential_mode == "replacement" and not has_non_unchanged:
        raise DirectoryError("SETTINGS_CREDENTIAL_MODE_MISMATCH", 422)

    if target == "minio":
        _check_minio_pair_integrity(all_specs, action_summary, endpoint_changed=destination_changed)

    return overrides, action_summary


def validate_secret_plan_for_preview(
    candidate_bundle,
    *,
    section: str,
    secret_changes: dict[str, SecretPlanAction],
    endpoint_changed: bool = False,
) -> list[dict[str, Any]]:
    """Validate metadata-only secret intents for preview/diff (ZERO secret values accepted)."""
    section_specs = {spec.logical_name: spec for spec in describe_credentials(candidate_bundle, section)}
    actions: dict[str, Literal["unchanged", "replace", "clear"]] = {}
    diff_rows: list[dict[str, Any]] = []

    status_labels = {
        "unchanged": "保留",
        "replace": "待更新",
        "clear": "待清除",
    }

    for logical_name in sorted(secret_changes.keys()):
        entry = secret_changes[logical_name]
        spec = section_specs.get(logical_name)
        if spec is None:
            raise DirectoryError("SETTINGS_CREDENTIAL_UNKNOWN", 422)
        if entry.action == "clear":
            if not spec.allow_clear:
                raise DirectoryError("SETTINGS_SECRET_CLEAR_NOT_ALLOWED", 422)
            if not entry.confirm_clear:
                raise DirectoryError("SETTINGS_SECRET_CLEAR_CONFIRMATION_REQUIRED", 422)
        actions[logical_name] = entry.action
        if entry.action != "unchanged":
            diff_rows.append({
                "logical_name": logical_name,
                "service": spec.service,
                "label": spec.label,
                "secret_ref": spec.secret_ref,
                "action": entry.action,
                "status_label": status_labels[entry.action],
                "source_kind": spec.source_kind,
                "configured_before": spec.configured,
            })

    if section == "infrastructure":
        _check_minio_pair_integrity(section_specs, actions, endpoint_changed=endpoint_changed)

    return diff_rows


def _audit_file_path(data_dir: Path | None) -> Path | None:
    if data_dir is None:
        return None
    return Path(data_dir) / "audit" / "settings_credentials_audit.jsonl"


def record_audit_event(
    *,
    actor: str,
    service: str,
    operation: Literal[
        "draft_probe",
        "current_probe",
        "preview",
        "apply_started",
        "apply_succeeded",
        "apply_failed",
        "rollback_succeeded",
        "manual_recovery_required",
        "resource_initialize_started",
        "resource_initialize_finished",
    ],
    config_revision: str,
    success: bool,
    credential_fields: list[str] | None = None,
    actions: dict[str, str] | None = None,
    error_code: str | None = None,
    apply_state: str | None = None,
    data_dir: Path | None = None,
) -> dict[str, Any]:
    """Record a strictly non-sensitive audit entry in memory, structured log, and append-only JSONL."""
    event: dict[str, Any] = {
        "id": str(uuid4()),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "actor": str(actor or "unknown")[:80],
        "service": str(service)[:80],
        "credential_fields": list(credential_fields or []),
        "actions": {str(k): str(v) for k, v in (actions or {}).items()},
        "operation": operation,
        "config_revision": str(config_revision or "")[:64],
        "success": bool(success),
        "error_code": str(error_code) if error_code else None,
        "apply_state": str(apply_state) if apply_state else None,
    }
    _AUDIT_EVENTS.appendleft(event)
    logger.info(
        "Settings audit actor=%s service=%s operation=%s success=%s error_code=%s apply_state=%s fields=%s",
        event["actor"], event["service"], event["operation"], event["success"],
        event["error_code"] or "-", event["apply_state"] or "-",
        ",".join(event["credential_fields"]) or "-",
    )
    audit_path = _audit_file_path(data_dir)
    if audit_path is not None:
        try:
            audit_path.parent.mkdir(parents=True, exist_ok=True)
            with audit_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(event, ensure_ascii=False) + "\n")
        except OSError:
            # Never fail an operation if DATA_DIR is read-only; in-memory & logger audit remain intact.
            pass
    return event


def list_audit_events(*, data_dir: Path | None = None, limit: int = 50) -> list[dict[str, Any]]:
    """Read recent non-sensitive settings & credential audit events."""
    bounded = max(1, min(int(limit), 200))
    items: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    audit_path = _audit_file_path(data_dir)
    if audit_path is not None and audit_path.is_file():
        try:
            lines = audit_path.read_text(encoding="utf-8").splitlines()
            for raw in reversed(lines[-bounded * 2 :]):
                try:
                    parsed = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                eid = parsed.get("id")
                if eid and eid not in seen_ids:
                    seen_ids.add(eid)
                    items.append(parsed)
                if len(items) >= bounded:
                    break
        except OSError:
            pass
    for ev in _AUDIT_EVENTS:
        if ev["id"] not in seen_ids:
            seen_ids.add(ev["id"])
            items.append(ev)
    items.sort(key=lambda row: row.get("timestamp", ""), reverse=True)
    return items[:bounded]
