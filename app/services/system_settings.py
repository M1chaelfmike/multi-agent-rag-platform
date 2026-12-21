"""Revisioned configuration previews for a host-managed YAML deployment."""
from hashlib import sha256
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

from pydantic import Field

from app.core.config_loader import REQUIRED_YAML_DOMAINS, ConfigError, deep_merge, load_config, load_yaml_mapping
from app.core.config_summary import build_config_summary
from app.schemas.chat import Contract
from app.services import connection_probe_store as probe_store, credential_management as creds
from app.services.model_availability import DirectoryError


Section = Literal["infrastructure", "providers", "processing", "worker", "chunking", "retrieval", "defaults"]
_SECTIONS = {
    "infrastructure": ("infrastructure", ("database", "minio", "milvus", "mineru")),
    "providers": ("providers", ("providers",)),
    "processing": ("processing", ("upload", "pipeline", "caption")),
    "worker": ("processing", ("worker",)),
    "chunking": ("processing", ("chunking",)),
    "retrieval": ("retrieval", ("search", "rrf", "reranker", "bm25", "embedding")),
    "defaults": ("retrieval", ("default_provider_id",)),
}
_FIXED = {
    "password_secret_ref", "access_key_secret_ref", "secret_key_secret_ref",
    "token_secret_ref", "public_base_url", "vlm_server_url", "adapter", "kind", "supported_capabilities",
    "legacy_defaults", "embedding_model", "embedding_dim", "rerank_model", "version", "k1", "b",
}
_LIST_FIELDS = frozenset({"infrastructure.milvus.trusted_http_hosts"})
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_SOURCE_FIELDS = ("host", "port", "name", "user", "endpoint", "secure", "bucket", "originals_bucket",
                  "artifacts_bucket", "uri", "trusted_http_hosts", "ssl_mode", "api_base_url", "base_url",
                  "secret_ref", "legacy_secret_ref", "embedding_secret_ref", "auth_secret_ref")
HistoryRestores = dict[Annotated[str, Field(pattern=r"^[a-z][a-z0-9_-]{0,63}$")],
                       Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")]]


class Draft(Contract):
    revision: str = Field(pattern=r"^[a-f0-9]{64}$")
    changes: dict[str, Any] = Field(default_factory=dict, max_length=200)
    secret_changes: dict[str, creds.SecretPlanAction] = Field(default_factory=dict, max_length=20)
    secret_revision: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    history_restores: HistoryRestores = Field(default_factory=dict, max_length=12)


class Candidate(Contract):
    """Non-secret candidate patch exported for host-controlled atomic application.

    Never stores raw passwords, tokens, or API keys; `secret_plan` carries only
    logical names, secret references, and intended actions (`replace` / `clear`).
    """

    section: Section
    profile: str
    revision: str = Field(pattern=r"^[a-f0-9]{64}$")
    secret_revision: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    changes: dict[str, Any] = Field(default_factory=dict, max_length=200)
    secret_plan: list[dict[str, Any]] = Field(default_factory=list, max_length=20)
    history_restores: HistoryRestores = Field(default_factory=dict, max_length=12)


def _paths(bundle):
    if bundle.v4_config is None:
        raise DirectoryError("SETTINGS_YAML_MODE_REQUIRED", 409)
    paths = {domain: bundle.config_dir / filename for domain, filename in REQUIRED_YAML_DOMAINS}
    if bundle.profile not in {"", "native", "default", "base"}:
        paths["overlay"] = bundle.config_dir / "environments" / f"{bundle.profile}.yaml"
    return paths


def settings_revision(bundle):
    digest = sha256(bundle.profile.encode())
    for name, path in _paths(bundle).items():
        digest.update(name.encode())
        digest.update(sha256(path.read_bytes() if path.exists() else b"").digest())
    return digest.hexdigest()


def _fields(data, prefix="", *, domain_prefix=""):
    for name, value in data.items():
        if name in _FIXED:
            continue
        path = f"{prefix}.{name}" if prefix else name
        full_path = f"{domain_prefix}.{path}" if domain_prefix else path
        if isinstance(value, dict):
            yield from _fields(value, path, domain_prefix=domain_prefix)
        elif full_path in _LIST_FIELDS and isinstance(value, list):
            yield path, [str(item) for item in value]
        elif isinstance(value, (str, bool, int, float)):
            yield path, value


def _section_values(bundle, section):
    domain, groups = _SECTIONS[section]
    effective = getattr(bundle.v4_config, domain).model_dump(mode="json")
    yaml_values = bundle.yaml_domains.get(domain, {})
    if section == "infrastructure":
        # MinerU has connection-level and task-level settings on the same page.
        page = {key: effective[key] for key in groups}
        values = {f"infrastructure.{path}": value
                  for path, value in _fields(page, domain_prefix="infrastructure")}
        values.update({f"processing.mineru.{path}": value
                       for path, value in _fields(bundle.v4_config.processing.mineru.model_dump(),
                                                  domain_prefix="processing.mineru")})
        files = {f"infrastructure.{path}": value
                 for path, value in _fields(yaml_values, domain_prefix="infrastructure")}
        files.update({f"processing.mineru.{path}": value for path, value in
                      _fields(bundle.yaml_domains["processing"].get("mineru", {}),
                              domain_prefix="processing.mineru")})
        return values, files
    return ({f"{domain}.{path}": value
             for path, value in _fields({key: effective[key] for key in groups}, domain_prefix=domain)},
            {f"{domain}.{path}": value for path, value in _fields(yaml_values, domain_prefix=domain)})


def _file_config(bundle, **kwargs):
    try:
        return load_config(mode="yaml", config_dir=bundle.config_dir, profile=bundle.profile, **kwargs)
    except (ConfigError, OSError):
        raise DirectoryError("SETTINGS_CONFIG_LOAD_FAILED", 422) from None


def read_section(runtime, section):
    if runtime.v4_config is None:
        return {"mode": runtime.mode, "editable": False, "summary": build_config_summary(runtime), "fields": []}
    revision = settings_revision(runtime)
    files = _file_config(runtime)
    if settings_revision(runtime) != revision:
        raise DirectoryError("SETTINGS_REVISION_CHANGED", 409)
    values, _ = _section_values(runtime, section)
    _, file_values = _section_values(files, section)
    yaml_matched = files.v4_config == runtime.v4_config
    secret_matched = creds.secrets_match(runtime, files)
    result: dict[str, Any] = {
        "mode": runtime.mode, "profile": runtime.profile, "editable": True, "revision": revision,
        "secret_revision": creds.secret_metadata_revision(files),
        "configuration_state": "applied" if (yaml_matched and secret_matched) else "restart_required",
        "secrets": {key: status.configured for key, status in runtime.secret_statuses.items()
                    if key.startswith("providers." if section == "providers" else "infrastructure.")},
        "fields": [{"path": path, "effective": value, "yaml": file_values.get(path),
                    "source": runtime.field_sources.get(path, "schema_defaults"),
                    "yaml_source": files.yaml_field_sources.get(path, "schema_defaults")}
                   for path, value in values.items()],
    }
    if section in {"infrastructure", "providers"}:
        result["credential_fields"] = [
            spec.to_public_dict() for spec in creds.describe_credentials(runtime, section)
        ]
        if section == "infrastructure":
            target_ids = ("database", "minio", "milvus", "mineru")
        else:
            target_ids = tuple(
                t
                for pid in runtime.v4_config.providers.providers
                for t in (f"provider.{pid}", f"provider.{pid}.retrieval")
            )
        result["connection_probes"] = probe_store.load_evaluated_probes(runtime, targets=target_ids)
    if section == "providers":
        result["provider_kinds"] = {
            pid: entry.kind for pid, entry in runtime.v4_config.providers.providers.items()
        }
    if section == "chunking":
        from app.services.chunk_processor import CHUNKER_VERSION, LEGACY_CHUNKER_VERSION

        active_version = runtime.v4_config.processing.chunking.version
        result["chunking_info"] = {
            "active_version": active_version,
            "default_version": CHUNKER_VERSION,
            "strategy": "structure_aware_markdown",
            "unit": "unicode_chars",
            "min_chars_effective": active_version == LEGACY_CHUNKER_VERSION,
            "overlap_supported": False,
            "tokenizer_enabled": False,
        }
    return result


def configuration_health(runtime) -> dict[str, Any]:
    """Return non-sensitive runtime vs on-disk configuration drift status."""
    if runtime.v4_config is None:
        return {"configuration_state": "legacy", "restart_required": False, "config_drift": False}
    try:
        files = _file_config(runtime)
        yaml_matched = files.v4_config == runtime.v4_config
        secret_matched = creds.secrets_match(runtime, files)
        synced = bool(yaml_matched and secret_matched)
        return {
            "configuration_state": "applied" if synced else "restart_required",
            "restart_required": not synced,
            "config_drift": not synced,
        }
    except Exception:
        return {"configuration_state": "unknown", "restart_required": False, "config_drift": False}


def _nested(changes, domain):
    result = {}
    for path, value in changes.items():
        parts = path.split(".")
        if parts[0] != domain:
            continue
        target = result
        for part in parts[1:-1]:
            target = target.setdefault(part, {})
        target[parts[-1]] = value
    return result


def check_milvus_uri_trust(bundle, *, extra_uris: tuple[str, ...] = ()) -> None:
    """Ensure plaintext Milvus http/grpc non-loopback URIs (effective & YAML draft) are explicitly trusted."""
    trusted = set(_LOOPBACK_HOSTS) | {item.lower() for item in bundle.trusted_http_hosts}
    if bundle.v4_config is not None:
        trusted.update(item.lower() for item in bundle.v4_config.infrastructure.milvus.trusted_http_hosts)
    uris = [bundle.settings.CDP_MILVUS_URI, *extra_uris]
    if bundle.v4_config is not None:
        uris.append(bundle.v4_config.infrastructure.milvus.uri)
    for uri in uris:
        if not uri:
            continue
        parsed = urlsplit(uri)
        if parsed.scheme in {"http", "grpc"}:
            host = (parsed.hostname or "").lower()
            if host not in trusted:
                raise DirectoryError("SETTINGS_MILVUS_HOST_NOT_TRUSTED", 422)


def build_candidate(
    runtime,
    section,
    draft,
    *,
    enforce_milvus_trust: bool = True,
    enforce_single_file_rule: bool = True,
    overrides: dict[str, Any] | None = None,
    load_options: dict[str, Any] | None = None,
):
    """Validate draft changes against the live revision using the unified YAML config loader."""
    if settings_revision(runtime) != draft.revision:
        raise DirectoryError("SETTINGS_REVISION_CHANGED", 409)
    opts = dict(load_options or {})
    current = _file_config(runtime, **opts)
    if getattr(draft, "secret_revision", None):
        if creds.secret_metadata_revision(current, secrets_dir=opts.get("secrets_dir")) != draft.secret_revision:
            raise DirectoryError("SETTINGS_SECRET_REVISION_CHANGED", 409)
    effective, yaml_values = _section_values(current, section)
    for key, value in draft.changes.items():
        if key not in effective:
            raise DirectoryError("SETTINGS_FIELD_NOT_EDITABLE", 422)
        if key in _LIST_FIELDS:
            if not isinstance(value, list) or len(value) > 64:
                raise DirectoryError("SETTINGS_FIELD_TYPE_MISMATCH", 422)
            for item in value:
                if type(item) is not str:
                    raise DirectoryError("SETTINGS_FIELD_TYPE_MISMATCH", 422)
                if len(item) > 253:
                    raise DirectoryError("SETTINGS_FIELD_TOO_LONG", 422)
            continue
        expected_type = type(effective[key])
        if type(value) is not expected_type and not (expected_type is float and type(value) is int):
            raise DirectoryError("SETTINGS_FIELD_TYPE_MISMATCH", 422)
        if isinstance(value, str) and len(value) > 2048:
            raise DirectoryError("SETTINGS_FIELD_TOO_LONG", 422)
    domains = {key.split(".")[0] for key in draft.changes}
    if enforce_single_file_rule and len(domains) > 1 and "overlay" not in _paths(runtime):
        raise DirectoryError("SETTINGS_APPLY_ONE_YAML_FILE_AT_A_TIME", 422)
    try:
        candidate = load_config(
            mode="yaml",
            config_dir=runtime.config_dir,
            profile=runtime.profile,
            yaml_patches={domain: _nested(draft.changes, domain) for domain in domains},
            overrides=overrides,
            **opts,
        )
    except (ConfigError, OSError) as exc:
        # The loader reports sanitized schema locations and reasons.
        raise DirectoryError(str(exc) if isinstance(exc, ConfigError) else "SETTINGS_CONFIG_LOAD_FAILED", 422) from None
    if section == "defaults":
        provider = candidate.v4_config.providers.providers[candidate.v4_config.retrieval.default_provider_id]
        if not provider.enabled or "embedding" not in provider.supported_capabilities:
            raise DirectoryError("SETTINGS_DEFAULT_PROVIDER_EMBEDDING_REQUIRED", 422)
    if (
        enforce_milvus_trust
        and section == "infrastructure"
        and ("infrastructure.milvus.uri" in draft.changes or "infrastructure.milvus.trusted_http_hosts" in draft.changes)
    ):
        draft_uri = draft.changes.get("infrastructure.milvus.uri")
        check_milvus_uri_trust(candidate, extra_uris=(str(draft_uri),) if draft_uri else ())
    if settings_revision(runtime) != draft.revision:
        raise DirectoryError("SETTINGS_REVISION_CHANGED", 409)
    return current, candidate, yaml_values


def preview(runtime, section, draft, *, load_options: dict[str, Any] | None = None, history_data_dir=None):
    opts = dict(load_options or {})
    current, candidate, yaml_values = build_candidate(
        runtime, section, draft, enforce_milvus_trust=True, enforce_single_file_rule=True, load_options=opts,
    )
    values, candidate_yaml = _section_values(candidate, section)
    startup_values, _ = _section_values(runtime, section)
    diff = [{"path": key, "yaml_before": yaml_values.get(key), "yaml_after": candidate_yaml.get(key),
             "effective_before": startup_values[key], "effective_after": values[key],
             "effective_source": candidate.field_sources.get(key, "schema_defaults")}
            for key in sorted(draft.changes)]

    minio_endpoint_changed = any(
        row["path"] in {"infrastructure.minio.endpoint", "infrastructure.minio.secure"}
        and row["yaml_before"] != row["yaml_after"]
        for row in diff
    )
    secret_changes = getattr(draft, "secret_changes", None) or {}
    if draft.history_restores:
        from app.services.config_history import validate_recovery

        validate_recovery(current, section, draft.history_restores, secret_changes, draft.changes,
                          secret_revision=draft.secret_revision, load_options=opts, data_dir=history_data_dir,
                          candidate=candidate)
    secret_diff = creds.validate_secret_plan_for_preview(
        candidate, section=section, secret_changes=secret_changes, endpoint_changed=minio_endpoint_changed,
    )

    source_change = any(row["path"].split(".")[-1] in _SOURCE_FIELDS
                        and row["yaml_before"] != row["yaml_after"] for row in diff) or bool(secret_diff)
    has_any_change = bool(diff or secret_diff)
    restart = [role for role in ("api", "worker") if role == "worker" or section != "worker"] if has_any_change else []
    secret_plan = [
        {"logical_name": row["logical_name"], "secret_ref": row["secret_ref"],
         "action": row["action"], "label": row["label"]}
        for row in secret_diff
    ]
    current_secret_rev = creds.secret_metadata_revision(current, secrets_dir=opts.get("secrets_dir"))
    candidate_obj = Candidate(
        section=section, profile=runtime.profile, revision=draft.revision,
        secret_revision=current_secret_rev if secret_plan or draft.history_restores else None,
        changes=draft.changes, secret_plan=secret_plan, history_restores=draft.history_restores,
    )
    flags = ["--config-dir ./config", f"--profile {runtime.profile}"]
    if source_change:
        flags.append("--confirm-endpoint")
    data_compat = any(
        row["path"].startswith(("infrastructure.database.", "infrastructure.minio.", "infrastructure.milvus."))
        and row["path"].split(".")[-1] in _SOURCE_FIELDS and row["yaml_before"] != row["yaml_after"]
        for row in diff
    )
    if data_compat:
        flags.append("--confirm-data-compatibility")
    if secret_plan:
        flags.append("--secrets-dir <host-secrets-dir>")
    return {
        "state": "validated_unapplied",
        "apply_state": "validated_unapplied",
        "diff": diff,
        "secret_diff": secret_diff,
        "restart": restart,
        "requires_endpoint_confirmation": source_change,
        "requires_data_compatibility_review": data_compat,
        "requires_host_apply": has_any_change,
        "apply_plan": {
            "apply_mode": "host_cli",
            "command_hint": f"python -m scripts.v4_1_apply_settings cdp-config-candidate.json {' '.join(flags)}",
            "secret_delivery": "宿主机交互式提示或 --secrets-stdin-json（凭据绝不写入 Patch JSON 或普通 YAML）" if secret_plan else None,
            "restart_services": restart,
        },
        "scope": "subsequent_tasks_and_queries" if section in {"processing", "chunking", "retrieval", "defaults"} else "process",
        "candidate": candidate_obj.model_dump(),
    }


def candidate_file(bundle, candidate):
    """Calculate one atomic host write using the exact loader overlay convention."""
    paths = _paths(bundle)
    domains = {key.split(".")[0] for key in candidate.changes}
    if not domains:
        raise DirectoryError("SETTINGS_NO_CHANGES", 422)
    if "overlay" in paths:
        path = paths["overlay"]
        raw = load_yaml_mapping(path, label="profile overlay") if path.exists() else {}
        for domain in sorted(domains):
            changes = _nested(candidate.changes, domain)
            existing = raw.get(domain, {})
            if domain == "providers" and "providers" not in existing:
                changes = changes["providers"]
            raw[domain] = deep_merge(existing, changes, prefix=domain, source_label="host_apply", field_sources={})
        return path, raw
    domain = next(iter(domains))
    path = paths[domain]
    raw = load_yaml_mapping(path, label=path.name)
    return path, deep_merge(raw, _nested(candidate.changes, domain), prefix=domain,
                            source_label="host_apply", field_sources={})
