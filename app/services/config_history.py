"""Host-published configuration history and read-only recovery plans."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, suppress
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
import re
import stat
import tempfile
from typing import Literal
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.core.config_schema import V4Config
from app.core.config_summary import build_config_summary
from app.services import connection_probe_store as probes, credential_management as creds, system_settings as settings
from app.services.model_availability import DirectoryError

logger = logging.getLogger(__name__)
_JOURNAL = ".settings-history.json"
_MAX_BYTES = 2 * 1024 * 1024
_VERSION = re.compile(r"[a-f0-9]{32}")
_REVISION = re.compile(r"[a-f0-9]{64}")
_OVERRIDE_SOURCES = ("env:", "dotenv:", "legacy_env:")
_APPLIED = {"restart_required", "confirmed", "unknown"}
_URL_FIELDS = {"base_url", "api_base_url", "uri", "endpoint"}
Value = str | bool | int | float | list[str]


class HistoryModel(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class CredentialVersion(HistoryModel):
    configured: bool
    marker: str | None = Field(default=None, pattern=_REVISION.pattern)


class Version(HistoryModel):
    id: str = Field(default_factory=lambda: uuid4().hex, pattern=_VERSION.pattern, frozen=True)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    actor: str | None = Field(default=None, max_length=128)
    kind: Literal["baseline", "apply", "restore"]
    state: Literal["restart_required", "confirmed", "unknown", "rolled_back", "failed", "manual_recovery_required"]
    revision: str = Field(pattern=_REVISION.pattern)
    confirmed_at: datetime | None = None
    sections: dict[str, dict[str, Value]] = Field(default_factory=dict)
    changed_paths: list[str] = Field(default_factory=list)
    credential_versions: dict[str, CredentialVersion] = Field(default_factory=dict)
    credential_changes: list[str] = Field(default_factory=list)
    restored_from: dict[str, str] = Field(default_factory=dict)
    probes: dict[str, dict[str, str]] = Field(default_factory=dict)


class ProfileHistory(HistoryModel):
    current_id: str | None = Field(default=None, pattern=_VERSION.pattern)
    versions: list[Version] = Field(default_factory=list, max_length=64)

    @model_validator(mode="after")
    def validate_ids(self):
        states = {row.id: row.state for row in self.versions}
        if len(states) != len(self.versions) or (self.current_id is not None and states.get(self.current_id) not in _APPLIED):
            raise ValueError("Invalid settings history version index")
        return self


class History(HistoryModel):
    schema_version: Literal[1] = 1
    profiles: dict[str, ProfileHistory] = Field(default_factory=dict, max_length=12)


def _read_json(path: Path, max_bytes: int):
    # Each caller selects a fixed file. IDs and card names are only lookup keys.
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    with os.fdopen(fd, "rb") as handle:
        info = os.fstat(handle.fileno())
        if path.is_symlink() or not stat.S_ISREG(info.st_mode) or info.st_size > max_bytes:
            raise ValueError("Invalid settings state file")
        data = handle.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise ValueError("Oversized settings state file")
        return json.loads(data)


def load(config_dir: Path) -> History:
    path = config_dir / _JOURNAL
    try:
        return History.model_validate(_read_json(path, _MAX_BYTES))
    except FileNotFoundError:
        if not path.is_symlink():
            return History()
    except (OSError, ValueError):
        pass
    raise DirectoryError("SETTINGS_HISTORY_UNAVAILABLE", 503)


def _write_json(path: Path, payload: str, *, mode: int):
    if path.is_symlink():
        raise OSError("Settings state path is a symlink")
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            tmp = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        tmp.chmod(mode)
        tmp.replace(path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def save(config_dir: Path, journal: History):
    raw = journal.model_dump_json()
    if len(raw.encode("utf-8")) > _MAX_BYTES:
        raise OSError("Settings history exceeds capacity")
    # Published with the same read access as the mounted non-secret YAML.
    _write_json(config_dir / _JOURNAL, raw, mode=0o644)


def retain(profile: ProfileHistory):
    confirmed = [row.id for row in profile.versions if row.state == "confirmed"][-10:]
    pending = [row for row in profile.versions if row.state in _APPLIED - {"confirmed"}][-10:]
    failures = [row.id for row in profile.versions if row.state not in _APPLIED][-10:]
    keep = {profile.current_id, *confirmed, *failures, *(row.id for row in pending)}
    for row in pending:
        if row.id == profile.current_id:
            keep.update(row.restored_from.values())
    profile.versions = [row for row in profile.versions if row.id in keep]


def safe_values(bundle, section) -> dict[str, Value]:
    # Use deployed, defaulted YAML rather than the running Environment Overrides.
    deployment = replace(bundle, v4_config=V4Config.model_validate(bundle.yaml_domains))
    values, _ = settings._section_values(deployment, section)
    return {key: _safe_value(key, value) for key, value in values.items()}


def _safe_value(key, value):
    if isinstance(value, str) and key.split(".")[-1] in _URL_FIELDS and "://" in value:
        try:
            parsed = urlsplit(value)
            host = parsed.hostname
            if parsed.scheme and host:
                authority = f"[{host}]" if ":" in host else host
                if parsed.port is not None:
                    authority += f":{parsed.port}"
                return urlunsplit((parsed.scheme, authority, parsed.path, "", ""))
        except ValueError:
            pass
        return "<invalid-url>"
    return value


def dynamic_changes(before, after):
    """Build a field diff from already validated non-sensitive settings."""
    return {key: {"before": _safe_value(key, before.get(key)), "after": _safe_value(key, value)}
            for key, value in after.items() if before.get(key) != value}


def _credential_versions(bundle, data_dir=None, secrets_dir=None):
    specs = creds.describe_credentials(bundle)
    _, generations = probes._read_store_unlocked(data_dir or bundle.settings.DATA_DIR)
    metadata = probes._secret_meta_for_names(bundle, (item.logical_name for item in specs),
                                             generations=generations, secrets_dir=secrets_dir)
    # Provenance for file-backed credentials only. Resolved secret contents are never used.
    return {entry["logical_name"]: CredentialVersion(
        configured=entry["configured"],
        marker=sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest()
        if entry["source_kind"] in {"secrets_dir", "file"} and entry["mtime_ns"] not in {"", "err"} else None,
    ) for entry in metadata}


def snapshot(bundle, *, kind, state, revision, actor=None, before=None, credential_changes=(), restored_from=None,
             data_dir=None, secrets_dir=None):
    sections = {section: safe_values(bundle, section) for section in settings._SECTIONS}
    changes = [path for section, values in sections.items() for path, value in values.items()
               if before is not None and value != before.get(section, {}).get(path)]
    versions = _credential_versions(bundle, data_dir, secrets_dir)
    if any(versions.get(name) is None or (versions[name].configured and not versions[name].marker)
           for name in credential_changes):
        state = "unknown"
    return Version(kind=kind, state=state, revision=revision, actor=actor, sections=sections,
                   changed_paths=sorted(changes), credential_changes=sorted(credential_changes),
                   credential_versions=versions, restored_from=restored_from or {})


def card(path: str) -> str:
    parts = path.split(".")
    return parts[2] if parts[0] == "providers" and len(parts) > 2 else parts[1] if len(parts) > 1 else ""


def _credential_card(name: str) -> str:
    parts = name.split(".")
    return parts[1] if len(parts) > 1 else ""


def _scope(values, spec):
    if spec.section == "providers":
        prefix = f"providers.providers.{spec.service}"
        suffixes = ["retrieval_override.base_url", "retrieval_override.auth_secret_ref"] if spec.target.endswith(".retrieval") else [
            "base_url", "auth.secret_ref", "auth.legacy_secret_ref", "auth.embedding_secret_ref"]
        return tuple(values.get(f"{prefix}.{key}") for key in suffixes)
    return tuple(value for key, value in sorted(values.items()) if card(key) == spec.service
                 and key.split(".")[-1] in settings._SOURCE_FIELDS)


def _requirements(files, section, group, version, *, load_options=None, data_dir=None, candidate=None):
    specs = [spec for spec in creds.describe_credentials(files, section) if spec.service == group]
    if not specs:
        return []
    current = _credential_versions(files, data_dir, (load_options or {}).get("secrets_dir"))
    current_fields = safe_values(files, section)
    historical = version.sections.get(section, {})
    final_fields = safe_values(candidate, section) if candidate is not None else historical
    requirements = []
    for spec in specs:
        previous = version.credential_versions.get(spec.logical_name)
        live = current[spec.logical_name]
        unchanged = previous is not None and previous == live and (bool(live.marker) or not live.configured)
        same_scope = _scope(current_fields, spec) == _scope(historical, spec) == _scope(final_fields, spec)
        if unchanged and (live.configured or not spec.required) and same_scope:
            continue
        if previous and not previous.configured and not live.configured and not spec.required:
            continue
        changed = previous and (previous.configured != live.configured or (
            previous.marker and live.marker and previous.marker != live.marker))
        requirements.append({"logical_name": spec.logical_name, "label": spec.label, "target": spec.target,
                             "allow_clear": bool(previous and not previous.configured and (
                                 spec.allow_clear or (spec.target.endswith(".retrieval") and not _scope(final_fields, spec)[0]))),
                             "state": "changed" if changed else "endpoint_changed" if not same_scope else "unconfirmed"})
    return requirements


def _profile(bundle):
    if bundle.v4_config is None:
        raise DirectoryError("SETTINGS_YAML_MODE_REQUIRED", 409)
    return load(bundle.config_dir).profiles.get(bundle.profile, ProfileHistory())


def _find(profile, version_id):
    if not _VERSION.fullmatch(version_id):
        raise DirectoryError("SETTINGS_HISTORY_NOT_FOUND", 404)
    for version in profile.versions:
        if version.id == version_id:
            return version
    raise DirectoryError("SETTINGS_HISTORY_NOT_FOUND", 404)


def _summary(profile, row, section, group, revision):
    fields = row.sections.get(section, {})
    return {"id": row.id, "created_at": row.created_at, "actor": row.actor, "kind": row.kind, "state": row.state,
            "revision": row.revision, "confirmed_at": row.confirmed_at,
            "current": profile.current_id == row.id and revision == row.revision
            and profile.versions[-1].state != "manual_recovery_required",
            "restorable": row.state == "confirmed" and any(card(key) == group for key in fields),
            "changed_paths": [key for key in row.changed_paths if card(key) == group and (key in fields or not row.sections)],
            "credential_changed": any(_credential_card(key) == group for key in row.credential_changes),
            "restored_from": row.restored_from.get(group)}


def _context(runtime, section, group, revision=None, secret_revision=None):
    profile = _profile(runtime)
    current_revision = settings.settings_revision(runtime)
    files = settings._file_config(runtime)
    if settings.settings_revision(runtime) != current_revision or (revision and revision != current_revision):
        raise DirectoryError("SETTINGS_REVISION_CHANGED", 409)
    if secret_revision and creds.secret_metadata_revision(files) != secret_revision:
        raise DirectoryError("SETTINGS_SECRET_REVISION_CHANGED", 409)
    values = {key: value for key, value in safe_values(files, section).items() if card(key) == group}
    if not values:
        raise DirectoryError("SETTINGS_HISTORY_CARD_NOT_FOUND", 404)
    return profile, files, current_revision, values


def list_versions(runtime, section, group):
    profile, _, revision, _ = _context(runtime, section, group)
    rows = (_summary(profile, row, section, group, revision) for row in reversed(profile.versions))
    return {"items": [row for row in rows if (row["kind"] == "baseline" or row["current"] or row["changed_paths"]
                                             or row["credential_changed"] or row["restored_from"])]}


def details(runtime, section, group, version_id, revision, secret_revision):
    profile, files, revision, current = _context(runtime, section, group, revision, secret_revision)
    row = _find(profile, version_id)
    historical = row.sections.get(section, {})
    effective, _ = settings._section_values(runtime, section)
    diff = []
    changes = {}
    for key, value in current.items():
        if key not in historical:
            continue
        target = _safe_value(key, historical[key])
        source = files.field_sources.get(key, "schema_defaults")
        overridden = source.startswith(_OVERRIDE_SOURCES)
        if value != target:
            diff.append({"path": key, "current": value, "historical": target,
                         "effective": _safe_value(key, effective.get(key)), "overridden": overridden})
            if not overridden:
                changes[key] = target
    summary = _summary(profile, row, section, group, revision)
    target = f"provider.{group}" if section == "providers" else group
    return {**summary, "diff": diff, "changes": changes if summary["restorable"] else {},
            "historical": {key: _safe_value(key, historical[key]) for key in current if key in historical},
            "credentials": _requirements(files, section, group, row) if summary["restorable"] else [],
            "probes": {key: value for key, value in row.probes.items() if key in {target, f"{target}.retrieval"}}}


def validate_recovery(current, section, restores, actions, changes, *, secret_revision, target=None, load_options=None,
                      data_dir=None, candidate=None):
    if not restores:
        return
    if not secret_revision:
        raise DirectoryError("SETTINGS_SECRET_REVISION_CHANGED", 409)
    profile = _profile(current)
    for group, version_id in restores.items():
        row = _find(profile, version_id)
        if row.state != "confirmed" or not any(card(key) == group for key in row.sections.get(section, {})):
            raise DirectoryError("SETTINGS_HISTORY_NOT_RESTORABLE", 409)
        if any(card(key) == group and current.field_sources.get(key, "").startswith(_OVERRIDE_SOURCES) for key in changes):
            raise DirectoryError("SETTINGS_HISTORY_ENVIRONMENT_OVERRIDE", 422)
        for required in _requirements(current, section, group, row, load_options=load_options, data_dir=data_dir,
                                      candidate=candidate):
            if target is not None and target != required["target"]:
                continue
            action = actions.get(required["logical_name"])
            if action is None or (action.action != "replace" and not (action.action == "clear" and required["allow_clear"])):
                raise DirectoryError("SETTINGS_HISTORY_CREDENTIALS_REQUIRED", 422)


def runtime_version(bundle) -> str | None:
    """Capture the manifest ID only at process startup and only for loaded files."""
    try:
        if bundle.v4_config is None or (bundle.config_dir / ".settings-apply.lock").exists():
            return None
        profile = _profile(bundle)
        if not profile.current_id or profile.versions[-1].state == "manual_recovery_required":
            return None
        row = _find(profile, profile.current_id)
        if row.revision != settings.settings_revision(bundle) or settings.configuration_health(bundle)["configuration_state"] != "applied":
            return None
        if row.credential_changes:
            observed = _credential_versions(bundle)
            if any(name not in observed or observed[name] != row.credential_versions.get(name)
                   or (observed[name].configured and observed[name].marker is None) for name in row.credential_changes):
                return None
        if not (bundle.config_dir / ".settings-apply.lock").exists() and row.revision == settings.settings_revision(bundle):
            return row.id
    except (OSError, DirectoryError):
        pass
    return None


@asynccontextmanager
async def publish_api_version(bundle):
    version = await asyncio.to_thread(runtime_version, bundle)
    if not version:
        yield
        return
    path = Path(bundle.settings.DATA_DIR) / "state" / "settings-api.json"
    digest = build_config_summary(bundle)["shared_config_digest"]

    async def heartbeat():
        while True:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                payload = json.dumps({"version": version, "digest": digest, "at": datetime.now(timezone.utc).isoformat()})
                await asyncio.to_thread(_write_json, path, payload, mode=0o600)
            except OSError:
                logger.warning("Settings API runtime evidence unavailable")
            await asyncio.sleep(15)

    task = asyncio.create_task(heartbeat())
    try:
        yield
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


def confirm_current(bundle, profile, data_dir):
    from app.services.worker_runtime_status import load_worker_instances

    row = _find(profile, profile.current_id or "")
    if profile.versions[-1].state == "manual_recovery_required":
        raise DirectoryError("SETTINGS_HISTORY_RUNTIME_UNCONFIRMED", 409)
    if row.revision != settings.settings_revision(bundle):
        raise DirectoryError("SETTINGS_REVISION_CHANGED", 409)
    if row.state == "confirmed":
        return row
    now = datetime.now(timezone.utc)
    try:
        api = _read_json(Path(data_dir) / "state" / "settings-api.json", 4096)
        age = now - datetime.fromisoformat(api["at"])
        digest = api["digest"]
        if not (api["version"] == row.id and _REVISION.fullmatch(digest) and timedelta(0) <= age <= timedelta(seconds=45)):
            raise ValueError("API version or heartbeat mismatch")
        workers = [item for item in load_worker_instances(data_dir, api_shared_digest=digest, now=now) if item["fresh"]]
        if not workers or any(item.get("settings_version_id") != row.id or not item["config_matched"] for item in workers):
            raise ValueError("Worker version or heartbeat mismatch")
    except (OSError, ValueError, KeyError, TypeError):
        raise DirectoryError("SETTINGS_HISTORY_RUNTIME_UNCONFIRMED", 409) from None
    row.state = "confirmed"
    row.confirmed_at = now
    row.probes = {key: {"status": row["status"], "checked_at": row["checked_at"]}
                  for key, row in probes.load_evaluated_probes(bundle).items()
                  if row.get("valid_for_current") and row.get("status") in {"ok", "failed", "missing_buckets"}
                  and isinstance(row.get("checked_at"), str)}
    return row
