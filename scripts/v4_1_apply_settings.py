"""Atomically apply a validated configuration candidate and planned secret updates on the host.

Security & Consistency Guarantees:
- Accepts ONLY non-secret `Candidate` JSON plus secret values via stdin JSON or interactive TTY prompt
  (never CLI argv, never persisted inside candidate JSON or YAML).
- Writes ONLY to validated YAML files inside `--config-dir` and uppercase schema-declared `secret_ref`
  entries inside `--secrets-dir` (or `--env-file`). Rejects symlinks and path traversal.
- Creates a private backup snapshot before swapping files, validates the post-apply configuration
  using `load_config()`, and automatically rolls back ALL files on any write or validation failure.
- Cleans up temporary staging files and backups in `finally`, and emits strictly non-sensitive JSON/audit.
"""
from __future__ import annotations

import argparse
import getpass
import json
import os
from pathlib import Path
import re
import shutil
import stat
import sys
import tempfile
from typing import Any

from pydantic import SecretStr, ValidationError
import yaml

from app.core.config_loader import ConfigError, load_config
from app.services import config_history as history, connection_probe_store as probe_store, credential_management as creds
from app.services.model_availability import DirectoryError
from app.services.system_settings import Candidate, Draft, _SECTIONS, candidate_file, preview, settings_revision

_SECRET_REF_RE = re.compile(r"^[A-Z][A-Z0-9_]{1,127}$")


def _acquire_lock(config_dir: Path) -> Path:
    lock = config_dir / ".settings-apply.lock"
    fd = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    os.close(fd)
    return lock


def _publish_history(bundle, journal, section):
    try:
        history.retain(section)
        history.save(bundle.config_dir, journal)
        return True
    except (OSError, ValueError):
        return False


def maintain_history(action, *, config_dir, profile, secrets_dir=None, env_file=None, data_dir=None):
    if secrets_dir is not None and env_file is not None:
        raise ValueError("Specify either --secrets-dir or --env-file, not both")
    opts = {"mode": "yaml", "config_dir": config_dir, "profile": profile}
    if secrets_dir is not None:
        opts.update(secrets_dir=secrets_dir, environ={"CDP_SECRETS_DIR": str(secrets_dir)})
    elif env_file is not None:
        opts.update(env_file=env_file, environ={})
    lock = _acquire_lock(config_dir)
    try:
        bundle = load_config(**opts)
        journal = history.load(bundle.config_dir)
        scope = journal.profiles.setdefault(bundle.profile, history.ProfileHistory())
        if action == "confirm":
            row = history.confirm_current(bundle, scope, data_dir or bundle.settings.DATA_DIR)
        elif scope.current_id:
            row = history._find(scope, scope.current_id)
            if row.revision != settings_revision(bundle):
                raise DirectoryError("SETTINGS_REVISION_CHANGED", 409)
        else:
            row = history.snapshot(bundle, kind="baseline", state="unknown", revision=settings_revision(bundle),
                                   actor=getpass.getuser(), data_dir=data_dir, secrets_dir=secrets_dir)
            scope.versions.append(row)
            scope.current_id = row.id
        if not _publish_history(bundle, journal, scope):
            raise DirectoryError("SETTINGS_HISTORY_UNAVAILABLE", 503)
        return {"history_id": row.id, "state": row.state, "revision": row.revision}
    finally:
        lock.unlink(missing_ok=True)


def _restrict_file_permissions(path: Path) -> None:
    try:
        path.chmod(0o600)
    except OSError:
        pass


def _write_atomic_temp(target: Path, content: str | bytes, *, mode: int = 0o600) -> Path:
    with tempfile.NamedTemporaryFile(mode="wb", dir=target.parent, delete=False) as stream:
        tmp = Path(stream.name)
        stream.write(content.encode("utf-8") if isinstance(content, str) else content)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        tmp.chmod(mode)
    except OSError:
        pass
    return tmp


def _update_env_file_content(original_text: str, updates: dict[str, str | None]) -> str:
    """Update or remove exact KEY=VALUE lines while preserving unrelated entries and comments."""
    lines = original_text.splitlines()
    remaining = dict(updates)
    out: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            key = stripped.split("=", 1)[0].strip()
            if key in remaining:
                val = remaining.pop(key)
                if val is not None:
                    out.append(f"{key}={val}")
                continue
        out.append(line)
    for key, val in remaining.items():
        if val is not None:
            out.append(f"{key}={val}")
    return "\n".join(out) + ("\n" if out else "")


def _read_secret_values(plan: list[dict[str, Any]], *, use_stdin_json: bool) -> dict[str, str]:
    needed_refs = [item["secret_ref"] for item in plan if item["action"] == "replace"]
    if not needed_refs:
        return {}
    provided: dict[str, str] = {}
    if use_stdin_json:
        raw = sys.stdin.read()
        if len(raw.encode("utf-8")) > 64 * 1024:
            raise ValueError("Secret stdin payload exceeds 64 KiB limit")
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError("Invalid JSON supplied on --secrets-stdin-json") from exc
        if not isinstance(parsed, dict):
            raise ValueError("--secrets-stdin-json must be a JSON object mapping secret_ref to value")
        unknown = sorted(set(parsed.keys()) - set(needed_refs))
        if unknown:
            raise ValueError(f"Unexpected secret keys not in candidate secret_plan: {', '.join(unknown)}")
        for ref in needed_refs:
            if ref not in parsed or not isinstance(parsed[ref], str):
                raise ValueError(f"Missing replacement value for secret reference '{ref}'")
            provided[ref] = creds._validate_replacement_secret(SecretStr(parsed[ref]))
        return provided

    if not sys.stdin.isatty():
        raise ValueError("Candidate includes secret replacements; supply --secrets-stdin-json or run interactively")
    for item in plan:
        if item["action"] != "replace":
            continue
        ref = item["secret_ref"]
        entered = getpass.getpass(f"Enter new secret value for {item.get('label', ref)} ({ref}): ")
        provided[ref] = creds._validate_replacement_secret(SecretStr(entered))
    return provided


def _snapshot_file(path: Path, backup_dir: Path, idx: int) -> dict[str, Any]:
    existed = path.exists()
    backup_path = backup_dir / f"bak-{idx}"
    mode = None
    if existed:
        mode = stat.S_IMODE(path.stat().st_mode)
        shutil.copy2(path, backup_path)
        _restrict_file_permissions(backup_path)
    return {"path": path, "existed": existed, "backup": backup_path, "mode": mode}


def _restore_snapshots(snapshots: list[dict[str, Any]]) -> bool:
    ok = True
    for snap in reversed(snapshots):
        target: Path = snap["path"]
        try:
            if snap["existed"]:
                tmp = _write_atomic_temp(
                    target,
                    snap["backup"].read_bytes(),
                    mode=snap["mode"] if snap["mode"] is not None else 0o600,
                )
                tmp.replace(target)
            else:
                target.unlink(missing_ok=True)
        except OSError:
            ok = False
    return ok


def apply_candidate(
    *,
    candidate_path: Path,
    config_dir: Path,
    profile: str,
    confirm_endpoint: bool = False,
    confirm_data_compatibility: bool = False,
    secrets_dir: Path | None = None,
    env_file: Path | None = None,
    secrets_stdin_json: bool = False,
    audit_data_dir: Path | None = None,
    secret_values_override: dict[str, str] | None = None,
    post_write_hook=None,
) -> dict[str, Any]:
    """Execute one atomic, locked, rollback-protected host apply."""
    if candidate_path.stat().st_size > 128_000:
        raise ValueError("Candidate exceeds the supported size")
    try:
        candidate = Candidate.model_validate_json(candidate_path.read_text(encoding="utf-8-sig"))
    except (UnicodeError, ValidationError) as exc:
        raise ValueError("Invalid configuration candidate") from exc

    if secrets_dir is not None and env_file is not None:
        raise ValueError("Specify either --secrets-dir or --env-file, not both")

    old_secrets_env = os.environ.get("CDP_SECRETS_DIR")
    if secrets_dir is not None:
        os.environ["CDP_SECRETS_DIR"] = str(secrets_dir.resolve())
    try:
        return _apply_candidate_inner(
            candidate=candidate,
            config_dir=config_dir,
            profile=profile,
            confirm_endpoint=confirm_endpoint,
            confirm_data_compatibility=confirm_data_compatibility,
            secrets_dir=secrets_dir,
            env_file=env_file,
            secrets_stdin_json=secrets_stdin_json,
            audit_data_dir=audit_data_dir,
            secret_values_override=secret_values_override,
            post_write_hook=post_write_hook,
        )
    finally:
        if secrets_dir is not None:
            if old_secrets_env is None:
                os.environ.pop("CDP_SECRETS_DIR", None)
            else:
                os.environ["CDP_SECRETS_DIR"] = old_secrets_env


def _apply_candidate_inner(
    *,
    candidate: Candidate,
    config_dir: Path,
    profile: str,
    confirm_endpoint: bool,
    confirm_data_compatibility: bool,
    secrets_dir: Path | None,
    env_file: Path | None,
    secrets_stdin_json: bool,
    audit_data_dir: Path | None,
    secret_values_override: dict[str, str] | None,
    post_write_hook,
) -> dict[str, Any]:
    load_kwargs: dict[str, Any] = {"mode": "yaml", "config_dir": config_dir, "profile": profile}
    preview_load_options: dict[str, Any] = {}
    if secrets_dir is not None:
        load_kwargs["secrets_dir"] = secrets_dir
        load_kwargs["environ"] = {"CDP_SECRETS_DIR": str(secrets_dir)}
        preview_load_options = {"secrets_dir": secrets_dir, "environ": {"CDP_SECRETS_DIR": str(secrets_dir)}}
    elif env_file is not None:
        load_kwargs["env_file"] = env_file
        load_kwargs["environ"] = {}
        preview_load_options = {"env_file": env_file, "environ": {}}
    bundle = load_config(**load_kwargs)
    if bundle.profile != candidate.profile:
        raise ValueError("Candidate profile differs from the selected host profile")

    secret_plan = list(candidate.secret_plan or [])
    if secret_plan and secrets_dir is None and env_file is None:
        raise ValueError("Candidate includes secret_plan; pass --secrets-dir or --env-file")

    # Validate secret_plan entries strictly against schema-declared credentials
    section_specs = {spec.logical_name: spec for spec in creds.describe_credentials(bundle, candidate.section)}
    secret_changes_map: dict[str, creds.SecretPlanAction] = {}
    for item in secret_plan:
        lname = str(item.get("logical_name", ""))
        ref = str(item.get("secret_ref", ""))
        action = str(item.get("action", ""))
        spec = section_specs.get(lname)
        if spec is None or spec.secret_ref != ref or not _SECRET_REF_RE.fullmatch(ref):
            raise ValueError(f"Unknown or mismatched secret reference in secret_plan: {lname}")
        if action not in {"replace", "clear"}:
            raise ValueError(f"Invalid secret_plan action for {lname}")
        secret_changes_map[lname] = creds.SecretPlanAction(action=action, confirm_clear=(action == "clear"))

    if not candidate.changes and not secret_plan:
        raise ValueError("Candidate has no configuration or secret changes")

    if secret_values_override is not None:
        secret_values = {
            ref: creds._validate_replacement_secret(SecretStr(val))
            for ref, val in secret_values_override.items()
        }
        missing = [item["secret_ref"] for item in secret_plan if item["action"] == "replace" and item["secret_ref"] not in secret_values]
        if missing:
            raise ValueError(f"Missing replacement values for: {', '.join(missing)}")
    else:
        secret_values = _read_secret_values(secret_plan, use_stdin_json=secrets_stdin_json)

    lock = _acquire_lock(bundle.config_dir)

    actor = getpass.getuser()
    staged_temps: list[Path] = []
    snapshots: list[dict[str, Any]] = []
    backup_dir: Path | None = None
    applied_any = False
    preserve_backup = False
    journal = history_scope = None
    before = None

    try:
        creds.record_audit_event(
            actor=actor,
            service=candidate.section,
            operation="apply_started",
            config_revision=candidate.revision,
            success=True,
            credential_fields=[item["logical_name"] for item in secret_plan],
            actions={item["logical_name"]: item["action"] for item in secret_plan},
            apply_state="applying",
            data_dir=audit_data_dir,
        )

        bundle = load_config(**load_kwargs)
        draft_for_preview = Draft(
            revision=candidate.revision,
            secret_revision=candidate.secret_revision,
            changes=candidate.changes,
            secret_changes=secret_changes_map,
            history_restores=candidate.history_restores,
        )
        result = preview(bundle, candidate.section, draft_for_preview, load_options=preview_load_options,
                         history_data_dir=audit_data_dir)
        if result["requires_endpoint_confirmation"] and not confirm_endpoint:
            raise ValueError("Confirm that deployment policy authorizes the endpoint and its credential references")
        if result["requires_data_compatibility_review"] and not confirm_data_compatibility:
            raise ValueError("Confirm historical database, object and index compatibility before changing the data source")

        try:
            journal = history.load(bundle.config_dir)
            history_scope = journal.profiles.setdefault(bundle.profile, history.ProfileHistory())
            before = {section: history.safe_values(bundle, section) for section in _SECTIONS}
            if history_scope.current_id is None:
                baseline = history.snapshot(bundle, kind="baseline", state="unknown", revision=candidate.revision,
                                            actor=actor, data_dir=audit_data_dir, secrets_dir=secrets_dir)
                history_scope.versions.append(baseline)
                history_scope.current_id = baseline.id
        except (DirectoryError, ValueError):
            journal = history_scope = None

        # Validate YAML target (if YAML changes present)
        yaml_target: Path | None = None
        yaml_doc: dict[str, Any] | None = None
        if candidate.changes:
            yaml_target, yaml_doc = candidate_file(bundle, candidate)
            if yaml_target.is_symlink() or not yaml_target.resolve().is_relative_to(bundle.config_dir.resolve()):
                raise ValueError("Configuration target must be inside the selected host configuration directory")
            yaml_target.parent.mkdir(parents=False, exist_ok=True)

        # Validate Secret targets
        secret_targets: list[tuple[Path, str | None]] = []
        env_updates: dict[str, str | None] = {}
        if secret_plan:
            if secrets_dir is not None:
                resolved_sdir = secrets_dir.resolve()
                resolved_sdir.mkdir(parents=True, exist_ok=True)
                for item in secret_plan:
                    ref = item["secret_ref"]
                    target = resolved_sdir / ref
                    if target.is_symlink() or not target.resolve().is_relative_to(resolved_sdir):
                        raise ValueError(f"Secret target path rejected for '{ref}'")
                    new_val = secret_values[ref] if item["action"] == "replace" else None
                    secret_targets.append((target, new_val))
            elif env_file is not None:
                if env_file.is_symlink():
                    raise ValueError("Env file must not be a symlink")
                for item in secret_plan:
                    ref = item["secret_ref"]
                    env_updates[ref] = secret_values[ref] if item["action"] == "replace" else None

        # Create private backup dir before mutating ANY file
        backup_dir = Path(tempfile.mkdtemp(prefix=".cdp-apply-bak-", dir=bundle.config_dir))
        try:
            backup_dir.chmod(0o700)
        except OSError:
            pass

        snap_idx = 0
        if yaml_target is not None:
            snapshots.append(_snapshot_file(yaml_target, backup_dir, snap_idx))
            snap_idx += 1
        for starget, _ in secret_targets:
            snapshots.append(_snapshot_file(starget, backup_dir, snap_idx))
            snap_idx += 1
        if env_file is not None and env_updates:
            snapshots.append(_snapshot_file(env_file, backup_dir, snap_idx))
            snap_idx += 1

        # Stage all temporary files before replacing anything
        yaml_temp: Path | None = None
        if yaml_target is not None and yaml_doc is not None:
            yaml_mode = stat.S_IMODE(yaml_target.stat().st_mode) if yaml_target.exists() else 0o644
            yaml_temp = _write_atomic_temp(
                yaml_target,
                yaml.safe_dump(yaml_doc, allow_unicode=True, sort_keys=False),
                mode=yaml_mode,
            )
            staged_temps.append(yaml_temp)

        staged_secrets: list[tuple[Path, Path | None]] = []
        for starget, new_val in secret_targets:
            if new_val is not None:
                stmp = _write_atomic_temp(starget, new_val + "\n", mode=0o600)
                staged_temps.append(stmp)
                staged_secrets.append((starget, stmp))
            else:
                staged_secrets.append((starget, None))

        env_temp: Path | None = None
        if env_file is not None and env_updates:
            orig_env = env_file.read_text(encoding="utf-8") if env_file.exists() else ""
            env_temp = _write_atomic_temp(env_file, _update_env_file_content(orig_env, env_updates), mode=0o600)
            staged_temps.append(env_temp)

        # Final optimistic revision check right before commit
        if settings_revision(bundle) != candidate.revision:
            raise ValueError("Configuration revision changed. Generate a fresh candidate")
        if candidate.secret_revision is not None:
            current = load_config(**load_kwargs)
            if creds.secret_metadata_revision(current, secrets_dir=secrets_dir) != candidate.secret_revision:
                raise DirectoryError("SETTINGS_SECRET_REVISION_CHANGED", 409)

        # Phase 2: Atomic replacements
        applied_any = True
        if yaml_temp is not None and yaml_target is not None:
            yaml_temp.replace(yaml_target)
        for starget, stmp in staged_secrets:
            if stmp is not None:
                stmp.replace(starget)
            else:
                starget.unlink(missing_ok=True)
        if env_temp is not None and env_file is not None:
            env_temp.replace(env_file)

        if post_write_hook is not None:
            post_write_hook()

        # Phase 3: Post-apply full configuration validation
        reloaded = load_config(**load_kwargs)
        new_rev = settings_revision(reloaded)
        new_secret_rev = creds.secret_metadata_revision(reloaded, secrets_dir=secrets_dir)

        if secret_plan and audit_data_dir is not None:
            probe_store.bump_secret_generations(
                audit_data_dir, [item["logical_name"] for item in secret_plan]
            )
        creds.record_audit_event(
            actor=actor,
            service=candidate.section,
            operation="apply_succeeded",
            config_revision=new_rev,
            success=True,
            credential_fields=[item["logical_name"] for item in secret_plan],
            actions={item["logical_name"]: item["action"] for item in secret_plan},
            apply_state="restart_required",
            data_dir=audit_data_dir,
        )
        history_id = None
        history_state = "unavailable"
        if history_scope is not None and (new_rev != candidate.revision or secret_plan):
            try:
                entry = history.snapshot(reloaded, kind="restore" if candidate.history_restores else "apply",
                                         state="restart_required", revision=new_rev, actor=actor, before=before,
                                         credential_changes=secret_changes_map, restored_from=candidate.history_restores,
                                         data_dir=audit_data_dir, secrets_dir=secrets_dir)
                history_scope.versions.append(entry)
                history_scope.current_id = entry.id
                if _publish_history(bundle, journal, history_scope):
                    history_id, history_state = entry.id, entry.state
            except (OSError, ValueError):
                pass
        return {
            "event": "configuration_file_applied",
            "state": "restart_required",
            "apply_state": "restart_required",
            "actor": actor,
            "profile": bundle.profile,
            "file": yaml_target.name if yaml_target is not None else None,
            "base_revision": candidate.revision,
            "new_revision": new_rev,
            "new_secret_revision": new_secret_rev,
            "secrets_applied": [
                {"logical_name": item["logical_name"], "secret_ref": item["secret_ref"], "action": item["action"]}
                for item in secret_plan
            ],
            "restart_required": result["restart"],
            "history_id": history_id,
            "history_state": history_state,
        }
    except Exception as exc:
        err_code = str(exc) if isinstance(exc, (DirectoryError, ConfigError)) else type(exc).__name__
        recovery_state = "failed"
        if applied_any and snapshots:
            restored = _restore_snapshots(snapshots)
            preserve_backup = not restored
            recovery_state = "rolled_back" if restored else "manual_recovery_required"
            creds.record_audit_event(
                actor=actor,
                service=candidate.section,
                operation="rollback_succeeded" if restored else "manual_recovery_required",
                config_revision=candidate.revision,
                success=False,
                credential_fields=[item["logical_name"] for item in secret_plan],
                actions={item["logical_name"]: item["action"] for item in secret_plan},
                error_code=err_code,
                apply_state=recovery_state,
                data_dir=audit_data_dir,
            )
        else:
            creds.record_audit_event(
                actor=actor,
                service=candidate.section,
                operation="apply_failed",
                config_revision=candidate.revision,
                success=False,
                credential_fields=[item["logical_name"] for item in secret_plan],
                actions={item["logical_name"]: item["action"] for item in secret_plan},
                error_code=err_code,
                apply_state="failed",
                data_dir=audit_data_dir,
            )
        if history_scope is not None:
            history_scope.versions.append(history.Version(
                kind="restore" if candidate.history_restores else "apply", state=recovery_state,
                revision=candidate.revision, actor=actor, changed_paths=sorted(candidate.changes),
                credential_changes=sorted(secret_changes_map), restored_from=candidate.history_restores,
            ))
            _publish_history(bundle, journal, history_scope)
        raise RuntimeError(json.dumps({
            "event": "configuration_apply_failed",
            "state": recovery_state,
            "apply_state": recovery_state,
            "error": err_code,
            "detail": str(exc) if isinstance(exc, (ValueError, DirectoryError, ConfigError)) else "Apply failed",
            **({"recovery_backup": backup_dir.name} if preserve_backup and backup_dir else {}),
        }, ensure_ascii=False)) from exc
    finally:
        for tmp in staged_temps:
            tmp.unlink(missing_ok=True)
        if backup_dir is not None and not preserve_backup:
            shutil.rmtree(backup_dir, ignore_errors=True)
        lock.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", nargs="?", type=Path)
    parser.add_argument("--config-dir", required=True, type=Path)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--confirm-endpoint", action="store_true")
    parser.add_argument("--confirm-data-compatibility", action="store_true")
    parser.add_argument("--secrets-dir", type=Path, default=None)
    parser.add_argument("--env-file", type=Path, default=None)
    parser.add_argument("--secrets-stdin-json", action="store_true")
    parser.add_argument("--audit-data-dir", type=Path, default=None)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--initialize-history", action="store_true")
    action.add_argument("--confirm-effective", action="store_true")
    args = parser.parse_args()
    try:
        if args.initialize_history or args.confirm_effective:
            if args.candidate is not None:
                parser.error("History maintenance does not accept a candidate")
            output = maintain_history(
                "confirm" if args.confirm_effective else "initialize", config_dir=args.config_dir,
                profile=args.profile, secrets_dir=args.secrets_dir, env_file=args.env_file, data_dir=args.audit_data_dir,
            )
        elif args.candidate is None:
            parser.error("A candidate is required to apply settings")
        else:
            output = apply_candidate(
                candidate_path=args.candidate,
                config_dir=args.config_dir,
                profile=args.profile,
                confirm_endpoint=args.confirm_endpoint,
                confirm_data_compatibility=args.confirm_data_compatibility,
                secrets_dir=args.secrets_dir,
                env_file=args.env_file,
                secrets_stdin_json=args.secrets_stdin_json,
                audit_data_dir=args.audit_data_dir,
            )
        print(json.dumps(output, ensure_ascii=False))
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
