"""Atomic, non-sensitive persistence for current-config connection probe results.

Design invariants:
- Stores ONLY current-effective-configuration probe results (NEVER draft probes).
- Persists to a fixed path inside existing DATA_DIR (`<DATA_DIR>/state/connection_probes.json`).
- Bounded target map (max 32 targets, max 128 KiB); atomic write via 0o600 temp file + fsync + os.replace.
- Computes per-target non-sensitive `config_fingerprint` from effective target parameters and
  target secret metadata (configured flag, source kind/name, file mtime_ns, and apply generation
  counter) — ZERO plaintext secrets, ZERO reversible encodings, ZERO password hashes.
- Changing one service's config or secret invalidates ONLY that target (`probe_state="retest_required"`).
- Recovers gracefully to empty state if the file is missing or corrupted.
"""
from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
import tempfile
import threading
from typing import Any, Iterable

from app.core.config_schema import sanitize_url
from app.services import credential_management as creds

logger = logging.getLogger(__name__)

_STORE_SCHEMA_VERSION = 1
_MAX_TARGETS = 32
_MAX_FILE_BYTES = 128 * 1024
_FILE_LOCK = threading.Lock()
# In-memory fallback keyed by resolved DATA_DIR string (or "" if unavailable) when DATA_DIR is read-only.
_MEMORY_PROBES: dict[str, dict[str, dict[str, Any]]] = {}
_MEMORY_GENERATIONS: dict[str, dict[str, int]] = {}


def _state_file(data_dir: Path | str | None) -> Path | None:
    if not data_dir:
        return None
    return Path(data_dir) / "state" / "connection_probes.json"


def _dir_key(data_dir: Path | str | None) -> str:
    if not data_dir:
        return ""
    try:
        return str(Path(data_dir).resolve())
    except OSError:
        return str(data_dir)


def _read_store_unlocked(data_dir: Path | str | None) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
    dkey = _dir_key(data_dir)
    path = _state_file(data_dir)
    probes: dict[str, dict[str, Any]] = {}
    generations: dict[str, int] = {}

    if path is not None and path.exists():
        try:
            if path.is_symlink() or not path.is_file():
                logger.warning("Ignoring non-regular connection probe state file")
            elif path.stat().st_size > _MAX_FILE_BYTES:
                logger.warning("Ignoring oversized connection probe state file")
            else:
                parsed = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(parsed, dict) and parsed.get("schema_version") == _STORE_SCHEMA_VERSION:
                    raw_probes = parsed.get("probes")
                    if isinstance(raw_probes, dict):
                        for target, row in list(raw_probes.items())[:_MAX_TARGETS]:
                            if isinstance(target, str) and isinstance(row, dict):
                                probes[target] = dict(row)
                    raw_gens = parsed.get("secret_generations")
                    if isinstance(raw_gens, dict):
                        for lname, gen in raw_gens.items():
                            if isinstance(lname, str) and isinstance(gen, int) and gen >= 0:
                                generations[lname] = gen
                else:
                    logger.warning("Resetting incompatible connection probe state schema")
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            logger.warning("Recovering from corrupted connection probe state (%s)", type(exc).__name__)

    # Merge any in-memory entries (e.g. when DATA_DIR is read-only in tests)
    for target, row in _MEMORY_PROBES.get(dkey, {}).items():
        if target not in probes:
            probes[target] = dict(row)
        else:
            mem_ts = str(row.get("checked_at") or "")
            disk_ts = str(probes[target].get("checked_at") or "")
            if mem_ts > disk_ts:
                probes[target] = dict(row)
    for lname, gen in _MEMORY_GENERATIONS.get(dkey, {}).items():
        if gen > generations.get(lname, 0):
            generations[lname] = gen
    return probes, generations


def _write_store_unlocked(
    data_dir: Path | str | None,
    probes: dict[str, dict[str, Any]],
    generations: dict[str, int],
) -> bool:
    dkey = _dir_key(data_dir)
    trimmed_probes = dict(list(probes.items())[:_MAX_TARGETS])
    _MEMORY_PROBES[dkey] = {k: dict(v) for k, v in trimmed_probes.items()}
    _MEMORY_GENERATIONS[dkey] = dict(generations)

    path = _state_file(data_dir)
    if path is None:
        return False
    payload = {
        "schema_version": _STORE_SCHEMA_VERSION,
        "probes": trimmed_probes,
        "secret_generations": generations,
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    if len(raw.encode("utf-8")) > _MAX_FILE_BYTES:
        logger.warning("Connection probe state exceeded max size; skipping disk write")
        return False

    tmp: Path | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.is_symlink():
            logger.warning("Refusing to overwrite symlinked connection probe state file")
            return False
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=path.parent, prefix=".probes-", delete=False
        ) as stream:
            tmp = Path(stream.name)
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            tmp.chmod(0o600)
        except OSError:
            pass
        os.replace(tmp, path)
        return True
    except OSError as exc:
        logger.warning("Unable to persist connection probe state to disk (%s); using process memory", type(exc).__name__)
        if tmp is not None:
            tmp.unlink(missing_ok=True)
        return False


def bump_secret_generations(data_dir: Path | str | None, logical_names: Iterable[str]) -> None:
    """Increment non-sensitive generation counters after host-controlled secret rotation.

    Contains ZERO secret bits; ensures persisted probes for rotated secrets are
    immediately marked `retest_required` even when secrets come from `--env-file`.
    """
    names = [str(n) for n in logical_names if n]
    if not names or not data_dir:
        return
    with _FILE_LOCK:
        probes, generations = _read_store_unlocked(data_dir)
        for name in names:
            generations[name] = int(generations.get(name, 0)) + 1
        _write_store_unlocked(data_dir, probes, generations)


def _secret_meta_for_names(
    bundle,
    logical_names: Iterable[str],
    *,
    generations: dict[str, int],
    secrets_dir: Path | None = None,
) -> list[dict[str, Any]]:
    if secrets_dir is None:
        raw_dir = os.environ.get("CDP_SECRETS_DIR", "").strip()
        secrets_dir = Path(raw_dir) if raw_dir else None

    statuses = getattr(bundle, "secret_statuses", {}) or {}
    specs = {spec.logical_name: spec for spec in creds.describe_credentials(bundle)}
    out: list[dict[str, Any]] = []
    for lname in sorted(set(logical_names)):
        st = statuses.get(lname)
        spec = specs.get(lname)
        configured = bool(st.configured) if st is not None else (bool(spec.configured) if spec else False)
        source_kind = str(st.source_kind) if st is not None else (str(spec.source_kind) if spec else "unset")
        source_name = str(st.source_name) if st is not None else (str(spec.source_name) if spec else "")
        mtime_ns = ""
        if source_kind == "secrets_dir" and secrets_dir is not None and source_name:
            path = secrets_dir / source_name
            if path.is_file():
                try:
                    st_stat = path.stat()
                    mtime_ns = f"{st_stat.st_mtime_ns}:{st_stat.st_ino}"
                except OSError:
                    mtime_ns = "err"
        elif source_kind == "file" and source_name:
            file_raw = os.environ.get(source_name, "").strip()
            if file_raw:
                path = Path(file_raw)
                if path.is_file():
                    try:
                        st_stat = path.stat()
                        mtime_ns = f"{st_stat.st_mtime_ns}:{st_stat.st_ino}"
                    except OSError:
                        mtime_ns = "err"
        out.append({
            "logical_name": lname,
            "configured": configured,
            "source_kind": source_kind,
            "source_name": source_name,
            "mtime_ns": mtime_ns,
            "generation": int(generations.get(lname, 0)),
        })
    return out


def target_config_fingerprint(
    bundle,
    target: str,
    *,
    data_dir: Path | str | None = None,
    generations: dict[str, int] | None = None,
    secrets_dir: Path | None = None,
) -> str:
    """Compute a strictly non-sensitive per-target connection fingerprint.

    Only parameters that affect actual connectivity for `target` are included so
    changes to unrelated services never invalidate other targets' probe records.
    """
    if generations is None:
        d = data_dir if data_dir is not None else getattr(bundle.settings, "DATA_DIR", None)
        with _FILE_LOCK:
            _, generations = _read_store_unlocked(d)

    s = bundle.settings
    db = bundle.database_settings
    v4 = getattr(bundle, "v4_config", None)
    payload: dict[str, Any] = {"target": target}

    if target == "database":
        payload["conn"] = {
            "host": db.DATABASE_HOST,
            "port": int(db.DATABASE_PORT),
            "name": db.DATABASE_NAME,
            "user": db.DATABASE_USER,
            "ssl_mode": db.DATABASE_SSL_MODE,
            "connect_timeout_seconds": int(db.DATABASE_CONNECT_TIMEOUT_SECONDS),
        }
        payload["secrets"] = _secret_meta_for_names(
            bundle, ("infrastructure.database.password",), generations=generations, secrets_dir=secrets_dir
        )
    elif target == "minio":
        payload["conn"] = {
            "endpoint": s.MINIO_ENDPOINT,
            "secure": bool(s.MINIO_SECURE),
            "bucket": s.MINIO_BUCKET,
            "originals_bucket": s.MINIO_ORIGINALS_BUCKET,
            "artifacts_bucket": s.MINIO_ARTIFACTS_BUCKET,
        }
        payload["secrets"] = _secret_meta_for_names(
            bundle,
            ("infrastructure.minio.access_key", "infrastructure.minio.secret_key"),
            generations=generations,
            secrets_dir=secrets_dir,
        )
    elif target == "milvus":
        trusted = sorted({h.lower() for h in (bundle.trusted_http_hosts or ())})
        if v4 is not None:
            trusted = sorted(set(trusted) | {h.lower() for h in v4.infrastructure.milvus.trusted_http_hosts})
        payload["conn"] = {
            "uri": sanitize_url(s.CDP_MILVUS_URI),
            "timeout_seconds": float(s.CDP_MILVUS_TIMEOUT_SECONDS),
            "trusted_http_hosts": trusted,
        }
        payload["secrets"] = _secret_meta_for_names(
            bundle, ("infrastructure.milvus.token",), generations=generations, secrets_dir=secrets_dir
        )
    elif target == "mineru":
        payload["conn"] = {
            "api_base_url": sanitize_url(s.MINERU_API_BASE_URL),
            "connect_timeout": float(s.MINERU_HTTP_CONNECT_TIMEOUT_SECONDS),
            "read_timeout": float(s.MINERU_HTTP_READ_TIMEOUT_SECONDS),
        }
        payload["secrets"] = []
    else:
        parts = target.split(".")
        pid = parts[1] if len(parts) >= 2 and parts[0] == "provider" else ""
        is_retrieval = len(parts) == 3 and parts[2] == "retrieval"
        entries = getattr(s, "_provider_entries", {}) or {}
        entry = entries.get(pid)
        if entry is not None:
            if is_retrieval:
                ret_url = entry.retrieval_override.base_url if entry.retrieval_override else ""
                payload["conn"] = {
                    "kind": entry.kind,
                    "enabled": bool(entry.enabled),
                    "adapter": entry.adapter,
                    "base_url": sanitize_url(ret_url or entry.base_url),
                    "timeout_seconds": float(entry.timeout.embedding_seconds),
                }
                sec_names = (
                    f"providers.{pid}.retrieval_override.auth",
                    f"providers.{pid}.embedding_auth",
                    f"providers.{pid}.auth",
                )
            else:
                payload["conn"] = {
                    "kind": entry.kind,
                    "enabled": bool(entry.enabled),
                    "adapter": entry.adapter,
                    "base_url": sanitize_url(entry.base_url),
                    "timeout_seconds": float(entry.timeout.chat_seconds),
                }
                sec_names = (f"providers.{pid}.auth",)
            payload["secrets"] = _secret_meta_for_names(
                bundle, sec_names, generations=generations, secrets_dir=secrets_dir
            )
        else:
            payload["conn"] = {"unknown_provider": pid}
            payload["secrets"] = []

    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return sha256(raw.encode("utf-8")).hexdigest()


def _sanitize_details(details: Any) -> dict[str, Any] | None:
    if not isinstance(details, dict):
        return None
    out: dict[str, Any] = {}
    for k, v in details.items():
        lk = str(k).lower()
        if any(bad in lk for bad in ("password", "secret", "token", "api_key", "dsn", "authorization")):
            continue
        if isinstance(v, (str, int, float, bool)) or v is None:
            out[str(k)] = v
        elif isinstance(v, list):
            out[str(k)] = [item for item in v if isinstance(item, (str, int, float, bool))][:32]
        elif isinstance(v, dict):
            out[str(k)] = {
                str(sk): sv for sk, sv in v.items() if isinstance(sv, (str, int, float, bool)) or sv is None
            }
    return out


def save_probe_result(bundle, target: str, result: dict[str, Any]) -> dict[str, Any]:
    """Persist one current-effective-config probe result atomically (NEVER call for drafts)."""
    if result.get("mode") == "draft" or result.get("draft") is True:
        raise ValueError("Refusing to persist draft connection probe result")

    data_dir = getattr(bundle.settings, "DATA_DIR", None)
    checked_at = result.get("checked_at")
    if isinstance(checked_at, datetime):
        checked_at_iso = checked_at.astimezone(timezone.utc).isoformat()
    else:
        checked_at_iso = str(checked_at or datetime.now(timezone.utc).isoformat())

    with _FILE_LOCK:
        probes, generations = _read_store_unlocked(data_dir)
        fp = target_config_fingerprint(bundle, target, data_dir=data_dir, generations=generations)
        record: dict[str, Any] = {
            "target": str(target),
            "service_type": str(result.get("service_type") or ""),
            "status": str(result.get("status") or "failed"),
            "checked_at": checked_at_iso,
            "latency_ms": result.get("latency_ms"),
            "error": str(result["error"]) if result.get("error") else None,
            "error_message": str(result["error_message"]) if result.get("error_message") else None,
            "details": _sanitize_details(result.get("details")),
            "config_fingerprint": fp,
        }
        probes[target] = record
        _write_store_unlocked(data_dir, probes, generations)

    return _evaluate_record(record, fp)


def _evaluate_record(record: dict[str, Any], current_fp: str) -> dict[str, Any]:
    stored_fp = str(record.get("config_fingerprint") or "")
    valid_for_current = bool(stored_fp) and stored_fp == current_fp
    status = str(record.get("status") or "failed")
    if not valid_for_current:
        probe_state = "retest_required"
    elif status == "ok":
        probe_state = "last_ok"
    else:
        probe_state = "last_failed"

    out: dict[str, Any] = {
        "target": record.get("target"),
        "service_type": record.get("service_type"),
        "mode": "current",
        "draft": False,
        "status": status,
        "probe_state": probe_state,
        "valid_for_current": valid_for_current,
        "stale_reason": None if valid_for_current else "config_changed",
        "config_version": stored_fp[:12] if stored_fp else "",
        "checked_at": record.get("checked_at"),
        "latency_ms": record.get("latency_ms"),
    }
    if record.get("details") is not None:
        out["details"] = record["details"]
    if record.get("error"):
        out["error"] = record["error"]
    if record.get("error_message"):
        out["error_message"] = record["error_message"]
    return out


def load_evaluated_probes(
    bundle,
    *,
    targets: Iterable[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Read persisted probe records and evaluate validity against the current running bundle."""
    data_dir = getattr(bundle.settings, "DATA_DIR", None)
    target_filter = set(targets) if targets is not None else None
    with _FILE_LOCK:
        probes, generations = _read_store_unlocked(data_dir)
    evaluated: dict[str, dict[str, Any]] = {}
    for target, record in sorted(probes.items()):
        if target_filter is not None and target not in target_filter:
            continue
        current_fp = target_config_fingerprint(bundle, target, data_dir=data_dir, generations=generations)
        evaluated[target] = _evaluate_record(record, current_fp)
    return evaluated


def clear_memory_cache() -> None:
    """Test helper to simulate a fresh API process restart without touching disk."""
    with _FILE_LOCK:
        _MEMORY_PROBES.clear()
        _MEMORY_GENERATIONS.clear()
