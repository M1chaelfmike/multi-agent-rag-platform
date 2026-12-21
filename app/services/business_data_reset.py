"""Controlled, plan-bound, resumable business data reset across PostgreSQL, MinIO, Milvus, and DATA_DIR.

Preserves system configuration, model registry, identities, verification/audit history,
global default models, Workflow profiles, config history, secrets, and all non-CDP shared resources.
Default mode is strictly read-only dry-run.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any
from urllib.error import URLError
from urllib.request import urlopen

from minio.error import S3Error
from sqlalchemy import text

from app.core.config_loader import LoadedConfigBundle, load_config
from app.core.config_summary import build_config_summary
from app.db.session import DatabaseManager
from app.services.legacy_artifact_storage import artifacts_bucket_for
from app.services.original_pdf_storage import make_minio_client, originals_bucket_for
from app.services.p5_vector_index import get_milvus
from app.services.worker_runtime_status import load_worker_instances

# Distinct PostgreSQL advisory lock keys:
# - WORKER_GPU_LOCK_KEY matches scripts/p3_run_worker.py (read-only check to ensure worker is stopped).
# - RESET_ADVISORY_LOCK_KEY guards against concurrent reset runs.
WORKER_GPU_LOCK_KEY = 420942100321
RESET_ADVISORY_LOCK_KEY = 420942109901

# Strict schema allowlists for known CDP revisions.
# Any table outside PRESERVED_TABLES | BUSINESS_DELETE_ORDER causes fail-closed refusal.
PRESERVED_TABLES: frozenset[str] = frozenset({
    "alembic_version",
    "model_identities",
    "model_registry",
    "model_registry_events",
    "model_registry_archive",
    "model_calls",
    "system_default_models",
    "system_default_model_events",
    "agent_node_model_profiles",
    "agent_node_model_profile_events",
    "worker_config_status",
    "dynamic_configuration",
    "dynamic_credentials",
    "dynamic_config_keys",
    "dynamic_config_events",
})

# Exact leaf-to-root foreign-key deletion order (NO TRUNCATE CASCADE, NO DROP).
BUSINESS_DELETE_ORDER: tuple[str, ...] = (
    "auto_index_requests",
    "vector_index_model_configs",
    "knowledge_base_vector_indexes",
    "vector_index_jobs",
    "knowledge_base_embedding_rebuilds",
    "knowledge_base_embedding_configs",
    "knowledge_base_reranker_bindings",
    "knowledge_base_documents",
    "chunk_keyword_data",
    "document_chunks",
    "chunk_builds",
    "document_artifacts",
    "processing_run_model_configs",
    "processing_stage_runs",
    "processing_runs",
    "batch_documents",
    "upload_batches",
    "documents",
    "source_files",
    "knowledge_bases",
)

# Strict DATA_DIR business subdirectory allowlist.
# Preserves DATA_DIR itself, <DATA_DIR>/state/ (API/Worker status, connection probes),
# <DATA_DIR>/experiments/, <DATA_DIR>/reset-plans/, config, secrets, and weights.
BUSINESS_DATA_SUBDIRS: tuple[str, ...] = (
    "uploads",
    "mineru",
    "outputs",
    "tasks",
    "vlm_checkpoints",
)

# Strict CDP Milvus collection naming contract (matches app/services/storage_audit.py).
CDP_MILVUS_COLLECTION_RE = re.compile(r"^cdp_(?:v4_s4|v5|vectors)_d[0-9]+_[a-f0-9]+$")

# Strict owned prefixes inside CDP-configured MinIO buckets.
CDP_BUCKET_PREFIXES = {
    "originals": ("sources/",),
    "artifacts": ("live-instances/", "legacy-instances/"),
    "assets": ("documents/",),
}

CONFIRM_PHRASE_PREFIX = "RESET BUSINESS DATA "


class ResetGuardError(RuntimeError):
    """Structured fail-closed guard refusal."""

    def __init__(self, code: str, message: str, *, details: dict[str, Any] | None = None):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.details = details or {}


@dataclass
class BackupCheck:
    verified: bool
    pg_dump_path: str
    pg_dump_size_bytes: int
    pg_dump_sha256: str
    manifest_path: str | None = None
    notes: dict[str, Any] | None = None


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canonical_hash(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return sha256(raw.encode("utf-8")).hexdigest()


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        tmp_path.replace(path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _sha256_file(path: Path) -> tuple[int, str]:
    digest = sha256()
    total = 0
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            total += len(chunk)
            digest.update(chunk)
    return total, digest.hexdigest()


def expected_env_confirm(identity: dict[str, Any]) -> str:
    return f"{identity['database_name']}@{identity['database_host']}:{identity['database_port']}"


def expected_confirm_phrase(plan_id: str) -> str:
    return f"{CONFIRM_PHRASE_PREFIX}{plan_id[:12]}"


def verify_backup_evidence(
    *,
    backup_manifest: Path | None = None,
    backup_file: Path | None = None,
    backup_sha256: str | None = None,
) -> BackupCheck:
    """Verify backup file existence, non-emptiness, and SHA-256 integrity."""
    notes: dict[str, Any] = {}
    manifest_str: str | None = None
    if backup_manifest is not None:
        if not backup_manifest.is_file():
            raise ResetGuardError("BACKUP_MANIFEST_MISSING", f"Backup manifest not found: {backup_manifest}")
        try:
            manifest = json.loads(backup_manifest.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ResetGuardError("BACKUP_MANIFEST_INVALID", f"Cannot parse backup manifest: {exc}") from None
        if not isinstance(manifest, dict):
            raise ResetGuardError("BACKUP_MANIFEST_INVALID", "Backup manifest must be a JSON object")
        dump_ref = manifest.get("pg_dump_file")
        expected_hash = manifest.get("pg_dump_sha256")
        if not isinstance(dump_ref, str) or not dump_ref.strip():
            raise ResetGuardError("BACKUP_MANIFEST_INVALID", "Backup manifest missing pg_dump_file")
        if not isinstance(expected_hash, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected_hash.strip()):
            raise ResetGuardError("BACKUP_MANIFEST_INVALID", "Backup manifest missing valid 64-hex pg_dump_sha256")
        candidate = Path(dump_ref)
        if not candidate.is_absolute():
            candidate = (backup_manifest.parent / candidate).resolve()
        backup_file = candidate
        backup_sha256 = expected_hash.strip().lower()
        manifest_str = str(backup_manifest.resolve())
        notes = {
            k: manifest.get(k)
            for k in ("created_at", "alembic_version", "minio_backup_ref", "milvus_backup_ref", "data_backup_ref")
            if k in manifest
        }
    else:
        if backup_file is None or not backup_sha256:
            raise ResetGuardError(
                "BACKUP_NOT_VERIFIED",
                "Execution requires either --backup-manifest <json> or both --backup-file <path> and --backup-sha256 <hex>",
            )
        backup_sha256 = backup_sha256.strip().lower()
        if not re.fullmatch(r"[0-9a-f]{64}", backup_sha256):
            raise ResetGuardError("BACKUP_SHA256_INVALID", "Backup SHA-256 must be a 64-character lowercase hex string")

    if not backup_file.is_file():
        raise ResetGuardError("BACKUP_FILE_MISSING", f"Backup file does not exist: {backup_file}")
    size_bytes, actual_hash = _sha256_file(backup_file)
    if size_bytes <= 0:
        raise ResetGuardError("BACKUP_FILE_EMPTY", f"Backup file is empty: {backup_file}")
    if actual_hash != backup_sha256:
        raise ResetGuardError(
            "BACKUP_CHECKSUM_MISMATCH",
            "Backup file SHA-256 does not match declared checksum",
            details={"expected": backup_sha256, "actual": actual_hash},
        )
    return BackupCheck(
        verified=True,
        pg_dump_path=str(backup_file.resolve()),
        pg_dump_size_bytes=size_bytes,
        pg_dump_sha256=actual_hash,
        manifest_path=manifest_str,
        notes=notes,
    )


def _check_api_stopped(url: str) -> None:
    try:
        with urlopen(url, timeout=2.5) as resp:
            if 200 <= resp.status < 500:
                raise ResetGuardError(
                    "API_STILL_RUNNING",
                    f"API endpoint {url} responded with HTTP {resp.status}; stop/freeze business API before reset",
                )
    except ResetGuardError:
        raise
    except (URLError, OSError):
        # Unreachable = API stopped (expected during maintenance window).
        return


def _shared_digest(bundle: LoadedConfigBundle) -> str:
    return str(build_config_summary(bundle)["shared_config_digest"])


def _build_environment_identity(bundle: LoadedConfigBundle, db_identity: dict[str, Any], alembic_version: str) -> dict[str, Any]:
    from app.services.infrastructure_clients import active_infrastructure

    s = bundle.settings
    db_s = bundle.database_settings
    current = active_infrastructure.get()
    return {
        "config_mode": bundle.mode,
        "profile": bundle.profile,
        "shared_config_digest": _shared_digest(bundle),
        "database_host": db_s.DATABASE_HOST,
        "database_port": db_s.DATABASE_PORT,
        "database_name": db_identity["db"],
        "database_user": db_identity["role"],
        "alembic_version": alembic_version,
        "minio_endpoint": s.MINIO_ENDPOINT,
        "minio_secure": bool(s.MINIO_SECURE),
        "minio_buckets": {
            "originals": originals_bucket_for(s),
            "artifacts": artifacts_bucket_for(s),
            "assets": s.MINIO_BUCKET,
        },
        "milvus_uri": s.CDP_MILVUS_URI,
        **({"milvus_database": current.services["milvus"][0].settings.database,
            "infrastructure_revisions": {name: pair[0].reference.revision for name, pair in sorted(current.services.items())}}
           if current else {}),
        "data_dir": str(Path(s.DATA_DIR).resolve()),
        "redis": "not_used_by_cdp",
    }


async def _inspect_postgres(conn) -> dict[str, Any]:
    db_identity = dict(
        (await conn.execute(text("SELECT current_database() AS db, current_user AS role"))).mappings().one()
    )
    alembic_version = (await conn.execute(text("SELECT version_num FROM alembic_version"))).scalar_one()
    public_tables = [
        r[0]
        for r in (
            await conn.execute(
                text("SELECT tablename FROM pg_tables WHERE schemaname='public' ORDER BY tablename")
            )
        ).all()
    ]
    public_set = set(public_tables)
    known = PRESERVED_TABLES | set(BUSINESS_DELETE_ORDER)
    unknown_tables = sorted(public_set - known)
    present_business = [t for t in BUSINESS_DELETE_ORDER if t in public_set]
    present_preserved = sorted(t for t in PRESERVED_TABLES if t in public_set)

    business_counts = {}
    for table in present_business:
        business_counts[table] = int((await conn.execute(text(f'SELECT count(*) FROM "{table}"'))).scalar_one())

    preserved_counts = {}
    preserved_digests = {}
    for table in present_preserved:
        preserved_counts[table] = int((await conn.execute(text(f'SELECT count(*) FROM "{table}"'))).scalar_one())
        digest = (
            await conn.execute(
                text(
                    f"""SELECT encode(sha256(convert_to(coalesce(string_agg(CAST(row_to_json(t) AS text), E'\\n'
                        ORDER BY CAST(row_to_json(t) AS text) COLLATE "C"), ''), 'UTF8')), 'hex')
                        FROM "{table}" t"""
                )
            )
        ).scalar_one()
        preserved_digests[table] = digest

    # Active task + unexpired lease checks.
    active_tasks = {
        "processing_runs": int(
            (await conn.execute(text("SELECT count(*) FROM processing_runs WHERE status IN ('queued','running')"))).scalar_one()
        ),
        "processing_runs_active_leases": int(
            (await conn.execute(text("SELECT count(*) FROM processing_runs WHERE lease_expires_at IS NOT NULL AND lease_expires_at > now()"))).scalar_one()
        ),
        "vector_index_jobs": int(
            (await conn.execute(text("SELECT count(*) FROM vector_index_jobs WHERE status IN ('queued','running')"))).scalar_one()
        ),
        "embedding_rebuilds": int(
            (await conn.execute(text("SELECT count(*) FROM knowledge_base_embedding_rebuilds WHERE status IN ('queued','running')"))).scalar_one()
        ),
        "auto_index_requests": int(
            (await conn.execute(text("SELECT count(*) FROM auto_index_requests WHERE status IN ('pending','waiting','linked')"))).scalar_one()
        ),
    }

    # Worker advisory lock check (matches scripts/p3_run_worker.py GPU_LOCK_KEY).
    worker_lock_held = bool(
        (
            await conn.execute(
                text(
                    """SELECT count(*) > 0 FROM pg_locks
                       WHERE locktype = 'advisory' AND granted AND objsubid = 1
                         AND ((classid::bigint << 32) | objid::bigint) = :key"""
                ),
                {"key": WORKER_GPU_LOCK_KEY},
            )
        ).scalar_one()
    )

    # Exact MinIO object references in PostgreSQL.
    minio_refs_rows = (
        await conn.execute(
            text(
                """SELECT DISTINCT bucket, object_key FROM (
                       SELECT bucket, object_key FROM source_files WHERE bucket IS NOT NULL AND object_key IS NOT NULL
                       UNION ALL
                       SELECT bucket, object_key FROM document_artifacts WHERE bucket IS NOT NULL AND object_key IS NOT NULL
                   ) refs ORDER BY bucket, object_key"""
            )
        )
    ).mappings().all()
    minio_refs = [{"bucket": r["bucket"], "object_key": r["object_key"]} for r in minio_refs_rows]

    # Exact Milvus collection references in PostgreSQL.
    milvus_ref_rows = (
        await conn.execute(
            text("SELECT DISTINCT collection_name FROM knowledge_base_vector_indexes ORDER BY collection_name")
        )
    ).all()
    milvus_refs = [r[0] for r in milvus_ref_rows]

    return {
        "db_identity": db_identity,
        "alembic_version": alembic_version,
        "unknown_tables": unknown_tables,
        "business_tables_order": present_business,
        "business_counts": business_counts,
        "preserved_tables": present_preserved,
        "preserved_counts": preserved_counts,
        "preserved_digests": preserved_digests,
        "active_tasks": active_tasks,
        "worker_lock_held": worker_lock_held,
        "minio_refs": minio_refs,
        "milvus_refs": milvus_refs,
    }


def _inspect_minio(settings, pg_minio_refs: list[dict[str, str]], *, minio_client=None) -> dict[str, Any]:
    client = minio_client or make_minio_client(settings)
    bucket_roles = {
        originals_bucket_for(settings): "originals",
        artifacts_bucket_for(settings): "artifacts",
        settings.MINIO_BUCKET: "assets",
    }
    configured_buckets = sorted(bucket_roles.keys())
    from app.services.infrastructure_clients import active_infrastructure

    all_buckets = (sorted(bucket for bucket in configured_buckets if client.bucket_exists(bucket))
                   if active_infrastructure.get() is not None else sorted(b.name for b in client.list_buckets()))
    preserved_buckets = [b for b in all_buckets if b not in bucket_roles]

    ref_set = {(r["bucket"], r["object_key"]) for r in pg_minio_refs}
    ambiguous_refs = [r for r in pg_minio_refs if r["bucket"] not in bucket_roles]

    planned_objects: list[dict[str, str]] = []
    ambiguous_objects: list[dict[str, str]] = []
    bucket_summaries: dict[str, dict[str, int]] = {}

    for bucket in configured_buckets:
        if bucket not in all_buckets:
            bucket_summaries[bucket] = {"total": 0, "referenced": 0, "cdp_prefix_orphan": 0, "ambiguous": 0}
            continue
        role = bucket_roles[bucket]
        allowed_prefixes = CDP_BUCKET_PREFIXES[role]
        # If multiple CDP roles happen to share the same bucket name, union their prefixes.
        for bname, brole in (
            (originals_bucket_for(settings), "originals"),
            (artifacts_bucket_for(settings), "artifacts"),
            (settings.MINIO_BUCKET, "assets"),
        ):
            if bname == bucket:
                allowed_prefixes = tuple(dict.fromkeys((*allowed_prefixes, *CDP_BUCKET_PREFIXES[brole])))

        counts = {"total": 0, "referenced": 0, "cdp_prefix_orphan": 0, "ambiguous": 0}
        for obj in client.list_objects(bucket, recursive=True):
            key = obj.object_name
            if key.endswith("/"):
                continue
            counts["total"] += 1
            if (bucket, key) in ref_set:
                counts["referenced"] += 1
                planned_objects.append({"bucket": bucket, "object_key": key, "reason": "pg_referenced"})
            elif any(key.startswith(prefix) for prefix in allowed_prefixes):
                counts["cdp_prefix_orphan"] += 1
                planned_objects.append({"bucket": bucket, "object_key": key, "reason": "cdp_prefix_orphan"})
            else:
                counts["ambiguous"] += 1
                ambiguous_objects.append({"bucket": bucket, "object_key": key, "reason": "unreferenced_unknown_prefix"})
        bucket_summaries[bucket] = counts

    planned_objects.sort(key=lambda item: (item["bucket"], item["object_key"]))
    ambiguous_objects.sort(key=lambda item: (item["bucket"], item["object_key"]))
    return {
        "configured_buckets": configured_buckets,
        "preserved_external_buckets": preserved_buckets,
        "bucket_summaries": bucket_summaries,
        "planned_objects": planned_objects,
        "ambiguous_objects": ambiguous_objects,
        "ambiguous_pg_refs": ambiguous_refs,
    }


def _inspect_milvus(settings, pg_milvus_refs: list[str], *, milvus_client=None) -> dict[str, Any]:
    client = milvus_client or get_milvus(settings.CDP_MILVUS_URI, settings.CDP_MILVUS_TOKEN.get_secret_value())
    close_after = milvus_client is None
    try:
        all_collections = sorted(client.list_collections(timeout=10))
        all_set = set(all_collections)
        ref_set = set(pg_milvus_refs)

        referenced_cdp: list[dict[str, Any]] = []
        orphan_cdp: list[dict[str, Any]] = []
        preserved_external: list[dict[str, Any]] = []
        ambiguous: list[dict[str, Any]] = []

        for name in all_collections:
            stats = client.get_collection_stats(name) or {}
            row_count = int(stats.get("row_count", 0) or 0)
            is_cdp_name = bool(CDP_MILVUS_COLLECTION_RE.fullmatch(name))
            if name in ref_set:
                if is_cdp_name:
                    referenced_cdp.append({"collection": name, "row_count": row_count, "reason": "pg_referenced"})
                else:
                    ambiguous.append({"collection": name, "row_count": row_count, "reason": "referenced_non_cdp_pattern"})
            elif is_cdp_name:
                orphan_cdp.append({"collection": name, "row_count": row_count, "reason": "cdp_orphan_collection"})
            else:
                preserved_external.append({"collection": name, "row_count": row_count})

        missing_referenced = sorted(name for name in ref_set if name not in all_set)
        planned_collections = sorted(
            [*referenced_cdp, *orphan_cdp],
            key=lambda item: item["collection"],
        )
        return {
            "planned_collections": planned_collections,
            "referenced_cdp_collections": referenced_cdp,
            "orphan_cdp_collections": orphan_cdp,
            "missing_referenced_collections": missing_referenced,
            "preserved_external_collections": preserved_external,
            "ambiguous_collections": ambiguous,
        }
    finally:
        if close_after:
            close = getattr(client, "close", None)
            if callable(close):
                close()


def _safe_subdir_target(data_root: Path, subdir_name: str) -> Path:
    if subdir_name not in BUSINESS_DATA_SUBDIRS:
        raise ResetGuardError("LOCAL_DIR_NOT_ALLOWLISTED", f"Directory {subdir_name!r} is not in business allowlist")
    candidate = data_root / subdir_name
    if candidate.is_symlink():
        raise ResetGuardError("LOCAL_DIR_SYMLINK_REJECTED", f"Target business directory must not be a symlink: {candidate}")
    resolved_root = data_root.resolve()
    resolved_target = candidate.resolve()
    if resolved_target == resolved_root or not resolved_target.is_relative_to(resolved_root):
        raise ResetGuardError("LOCAL_DIR_TRAVERSAL_REJECTED", f"Target escapes DATA_DIR: {candidate}")
    return resolved_target


def _inspect_local_data(data_dir: Path) -> dict[str, Any]:
    root = data_dir.resolve()
    existing_top = sorted(p.name for p in root.iterdir()) if root.exists() else []
    preserved_entries = [name for name in existing_top if name not in BUSINESS_DATA_SUBDIRS]
    targets: list[dict[str, Any]] = []
    symlink_errors: list[str] = []

    for subdir in BUSINESS_DATA_SUBDIRS:
        raw_path = root / subdir
        if raw_path.is_symlink():
            symlink_errors.append(str(raw_path))
            targets.append({"subdir": subdir, "path": str(raw_path), "exists": True, "files": 0, "dirs": 0, "symlinks": 1})
            continue
        target = _safe_subdir_target(root, subdir)
        if not target.exists():
            targets.append({"subdir": subdir, "path": str(target), "exists": False, "files": 0, "dirs": 0, "symlinks": 0})
            continue
        files = dirs = symlinks = 0
        for dirpath, dirnames, filenames in os.walk(target, followlinks=False):
            dp = Path(dirpath)
            for d in list(dirnames):
                child = dp / d
                if child.is_symlink():
                    symlinks += 1
                    dirnames.remove(d)
                else:
                    dirs += 1
            for f in filenames:
                child = dp / f
                if child.is_symlink():
                    symlinks += 1
                else:
                    files += 1
        targets.append({
            "subdir": subdir,
            "path": str(target),
            "exists": True,
            "files": files,
            "dirs": dirs,
            "symlinks": symlinks,
        })

    return {
        "data_dir": str(root),
        "target_subdirs": targets,
        "preserved_entries": preserved_entries,
        "symlink_errors": symlink_errors,
    }


def _check_active_workers(bundle: LoadedConfigBundle) -> list[dict[str, Any]]:
    data_dir = Path(bundle.settings.DATA_DIR)
    instances = load_worker_instances(data_dir, api_shared_digest=_shared_digest(bundle))
    return [
        {
            "worker_id": inst.get("worker_id"),
            "role": inst.get("role"),
            "activity": inst.get("activity"),
            "heartbeat_at": inst.get("heartbeat_at"),
        }
        for inst in instances
        if inst.get("fresh")
    ]


async def build_reset_plan(
    *,
    bundle: LoadedConfigBundle | None = None,
    db: DatabaseManager | None = None,
    minio_client=None,
    milvus_client=None,
) -> dict[str, Any]:
    """Read-only dry-run inspection producing a deterministic reset plan (ZERO mutations)."""
    bundle = bundle or load_config()
    owns_db = db is None
    db = db or DatabaseManager(bundle.database_settings)
    try:
        async with db.engine.connect() as conn:
            pg = await _inspect_postgres(conn)
    finally:
        if owns_db:
            await db.dispose()

    minio_info = _inspect_minio(bundle.settings, pg["minio_refs"], minio_client=minio_client)
    milvus_info = _inspect_milvus(bundle.settings, pg["milvus_refs"], milvus_client=milvus_client)
    local_info = _inspect_local_data(Path(bundle.settings.DATA_DIR))
    active_workers = _check_active_workers(bundle)
    identity = _build_environment_identity(bundle, pg["db_identity"], pg["alembic_version"])

    blocking_issues: list[dict[str, Any]] = []
    if pg["unknown_tables"]:
        blocking_issues.append({"code": "UNKNOWN_DATABASE_TABLES", "tables": pg["unknown_tables"]})
    if any(v > 0 for v in pg["active_tasks"].values()):
        blocking_issues.append({"code": "ACTIVE_TASKS_PRESENT", "counts": pg["active_tasks"]})
    if pg["worker_lock_held"]:
        blocking_issues.append({"code": "WORKER_LOCK_ACTIVE", "lock_key": WORKER_GPU_LOCK_KEY})
    if active_workers:
        blocking_issues.append({"code": "ACTIVE_WORKERS_DETECTED", "workers": active_workers})
    if minio_info["ambiguous_objects"] or minio_info["ambiguous_pg_refs"]:
        blocking_issues.append({
            "code": "AMBIGUOUS_MINIO_OBJECTS",
            "count": len(minio_info["ambiguous_objects"]) + len(minio_info["ambiguous_pg_refs"]),
            "sample": minio_info["ambiguous_objects"][:5],
        })
    if milvus_info["ambiguous_collections"]:
        blocking_issues.append({
            "code": "AMBIGUOUS_MILVUS_COLLECTIONS",
            "collections": milvus_info["ambiguous_collections"],
        })
    if local_info["symlink_errors"]:
        blocking_issues.append({
            "code": "LOCAL_DIR_SYMLINK_REJECTED",
            "paths": local_info["symlink_errors"],
        })

    plan_core = {
        "schema_version": 1,
        "identity": identity,
        "postgresql": {
            "business_tables_order": pg["business_tables_order"],
            "business_counts": pg["business_counts"],
            "preserved_tables": pg["preserved_tables"],
            "preserved_counts": pg["preserved_counts"],
            "preserved_digests": pg["preserved_digests"],
        },
        "minio": {
            "configured_buckets": minio_info["configured_buckets"],
            "preserved_external_buckets": minio_info["preserved_external_buckets"],
            "bucket_summaries": minio_info["bucket_summaries"],
            "planned_objects": minio_info["planned_objects"],
        },
        "milvus": {
            "planned_collections": milvus_info["planned_collections"],
            "missing_referenced_collections": milvus_info["missing_referenced_collections"],
            "preserved_external_collections": milvus_info["preserved_external_collections"],
        },
        "local_data": {
            "data_dir": local_info["data_dir"],
            "target_subdirs": local_info["target_subdirs"],
            "preserved_entries": local_info["preserved_entries"],
        },
        "redis": {"action": "none", "reason": "CDP does not store business data in Redis"},
    }
    plan_id = _canonical_hash(plan_core)

    return {
        "plan_id": plan_id,
        "generated_at": _utc_now(),
        "mode": "dry_run",
        "expected_env_confirm": expected_env_confirm(identity),
        "expected_confirm_phrase": expected_confirm_phrase(plan_id),
        "blocking_issues": blocking_issues,
        "active_tasks": pg["active_tasks"],
        "worker_lock_held": pg["worker_lock_held"],
        "active_workers": active_workers,
        **plan_core,
    }


def save_plan(plan: dict[str, Any], path: Path) -> Path:
    _atomic_write_json(path, plan)
    return path


def load_plan(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ResetGuardError("PLAN_FILE_MISSING", f"Reset plan file not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ResetGuardError("PLAN_FILE_INVALID", f"Cannot parse reset plan: {exc}") from None
    if not isinstance(data, dict) or not data.get("plan_id"):
        raise ResetGuardError("PLAN_FILE_INVALID", "Reset plan JSON missing plan_id")
    core = {
        key: data[key]
        for key in ("schema_version", "identity", "postgresql", "minio", "milvus", "local_data", "redis")
        if key in data
    }
    recomputed = _canonical_hash(core)
    if recomputed != data["plan_id"]:
        raise ResetGuardError(
            "PLAN_INTEGRITY_MISMATCH",
            "Reset plan file was modified after dry-run generation (plan_id mismatch)",
        )
    return data


def _empty_local_subdir(data_root: Path, subdir_name: str) -> dict[str, int]:
    target = _safe_subdir_target(data_root, subdir_name)
    if not target.exists():
        return {"removed_files": 0, "removed_dirs": 0, "removed_symlinks": 0}
    removed_files = removed_dirs = removed_symlinks = 0
    resolved_root = data_root.resolve()
    # Bottom-up walk with followlinks=False: never follow symlinks, unlink symlink itself only.
    for dirpath, dirnames, filenames in os.walk(target, topdown=False, followlinks=False):
        dp = Path(dirpath)
        if not dp.resolve().is_relative_to(resolved_root):
            raise ResetGuardError("LOCAL_DIR_TRAVERSAL_REJECTED", f"Refused path outside DATA_DIR: {dp}")
        for f in filenames:
            child = dp / f
            if child.is_symlink():
                child.unlink()
                removed_symlinks += 1
            else:
                child.unlink()
                removed_files += 1
        for d in dirnames:
            child = dp / d
            if child.is_symlink():
                child.unlink()
                removed_symlinks += 1
            else:
                child.rmdir()
                removed_dirs += 1
    return {
        "removed_files": removed_files,
        "removed_dirs": removed_dirs,
        "removed_symlinks": removed_symlinks,
    }


def _state_path_for(plan_path: Path) -> Path:
    return plan_path.with_name(plan_path.name + ".state.json")


async def execute_reset(
    *,
    plan_path: Path,
    plan_id: str,
    confirm_env: str,
    confirm_phrase: str,
    confirm_writes_frozen: bool,
    backup_manifest: Path | None = None,
    backup_file: Path | None = None,
    backup_sha256: str | None = None,
    check_api_stopped_url: str | None = None,
    resume: bool = False,
    bundle: LoadedConfigBundle | None = None,
    db: DatabaseManager | None = None,
    minio_client=None,
    milvus_client=None,
) -> dict[str, Any]:
    """Execute a verified dry-run reset plan with full precondition checks, locking, progress journal, and post-verification."""
    if not confirm_writes_frozen:
        raise ResetGuardError(
            "WRITES_FREEZE_NOT_CONFIRMED",
            "Operator must explicitly confirm API business writes are frozen (--confirm-writes-frozen)",
        )

    plan = load_plan(plan_path)
    if plan["plan_id"] != plan_id:
        raise ResetGuardError("PLAN_ID_MISMATCH", "Provided --plan-id does not match plan file")

    if confirm_phrase != expected_confirm_phrase(plan_id):
        raise ResetGuardError(
            "CONFIRMATION_PHRASE_MISMATCH",
            f"Confirmation phrase must exactly match: {expected_confirm_phrase(plan_id)!r}",
        )

    backup = verify_backup_evidence(
        backup_manifest=backup_manifest,
        backup_file=backup_file,
        backup_sha256=backup_sha256,
    )

    if check_api_stopped_url:
        _check_api_stopped(check_api_stopped_url)

    bundle = bundle or load_config()
    owns_db = db is None
    db = db or DatabaseManager(bundle.database_settings)

    state_path = _state_path_for(plan_path)
    prior_state: dict[str, Any] | None = None
    if state_path.is_file():
        prior_state = json.loads(state_path.read_text(encoding="utf-8"))
        if prior_state.get("plan_id") != plan_id:
            raise ResetGuardError("STATE_PLAN_MISMATCH", "Existing progress file belongs to a different plan_id")
        if prior_state.get("status") not in {"completed", "failed"} and not resume:
            raise ResetGuardError("PRIOR_RESET_INCOMPLETE", "A prior reset state exists; pass --resume to continue")

    # Acquire PostgreSQL session advisory lock for concurrency protection.
    try:
        async with db.engine.connect() as lock_conn:
            locked = bool(
                (
                    await lock_conn.execute(
                        text("SELECT pg_try_advisory_lock(:key)"),
                        {"key": RESET_ADVISORY_LOCK_KEY},
                    )
                ).scalar_one()
            )
            if not locked:
                raise ResetGuardError(
                    "RESET_ALREADY_IN_PROGRESS",
                    "Another business data reset holds the PostgreSQL advisory lock",
                )
            try:
                # Re-verify live environment identity & preconditions while holding lock.
                live_pg = await _inspect_postgres(lock_conn)
                live_identity = _build_environment_identity(bundle, live_pg["db_identity"], live_pg["alembic_version"])
                if expected_env_confirm(live_identity) != confirm_env:
                    raise ResetGuardError(
                        "ENV_CONFIRM_MISMATCH",
                        f"Environment mismatch: expected --confirm-env {expected_env_confirm(live_identity)!r}",
                    )

                for key in (
                    "database_host",
                    "database_port",
                    "database_name",
                    "database_user",
                    "alembic_version",
                    "minio_endpoint",
                    "milvus_uri",
                    "data_dir",
                    "shared_config_digest",
                ):
                    if plan["identity"].get(key) != live_identity.get(key):
                        raise ResetGuardError(
                            "PLAN_ENVIRONMENT_DRIFT",
                            f"Live environment differs from dry-run plan on field {key!r}",
                            details={"plan": plan["identity"].get(key), "live": live_identity.get(key)},
                        )

                if live_pg["unknown_tables"]:
                    raise ResetGuardError(
                        "UNKNOWN_DATABASE_TABLES",
                        f"Unknown public tables present: {live_pg['unknown_tables']}",
                    )
                if any(v > 0 for v in live_pg["active_tasks"].values()):
                    raise ResetGuardError(
                        "ACTIVE_TASKS_PRESENT",
                        "Refusing reset while queued/running tasks or active leases exist",
                        details=live_pg["active_tasks"],
                    )
                if live_pg["worker_lock_held"]:
                    raise ResetGuardError(
                        "WORKER_LOCK_ACTIVE",
                        "Refusing reset while Worker holds PostgreSQL GPU/claim advisory lock",
                    )
                active_workers = _check_active_workers(bundle)
                if active_workers:
                    raise ResetGuardError(
                        "ACTIVE_WORKERS_DETECTED",
                        "Refusing reset while active Worker heartbeats are present",
                        details={"workers": active_workers},
                    )
                if plan.get("blocking_issues"):
                    # Only block if plan itself captured unresolved structural/ambiguity issues.
                    non_transient = [
                        issue
                        for issue in plan["blocking_issues"]
                        if issue["code"] in {
                            "UNKNOWN_DATABASE_TABLES",
                            "AMBIGUOUS_MINIO_OBJECTS",
                            "AMBIGUOUS_MILVUS_COLLECTIONS",
                            "LOCAL_DIR_SYMLINK_REJECTED",
                        }
                    ]
                    if non_transient:
                        raise ResetGuardError(
                            non_transient[0]["code"],
                            "Dry-run plan contains unresolved ambiguous/unsafe resources",
                            details={"issues": non_transient},
                        )

                # Snapshot preserved digests BEFORE mutation (on first run; reuse on resume).
                preserved_before = (
                    prior_state["preserved_before"]
                    if prior_state and prior_state.get("preserved_before")
                    else {
                        "counts": live_pg["preserved_counts"],
                        "digests": live_pg["preserved_digests"],
                    }
                )
                stages = (
                    dict(prior_state["stages"])
                    if prior_state and isinstance(prior_state.get("stages"), dict)
                    else {
                        "postgresql": {"status": "pending"},
                        "milvus": {"status": "pending"},
                        "minio": {"status": "pending"},
                        "local_data": {"status": "pending"},
                        "verify": {"status": "pending"},
                    }
                )
                state: dict[str, Any] = {
                    "plan_id": plan_id,
                    "plan_path": str(plan_path.resolve()),
                    "started_at": prior_state["started_at"] if prior_state else _utc_now(),
                    "updated_at": _utc_now(),
                    "status": "running",
                    "identity": live_identity,
                    "backup": {
                        "pg_dump_path": backup.pg_dump_path,
                        "pg_dump_size_bytes": backup.pg_dump_size_bytes,
                        "pg_dump_sha256": backup.pg_dump_sha256,
                        "manifest_path": backup.manifest_path,
                    },
                    "preserved_before": preserved_before,
                    "stages": stages,
                }
                _atomic_write_json(state_path, state)

                def save_state() -> None:
                    state["updated_at"] = _utc_now()
                    _atomic_write_json(state_path, state)

                try:
                    # Stage 1: PostgreSQL atomic 20-table business deletion (leaf-to-root, NO TRUNCATE CASCADE).
                    if stages["postgresql"].get("status") != "completed":
                        deleted_rows: dict[str, int] = {}
                        async with db.engine.begin() as tx:
                            for table in plan["postgresql"]["business_tables_order"]:
                                if table not in BUSINESS_DELETE_ORDER:
                                    raise ResetGuardError("TABLE_NOT_ALLOWLISTED", f"Refused table {table!r}")
                                res = await tx.execute(text(f'DELETE FROM "{table}"'))
                                deleted_rows[table] = int(res.rowcount or 0)
                        stages["postgresql"] = {
                            "status": "completed",
                            "completed_at": _utc_now(),
                            "deleted_rows": deleted_rows,
                        }
                        save_state()

                    # Stage 2: Milvus planned CDP collections only (idempotent drop).
                    if stages["milvus"].get("status") != "completed":
                        milvus = milvus_client or get_milvus(
                            bundle.settings.CDP_MILVUS_URI,
                            bundle.settings.CDP_MILVUS_TOKEN.get_secret_value(),
                        )
                        close_m = milvus_client is None
                        dropped: list[str] = list(stages["milvus"].get("dropped", []))
                        already_absent: list[str] = list(stages["milvus"].get("already_absent", []))
                        try:
                            existing = set(milvus.list_collections(timeout=10))
                            for item in plan["milvus"]["planned_collections"]:
                                name = item["collection"]
                                if not CDP_MILVUS_COLLECTION_RE.fullmatch(name):
                                    raise ResetGuardError("MILVUS_COLLECTION_NOT_ALLOWLISTED", f"Refused collection {name!r}")
                                if name in dropped or name in already_absent:
                                    continue
                                if name not in existing:
                                    already_absent.append(name)
                                else:
                                    milvus.drop_collection(name)
                                    dropped.append(name)
                                stages["milvus"] = {
                                    "status": "running",
                                    "dropped": dropped,
                                    "already_absent": already_absent,
                                }
                                save_state()
                            stages["milvus"] = {
                                "status": "completed",
                                "completed_at": _utc_now(),
                                "dropped": dropped,
                                "already_absent": already_absent,
                            }
                            save_state()
                        except Exception as exc:
                            stages["milvus"] = {
                                "status": "failed",
                                "error": str(exc),
                                "dropped": dropped,
                                "already_absent": already_absent,
                            }
                            save_state()
                            raise
                        finally:
                            if close_m:
                                close_fn = getattr(milvus, "close", None)
                                if callable(close_fn):
                                    close_fn()

                    # Stage 3: MinIO planned CDP objects only (never remove_bucket, never external buckets).
                    if stages["minio"].get("status") != "completed":
                        mc = minio_client or make_minio_client(bundle.settings)
                        allowed_buckets = set(plan["minio"]["configured_buckets"])
                        done_set = set(tuple(x) for x in stages["minio"].get("deleted_keys", []))
                        deleted_count = int(stages["minio"].get("deleted_count", len(done_set)))
                        missing_count = int(stages["minio"].get("missing_count", 0))
                        try:
                            for obj in plan["minio"]["planned_objects"]:
                                bucket, key = obj["bucket"], obj["object_key"]
                                if bucket not in allowed_buckets:
                                    raise ResetGuardError("MINIO_BUCKET_NOT_ALLOWLISTED", f"Refused bucket {bucket!r}")
                                if (bucket, key) in done_set:
                                    continue
                                try:
                                    mc.remove_object(bucket, key)
                                    deleted_count += 1
                                except S3Error as exc:
                                    if exc.code in {"NoSuchKey", "NoSuchObject", "NoSuchBucket"}:
                                        missing_count += 1
                                    else:
                                        raise
                                done_set.add((bucket, key))
                            stages["minio"] = {
                                "status": "completed",
                                "completed_at": _utc_now(),
                                "deleted_count": deleted_count,
                                "missing_count": missing_count,
                            }
                            save_state()
                        except Exception as exc:
                            stages["minio"] = {
                                "status": "failed",
                                "error": str(exc),
                                "deleted_count": deleted_count,
                                "missing_count": missing_count,
                                "deleted_keys": sorted([b, k] for b, k in done_set),
                            }
                            save_state()
                            raise

                    # Stage 4: Local DATA_DIR allowlisted business subdirectories only.
                    if stages["local_data"].get("status") != "completed":
                        data_root = Path(bundle.settings.DATA_DIR).resolve()
                        subdir_results: dict[str, dict[str, int]] = {}
                        try:
                            for subdir in BUSINESS_DATA_SUBDIRS:
                                subdir_results[subdir] = _empty_local_subdir(data_root, subdir)
                            stages["local_data"] = {
                                "status": "completed",
                                "completed_at": _utc_now(),
                                "subdirs": subdir_results,
                            }
                            save_state()
                        except Exception as exc:
                            stages["local_data"] = {
                                "status": "failed",
                                "error": str(exc),
                                "subdirs": subdir_results,
                            }
                            save_state()
                            raise

                    # Stage 5: Cross-storage residual verification + preserved data integrity check.
                    post_pg = await _inspect_postgres(lock_conn)
                    residual_pg = {t: c for t, c in post_pg["business_counts"].items() if c != 0}
                    preserved_drift = {}
                    for table, old_digest in preserved_before["digests"].items():
                        new_digest = post_pg["preserved_digests"].get(table)
                        if new_digest != old_digest:
                            preserved_drift[table] = {"before": old_digest, "after": new_digest}

                    post_minio = _inspect_minio(bundle.settings, post_pg["minio_refs"], minio_client=minio_client)
                    post_milvus = _inspect_milvus(bundle.settings, post_pg["milvus_refs"], milvus_client=milvus_client)
                    post_local = _inspect_local_data(Path(bundle.settings.DATA_DIR))
                    residual_local = [
                        item for item in post_local["target_subdirs"]
                        if item["files"] > 0 or item["dirs"] > 0 or item["symlinks"] > 0
                    ]

                    verify_ok = (
                        not residual_pg
                        and not preserved_drift
                        and not post_minio["planned_objects"]
                        and not post_milvus["planned_collections"]
                        and not residual_local
                    )
                    stages["verify"] = {
                        "status": "completed" if verify_ok else "failed",
                        "completed_at": _utc_now(),
                        "residual_pg_tables": residual_pg,
                        "preserved_table_drift": preserved_drift,
                        "residual_minio_objects": len(post_minio["planned_objects"]),
                        "residual_milvus_collections": [c["collection"] for c in post_milvus["planned_collections"]],
                        "preserved_external_milvus_collections": [
                            c["collection"] for c in post_milvus["preserved_external_collections"]
                        ],
                        "preserved_external_minio_buckets": post_minio["preserved_external_buckets"],
                        "residual_local_subdirs": residual_local,
                        "preserved_local_entries": post_local["preserved_entries"],
                    }
                    state["status"] = "completed" if verify_ok else "failed"
                    state["completed_at"] = _utc_now()
                    save_state()
                    if not verify_ok:
                        raise ResetGuardError(
                            "RESIDUAL_VERIFICATION_FAILED",
                            "Post-reset verification detected residual business data or unexpected preserved-table drift",
                            details=stages["verify"],
                        )
                    return state
                except Exception:
                    if state["status"] == "running":
                        state["status"] = "failed"
                        save_state()
                    raise
            finally:
                await lock_conn.execute(
                    text("SELECT pg_advisory_unlock(:key)"),
                    {"key": RESET_ADVISORY_LOCK_KEY},
                )
    finally:
        if owns_db:
            await db.dispose()
