"""Read-only Worker runtime liveness and task queue aggregation (zero DB migration).

Design principles:
- Strictly separates Worker instance-level heartbeats from task lease heartbeats
  (`processing_runs.heartbeat_at`): an idle Worker still reports fresh liveness.
- Per-instance JSON files under `<DATA_DIR>/state/workers/` prevent cross-worker
  overwrite in multi-worker topologies and auto-prune bounded history.
- State write errors never block Worker task claiming or execution.
- Task overview uses single SQL COUNT(*) FILTER aggregations without loading
  full ProcessingRun records or exposing document content / secrets.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import logging
import os
from pathlib import Path
import re
import tempfile
from typing import Any

from sqlalchemy import text

from app.services.live_artifact_publication import UNPINNED_PREFIX
from app.services.p3_durable_queue import LIVE_PIPELINE_VERSIONS
from app.services.worker_config_status import compare_worker_config

logger = logging.getLogger(__name__)

INSTANCE_HEARTBEAT_INTERVAL_SECONDS = 15
INSTANCE_HEARTBEAT_TTL_SECONDS = 45
MAX_INSTANCE_FILES = 32
PRUNE_AGE_SECONDS = 24 * 3600
_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso_now(now: datetime | None = None) -> str:
    return (now or _utc_now()).isoformat()


def _parse_iso(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _workers_state_dir(data_dir: Path | str | None) -> Path | None:
    if data_dir is None:
        return None
    base = Path(data_dir)
    if not str(base).strip():
        return None
    return base / "state" / "workers"


def _safe_worker_filename(worker_id: str) -> str:
    cleaned = _SAFE_ID_RE.sub("_", worker_id.strip())[:80].strip("._") or "worker"
    return f"{cleaned}.json"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        try:
            os.chmod(tmp_path, 0o600)
        except OSError:
            pass
        with os.fdopen(fd, "wb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _prune_instance_files(directory: Path, now: datetime) -> None:
    try:
        files = [p for p in directory.iterdir() if p.is_file() and p.suffix == ".json"]
    except OSError:
        return
    entries: list[tuple[float, Path]] = []
    cutoff = now - timedelta(seconds=PRUNE_AGE_SECONDS)
    for item in files:
        try:
            stat = item.stat()
            mtime = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc)
            if mtime < cutoff:
                item.unlink(missing_ok=True)
                continue
            entries.append((stat.st_mtime, item))
        except OSError:
            continue
    if len(entries) > MAX_INSTANCE_FILES:
        entries.sort(key=lambda pair: pair[0], reverse=True)
        for _, victim in entries[MAX_INSTANCE_FILES:]:
            try:
                victim.unlink(missing_ok=True)
            except OSError:
                pass


def write_worker_instance_heartbeat(
    *,
    data_dir: Path | str | None,
    worker_id: str,
    shared_config_digest: str,
    role: str = "active",
    activity: str = "idle",
    started_at: str | None = None,
    settings_version_id: str | None = None,
    dynamic_configuration: dict | None = None,
    ttl_seconds: int = INSTANCE_HEARTBEAT_TTL_SECONDS,
    now: datetime | None = None,
) -> bool:
    """Persist one Worker instance's non-sensitive liveness record (best-effort)."""
    directory = _workers_state_dir(data_dir)
    if directory is None or not worker_id.strip():
        return False
    ts = now or _utc_now()
    payload = {
        "schema_version": 1,
        "worker_id": worker_id.strip()[:128],
        "pid": os.getpid(),
        "role": role,
        "activity": activity,
        "shared_config_digest": shared_config_digest,
        "heartbeat_at": _iso_now(ts),
        "started_at": started_at or _iso_now(ts),
        "ttl_seconds": int(ttl_seconds),
    }
    if settings_version_id is not None:
        payload["settings_version_id"] = settings_version_id
    if dynamic_configuration is not None:
        payload["dynamic_configuration"] = dynamic_configuration
    try:
        _atomic_write_json(directory / _safe_worker_filename(worker_id), payload)
        _prune_instance_files(directory, ts)
        return True
    except Exception:
        logger.warning("Failed to persist Worker instance heartbeat for %s", worker_id)
        return False


def mark_worker_instance_stopped(
    *,
    data_dir: Path | str | None,
    worker_id: str,
    shared_config_digest: str = "",
    started_at: str | None = None,
    now: datetime | None = None,
) -> bool:
    """Record planned Worker exit so observers distinguish clean stop from crash."""
    return write_worker_instance_heartbeat(
        data_dir=data_dir,
        worker_id=worker_id,
        shared_config_digest=shared_config_digest,
        role="stopped",
        activity="stopped",
        started_at=started_at,
        now=now,
    )


def load_worker_instances(
    data_dir: Path | str | None,
    *,
    api_shared_digest: str,
    now: datetime | None = None,
) -> list[dict[str, Any]]:
    """Read bounded per-instance liveness records without mutating business state."""
    directory = _workers_state_dir(data_dir)
    if directory is None or not directory.is_dir():
        return []
    ts = now or _utc_now()
    records: list[dict[str, Any]] = []
    try:
        files = sorted(
            (p for p in directory.iterdir() if p.is_file() and p.suffix == ".json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )[:MAX_INSTANCE_FILES]
    except OSError:
        return []
    for path in files:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(raw, dict):
            continue
        worker_id = raw.get("worker_id")
        hb_dt = _parse_iso(raw.get("heartbeat_at"))
        if not isinstance(worker_id, str) or not worker_id.strip() or hb_dt is None:
            continue
        role = str(raw.get("role") or "active")
        activity = str(raw.get("activity") or "idle")
        ttl_raw = raw.get("ttl_seconds", INSTANCE_HEARTBEAT_TTL_SECONDS)
        ttl = int(ttl_raw) if isinstance(ttl_raw, (int, float)) and ttl_raw > 0 else INSTANCE_HEARTBEAT_TTL_SECONDS
        age_seconds = max(0.0, (ts - hb_dt).total_seconds())
        stopped = role == "stopped"
        fresh = (not stopped) and (age_seconds <= ttl)
        digest = str(raw.get("shared_config_digest") or "")
        records.append({
            "worker_id": worker_id.strip()[:128],
            "role": role,
            "activity": activity,
            "heartbeat_at": hb_dt.isoformat(),
            "age_seconds": round(age_seconds, 1),
            "ttl_seconds": ttl,
            "fresh": fresh,
            "stopped": stopped,
            "shared_config_digest": digest or None,
            **({"settings_version_id": raw["settings_version_id"]} if "settings_version_id" in raw else {}),
            "config_matched": bool(digest and api_shared_digest and digest == api_shared_digest),
        })
    return records


def evaluate_worker_liveness(
    *,
    instances: list[dict[str, Any]],
    db_worker_config: dict[str, Any] | None,
    api_shared_digest: str,
) -> dict[str, Any]:
    """Classify Worker liveness strictly from fresh Worker-emitted heartbeats.

    Never treats API health or config digest equality as proof of Worker liveness.
    """
    db_state = (db_worker_config or {}).get("state")
    db_digest = (db_worker_config or {}).get("shared_digest")
    db_last_seen_dt = _parse_iso((db_worker_config or {}).get("last_seen"))
    db_last_seen = db_last_seen_dt.isoformat() if db_last_seen_dt else None

    if instances:
        fresh_list = [item for item in instances if item["fresh"]]
        expired_list = [item for item in instances if not item["fresh"] and not item["stopped"]]
        stopped_list = [item for item in instances if item["stopped"]]

        if fresh_list:
            fresh_list.sort(key=lambda item: item["heartbeat_at"], reverse=True)
            latest = fresh_list[0]
            all_digests_match = all(item["config_matched"] for item in fresh_list)
            any_digest_present = any(item["shared_config_digest"] for item in fresh_list)
            if not any_digest_present:
                config_consistency = "unknown"
            elif all_digests_match:
                config_consistency = "matched"
            else:
                config_consistency = "mismatch"
            return {
                "status": "healthy",
                "reason": "active_heartbeat",
                "basis": "worker_instance_heartbeat",
                "basis_label": "Worker 实例级心跳（独立于任务租约心跳，空闲时亦持续上报）",
                "last_heartbeat_at": latest["heartbeat_at"],
                "heartbeat_ttl_seconds": latest["ttl_seconds"],
                "instance_count": len(fresh_list),
                "instances": [
                    {
                        "worker_id": item["worker_id"],
                        "role": item["role"],
                        "activity": item["activity"],
                        "heartbeat_at": item["heartbeat_at"],
                        "fresh": True,
                        "config_matched": item["config_matched"],
                    }
                    for item in fresh_list
                ],
                "config_consistency": config_consistency,
                "api_shared_digest": api_shared_digest,
                "worker_shared_digest": latest["shared_config_digest"],
            }

        # No fresh instances remain, but we have expired or cleanly-stopped records.
        most_recent = sorted(instances, key=lambda item: item["heartbeat_at"], reverse=True)[0]
        reason = "heartbeat_expired" if expired_list else "worker_stopped"
        if db_state == "different":
            config_consistency = "mismatch"
        elif most_recent["shared_config_digest"] and most_recent["shared_config_digest"] != api_shared_digest:
            config_consistency = "mismatch"
        elif most_recent["shared_config_digest"]:
            config_consistency = "stale"
        else:
            config_consistency = "unknown"
        return {
            "status": "abnormal",
            "reason": reason,
            "basis": "worker_instance_heartbeat",
            "basis_label": "Worker 实例级心跳（已过期或已退出）",
            "last_heartbeat_at": most_recent["heartbeat_at"],
            "heartbeat_ttl_seconds": most_recent["ttl_seconds"],
            "instance_count": 0,
            "instances": [
                {
                    "worker_id": item["worker_id"],
                    "role": item["role"],
                    "activity": item["activity"],
                    "heartbeat_at": item["heartbeat_at"],
                    "fresh": False,
                    "config_matched": item["config_matched"],
                }
                for item in (expired_list or stopped_list)[:4]
            ],
            "config_consistency": config_consistency,
            "api_shared_digest": api_shared_digest,
            "worker_shared_digest": most_recent["shared_config_digest"],
        }

    # Fallback when no per-instance files exist: inspect Worker-written DB table `worker_config_status`.
    # Note: config equality NEVER makes a stale record healthy!
    if db_state in {"matched", "different"}:
        return {
            "status": "healthy",
            "reason": "config_heartbeat_fresh",
            "basis": "worker_config_heartbeat_fallback",
            "basis_label": "Worker 进程配置表心跳（兼容模式：当前未上报独立实例标识）",
            "last_heartbeat_at": db_last_seen,
            "heartbeat_ttl_seconds": 60,
            "instance_count": None,
            "instances": [],
            "config_consistency": "matched" if db_state == "matched" else "mismatch",
            "api_shared_digest": api_shared_digest,
            "worker_shared_digest": db_digest,
        }
    if db_state == "stale":
        return {
            "status": "abnormal",
            "reason": "heartbeat_expired",
            "basis": "worker_config_heartbeat_fallback",
            "basis_label": "Worker 进程配置表心跳已过期（超过 60 秒未更新）",
            "last_heartbeat_at": db_last_seen,
            "heartbeat_ttl_seconds": 60,
            "instance_count": 0,
            "instances": [],
            "config_consistency": "mismatch" if (db_digest and db_digest != api_shared_digest) else "stale",
            "api_shared_digest": api_shared_digest,
            "worker_shared_digest": db_digest,
        }

    return {
        "status": "unknown",
        "reason": "no_heartbeat_record",
        "basis": "unavailable",
        "basis_label": "未收到 Worker 实例级心跳记录（无法确认 Worker 运行状态）",
        "last_heartbeat_at": None,
        "heartbeat_ttl_seconds": INSTANCE_HEARTBEAT_TTL_SECONDS,
        "instance_count": None,
        "instances": [],
        "config_consistency": "unknown",
        "api_shared_digest": api_shared_digest,
        "worker_shared_digest": None,
    }


async def query_worker_task_overview(db) -> dict[str, Any]:
    """Aggregate Durable Worker task counts via SQL COUNT(*) FILTER without loading rows."""
    async with db.engine.connect() as conn:
        row = (await conn.execute(
            text("""
                SELECT
                    COUNT(*) FILTER (
                        WHERE status = 'queued'
                          AND pipeline_version = ANY(:versions)
                          AND processing_fingerprint LIKE :prefix
                          AND attempt_count < max_attempts
                          AND (next_retry_at IS NULL OR next_retry_at <= clock_timestamp())
                    ) AS waiting_claim,
                    COUNT(*) FILTER (
                        WHERE status = 'queued'
                          AND pipeline_version = ANY(:versions)
                          AND processing_fingerprint LIKE :prefix
                          AND attempt_count < max_attempts
                          AND next_retry_at IS NOT NULL
                          AND next_retry_at > clock_timestamp()
                    ) AS waiting_retry,
                    COUNT(*) FILTER (
                        WHERE status = 'running'
                          AND pipeline_version = ANY(:versions)
                          AND worker_id IS NOT NULL
                          AND lease_token IS NOT NULL
                          AND lease_expires_at IS NOT NULL
                          AND lease_expires_at > clock_timestamp()
                    ) AS running,
                    COUNT(*) FILTER (
                        WHERE status = 'running'
                          AND pipeline_version = ANY(:versions)
                          AND (
                              worker_id IS NULL
                              OR lease_token IS NULL
                              OR lease_expires_at IS NULL
                              OR lease_expires_at <= clock_timestamp()
                          )
                    ) AS expired_lease,
                    COUNT(*) FILTER (
                        WHERE status = 'failed'
                          AND pipeline_version = ANY(:versions)
                    ) AS failed
                FROM processing_runs
            """),
            {"versions": list(LIVE_PIPELINE_VERSIONS), "prefix": UNPINNED_PREFIX + "%"},
        )).mappings().one()

        secondary: dict[str, dict[str, int]] = {}
        for key, table in (
            ("vector_index_jobs", "vector_index_jobs"),
            ("embedding_rebuilds", "knowledge_base_embedding_rebuilds"),
        ):
            try:
                sec_row = (await conn.execute(
                    text(f"""
                        SELECT
                            COUNT(*) FILTER (WHERE status = 'queued') AS queued,
                            COUNT(*) FILTER (WHERE status = 'running') AS running,
                            COUNT(*) FILTER (WHERE status = 'failed') AS failed
                        FROM {table}
                    """)
                )).mappings().one()
                secondary[key] = {
                    "queued": int(sec_row["queued"] or 0),
                    "running": int(sec_row["running"] or 0),
                    "failed": int(sec_row["failed"] or 0),
                }
            except Exception:
                continue

    return {
        "available": True,
        "scope": "processing_runs (p3-live-unpinned-v1 / p3-live-recaption-v1)",
        "scope_label": "Durable Worker 文档处理任务（PDF 解析与图片重解读）",
        "failed_scope_note": "累计终态失败数：统计当前 Durable Worker 管辖流水线的累计 status='failed' 任务（不含已重试转为排队/运行/完成的任务，不含旧版非 Durable 记录）；向量索引与重建任务单独列出。",
        "waiting_claim": int(row["waiting_claim"] or 0),
        "running": int(row["running"] or 0),
        "waiting_retry": int(row["waiting_retry"] or 0),
        "failed": int(row["failed"] or 0),
        "expired_lease": int(row["expired_lease"] or 0),
        "secondary_queues": secondary,
    }


async def document_task_overview(db):
    """V5 retries requeue the same job immediately. There is no delayed queue."""
    async with db.engine.connect() as conn:
        row = (await conn.execute(text("""
            SELECT count(*) FILTER (WHERE state='queued') AS waiting_claim,
                   count(*) FILTER (WHERE state='running' AND lease_expires_at > now()) AS running,
                   count(*) FILTER (WHERE state='running' AND
                       (lease_expires_at IS NULL OR lease_expires_at <= now())) AS expired_lease,
                   count(*) FILTER (WHERE state='failed') AS failed
              FROM v5_document_update_jobs
        """))).mappings().one()
    return dict(row, available=True, waiting_retry=0, scope="v5_document_update_jobs",
                scope_label="V5 文档处理任务", failed_scope_note="失败任务手动重试后直接进入待处理队列。")


async def get_worker_runtime_status(
    *,
    db,
    revision: str | None,
    api_shared_digest: str,
    data_dir: Path | str | None,
    document_jobs: bool = False,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Assemble read-only Worker liveness and task overview snapshot."""
    ts = now or _utc_now()
    db_worker_config: dict[str, Any] | None = None
    tasks: dict[str, Any] = {
        "available": False,
        "scope": "processing_runs (p3-live-unpinned-v1 / p3-live-recaption-v1)",
        "scope_label": "Durable Worker 文档处理任务（PDF 解析与图片重解读）",
        "failed_scope_note": "数据库当前不可访问，暂无法读取任务概况统计。",
        "waiting_claim": None,
        "running": None,
        "waiting_retry": None,
        "failed": None,
        "expired_lease": None,
        "secondary_queues": {},
    }
    if document_jobs:
        tasks.update(scope="v5_document_update_jobs", scope_label="V5 文档处理任务")
    try:
        if revision and not document_jobs:
            db_worker_config = await compare_worker_config(db, revision, api_shared_digest)
        tasks = await document_task_overview(db) if document_jobs else await query_worker_task_overview(db)
    except Exception:
        logger.warning("Failed to query Worker status or task aggregates from PostgreSQL")

    instances = load_worker_instances(data_dir, api_shared_digest=api_shared_digest, now=ts)
    worker = evaluate_worker_liveness(
        instances=instances,
        db_worker_config=db_worker_config,
        api_shared_digest=api_shared_digest,
    )
    return {
        "checked_at": _iso_now(ts),
        "worker": worker,
        "tasks": tasks,
    }
