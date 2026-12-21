"""Short-lived evidence of the effective settings and instance liveness of active Workers."""
import asyncio
from datetime import datetime, timezone
import logging
from pathlib import Path
from typing import Callable

from sqlalchemy import text

from app.services.kb_embedding import AGENT_REVISIONS

logger = logging.getLogger(__name__)


async def publish_worker_config(
    db,
    revision,
    digest,
    *,
    worker_id: str | None = None,
    data_dir: Path | str | None = None,
    role: str = "active",
    activity_getter: Callable[[], str] | None = None,
    started_at: str | None = None,
    settings_version_id: str | None = None,
):
    from app.services.worker_runtime_status import write_worker_instance_heartbeat

    started = started_at or datetime.now(timezone.utc).isoformat()
    while True:
        if revision in AGENT_REVISIONS and role == "active":
            try:
                async with asyncio.timeout(8), db.engine.begin() as conn:
                    await conn.execute(text("""
                        INSERT INTO worker_config_status (shared_digest) VALUES (:digest)
                        ON CONFLICT (singleton) DO UPDATE
                        SET shared_digest=EXCLUDED.shared_digest,last_seen=clock_timestamp()
                    """), {"digest": digest})
            except Exception:
                logger.warning("Worker configuration heartbeat unavailable")
        if worker_id and data_dir is not None:
            activity = activity_getter() if activity_getter else "idle"
            await asyncio.to_thread(
                write_worker_instance_heartbeat,
                data_dir=data_dir,
                worker_id=worker_id,
                shared_config_digest=digest,
                role=role,
                activity=activity,
                started_at=started,
                settings_version_id=settings_version_id,
            )
        await asyncio.sleep(15)


async def compare_worker_config(db, revision, digest):
    if revision not in AGENT_REVISIONS:
        return {"state": "unavailable"}
    async with asyncio.timeout(5), db.engine.connect() as conn:
        row = (await conn.execute(text("""
            SELECT shared_digest,last_seen,last_seen > clock_timestamp()-interval '60 seconds' AS fresh
            FROM worker_config_status
        """))).mappings().one_or_none()
    if row is None:
        return {"state": "unavailable"}
    return {"state": "stale" if not row["fresh"] else "matched" if row["shared_digest"] == digest else "different",
            "shared_digest": row["shared_digest"], "last_seen": row["last_seen"]}
