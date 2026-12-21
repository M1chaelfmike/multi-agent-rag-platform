"""Run in a short transaction on the API database. No provider access or replay."""
import asyncio
import logging
import os
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass

from sqlalchemy import text

from .journal import append
from .history import USAGE


@dataclass(frozen=True)
class Retention:
    delta: int = 7
    detail: int = 30
    summary: int = 90

    def __post_init__(self):
        if not 1 <= self.delta <= self.detail <= self.summary <= 36500:
            raise ValueError("INVALID_WORKFLOW_RETENTION")

    @classmethod
    def configured(cls):
        return cls(*(int(os.getenv(f"CDP_WORKFLOW_{name}_DAYS", default))
                     for name, default in (("DELTA", 7), ("DETAIL", 30), ("SUMMARY", 90))))


async def maintain(db, policy=None):
    policy = policy or Retention.configured()
    expired = (await db.execute(text("""
        SELECT run_id FROM v5_workflow_runs WHERE status='running' AND lease_until<now()
        ORDER BY lease_until LIMIT 100 FOR UPDATE SKIP LOCKED
    """))).scalars().all()
    for run in expired:
        executions = (await db.execute(text("""UPDATE v5_workflow_node_executions SET status='failed',
            finished_at=clock_timestamp(),reason='EXECUTION_INTERRUPTED'
            WHERE run_id=:run AND status='running' RETURNING execution_id"""), {"run": run})).scalars().all()
        for execution in executions:
            await append(db, run, "node.failed", execution, reason="EXECUTION_INTERRUPTED")
        await db.execute(text("""UPDATE v5_workflow_runs SET status='failed',finished_at=clock_timestamp(),
            lease_until=NULL,error_code='EXECUTION_INTERRUPTED' WHERE run_id=:run"""), {"run": run})
        await append(db, run, "run.failed", error_code="EXECUTION_INTERRUPTED")

    params = vars(policy)
    await db.execute(text("""DELETE FROM v5_workflow_runs
        WHERE finished_at < now()-make_interval(days=>:summary)"""), params)
    ids = (await db.execute(text("""SELECT run_id FROM v5_workflow_runs
        WHERE finished_at < now()-make_interval(days=>:detail) AND snapshot IS NOT NULL
        ORDER BY finished_at LIMIT 100 FOR UPDATE SKIP LOCKED"""), params)).scalars().all()
    if ids:
        await db.execute(text(f"""UPDATE v5_workflow_runs r SET usage_summary=(
            SELECT to_jsonb(metrics) FROM ({USAGE} WHERE n.run_id=r.run_id) metrics)
            WHERE r.run_id=ANY(CAST(:ids AS uuid[]))"""), {"ids": ids})
        for suffix in ("events", "evidence", "node_executions"):
            await db.execute(text(f"DELETE FROM v5_workflow_{suffix} WHERE run_id=ANY(CAST(:ids AS uuid[]))"),
                             {"ids": ids})
        await db.execute(text("""UPDATE v5_workflow_runs SET snapshot=NULL,question=NULL,result=NULL,
            pruned_through=last_seq WHERE run_id=ANY(CAST(:ids AS uuid[]))"""), {"ids": ids})
    await db.execute(text("""
        WITH removed AS (
            DELETE FROM v5_workflow_events e USING v5_workflow_runs r
            WHERE r.run_id=e.run_id AND e.kind='node.delta' AND r.finished_at IS NOT NULL
            AND e.created_at < now()-make_interval(days=>:delta) RETURNING e.run_id,e.seq
        ) UPDATE v5_workflow_runs r SET pruned_through=greatest(r.pruned_through,t.cut)
          FROM (SELECT run_id,max(seq) cut FROM removed GROUP BY run_id) t WHERE r.run_id=t.run_id
    """), params)


@asynccontextmanager
async def maintenance_loop(app, managed):
    if not managed:
        yield
        return
    policy = Retention.configured()

    async def sweep():
        from app.db.session import get_database_manager
        while True:
            await asyncio.sleep(300)
            try:
                if (await app.state.database_runtime.status())["database_ready"]:
                    async with get_database_manager().engine.begin() as db:
                        if await db.scalar(text("SELECT pg_try_advisory_xact_lock(810043)")):
                            await maintain(db, policy)
            except Exception as exc:
                logging.getLogger(__name__).warning("workflow_maintenance_failed kind=%s", type(exc).__name__)

    task = asyncio.create_task(sweep())
    try:
        yield
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
