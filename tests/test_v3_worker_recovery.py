"""Exercise process termination against disposable PostgreSQL, without model calls."""
import asyncio
from datetime import datetime, timezone
import json
import os
import sys
from unittest import IsolatedAsyncioTestCase, skipUnless
from uuid import UUID, uuid4

from sqlalchemy import text

from app.db.session import DatabaseManager
from app.db.settings import DatabaseSettings
from app.models.business import Document, ProcessingRun, SourceFile
from app.services.live_artifact_publication import UNPINNED_PREFIX
from app.services.p3_durable_queue import PIPELINE_VERSION
from app.services.p3_worker_runtime import claim_next_live_run, recover_expired_live_runs
from app.services.processing_job_lease import finish_run

_CLAIM_AND_WAIT = """
import asyncio, json
from app.db.session import get_database_manager
from app.services.p3_worker_runtime import claim_next_live_run
async def main():
    async with get_database_manager().session_factory.begin() as session:
        claim = await claim_next_live_run(session, worker_id="isolated-dead-worker")
    print(json.dumps({"run": str(claim.run_id), "token": str(claim.lease_token)}), flush=True)
    await asyncio.sleep(3600)
asyncio.run(main())
"""
_QUERY_AND_EXIT = """
import asyncio, sys
import httpx
from fastapi import FastAPI
from app.api.processing_runs import router
from app.db.session import get_database_manager
async def main():
    app = FastAPI()
    app.include_router(router)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://isolated") as api:
        result = await api.get("/processing-runs/" + sys.argv[1])
        assert result.status_code == 200
        print(result.json()["status"], flush=True)
    await get_database_manager().dispose()
asyncio.run(main())
"""


@skipUnless(os.getenv("KB_V3_DB_TEST") == "1", "requires disposable PostgreSQL")
class WorkerProcessRecovery(IsolatedAsyncioTestCase):
    async def test_terminated_worker_is_fenced_after_reclaim(self):
        db = DatabaseManager(DatabaseSettings(_env_file=None))
        self.addAsyncCleanup(db.dispose)
        source_id, document_id, run_id = uuid4(), uuid4(), uuid4()
        async with db.session_factory.begin() as session:
            session.add(SourceFile(id=source_id, sha256=source_id.hex * 2, size_bytes=10))
            await session.flush()
            session.add(Document(id=document_id, source_file_id=source_id))
            await session.flush()
            session.add(ProcessingRun(id=run_id, document_id=document_id, status="queued",
                pipeline_version=PIPELINE_VERSION, processing_fingerprint=UNPINNED_PREFIX + uuid4().hex,
                created_at=datetime(2000, 1, 1, tzinfo=timezone.utc)))
        worker = await asyncio.create_subprocess_exec(sys.executable, "-c", _CLAIM_AND_WAIT,
                                                       stdout=asyncio.subprocess.PIPE)
        try:
            line = await asyncio.wait_for(worker.stdout.readline(), 15)
            before = json.loads(line)
            self.assertEqual(before["run"], str(run_id))
            self.assertEqual(await self.read_in_new_api_process(run_id), "running")
        finally:
            if worker.returncode is None:
                worker.kill()
            await worker.wait()
        self.assertNotEqual(worker.returncode, 0)
        self.assertEqual(await self.read_in_new_api_process(run_id), "running")
        async with db.session_factory.begin() as session:
            # Advance only the test lease deadline rather than sleep for production's TTL.
            await session.execute(text("UPDATE processing_runs SET lease_expires_at=now()-interval '1 second' WHERE id=:id"),
                                  {"id": run_id})
            self.assertEqual(await recover_expired_live_runs(session, retry_seconds=0), (1, 0))
        async with db.session_factory.begin() as session:
            claim = await claim_next_live_run(session, worker_id="isolated-recovery-worker")
            self.assertEqual((claim.run_id, claim.attempt_count), (run_id, 2))
            self.assertNotEqual(str(claim.lease_token), before["token"])
        async with db.session_factory.begin() as session:
            self.assertFalse(await finish_run(session, run_id=run_id, worker_id="isolated-dead-worker",
                lease_token=UUID(before["token"]), publication_verified=True, quality_status="passed"))
            self.assertTrue(await finish_run(session, run_id=run_id, worker_id=claim.worker_id,
                lease_token=claim.lease_token, publication_verified=True, quality_status="passed"))
        self.assertEqual(await self.read_in_new_api_process(run_id), "completed")

    async def read_in_new_api_process(self, run_id):
        api = await asyncio.create_subprocess_exec(sys.executable, "-c", _QUERY_AND_EXIT, str(run_id),
                                                    stdout=asyncio.subprocess.PIPE)
        try:
            output, _ = await asyncio.wait_for(api.communicate(), 15)
            self.assertEqual(api.returncode, 0)
            return output.decode().strip()
        finally:
            if api.returncode is None:
                api.kill()
                await api.wait()
