"""Real PostgreSQL HTTP -> queue -> Worker tests; fixtures always roll back.

Opt in with P3_RUN_DB_INTEGRATION=1. No GPU, MinIO or external API calls.
"""
import asyncio
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase, skipUnless
from uuid import uuid4

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.schema import CreateSchema, DropSchema

from app.api.processing_runs import router
from app.core.config import Settings, get_settings
from app.db.session import DatabaseManager, get_db_session
from app.db.settings import DatabaseSettings
from app.models.business import (
    Base, BatchDocument, Document, KnowledgeBase, KnowledgeBaseDocument, ProcessingRun,
    ProcessingStageRun, SourceFile, UploadBatch,
)
from app.services.live_artifact_publication import UNPINNED_PREFIX, stable_live_run_id
from app.services.p3_durable_queue import PIPELINE_VERSION
from app.services.p3_worker_runtime import claim_next_live_run, execute_claimed_run
from app.services.processing_job_lease import finish_run


@skipUnless(os.environ.get("P3_RUN_DB_INTEGRATION") == "1", "Set P3_RUN_DB_INTEGRATION=1")
class RetryDatabaseTests(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.manager = DatabaseManager(DatabaseSettings())
        await self.manager.probe()
        self.connection = await self.manager.engine.connect()
        self.outer = await self.connection.begin()
        self.temp = TemporaryDirectory()
        self.settings = Settings(DATA_DIR=Path(self.temp.name))
        self.bid, self.local, self.doc, source = uuid4(), uuid4(), uuid4(), uuid4()
        self.rid = stable_live_run_id(self.bid, self.local)
        self.pdf = self.settings.upload_dir / self.bid.hex / f"{self.local.hex}.pdf"
        self.pdf.parent.mkdir(parents=True)
        payload = b"%PDF-1.4\nretry integration test\n%%EOF"
        self.pdf.write_bytes(payload)
        self.settings.task_dir.mkdir()
        (self.settings.task_dir / f"{self.bid.hex}.json").write_text(json.dumps({
            "batch_id": self.bid.hex, "documents": [{"document_id": self.local.hex, "filename": "retry.pdf"}],
        }), encoding="utf-8")
        async with self.session() as session:
            async with session.begin():
                session.add(SourceFile(id=source, sha256=hashlib.sha256(payload).hexdigest(), size_bytes=len(payload)))
                await session.flush()
                session.add(Document(id=self.doc, source_file_id=source))
                session.add(UploadBatch(id=self.bid, status="local_registered", total_documents=1,
                                        failed_documents=1))
                await session.flush()
                session.add(BatchDocument(id=self.local, batch_id=self.bid, document_id=self.doc,
                                          original_filename="retry.pdf", position=0, status="local_registered"))
                session.add(ProcessingRun(
                    id=self.rid, document_id=self.doc, processing_fingerprint=UNPINNED_PREFIX+self.local.hex,
                    pipeline_version=PIPELINE_VERSION, status="failed", attempt_count=3, max_attempts=3,
                    error_message="ConnectError: original failure", finished_at=datetime.now(timezone.utc),
                    created_at=datetime(2000, 1, 1, tzinfo=timezone.utc),
                ))
        self.app = FastAPI()
        self.app.include_router(router, prefix="/api/v1")
        async def dependency():
            async with self.session() as session:
                yield session
        self.app.dependency_overrides[get_db_session] = dependency
        self.app.dependency_overrides[get_settings] = lambda: self.settings
        self.client = AsyncClient(transport=ASGITransport(app=self.app), base_url="http://test")
        self.url = f"/api/v1/processing-runs/{self.rid}/retry"

    def session(self):
        return AsyncSession(bind=self.connection, expire_on_commit=False,
                            join_transaction_mode="create_savepoint")

    async def asyncTearDown(self):
        try:
            await self.client.aclose()
            await self.outer.rollback()
        finally:
            await self.connection.close()
            await self.manager.dispose()
            self.temp.cleanup()

    async def set_run(self, **changes):
        async with self.session() as session:
            async with session.begin():
                run = await session.get(ProcessingRun, self.rid)
                for key, value in changes.items():
                    setattr(run, key, value)

    async def test_retry_then_worker_executes_without_service_restart(self):
        response = await self.client.post(self.url, json={"reason": "MinerU is back"})
        self.assertEqual(202, response.status_code, response.text)
        self.assertEqual((3, 4), (response.json()["attempt_count"], response.json()["max_attempts"]))
        again = await self.client.post(self.url)
        self.assertTrue(again.json()["already_queued"])
        self.assertEqual(4, again.json()["max_attempts"])
        async with self.session() as session:
            async with session.begin():
                audits = (await session.execute(select(ProcessingStageRun).where(
                    ProcessingStageRun.processing_run_id == self.rid))).scalars().all()
                self.assertEqual(1, len(audits))
                self.assertEqual("ConnectError: original failure", json.loads(audits[0].error_message)["previous_error"])
                self.assertEqual(0, (await session.get(UploadBatch, self.bid)).failed_documents)
                claim = await claim_next_live_run(session, worker_id="retry-test-worker")
                self.assertEqual(self.rid, claim.run_id)
                self.assertEqual(4, claim.attempt_count)
        owner = self
        class Manager:
            def session_factory(self): return owner.session()
        calls = []
        async def pipeline_runner(**kwargs):
            calls.append((kwargs["batch_id"], kwargs["document_id"]))
        async def publisher(**kwargs):
            async with self.session() as session:
                async with session.begin():
                    self.assertTrue(await finish_run(
                        session, run_id=self.rid, worker_id=claim.worker_id, lease_token=claim.lease_token,
                        publication_verified=True, quality_status="passed",
                    ))
            return {"reuse_eligible": False, "db_rows_added": 0}
        result = await execute_claimed_run(db=Manager(), settings=self.settings, claim=claim,
                                           pipeline_runner=pipeline_runner, publisher=publisher)
        self.assertEqual("COMPLETED", result.status)
        self.assertEqual([(self.bid.hex, self.local.hex)], calls)
        async with self.session() as session:
            self.assertEqual("completed", (await session.get(ProcessingRun, self.rid)).status)

    async def test_history_pages_and_filters_existing_runs(self):
        kb_id, finished_id = uuid4(), uuid4()
        route = "/api/v1/processing-runs"
        original = await self.client.get(route, params={"document_id": str(self.doc)})
        self.assertEqual("retry.pdf", original.json()["items"][0]["document_title"])
        async with self.session() as session:
            async with session.begin():
                doc = await session.get(Document, self.doc)
                doc.title = "History fixture"
                session.add(KnowledgeBase(id=kb_id, name="History fixture"))
                await session.flush()
                session.add(KnowledgeBaseDocument(kb_id=kb_id, document_id=self.doc))
                session.add(ProcessingRun(
                    id=finished_id, document_id=self.doc, processing_fingerprint="historical",
                    pipeline_version="legacy", status="completed",
                ))

        first = await self.client.get(route, params={"kb_id": str(kb_id), "limit": 1})
        self.assertEqual(200, first.status_code, first.text)
        self.assertEqual(2, first.json()["total"])
        self.assertEqual(str(finished_id), first.json()["items"][0]["id"])
        second = await self.client.get(route, params={"kb_id": str(kb_id), "limit": 1, "offset": 1})
        self.assertEqual(str(self.rid), second.json()["items"][0]["id"])
        self.assertEqual("History fixture", second.json()["items"][0]["document_title"])
        self.assertTrue(second.json()["items"][0]["can_retry"])
        failed = await self.client.get(route, params={"document_id": str(self.doc), "status": "failed"})
        self.assertEqual(1, failed.json()["total"])
        self.assertEqual(str(self.rid), failed.json()["items"][0]["id"])
        self.assertEqual(202, (await self.client.post(self.url)).status_code)
        queued = await self.client.get(route, params={"kb_id": str(kb_id), "status": "queued"})
        self.assertEqual(str(self.rid), queued.json()["items"][0]["id"])
        self.assertFalse(queued.json()["items"][0]["can_retry"])

    async def test_running_completed_cancelled_and_legacy_are_untouched(self):
        for status in ("running", "completed", "cancelled"):
            await self.set_run(status=status)
            response = await self.client.post(self.url)
            self.assertEqual(409, response.status_code, response.text)
        await self.set_run(status="failed", pipeline_version="legacy-processor-2.0")
        self.assertEqual(409, (await self.client.post(self.url)).status_code)
        async with self.session() as session:
            self.assertEqual(0, await session.scalar(select(func.count()).select_from(ProcessingStageRun)
                                                     .where(ProcessingStageRun.processing_run_id == self.rid)))

    async def test_missing_input_rolls_back_budget_and_status(self):
        self.pdf.unlink()
        response = await self.client.post(self.url)
        self.assertEqual(409, response.status_code, response.text)
        async with self.session() as session:
            run = await session.get(ProcessingRun, self.rid)
            self.assertEqual(("failed", 3, 3), (run.status, run.attempt_count, run.max_attempts))

    async def test_missing_run_is_404(self):
        response = await self.client.post(f"/api/v1/processing-runs/{uuid4()}/retry")
        self.assertEqual(404, response.status_code)

    async def test_changed_original_pdf_does_not_consume_an_attempt(self):
        self.pdf.write_bytes(b"different PDF")
        response = await self.client.post(self.url)
        self.assertEqual(409, response.status_code, response.text)
        self.assertEqual("RETRY_INPUT_CHECKSUM_MISMATCH", response.json()["detail"]["code"])
        async with self.session() as session:
            self.assertEqual(3, (await session.get(ProcessingRun, self.rid)).max_attempts)

    async def test_second_manual_recovery_preserves_both_failures(self):
        self.assertEqual(202, (await self.client.post(self.url)).status_code)
        await self.set_run(status="failed", attempt_count=4, error_message="Second failure")
        response = await self.client.post(self.url)
        self.assertEqual(202, response.status_code, response.text)
        self.assertEqual(5, response.json()["max_attempts"])
        async with self.session() as session:
            events = (await session.execute(select(ProcessingStageRun).where(
                ProcessingStageRun.processing_run_id == self.rid,
            ).order_by(ProcessingStageRun.attempt))).scalars().all()
            self.assertEqual(2, len(events))
            self.assertEqual("Second failure", json.loads(events[1].error_message)["previous_error"])

    async def test_simultaneous_http_requests_grant_exactly_one_attempt(self):
        # Separate committed schema allows real row-lock contention while keeping
        # every fixture invisible to the live Worker polling public tables.
        schema = "cdp_retry_test_" + uuid4().hex
        created = False
        try:
            async with self.manager.engine.begin() as connection:
                await connection.execute(CreateSchema(schema))
                isolated = await connection.execution_options(schema_translate_map={None: schema})
                await isolated.run_sync(lambda sync: Base.metadata.create_all(sync, checkfirst=False))
            created = True
            factory = async_sessionmaker(self.manager.engine.execution_options(
                schema_translate_map={None: schema}), expire_on_commit=False)
            source = uuid4()
            payload = self.pdf.read_bytes()
            async with factory.begin() as session:
                session.add(SourceFile(id=source, sha256=hashlib.sha256(payload).hexdigest(), size_bytes=len(payload)))
                await session.flush()
                session.add(Document(id=self.doc, source_file_id=source))
                session.add(UploadBatch(id=self.bid, status="local_registered", total_documents=1,
                                        failed_documents=1))
                await session.flush()
                session.add(BatchDocument(id=self.local, batch_id=self.bid, document_id=self.doc,
                                          position=0, original_filename="retry.pdf", status="local_registered"))
                session.add(ProcessingRun(id=self.rid, document_id=self.doc,
                                          processing_fingerprint=UNPINNED_PREFIX+self.local.hex,
                                          pipeline_version=PIPELINE_VERSION, status="failed",
                                          attempt_count=3, max_attempts=3, error_message="Simulated failure"))
            async def dependency():
                async with factory() as session:
                    yield session
            self.app.dependency_overrides[get_db_session] = dependency
            responses = await asyncio.gather(self.client.post(self.url), self.client.post(self.url))
            self.assertEqual([202, 202], [r.status_code for r in responses], [r.text for r in responses])
            self.assertEqual([False, True], sorted(r.json()["already_queued"] for r in responses))
            async with factory() as session:
                self.assertEqual(4, (await session.get(ProcessingRun, self.rid)).max_attempts)
                self.assertEqual(1, await session.scalar(select(func.count()).select_from(ProcessingStageRun)))
        finally:
            if created:
                async with self.manager.engine.begin() as connection:
                    await connection.execute(DropSchema(schema, cascade=True))
