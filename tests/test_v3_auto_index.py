"""V3 auto-index integration with disposable PostgreSQL and fake providers."""
import asyncio
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase, skipUnless
from unittest.mock import patch
from uuid import UUID, uuid4

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
import pymupdf
from sqlalchemy import select, text

from app.api.documents import router
from app.api.studio_lifecycle import router as studio_router
from app.core.config import Settings, get_settings
from app.db.session import DatabaseManager, get_db_session
from app.db.settings import DatabaseSettings
from app.models.business import BatchDocument, DocumentArtifact, KnowledgeBase, ProcessingRun
from app.services.auto_index import auto_index_once, auto_index_status, retry_auto_index
from app.services.kb_embedding import write_binding
from app.services.live_artifact_publication import stable_live_run_id
from app.services.model_registry import select_model
from app.services.vector_index_jobs import index_job_once


@skipUnless(os.getenv("KB_V3_DB_TEST") == "1", "requires disposable PostgreSQL")
class AutoIndexIntegration(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        disk = TemporaryDirectory()
        self.addCleanup(disk.cleanup)
        self.db = DatabaseManager(DatabaseSettings(_env_file=None))
        self.addAsyncCleanup(self.db.dispose)
        self.settings = Settings(_env_file=None, DATA_DIR=Path(disk.name))
        self.kb = uuid4()
        self.runs = []
        self.addAsyncCleanup(self.cancel_remaining_runs)
        async with self.db.session_factory.begin() as session:
            session.add(KnowledgeBase(id=self.kb, name="test-" + str(self.kb)))
        app = FastAPI()
        app.include_router(router, prefix="/api/v1")
        app.include_router(studio_router, prefix="/api/v1")
        app.dependency_overrides[get_settings] = lambda: self.settings

        async def session_override():
            async with self.db.session_factory() as session:
                yield session

        app.dependency_overrides[get_db_session] = session_override
        self.client = AsyncClient(transport=ASGITransport(app=app), base_url="http://test")
        self.addAsyncCleanup(self.client.aclose)

    async def upload(self, pdf: bytes, count: int = 1, auto: bool = True):
        choice = {"provider": "local", "model": self.settings.CDP_LOCAL_VLM_MODEL}
        data = {"kb_id": str(self.kb), "vlm_config": json.dumps(choice)}
        if auto:
            data["auto_index"] = "true"
        with (patch.dict(os.environ, {"CDP_P3_EXECUTION_MODE": "durable"}),
              patch("app.api.documents.get_database_manager", return_value=self.db),
              patch("app.services.live_upload_registration.get_database_manager", return_value=self.db),
              patch("app.services.p3_execution_switch.get_database_manager", return_value=self.db),
              patch("app.services.p3_execution_switch.get_settings", return_value=self.settings)):
            response = await self.client.post("/api/v1/documents/upload",
                files=[("files", (f"{index}.pdf", pdf, "application/pdf")) for index in range(count)], data=data)
        self.assertEqual(response.status_code, 201, response.text)
        body = response.json()
        runs = [stable_live_run_id(UUID(body["batch_id"]), UUID(item["document_id"])) for item in body["documents"]]
        self.runs.extend(runs)
        return runs

    async def cancel_remaining_runs(self):
        async with self.db.session_factory.begin() as session:
            for run_id in self.runs:
                run = await session.get(ProcessingRun, run_id)
                if run.status == "queued":
                    run.status = "cancelled"

    async def status(self, run):
        async with self.db.engine.connect() as conn:
            rows = await auto_index_status(conn, run, self.kb)
        return rows[0] if rows else None

    async def complete(self, run):
        async with self.db.session_factory.begin() as session:
            record = await session.get(ProcessingRun, run)
            record.status = "completed"
            session.add(DocumentArtifact(
                document_id=record.document_id, processing_run_id=run, artifact_type="final_markdown",
                bucket="controlled-fixture", object_key=str(run), sha256="a" * 64, size_bytes=100,
                status="available", verified_at=record.created_at))

    async def due(self, run):
        async with self.db.engine.begin() as conn:
            await conn.execute(text("UPDATE auto_index_requests SET next_attempt_at=now() WHERE kb_id=:kb AND run_id=:run"),
                               {"kb": self.kb, "run": run})

    async def test_multi_upload_binding_wait_duplicate_and_index_retry(self):
        with pymupdf.open() as pdf:
            pdf.new_page().insert_text((50, 80), "An EEG spectral comparison.")
            content = pdf.tobytes()
        first, duplicate = await self.upload(content, count=2)
        manual, = await self.upload(content, auto=False)
        self.assertIsNone(await self.status(manual))
        self.assertEqual((await self.status(first))["status"], "awaiting_processing")
        self.assertFalse(await auto_index_once(self.db, self.settings))
        await self.complete(first)
        self.assertTrue(await auto_index_once(self.db, self.settings))
        self.assertEqual((await self.status(first))["reason"], "KB_EMBEDDING_NOT_BOUND")
        binding = select_model(self.settings, "embedding", "local", self.settings.EMBEDDING_MODEL).snapshot()
        async with self.db.engine.begin() as conn:
            await write_binding(conn, self.kb, binding)
        await self.due(first)
        with (patch("app.services.auto_index.make_minio_client"),
              patch("app.services.chunk_repository._read_minio_artifact_verified",
                    return_value="# Clinical signal\n\nEEG spectral comparison and performance metrics."),
              patch("app.services.vector_index_jobs.p5.publish_vectors", side_effect=RuntimeError("fixture interruption"))):
            self.assertTrue(await auto_index_once(self.db, self.settings))
            initial = await self.status(first)
            self.assertEqual((initial["status"], initial["chunk_build_status"]), ("queued", "completed"))
            self.assertEqual(initial["config"]["fingerprint"], binding["fingerprint"])
            await self.complete(duplicate)
            self.assertTrue(await auto_index_once(self.db, self.settings))
            self.assertEqual((await self.status(duplicate))["job_id"], initial["job_id"])
            self.assertFalse(await auto_index_once(self.db, self.settings))
            with patch("app.services.vector_index_jobs.p5.publish_vectors", side_effect=asyncio.CancelledError):
                with self.assertRaises(asyncio.CancelledError):
                    await index_job_once(self.db, self.settings)
            interrupted = await self.status(first)
            self.assertEqual((interrupted["status"], interrupted["job_id"]), ("running", initial["job_id"]))
            self.assertTrue(await index_job_once(self.db, self.settings))
            self.assertEqual((await self.status(first))["status"], "failed")
            async with self.db.engine.begin() as conn:
                await retry_auto_index(conn, self.kb, first)
            self.assertTrue(await auto_index_once(self.db, self.settings))
        retry = await self.status(first)
        self.assertNotEqual(retry["job_id"], initial["job_id"])
        with patch("app.services.vector_index_jobs.p5.publish_vectors"):
            self.assertTrue(await index_job_once(self.db, self.settings))
        self.assertTrue((await self.status(first))["retrieval_ready"])
        self.assertEqual((await self.status(first))["status"], "ready")
        summary = await self.client.get("/api/v1/studio/operations")
        self.assertEqual(summary.status_code, 200, summary.text)
        self.assertGreaterEqual(summary.json()["status_counts"]["vector_index_jobs"]["completed"], 1)
        models = await self.client.get("/api/v1/studio/model-observations")
        self.assertEqual(models.status_code, 200, models.text)
        self.assertEqual(models.json()["sample_limit"], 20)
        async with self.db.session_factory() as session:
            records = (await session.scalars(select(ProcessingRun.document_id).where(ProcessingRun.id.in_(self.runs)))).all()
        self.assertEqual(len(set(records)), 1)

    async def test_parse_failure_then_retry_and_membership_removed(self):
        with pymupdf.open() as pdf:
            pdf.new_page().insert_text((50, 80), "A synthetic table.")
            content = pdf.tobytes()
        run, = await self.upload(content)
        async with self.db.session_factory.begin() as session:
            record = await session.get(ProcessingRun, run)
            record.status = "failed"
            await session.execute(text("DELETE FROM knowledge_base_documents WHERE kb_id=:kb"), {"kb": self.kb})
        self.assertFalse(await auto_index_once(self.db, self.settings))
        self.assertEqual((await self.status(run))["status"], "cancelled")
        await self.complete(run)
        await self.due(run)
        await auto_index_once(self.db, self.settings)
        outcome = await self.status(run)
        self.assertEqual((outcome["status"], outcome["job_id"], outcome["retrieval_ready"]),
                         ("cancelled", None, False))
