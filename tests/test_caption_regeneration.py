import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from uuid import uuid4
from zipfile import ZipFile

import httpx
from fastapi import FastAPI
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.processing_runs import router
from app.core.config import Settings, get_settings
from app.db.session import DatabaseManager, get_db_session
from app.db.settings import DatabaseSettings
from app.models.business import BatchDocument, Document, DocumentArtifact, ProcessingRun, SourceFile, UploadBatch
from app.services.caption_regeneration import StagedRun, recaption_image_count, stage_caption_run
from app.services.document_pipeline_service import run_document_pipeline
from app.services.live_artifact_publication import stable_live_run_id
from app.services.p3_durable_queue import PIPELINE_VERSION, RECAPTION_PIPELINE_VERSION
from app.services.p3_worker_runtime import claim_next_live_run
from app.services.vlm_caption_service import caption_markdown_images


class CaptionRegenerationTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.settings = Settings(
            _env_file=None, DATA_DIR=Path(temp.name), VLM_PROVIDER_ID="local",
            VLM_RECAPTION_SOURCE=str(uuid4()), VLM_CAPTION_LANGUAGE="en", VLM_MODEL="test-recaption",
            VLM_API_BASE_URL="http://127.0.0.1:19292/v1", VLM_MAX_RETRIES=1,
        )
        self.source = BatchDocument(id=uuid4(), batch_id=uuid4(), document_id=uuid4(),
                                    original_filename="paper.pdf", position=0)
        batch, occurrence = self.source.batch_id.hex, self.source.id.hex
        source_upload = self.settings.upload_dir / batch
        source_upload.mkdir(parents=True)
        pdf = b"%PDF-1.4\nfixture"
        (source_upload / (occurrence + ".pdf")).write_bytes(pdf)
        self.pdf = SourceFile(sha256=hashlib.sha256(pdf).hexdigest(), size_bytes=len(pdf))

        source_dir = self.settings.mineru_dir / batch / occurrence
        extracted = source_dir / "extracted"
        (extracted / "images").mkdir(parents=True)
        self.image = b"image fixture without network"
        self.image_file = hashlib.sha256(self.image).hexdigest() + ".png"
        (extracted / "images" / "figure.png").write_bytes(self.image)
        (extracted / "full.md").write_text(
            "# Manuscript\n\nThe recovery procedure uses the observed morphology.\n\n![](images/figure.png)\n",
            encoding="utf-8",
        )
        manifest = {"batch_id": batch, "document_id": occurrence, "markdown": "full.md",
                    "markdown_image_references": ["images/figure.png"]}
        (source_dir / "result_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        with ZipFile(source_dir / "result.zip", "w") as archive:
            archive.writestr("full.md", "saved parse")
        zipped = (source_dir / "result.zip").read_bytes()
        self.zip = DocumentArtifact(sha256=hashlib.sha256(zipped).hexdigest(), size_bytes=len(zipped))

        self.old_output = self.settings.output_dir / batch / occurrence
        self.old_output.mkdir(parents=True)
        self.old_final = "# Historical artifact\n\n> **Original description kept for comparison.**\n"
        (self.old_output / "final.md").write_text(self.old_final, encoding="utf-8")
        (self.old_output / "assets_with_table_descriptions.md").write_text(
            "# Manuscript\n\nThe recovery procedure uses the observed morphology.\n\n"
            f"![]({self.settings.ASSET_BASE_URL}/api/v1/assets/documents/{batch}/{occurrence}/images/{self.image_file})\n"
            "\n> **Table description:** Preserved interpretation.\n",
            encoding="utf-8",
        )
        self.staged = StagedRun(uuid4(), uuid4(), [])

    def _write_asset_manifest(self, settings, batch, occurrence):
        manifest = {"batch_id": batch, "document_id": occurrence, "bucket": settings.MINIO_BUCKET,
                    "image_count": 1, "images": [{"source": "images/figure.png",
                    "object_key": f"documents/{batch}/{occurrence}/images/{self.image_file}"}]}
        path = settings.mineru_dir / batch / occurrence / "minio_manifest.json"
        path.write_text(json.dumps(manifest), encoding="utf-8")

    async def test_regenerates_english_without_reparsing_or_rewriting_previous_result(self):
        self.assertEqual(recaption_image_count(self.settings, self.source), 1)
        await stage_caption_run(self.settings, self.source, self.pdf, self.zip, self.staged)
        requests = []

        def model_response(request):
            payload = json.loads(request.content)
            requests.append(payload)
            contents = payload["messages"][0]["content"]
            self.assertTrue(any("Write the entire description in English." in entry.get("text", "")
                                for entry in contents))
            caption = "该图片展示不同的流程和主要步骤。" if len(requests) == 1 else "The figure illustrates the recorded signal and the classification workflow."
            return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": caption}}]})

        def caption(settings, batch, occurrence):
            return caption_markdown_images(settings, batch, occurrence, transport=httpx.MockTransport(model_response))

        with (patch("app.services.document_pipeline_service._run_mineru") as mineru,
              patch("app.services.document_pipeline_service.process_result") as extraction,
              patch("app.services.document_pipeline_service.describe_markdown_tables") as tables,
              patch("app.services.document_pipeline_service.upload_mineru_images", self._write_asset_manifest),
              patch("app.services.document_pipeline_service.caption_markdown_images", caption),
              patch("app.services.vlm_caption_parallel.asyncio.sleep", return_value=None)):
            result = await run_document_pipeline(self.settings, self.staged.batch_id.hex, self.staged.occurrence_id.hex)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(len(requests), 2)
        mineru.assert_not_called()
        extraction.assert_not_called()
        tables.assert_not_called()
        actual = Path(result["final_markdown"]).read_text(encoding="utf-8")
        self.assertIn("The recovery procedure uses the observed morphology.", actual)
        self.assertIn("Table description:** Preserved interpretation.", actual)
        self.assertIn("Image description:** The figure illustrates", actual)
        self.assertNotIn("该图片展示", actual)
        self.assertIn(f"/{self.staged.batch_id.hex}/{self.staged.occurrence_id.hex}/images/", actual)
        self.assertEqual((self.old_output / "final.md").read_text(encoding="utf-8"), self.old_final)

    async def test_recaption_refuses_to_reparse_if_reused_zip_is_tampered(self):
        await stage_caption_run(self.settings, self.source, self.pdf, self.zip, self.staged)
        path = self.settings.mineru_dir / self.staged.batch_id.hex / self.staged.occurrence_id.hex / "result.zip"
        path.write_bytes(b"invalid")
        with patch("app.services.document_pipeline_service._run_mineru") as mineru:
            with self.assertRaisesRegex(ValueError, "RECAPTION_SOURCE_CHECKPOINT_INVALID"):
                await run_document_pipeline(self.settings, self.staged.batch_id.hex, self.staged.occurrence_id.hex)
            mineru.assert_not_called()

    @unittest.skipUnless(os.environ.get("P3_RUN_DB_INTEGRATION") == "1", "Set P3_RUN_DB_INTEGRATION=1")
    async def test_api_enqueues_an_idempotent_version_only_the_updated_worker_can_claim(self):
        database = DatabaseManager(DatabaseSettings())
        try:
            await database.probe()
            async with database.engine.connect() as connection:
                outer = await connection.begin()
                try:
                    await self._check_api_and_queue(connection)
                finally:
                    await outer.rollback()
        finally:
            await database.dispose()

    async def _check_api_and_queue(self, connection):
        source_id = stable_live_run_id(self.source.batch_id, self.source.id)
        self.source.status = "local_registered"
        now = datetime.now(timezone.utc)
        def session():
            return AsyncSession(bind=connection, expire_on_commit=False, join_transaction_mode="create_savepoint")
        async with session() as tx, tx.begin():
            tx.add(self.pdf)
            await tx.flush()
            tx.add(Document(id=self.source.document_id, source_file_id=self.pdf.id))
            tx.add(UploadBatch(id=self.source.batch_id, status="local_registered", total_documents=1))
            await tx.flush()
            tx.add(self.source)
            tx.add(ProcessingRun(id=source_id, document_id=self.source.document_id, status="completed",
                                 processing_fingerprint="live-unpinned-v1:" + self.source.id.hex,
                                 pipeline_version=PIPELINE_VERSION))
            await tx.flush()
            for kind in ("final_markdown", "result_zip"):
                tx.add(DocumentArtifact(
                    processing_run_id=source_id, document_id=self.source.document_id, artifact_type=kind,
                    bucket="test-artifacts", object_key=f"{source_id}/{kind}", sha256=self.zip.sha256,
                    size_bytes=self.zip.size_bytes, status="available", verified_at=now,
                ))

        app = FastAPI()
        app.include_router(router, prefix="/api/v1")
        async def dependency():
            async with session() as tx:
                yield tx
        app.dependency_overrides[get_db_session] = dependency
        app.dependency_overrides[get_settings] = lambda: self.settings
        url = f"/api/v1/processing-runs/{source_id}"
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            with patch.dict(os.environ, {"CDP_P3_EXECUTION_MODE": "durable"}):
                self.assertEqual((await client.get(url)).json()["caption_regeneration_image_count"], 1)
                payload = {"provider": "local", "model": self.settings.CDP_LOCAL_VLM_MODEL,
                           "language": "en", "request_id": str(uuid4())}
                endpoint = url + "/regenerate-captions"
                accepted = await client.post(endpoint, json=payload)
                self.assertEqual(accepted.status_code, 202, accepted.text)
                new_run = accepted.json()["run_id"]
                self.assertNotEqual(new_run, str(source_id))
                self.assertEqual((await client.post(endpoint, json=payload)).json(), accepted.json())
                self.assertEqual((await client.post(endpoint, json={**payload, "language": "zh"})).status_code, 409)
                config = (await client.get(f"/api/v1/processing-runs/{new_run}")).json()["model_config"]
                self.assertEqual((config["caption_language"], config["regenerated_from_run_id"]), ("en", str(source_id)))

        async with session() as tx, tx.begin():
            runs = (await tx.scalars(select(ProcessingRun).where(ProcessingRun.document_id == self.source.document_id))).all()
            self.assertEqual({row.status for row in runs}, {"queued", "completed"})
            self.assertEqual(len(runs), 2)
            self.assertFalse(any(row.status == "queued" and row.pipeline_version == PIPELINE_VERSION for row in runs))
            claim = await claim_next_live_run(tx, worker_id="isolated-caption-test")
            self.assertEqual((str(claim.run_id), claim.pipeline_version), (new_run, RECAPTION_PIPELINE_VERSION))
