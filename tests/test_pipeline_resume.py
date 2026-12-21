import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock, patch
from uuid import uuid4
from zipfile import ZipFile

from app.core.config import Settings
from app.services.document_pipeline_service import run_document_pipeline


class PipelineResumeTests(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = TemporaryDirectory()
        self.settings = Settings(DATA_DIR=Path(self.temp.name))
        self.bid, self.did = uuid4().hex, uuid4().hex
        self.result = self.settings.mineru_dir / self.bid / self.did
        self.output = self.settings.output_dir / self.bid / self.did
        pdf = self.settings.upload_dir / self.bid / f"{self.did}.pdf"
        pdf.parent.mkdir(parents=True)
        pdf.write_bytes(b"%PDF-test-input")
        self.settings.task_dir.mkdir()
        (self.settings.task_dir / f"{self.bid}.json").write_text(json.dumps({
            "batch_id": self.bid, "documents": [{"document_id": self.did, "filename": "resume.pdf"}],
        }))
        async def mineru(*args):
            self.result.mkdir(parents=True, exist_ok=True)
            with ZipFile(self.result / "result.zip", "w") as archive:
                archive.writestr("paper.md", "Extracted text")
        def extract(*args, **kwargs):
            extracted = self.result / "extracted"
            extracted.mkdir(exist_ok=True)
            (extracted / "paper.md").write_text("Extracted text")
            resource = {"markdown": "paper.md", "markdown_image_references": [],
                        "text_recovery_status": "no_damage"}
            (self.result / "result_manifest.json").write_text(json.dumps(resource))
            (self.result / "text_recovery_manifest.json").write_text("{}")
            return resource
        def minio(*args): (self.result / "minio_manifest.json").write_text("{}")
        def assets(*args): (self.output / "assets.md").write_text("Assets markdown")
        def captions(*args):
            if self.captions.call_count == 1:
                raise ConnectionError("VLM is temporarily unavailable")
            (self.result / "caption_manifest.json").write_text("{}")
        def final(*args, **kwargs):
            path = self.output / "final.md"
            path.write_text("Final markdown")
            return {"output_path": str(path)}
        self.mineru, self.extract = AsyncMock(side_effect=mineru), Mock(side_effect=extract)
        self.minio, self.assets = Mock(side_effect=minio), Mock(side_effect=assets)
        self.captions, self.final = Mock(side_effect=captions), Mock(side_effect=final)
        self.quality = Mock(return_value={"quality_status": "passed"})
        self.patches = []
        for name, replacement in (("_run_mineru", self.mineru), ("process_result", self.extract),
                                  ("upload_mineru_images", self.minio), ("build_asset_markdown", self.assets),
                                  ("caption_markdown_images", self.captions), ("finalize_markdown", self.final),
                                  ("_build_quality_report", self.quality)):
            patcher = patch("app.services.document_pipeline_service." + name, replacement)
            patcher.start()
            self.patches.append(patcher)

    async def asyncTearDown(self):
        for patcher in reversed(self.patches): patcher.stop()
        self.temp.cleanup()

    async def fail_once(self):
        with self.assertRaises(ConnectionError):
            await run_document_pipeline(self.settings, self.bid, self.did)

    async def test_resume_skips_verified_prefix_and_executes_failed_stage_onward(self):
        await self.fail_once()
        result = await run_document_pipeline(self.settings, self.bid, self.did)
        self.assertEqual("completed", result["status"])
        for work in (self.mineru, self.extract, self.minio, self.assets):
            self.assertEqual(1, work.call_count)
        self.assertEqual(2, self.captions.call_count)
        self.final.assert_called_once()
        self.quality.assert_called_once()
        self.assertTrue(all(stage["status"] == "completed" for stage in result["stages"].values()))

    async def test_damaged_prefix_output_rebuilds_that_stage_and_descendants(self):
        await self.fail_once()
        (self.output / "assets.md").write_text("Unexpected modification")
        await run_document_pipeline(self.settings, self.bid, self.did)
        self.assertEqual(1, self.mineru.call_count)
        self.assertEqual(1, self.extract.call_count)
        self.assertEqual(1, self.minio.call_count)
        self.assertEqual(2, self.assets.call_count)

    async def test_missing_zip_rebuilds_the_entire_dependency_chain(self):
        await self.fail_once()
        (self.result / "result.zip").unlink()
        await run_document_pipeline(self.settings, self.bid, self.did)
        for work in (self.mineru, self.extract, self.minio, self.assets):
            self.assertEqual(2, work.call_count)
        self.assertTrue(self.extract.call_args.kwargs["force"])

    async def test_corrupted_zip_is_replaced_on_retry(self):
        await self.fail_once()
        (self.result / "result.zip").write_bytes(b"broken ZIP")
        await run_document_pipeline(self.settings, self.bid, self.did)
        self.assertEqual(2, self.mineru.call_count)
        with ZipFile(self.result / "result.zip") as archive:
            self.assertIsNone(archive.testzip())
