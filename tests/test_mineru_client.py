
import io
import tempfile
import unittest
import zipfile
from pathlib import Path

import httpx

from app.core.config import Settings
from app.services.mineru_client import MinerUClient


class TestMinerUClient(unittest.IsolatedAsyncioTestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

        self.settings = Settings(
            MINERU_API_BASE_URL="http://127.0.0.1:18080",
            MINERU_BACKEND="pipeline",
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    async def test_submit_pdf(self):
        path = self.root / "paper.pdf"
        path.write_bytes(b"%PDF-1.4\nmock")

        def handler(request: httpx.Request):
            self.assertEqual(request.method, "POST")
            self.assertEqual(request.url.path, "/tasks")

            self.assertIn(
                b'filename="paper.pdf"',
                request.content,
            )
            self.assertIn(
                b'name="response_format_zip"',
                request.content,
            )
            self.assertNotIn(b'name="server_url"', request.content)

            return httpx.Response(
                202,
                json={
                    "task_id": "task-123",
                    "status": "pending",
                },
            )

        transport = httpx.MockTransport(handler)

        async with MinerUClient(
            self.settings,
            transport=transport,
        ) as mineru:
            result = await mineru.submit_pdf(path)

        self.assertEqual(result["task_id"], "task-123")

    async def test_vlm_backend_submits_the_configured_endpoint(self):
        path = self.root / "paper.pdf"
        path.write_bytes(b"%PDF-1.4\nmock")
        settings = self.settings.model_copy(update={
            "MINERU_BACKEND": "vlm-http-client",
            "MINERU_VLM_SERVER_URL": "http://llama-fixture:7000/",
        })

        def handler(request):
            self.assertIn(b'name="backend"\r\n\r\nvlm-http-client\r\n', request.content)
            self.assertIn(b'name="server_url"', request.content)
            self.assertIn(b'http://llama-fixture:7000\r\n', request.content)
            return httpx.Response(202, json={"task_id": "fixture"})

        async with MinerUClient(settings, transport=httpx.MockTransport(handler)) as client:
            self.assertEqual((await client.submit_pdf(path))["task_id"], "fixture")

    async def test_get_status(self):

        def handler(request: httpx.Request):
            self.assertEqual(
                request.url.path,
                "/tasks/task-123",
            )
            return httpx.Response(
                200,
                json={
                    "task_id": "task-123",
                    "status": "processing",
                },
            )

        async with MinerUClient(
            self.settings,
            httpx.MockTransport(handler),
        ) as mineru:
            result = await mineru.get_task("task-123")

        self.assertEqual(result["status"], "processing")

    async def test_download_zip(self):

        content = io.BytesIO()

        with zipfile.ZipFile(content, "w") as archive:
            archive.writestr(
                "paper.md",
                "# Hello MinerU",
            )

        def handler(request: httpx.Request):
            return httpx.Response(
                200,
                content=content.getvalue(),
                headers={"content-type": "application/zip"},
            )

        destination = self.root / "result.zip"

        async with MinerUClient(
            self.settings,
            httpx.MockTransport(handler),
        ) as mineru:
            result = await mineru.download_zip(
                "task-123",
                destination,
            )

        self.assertTrue(result.is_file())

        with zipfile.ZipFile(result) as archive:
            self.assertEqual(
                archive.read("paper.md"),
                b"# Hello MinerU",
            )

    async def test_result_not_ready(self):

        def handler(request: httpx.Request):
            return httpx.Response(
                202,
                json={"detail": "Processing"},
            )

        destination = self.root / "result.zip"

        async with MinerUClient(
            self.settings,
            httpx.MockTransport(handler),
        ) as mineru:
            with self.assertRaises(RuntimeError):
                await mineru.download_zip(
                    "task-123",
                    destination,
                )

        self.assertFalse(destination.exists())
        self.assertFalse(
            (self.root / "result.zip.part").exists()
        )


if __name__ == "__main__":
    unittest.main()
