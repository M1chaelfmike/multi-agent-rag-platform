import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from uuid import uuid4

import httpx

from app.core.config import Settings
from app.services.vlm_caption_service import B4_LEGACY_PROMPT_VERSION, caption_markdown_images


class CaptionResumeTests(TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.settings = Settings(DATA_DIR=Path(self.temp.name), VLM_API_KEY="test-key",
                                 VLM_API_BASE_URL="http://test-vlm/v1", VLM_MODEL="test-model")
        self.bid, self.did = uuid4().hex, uuid4().hex
        self.result = self.settings.mineru_dir / self.bid / self.did
        self.images = self.result / "extracted" / "images"
        self.images.mkdir(parents=True)
        (self.images / "one.png").write_bytes(b"image-one")
        (self.images / "two.png").write_bytes(b"image-two")
        (self.result / "extracted" / "paper.md").write_text(
            "![](images/one.png)\nFigure 1: First figure.\n\n"
            "![](images/two.png)\nFigure 2: Second figure.\n", encoding="utf-8")
        (self.result / "result_manifest.json").write_text(json.dumps({
            "batch_id": self.bid, "document_id": self.did, "markdown": "paper.md",
            "markdown_image_references": ["images/one.png", "images/two.png"],
        }))

    def success(self, request):
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop",
                                                     "message": {"content": "Figure description"}}]})

    def test_partial_success_is_saved_and_only_unfinished_image_is_requested(self):
        calls = []
        def flaky(request):
            calls.append(json.loads(request.content))
            return self.success(request) if len(calls) == 1 else httpx.Response(503)
        with self.assertRaisesRegex(RuntimeError, "VLM_B4_PARTIAL_FAILURE"):
            caption_markdown_images(self.settings, self.bid, self.did, httpx.MockTransport(flaky))
        self.assertFalse((self.result / "caption_manifest.json").exists())
        checkpoints = self.settings.DATA_DIR / "vlm_checkpoints" / self.bid / self.did
        progress = json.loads((checkpoints / "progress.json").read_text())
        self.assertEqual((1, 1), (progress["completed_images"], progress["failed_images"]))
        self.assertEqual(1, len(list((checkpoints / "images").glob("*.json"))))
        retried = []
        def restored(request):
            retried.append(request)
            return self.success(request)
        result = caption_markdown_images(self.settings, self.bid, self.did, httpx.MockTransport(restored))
        self.assertEqual(1, len(retried))
        self.assertEqual(2, result["captioned_images"])

    def test_changed_image_invalidates_only_its_own_caption(self):
        caption_markdown_images(self.settings, self.bid, self.did, httpx.MockTransport(self.success))
        (self.images / "one.png").write_bytes(b"changed-image")
        calls = []
        def capture(request):
            calls.append(request)
            return self.success(request)
        result = caption_markdown_images(self.settings, self.bid, self.did, httpx.MockTransport(capture))
        self.assertEqual(1, len(calls))
        self.assertEqual(2, result["captioned_images"])

    def test_provider_change_invalidates_cached_requests(self):
        caption_markdown_images(self.settings, self.bid, self.did, httpx.MockTransport(self.success))
        self.settings.VLM_API_BASE_URL = "http://another-vlm/v1"
        calls = []
        def capture(request):
            calls.append(request)
            return self.success(request)
        caption_markdown_images(self.settings, self.bid, self.did, httpx.MockTransport(capture))
        self.assertEqual(2, len(calls))

    def test_each_image_follows_nearby_prose_and_language_changes_invalidate_its_cache(self):
        paper = self.result / "extracted" / "paper.md"
        english = "The measured signal and the reference show a similar periodic pattern."
        chinese = "本节对照实验观测曲线与参考曲线在各时间点的变化。"
        template = (
            "{}\n![](images/one.png)\n图 1：观测波形。\n\n"
            + "\n" * 14
            + chinese + "\n![](images/two.png)\nFigure 2: Reference waveform.\n"
        )
        paper.write_text(template.format(english), encoding="utf-8")
        calls = []

        def response(request):
            payload = json.loads(request.content)
            instruction = payload["messages"][0]["content"][0]["text"]
            calls.append(instruction)
            caption = "Two curves are visible." if "Write the entire description in English" in instruction else "图中有两条曲线。"
            return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": caption}}]})

        transport = httpx.MockTransport(response)
        result = caption_markdown_images(self.settings, self.bid, self.did, transport)
        self.assertEqual([("en", "Two curves are visible."), ("zh", "图中有两条曲线。")],
                         [(item["language"], item["caption"]) for item in result["images"]])
        self.assertTrue(all(english not in prompt and chinese not in prompt for prompt in calls))
        self.assertTrue(any("图 1：观测波形。" in prompt for prompt in calls))

        calls.clear()
        paper.write_text(template.format(chinese), encoding="utf-8")
        result = caption_markdown_images(self.settings, self.bid, self.did, transport)
        self.assertEqual(["zh", "zh"], [item["language"] for item in result["images"]])
        self.assertEqual(1, len(calls))

    def test_figure_caption_then_document_language_are_used_without_nearby_prose(self):
        (self.result / "extracted" / "paper.md").write_text(
            "This document describes the response of the system over time.\n" + "\n" * 14
            + "![](images/one.png)\n图 1 观测与参考曲线。\n\n![](images/two.png)\n",
            encoding="utf-8",
        )
        result = caption_markdown_images(self.settings, self.bid, self.did, httpx.MockTransport(self.success))
        self.assertEqual(["zh", "en"], [item["language"] for item in result["images"]])

    def test_legacy_snapshot_keeps_its_prompt_and_can_resume_from_cache(self):
        settings = self.settings.model_copy(update={"VLM_PROMPT_VERSION": B4_LEGACY_PROMPT_VERSION})
        calls = []

        def capture(request):
            calls.append(json.loads(request.content)["messages"][0]["content"][0]["text"])
            return self.success(request)

        transport = httpx.MockTransport(capture)
        result = caption_markdown_images(settings, self.bid, self.did, transport)
        self.assertEqual(B4_LEGACY_PROMPT_VERSION, result["prompt_version"])
        self.assertTrue(all("使用中文，输出" in prompt for prompt in calls))
        self.assertNotIn("language", result["images"][0])
        caption_markdown_images(settings, self.bid, self.did, transport)
        self.assertEqual(2, len(calls))
