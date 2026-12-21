import asyncio
import json
from tempfile import TemporaryDirectory
from pathlib import Path
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import patch
from uuid import uuid4

import httpx
from pydantic import SecretStr

from app.services.model_registry import Model, ModelError, post_model, registry_observations
from app.services.operations_observations import aggregate_captions, run_observation
from app.services.p5_vector_index import embed_texts
from app.services.provider_retry import retry_after


class ModelObservationsTest(IsolatedAsyncioTestCase):
    async def test_same_model_bounded_retry_and_unknown_tokens(self):
        attempts = []
        model = Model("cloud", "controlled-reranker", "reranker", "siliconflow_rerank",
                      "http://fixture.test", SecretStr(""))

        def respond(request):
            attempts.append(json.loads(request.content)["model"])
            if len(attempts) == 1:
                return httpx.Response(429, headers={"Retry-After": "0"})
            return httpx.Response(200, json={"results": [], "usage": {"total_tokens": 11}})

        client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
        with patch("app.services.model_registry.httpx.AsyncClient", return_value=client):
            self.assertEqual((await post_model(model, "rerank", {"model": model.model}, 2))["results"], [])
        self.assertEqual(attempts, [model.model, model.model])
        sample = next(row for row in registry_observations() if row["model"] == model.model)
        self.assertEqual([sample[key] for key in ("requests", "success", "failures", "retries", "total_tokens")],
                         [2, 1, 1, 1, 11])
        self.assertNotIn("prompt_tokens", sample)

    async def test_local_probe_timeout_and_no_retry_before_long_provider_wait(self):
        async def slow(_request):
            await asyncio.sleep(10)

        local = Model("local", "controlled-timeout", "vlm_caption", "openai_vlm",
                      "http://fixture.test", SecretStr(""))
        client = httpx.AsyncClient(transport=httpx.MockTransport(slow))
        with patch("app.services.model_registry.httpx.AsyncClient", return_value=client):
            with self.assertRaisesRegex(ModelError, "PROVIDER_TIMEOUT"):
                await post_model(local, "chat/completions", {}, .1)
        sample = next(row for row in registry_observations() if row["model"] == local.model)
        self.assertEqual([sample[key] for key in ("requests", "failures", "timeouts", "retries")], [1, 1, 1, 0])

        attempts = []

        def unavailable(request):
            attempts.append(request)
            return httpx.Response(429, headers={"Retry-After": "60"})

        with self.assertRaisesRegex(ValueError, "P5_EMBEDDING_TRANSIENT_FAILURE_EXHAUSTED"):
            embed_texts(["test"], base_url="http://127.0.0.1", model="local-embedding",
                        token="", dimension=2, timeout=1, transport=httpx.MockTransport(unavailable))
        self.assertEqual(len(attempts), 1)
        with patch("app.services.provider_retry.time.time", return_value=0):
            self.assertEqual(retry_after("Thu, 01 Jan 1970 00:00:04 GMT"), 4)


class ProcessingObservationTest(TestCase):
    def test_manifest_stages_counters_and_provider_reported_tokens(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            settings = SimpleNamespace(output_dir=root / "output", mineru_dir=root / "mineru")
            occurrence = SimpleNamespace(batch_id=uuid4(), id=uuid4())
            relative = Path(occurrence.batch_id.hex) / occurrence.id.hex
            checkpoint = settings.output_dir / relative / "pipeline_state.json"
            progress = root / "vlm_checkpoints" / relative / "progress.json"
            caption = settings.mineru_dir / relative / "caption_manifest.json"
            for path, content in (
                (checkpoint, {"stages": {"mineru": {"started_at": "2026-11-30T00:00:00+00:00",
                                                    "completed_at": "2026-11-30T00:00:01.25+00:00"},
                                         "vlm_captions": {"started_at": "unknown"}}}),
                (progress, {"total_images": 2, "completed_images": 2, "failed_images": 0}),
                (caption, {"status": "completed", "images": [{"duration_seconds": 1, "prompt_tokens": 0},
                                                              {"duration_seconds": .5}]}),
            ):
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps(content), encoding="utf-8")
            result = run_observation(occurrence, settings)
            self.assertEqual(result["stage_timings_ms"], {"mineru": 1250})
            self.assertEqual(result["image_progress"], {"total_images": 2, "completed_images": 2, "failed_images": 0})
            self.assertEqual(aggregate_captions(settings, [("local", "vision", occurrence)])[0],
                             {"provider": "local", "model": "vision", "purpose": "vlm_caption",
                              "successful_images": 2, "average_success_ms": 750,
                              "prompt_tokens": 0, "completion_tokens": None})
