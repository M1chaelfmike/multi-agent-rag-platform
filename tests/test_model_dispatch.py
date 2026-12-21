import unittest
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from fastapi import HTTPException, Request
from pydantic import SecretStr, ValidationError

from app.api.model_dispatch import search
from app.core.config import Settings
from app.schemas.model_dispatch import ModelSelection, SearchSelection
from app.services.model_registry import (
    ModelError, caption_settings, caption_snapshot, catalog, local_rerank_inputs, model_status, public_snapshot,
    select_model, select_paired_reranker, validate_reranking,
)
from app.services.vector_index_jobs import collection_for_snapshot, get_compatibility, legacy_model
from app.services.vlm_caption_parallel import _cache_key
from app.services.vlm_caption_service import B4_LEGACY_PROMPT_VERSION, B4_PROMPT_VERSION


class ModelDispatchTests(unittest.TestCase):
    def setUp(self):
        self.settings = Settings(_env_file=None, VLM_API_KEY=SecretStr("test-token"))

    def test_browser_cannot_override_endpoint_or_submit_unlisted_vision_model(self):
        with self.assertRaises(ValidationError):
            ModelSelection(provider="local", model="qwen3.5-4b", endpoint="https://example.com/v1")
        with self.assertRaisesRegex(ModelError, "MODEL_NOT_ALLOWED_FOR_PURPOSE"):
            select_model(self.settings, "vlm_caption", "local", "qwen3-embedding-0.6b")

    def test_snapshot_replays_original_provider_options(self):
        model = select_model(self.settings, "vlm_caption", "local", "qwen3.5-4b")
        snap = caption_snapshot(model, self.settings, concurrency=2, retries=4)
        new_settings = self.settings.model_copy(update={"VLM_MAX_RETRIES": 0, "VLM_MODEL": "new-cloud-default"})
        resumed = caption_settings(new_settings, snap)
        self.assertEqual((resumed.VLM_MODEL, resumed.VLM_PROVIDER_ID, resumed.VLM_MAX_CONCURRENCY,
                          resumed.VLM_MAX_RETRIES), ("qwen3.5-4b", "local", 2, 4))
        self.assertEqual(resumed.VLM_PROMPT_VERSION, B4_PROMPT_VERSION)
        legacy_snapshot = {**snap, "prompt_version": B4_LEGACY_PROMPT_VERSION}
        self.assertEqual(caption_settings(new_settings, legacy_snapshot).VLM_PROMPT_VERSION,
                         B4_LEGACY_PROMPT_VERSION)
        self.assertNotIn("endpoint", public_snapshot(snap))
        self.assertNotIn("test-token", repr(snap))
        with self.assertRaisesRegex(ModelError, "MODEL_SNAPSHOT_CONFIGURATION_CHANGED"):
            caption_settings(new_settings.model_copy(update={"LLAMA_SWAP_BASE_URL": "http://localhost:8888/v1"}), snap)

    def test_provider_changes_caption_checkpoint_and_same_dimension_collection(self):
        base = dict(image_sha="x", image_ref="images/a.png", payload={"model": "same"},
                    api_base="https://example.com/v1", prompt_version="B4")
        self.assertNotEqual(_cache_key(**base, model_fingerprint="provider1"),
                            _cache_key(**base, model_fingerprint="provider2"))
        legacy = legacy_model(self.settings).snapshot()
        cloud = select_model(self.settings, "embedding", "cloud", "BAAI/bge-m3").snapshot()
        self.assertEqual(legacy["dimension"], cloud["dimension"])
        self.assertNotEqual(collection_for_snapshot(legacy), collection_for_snapshot(cloud))
        source = uuid4()
        row = dict(id=uuid4(), vector_scope_id=uuid4(), source_file_id=source, document_id=uuid4(),
                   chunk_build_id=uuid4(), collection_name=collection_for_snapshot(legacy),
                   chunk_count=83, status="ready", config=legacy)
        self.assertEqual(get_compatibility(self.settings, [row], source, legacy)["state"], "compatible")
        self.assertEqual(get_compatibility(self.settings, [row], source, cloud)["state"], "rebuild_required")
        self.assertEqual(get_compatibility(self.settings, [row], uuid4(), cloud)["state"], "kb_model_conflict")

    def test_rerank_requires_unique_indices_and_finite_scores(self):
        rows = [{"index": 1, "relevance_score": .8}, {"index": 0, "relevance_score": .1}]
        self.assertEqual(validate_reranking({"results": rows}, 2), [(1, .8), (0, .1)])
        for invalid in ([rows[0], rows[0]], [rows[0], {"index": 0, "relevance_score": float("nan")}],
                        [rows[0], {"index": 2, "relevance_score": .2}]):
            with self.assertRaises(ModelError):
                validate_reranking({"results": invalid}, 2)
        with self.assertRaises(ValidationError):
            SearchSelection(query="ECG", mode="vector", candidate_top_k=3, final_top_k=5)

    def test_local_reranker_uses_bounded_unicode_text(self):
        query = "心电信号 ECG"
        table = "<table><tr><td>" + "实际波形" * 120 + "</td></tr></table>"
        self.assertEqual(local_rerank_inputs(query, ["短文本"]), ["短文本"])
        excerpt, = local_rerank_inputs(query, [table])
        self.assertNotIn("<td>", excerpt)
        self.assertLessEqual(len((query + excerpt).encode("utf-8")), 448)
        with self.assertRaisesRegex(ModelError, "LOCAL_RERANK_QUERY_EXCEEDS_PAIR_LIMIT"):
            local_rerank_inputs("长查询" * 100, [table])

    def test_siliconflow_catalog_has_active_same_family_pairs_and_inactive_bce(self):
        cloud = [entry for entry in catalog(self.settings) if entry.provider == "cloud"]
        embeddings = [entry for entry in cloud if entry.purpose == "embedding" and not entry.deprecated]
        rankers = [entry for entry in cloud if entry.purpose == "reranker" and not entry.deprecated]
        self.assertEqual((len(embeddings), len(rankers)), (8, 6))
        cases = {
            "Qwen/Qwen3-Embedding-0.6B": (1024, "Qwen/Qwen3-Reranker-0.6B"),
            "Qwen/Qwen3-Embedding-4B": (2560, "Qwen/Qwen3-Reranker-4B"),
            "Qwen/Qwen3-Embedding-8B": (4096, "Qwen/Qwen3-Reranker-8B"),
            "Qwen/Qwen3-VL-Embedding-8B": (4096, "Qwen/Qwen3-VL-Reranker-8B"),
            "BAAI/bge-m3": (1024, "BAAI/bge-reranker-v2-m3"),
            "Pro/BAAI/bge-m3": (1024, "Pro/BAAI/bge-reranker-v2-m3"),
            "BAAI/bge-large-zh-v1.5": (1024, "BAAI/bge-reranker-v2-m3"),
            "BAAI/bge-large-en-v1.5": (1024, "BAAI/bge-reranker-v2-m3"),
        }
        for model in embeddings:
            self.assertEqual((model.dimension, model.paired_reranker), cases[model.model])
            matched = select_paired_reranker(self.settings, model.snapshot(), "cloud", model.paired_reranker)
            self.assertEqual((matched.endpoint, matched.model), (model.endpoint, model.paired_reranker))
        old = next(entry for entry in cloud if entry.model == "netease-youdao/bce-embedding-base_v1")
        self.assertEqual(model_status(old)["status"], "deprecated")
        with self.assertRaisesRegex(ModelError, "MODEL_DEPRECATED"):
            select_model(self.settings, "embedding", "cloud", old.model)

    def test_custom_cloud_uses_explicit_pair_only(self):
        custom = self.settings.model_copy(update={
            "CDP_CLOUD_RETRIEVAL_URL": "https://example.com/v1",
            "CDP_CLOUD_RETRIEVAL_API_KEY": SecretStr("custom-token"),
            "CDP_CLOUD_EMBEDDING_MODEL": "custom-embedding",
            "CDP_CLOUD_RERANK_MODEL": "custom-reranker",
        })
        embedder = select_model(custom, "embedding", "cloud", "custom-embedding")
        ranker = select_paired_reranker(custom, embedder.snapshot(), "cloud", "custom-reranker")
        self.assertEqual(ranker.endpoint, embedder.endpoint)
        with self.assertRaisesRegex(ModelError, "MODEL_NOT_ALLOWED_FOR_PURPOSE"):
            select_model(custom, "embedding", "cloud", "Qwen/Qwen3-Embedding-4B")

    def test_legacy_snapshot_identity_ignores_pair_metadata(self):
        model = select_model(self.settings, "embedding", "cloud", "BAAI/bge-m3")
        snapshot = model.snapshot()
        self.assertNotIn("context_tokens", snapshot)
        self.assertNotIn("paired_reranker", snapshot)
        self.assertEqual(snapshot["fingerprint"], "953a1f9f2dadcb5d3e12f8aa35bcec3e9713e5173ad9297ab1b89ab62dca6f6e")


class SearchPairTests(unittest.IsolatedAsyncioTestCase):
    async def test_mismatched_pair_is_refused_before_retrieval(self):
        settings = Settings(_env_file=None, VLM_API_KEY=SecretStr("test-token"))
        embedding = select_model(settings, "embedding", "cloud", "BAAI/bge-m3")
        scope = {"model_config": embedding.snapshot(), "config": None}
        for provider, model in (
            ("cloud", "Pro/BAAI/bge-reranker-v2-m3"),
            ("cloud", "Qwen/Qwen3-Reranker-0.6B"),
            ("local", "bge-reranker-v2-m3"),
        ):
            with self.subTest(provider=provider, model=model), patch(
                "app.api.model_dispatch.get_database_manager"
            ), patch("app.api.model_dispatch.load_scope", AsyncMock(return_value=scope)), patch(
                "app.api.model_dispatch.retrieve", AsyncMock()
            ) as retrieve:
                payload = SearchSelection(query="ECG", reranker={"provider": provider, "model": model})
                with self.assertRaises(HTTPException) as rejected:
                    await search(uuid4(), payload, Request({"type": "http", "headers": []}), settings)
                self.assertEqual((rejected.exception.status_code, rejected.exception.detail),
                                 (409, "SEARCH_RERANKER_PAIR_MISMATCH"))
                retrieve.assert_not_awaited()
