"""V4 S7 supplementary tests: Model lifecycle (Enabled / Hidden / Disabled) & existing KB availability."""
from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase, TestCase, skipUnless
from unittest.mock import patch
from uuid import UUID, uuid4

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient, MockTransport, Response
from pydantic import SecretStr
from sqlalchemy import text

from app.api import documents, knowledge_bases, model_dispatch, model_management, processing_runs
from app.core.config import Settings, get_settings
from app.db.session import get_db_session
from app.schemas.model_dispatch import ModelDraft, ModelPatch
from app.services import model_directory as registry
from app.services.auto_index import auto_index_once, record_auto_index_requests
from app.services.embedding_rebuilds import embedding_rebuild_once
from app.services.kb_embedding import read_binding
from app.services.live_artifact_publication import UNPINNED_PREFIX, stable_live_run_id
from app.services.model_availability import (
    ModelUnavailableError,
    evaluate_model_row,
    is_legacy_unverified_v1_compat,
    lifecycle_state_for_row,
)
from app.services.model_dispatch import write_caption_snapshots
from app.services.model_registry import caption_snapshot
from app.services.p3_durable_queue import PIPELINE_VERSION
from app.services.p3_worker_runtime import claim_next_live_run, execute_claimed_run
from app.services.p5_vector_search import load_scope
from app.services.vector_index_jobs import index_job_once, submit_job
from tests.fixtures.v4_s3_database import client_with_fixture
from tests.test_kb_embedding_integration import seed_index
from tests.test_v4_s3_model_registry import AUTH, OPERATOR, OPERATOR_TOKEN, fixture_database


class LifecycleSemanticsUnitTests(TestCase):
    """Offline unit tests verifying Enabled / Hidden / Disabled separation and structured errors."""

    def _row(self, **overrides):
        base = {
            "id": uuid4(),
            "provider_id": "local",
            "api_model_name": "qwen3-embedding-0.6b",
            "display_name": "Qwen3 Embedding",
            "capability": "embedding",
            "origin": "user",
            "enabled": True,
            "visible": True,
            "is_default": False,
            "verification_status": "verified",
            "verified_at": "2026-12-10T00:00:00Z",
            "verified_policy": None,
            "verification_error": None,
            "semantic_conflict": False,
            "model_metadata": {"dimension": 1024},
            "legacy_dimensions": [],
            "row_version": 2,
        }
        base.update(overrides)
        return base

    def test_hidden_is_usable_for_existing_while_disabled_raises_structured_error(self):
        settings = Settings(_env_file=None, CDP_LOCAL_MODEL_API_KEY=SecretStr("local-key"))
        from app.services.model_availability import model_policy_digest
        from app.services.model_registry import provider_model

        sample_model = provider_model(settings, "local", "embedding", "qwen3-embedding-0.6b", dimension=1024)
        digest = model_policy_digest(sample_model)

        hidden_row = self._row(enabled=True, visible=False, verified_policy=digest)
        self.assertEqual(lifecycle_state_for_row(hidden_row), "hidden")
        resolved = evaluate_model_row(
            settings, hidden_row, affected_operation="vector_search", allow_hidden=True,
        )
        self.assertEqual(resolved.model, "qwen3-embedding-0.6b")

        disabled_row = self._row(enabled=False, visible=True, verified_policy=digest)
        self.assertEqual(lifecycle_state_for_row(disabled_row), "disabled")
        with self.assertRaises(ModelUnavailableError) as ctx:
            evaluate_model_row(
                settings, disabled_row, affected_operation="vector_search", allow_hidden=True,
            )
        detail = ctx.exception.to_detail()
        self.assertEqual(detail["code"], "MODEL_DISABLED")
        self.assertEqual(detail["model_id"], str(disabled_row["id"]))
        self.assertEqual(detail["provider_id"], "local")
        self.assertEqual(detail["capability"], "embedding")
        self.assertEqual(detail["affected_operation"], "vector_search")
        self.assertIn("re_enable_model", detail["recovery_action"])

    def test_legacy_unverified_v1_compat_blocks_explicit_admin_disable_and_v2_snapshots(self):
        legacy_row = self._row(
            origin="historical",
            enabled=False,
            visible=False,
            verification_status="legacy",
            verified_at=None,
            verified_policy=None,
        )
        v1_snapshot = {"provider": "local", "model": "qwen3-embedding-0.6b", "purpose": "embedding", "dimension": 1024}
        v2_snapshot = {**v1_snapshot, "registry_id": str(legacy_row["id"]), "fingerprint_version": 2}
        self.assertTrue(is_legacy_unverified_v1_compat(legacy_row, v1_snapshot))
        self.assertFalse(is_legacy_unverified_v1_compat(legacy_row, v2_snapshot))

        admin_disabled = {**legacy_row, "model_metadata": {"dimension": 1024, "admin_disabled": True}}
        self.assertFalse(is_legacy_unverified_v1_compat(admin_disabled, v1_snapshot))


class PipelineStageBoundaryPreflightTests(IsolatedAsyncioTestCase):
    """Offline check that disabling VLM mid-run stops at safe stage boundary before caption API calls."""

    async def test_before_vlm_caption_boundary_blocks_caption_and_preserves_prior_checkpoints(self):
        from app.services.document_pipeline_service import run_document_pipeline

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            batch_id = "a" * 32
            doc_id = "b" * 32
            settings = Settings(_env_file=None, DATA_DIR=root)
            (settings.task_dir).mkdir(parents=True, exist_ok=True)
            (settings.upload_dir / batch_id).mkdir(parents=True, exist_ok=True)
            (settings.mineru_dir / batch_id / doc_id / "extracted").mkdir(parents=True, exist_ok=True)
            (settings.output_dir / batch_id / doc_id).mkdir(parents=True, exist_ok=True)

            (settings.upload_dir / batch_id / f"{doc_id}.pdf").write_bytes(b"%PDF-1.4\n%%EOF\n")
            (settings.task_dir / f"{batch_id}.json").write_text(
                json.dumps({"batch_id": batch_id, "documents": [{"document_id": doc_id, "filename": "x.pdf"}]}),
                encoding="utf-8",
            )
            result_dir = settings.mineru_dir / batch_id / doc_id
            output_dir = settings.output_dir / batch_id / doc_id

            async def fake_mineru(_s, _p, _n, zip_path, _state, _sp):
                zip_path.write_bytes(b"PK\x05\x06" + b"\x00" * 18)

            def fake_extract(_s, _b, _d, force=False):
                (result_dir / "result_manifest.json").write_text(
                    json.dumps({"markdown_image_references": ["images/fig1.png"]}), encoding="utf-8",
                )
                (result_dir / "text_recovery_manifest.json").write_text("{}", encoding="utf-8")
                return {"text_recovery_status": "ok"}

            def fake_minio(_s, _b, _d):
                (result_dir / "minio_manifest.json").write_text("{}", encoding="utf-8")

            def fake_assets(_s, _b, _d):
                (output_dir / "assets.md").write_text("![](images/fig1.png)\n", encoding="utf-8")

            async def simulate_vlm_disabled_before_stage_5():
                raise ModelUnavailableError(
                    "MODEL_DISABLED",
                    model_id=uuid4(),
                    provider_id="local",
                    capability="vlm_caption",
                    affected_operation="upload_caption",
                )

            with patch("app.services.document_pipeline_service._run_mineru", side_effect=fake_mineru), \
                 patch("app.services.document_pipeline_service.process_result", side_effect=fake_extract), \
                 patch("app.services.document_pipeline_service.upload_mineru_images", side_effect=fake_minio), \
                 patch("app.services.document_pipeline_service.build_asset_markdown", side_effect=fake_assets), \
                 patch("app.services.document_pipeline_service.caption_markdown_images") as caption_mock:
                with self.assertRaises(ModelUnavailableError) as exc:
                    await run_document_pipeline(
                        settings,
                        batch_id,
                        doc_id,
                        before_vlm_caption=simulate_vlm_disabled_before_stage_5,
                    )
                caption_mock.assert_not_called()
            self.assertEqual(exc.exception.code, "MODEL_DISABLED")
            # Earlier stage checkpoints (Stages 1-4) remain cleanly saved for later resume.
            state = json.loads((output_dir / "pipeline_state.json").read_text(encoding="utf-8"))
            for stage in ("mineru", "extract_and_recover", "minio", "markdown_assets"):
                self.assertEqual(state["stages"][stage]["status"], "completed")
            self.assertEqual(state["stages"]["vlm_captions"]["status"], "failed")


@skipUnless(os.environ.get("CDP_S4_DB_TEST") == "1", "requires disposable S4 PostgreSQL")
class ModelLifecycleAvailabilityIntegrationTests(IsolatedAsyncioTestCase):
    """Full 13-scenario PostgreSQL + controlled Provider fixture lifecycle verification."""

    async def asyncSetUp(self):
        self.db = fixture_database()
        self.addAsyncCleanup(self.db.dispose)
        self._tmpdir = TemporaryDirectory()
        self.addCleanup(self._tmpdir.cleanup)
        self.settings = Settings(
            _env_file=None,
            DATA_DIR=Path(self._tmpdir.name),
            CDP_RETRIEVAL_DEFAULT_PROVIDER="local",
            CDP_LOCAL_MODEL_API_KEY=SecretStr("controlled-local-key"),
            VLM_API_KEY=SecretStr("controlled-cloud-key"),
            CDP_CLOUD_RETRIEVAL_API_KEY=SecretStr("controlled-cloud-key"),
            ASSET_BASE_URL="http://fixture",
        )
        app = FastAPI()
        app.include_router(model_management.router, prefix="/api/v1")
        app.include_router(knowledge_bases.router, prefix="/api/v1")
        app.include_router(model_dispatch.router, prefix="/api/v1")
        app.include_router(documents.router, prefix="/api/v1")
        app.include_router(processing_runs.router, prefix="/api/v1")
        app.dependency_overrides[get_settings] = lambda: self.settings

        async def db_session():
            async with self.db.session_factory() as session:
                yield session

        app.dependency_overrides[get_db_session] = db_session
        self.client = AsyncClient(transport=ASGITransport(app=app), base_url="http://fixture")
        self.addAsyncCleanup(self.client.aclose)

        self.external_calls: list[dict] = []

        for patcher in (
            patch.object(model_management, "get_database_manager", return_value=self.db),
            patch.object(model_dispatch, "get_database_manager", return_value=self.db),
            patch.object(documents, "get_database_manager", return_value=self.db),
            patch.object(processing_runs, "get_database_manager", return_value=self.db),
            patch.object(knowledge_bases.service, "get_settings", side_effect=lambda: self.settings),
            patch("app.services.p3_execution_switch.get_database_manager", return_value=self.db),
            patch("app.services.p3_execution_switch.get_settings", side_effect=lambda: self.settings),
            patch.dict(os.environ, {
                "CDP_MODEL_ADMIN_ID": OPERATOR,
                "CDP_MODEL_ADMIN_TOKEN": OPERATOR_TOKEN,
                "CDP_EXECUTION_MODE": "durable",
            }),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def counted_transport(self):
        async def handler(request):
            body = json.loads(request.content) if request.content else {}
            self.external_calls.append({"path": request.url.path, "model": body.get("model")})
            if request.url.path.endswith("/embeddings"):
                inputs = body.get("input", [])
                return Response(200, json={"data": [
                    {"index": idx, "embedding": [1.0] + [0.0] * 1023} for idx in range(len(inputs))
                ]})
            if request.url.path.endswith("/rerank"):
                docs = body.get("documents", [])
                return Response(200, json={"results": [
                    {"index": idx, "relevance_score": round(1.0 / (idx + 1), 4)} for idx in range(len(docs))
                ]})
            return Response(200, json={"choices": [{"message": {"content": "Controlled fixture caption"}}]})

        def make_client(**kwargs):
            return AsyncClient(transport=MockTransport(handler), **kwargs)

        return patch("app.services.model_registry.httpx.AsyncClient", make_client)

    async def create_enabled_model(self, capability: str, provider: str = "local") -> dict:
        async with self.db.engine.begin() as conn:
            row = await registry.create_model(
                conn,
                self.settings,
                OPERATOR,
                ModelDraft(
                    provider_id=provider,
                    capability=capability,
                    api_model_name=f"s7-lc-{capability}-{uuid4().hex[:10]}",
                    display_name=f"S7 Lifecycle {capability}",
                ),
            )
        with patch("app.services.model_registry.httpx.AsyncClient", client_with_fixture):
            verified = await registry.verify(self.db, self.settings, row["id"], OPERATOR, uuid4())
        self.assertEqual(verified["attempt"]["status"], "verified")
        async with self.db.engine.begin() as conn:
            return await registry.patch_model(
                conn,
                self.settings,
                row["id"],
                OPERATOR,
                ModelPatch(row_version=verified["model"]["row_version"], enabled=True),
            )

    async def create_kb_with_seeded_index(self, embed: dict, ranker: dict) -> tuple[str, dict]:
        res = await self.client.post(
            "/api/v1/knowledge-bases",
            json={
                "name": "s7-lifecycle-kb-" + uuid4().hex[:8],
                "embedding_model_id": str(embed["id"]),
                "reranker_model_id": str(ranker["id"]),
            },
        )
        self.assertEqual(res.status_code, 201, res.text)
        kb_id = res.json()["id"]
        async with self.db.engine.begin() as conn:
            binding = await read_binding(conn, UUID(kb_id))
            seeded = await seed_index(conn, UUID(kb_id), binding)
        return kb_id, seeded

    async def get_impact(self, model_id: UUID | str) -> dict:
        res = await self.client.get(f"/api/v1/models/{model_id}/disable-impact", headers=AUTH)
        self.assertEqual(res.status_code, 200, res.text)
        self.assertEqual(res.headers.get("cache-control"), "no-store")
        return res.json()

    async def disable_with_preflight(self, model_id: UUID | str) -> tuple[dict, dict]:
        impact = await self.get_impact(model_id)
        res = await self.client.patch(
            f"/api/v1/models/{model_id}",
            headers=AUTH,
            json={
                "row_version": impact["row_version"],
                "enabled": False,
                "confirm_disable": True,
                "expected_impact_digest": impact["impact_digest"],
            },
        )
        self.assertEqual(res.status_code, 200, res.text)
        return res.json(), impact

    async def enable_model(self, model: dict) -> dict:
        res = await self.client.patch(
            f"/api/v1/models/{model['id']}",
            headers=AUTH,
            json={"row_version": model["row_version"], "enabled": True},
        )
        self.assertEqual(res.status_code, 200, res.text)
        return res.json()

    async def test_scenarios_1_2_3_4_5_8_9_10_11_13_kb_embedding_reranker_lifecycle(self):
        """Covers requirements 1, 2, 3, 4, 5, 8, 9, 10, 11, and 13 end-to-end on isolated PG."""
        local_embed = await self.create_enabled_model("embedding", "local")
        local_ranker = await self.create_enabled_model("reranker", "local")
        cloud_embed = await self.create_enabled_model("embedding", "cloud")
        cloud_ranker = await self.create_enabled_model("reranker", "cloud")

        kb_id, seeded = await self.create_kb_with_seeded_index(local_embed, local_ranker)
        before_state = (await self.client.get(f"/api/v1/knowledge-bases/{kb_id}/embedding")).json()
        before_scope = await load_scope(self.db, UUID(kb_id), include_retrieval=True)
        before_index = before_scope["indexes"][0]

        def fake_milvus_search(*args, **kwargs):
            return [{
                "vector_id": str(uuid4()),
                "index_id": str(before_index["index_id"]),
                "chunk_id": str(seeded["chunk"]),
                "chunk_index": 0,
                "content_sha256": seeded["digest"],
                "score": 0.91,
            }]

        def fake_embed_texts(texts, *, base_url, model, token, dimension, timeout, retries=0):
            self.external_calls.append({"path": "/v1/embeddings", "model": model})
            return [[1.0] + [0.0] * (dimension - 1) for _ in texts]

        with self.counted_transport(), \
             patch("app.services.p5_vector_search.embed_texts", side_effect=fake_embed_texts), \
             patch("app.services.p5_vector_search.get_milvus", return_value=object()), \
             patch("app.services.p5_vector_search.search_milvus", side_effect=fake_milvus_search):

            # Scenario 1: Enabled Embedding + Enabled Reranker -> Vector, Hybrid, Rerank all succeed.
            self.assertTrue(before_state["availability"]["embedding"]["available"])
            self.assertTrue(before_state["availability"]["reranker"]["available"])
            self.assertTrue(before_state["availability"]["operations"]["vector_search"])
            self.assertTrue(before_state["availability"]["operations"]["hybrid_search"])
            self.assertTrue(before_state["availability"]["operations"]["rerank"])

            ok_vec = await self.client.post(
                f"/api/v1/knowledge-bases/{kb_id}/search",
                json={"query": "Embedding migration", "mode": "vector", "rerank_mode": "off"},
            )
            self.assertEqual(ok_vec.status_code, 200, ok_vec.text)
            self.assertEqual(len(ok_vec.json()["matches"]), 1)
            self.assertFalse(ok_vec.json()["reranker_degraded"])

            ok_hyb = await self.client.post(
                f"/api/v1/knowledge-bases/{kb_id}/search",
                json={"query": "Embedding migration", "mode": "hybrid", "rerank_mode": "default"},
            )
            self.assertEqual(ok_hyb.status_code, 200, ok_hyb.text)
            self.assertTrue(ok_hyb.json()["reranked"])
            self.assertEqual(ok_hyb.json()["reranker"]["registry_id"], str(local_ranker["id"]))

            # Scenario 8: Hidden Embedding & Hidden Reranker do NOT affect existing KB!
            hid_embed = (await self.client.patch(
                f"/api/v1/models/{local_embed['id']}",
                headers=AUTH,
                json={"row_version": local_embed["row_version"], "visible": False},
            )).json()
            hid_ranker = (await self.client.patch(
                f"/api/v1/models/{local_ranker['id']}",
                headers=AUTH,
                json={"row_version": local_ranker["row_version"], "visible": False},
            )).json()
            self.assertEqual(hid_embed["lifecycle_state"], "hidden")
            self.assertTrue(hid_embed["usable_for_existing"])
            self.assertFalse(hid_embed["selectable"])

            # Hidden models excluded from normal picker GET /models.
            normal_ids = {m["id"] for m in (await self.client.get("/api/v1/models")).json()["models"]}
            self.assertNotIn(str(local_embed["id"]), normal_ids)
            self.assertNotIn(str(local_ranker["id"]), normal_ids)

            # Existing KB still reports available (hidden) and Hybrid + default Reranker still work!
            hidden_state = (await self.client.get(f"/api/v1/knowledge-bases/{kb_id}/embedding")).json()
            self.assertTrue(hidden_state["availability"]["embedding"]["available"])
            self.assertEqual(hidden_state["availability"]["embedding"]["lifecycle_state"], "hidden")
            self.assertTrue(hidden_state["availability"]["reranker"]["available"])
            self.assertEqual(hidden_state["availability"]["reranker"]["lifecycle_state"], "hidden")

            ok_hidden = await self.client.post(
                f"/api/v1/knowledge-bases/{kb_id}/search",
                json={"query": "Embedding migration", "mode": "hybrid", "rerank_mode": "default"},
            )
            self.assertEqual(ok_hidden.status_code, 200, ok_hidden.text)
            self.assertTrue(ok_hidden.json()["reranked"])
            self.assertEqual(ok_hidden.json()["reranker"]["registry_id"], str(local_ranker["id"]))

            # Restore visibility before testing disable.
            local_embed = (await self.client.patch(
                f"/api/v1/models/{hid_embed['id']}", headers=AUTH,
                json={"row_version": hid_embed["row_version"], "visible": True},
            )).json()
            local_ranker = (await self.client.patch(
                f"/api/v1/models/{hid_ranker['id']}", headers=AUTH,
                json={"row_version": hid_ranker["row_version"], "visible": True},
            )).json()

            # Scenario 2 & 3 & 4 & 9 & 13: Disable Embedding -> preflight impact, block Vector/Hybrid/Index,
            # keep BM25 working, NO cross-provider fallback, ZERO external calls!
            disabled_embed, embed_impact = await self.disable_with_preflight(local_embed["id"])
            self.assertEqual(embed_impact["counts"]["bound_knowledge_bases"], 1)
            self.assertEqual(embed_impact["counts"]["active_vector_indexes"], 1)
            self.assertIn("vector_search", embed_impact["blocked_capabilities"])
            self.assertIn("keyword_bm25_search", embed_impact["preserved_capabilities"])

            kb_embed_disabled = (await self.client.get(f"/api/v1/knowledge-bases/{kb_id}/embedding")).json()
            self.assertFalse(kb_embed_disabled["availability"]["embedding"]["available"])
            self.assertEqual(kb_embed_disabled["availability"]["embedding"]["code"], "MODEL_DISABLED")
            self.assertFalse(kb_embed_disabled["availability"]["operations"]["vector_search"])
            self.assertFalse(kb_embed_disabled["availability"]["operations"]["hybrid_search"])
            self.assertTrue(kb_embed_disabled["availability"]["operations"]["keyword_search"])
            # Binding preserved untouched (no auto-switch to cloud_embed!).
            self.assertEqual(kb_embed_disabled["binding"], before_state["binding"])

            self.external_calls.clear()

            # Vector search rejected with structured error, 0 external calls.
            vec_blocked = await self.client.post(
                f"/api/v1/knowledge-bases/{kb_id}/search",
                json={"query": "Embedding migration", "mode": "vector", "rerank_mode": "off"},
            )
            self.assertEqual(vec_blocked.status_code, 409)
            vec_detail = vec_blocked.json()["detail"]
            self.assertEqual(vec_detail["code"], "MODEL_DISABLED")
            self.assertEqual(vec_detail["model_id"], str(local_embed["id"]))
            self.assertEqual(vec_detail["provider_id"], "local")
            self.assertEqual(vec_detail["capability"], "embedding")
            self.assertEqual(vec_detail["affected_operation"], "vector_search")
            self.assertTrue(vec_detail["recovery_action"])

            # Hybrid search rejected with structured error, 0 external calls.
            hyb_blocked = await self.client.post(
                f"/api/v1/knowledge-bases/{kb_id}/search",
                json={"query": "Embedding migration", "mode": "hybrid", "rerank_mode": "off"},
            )
            self.assertEqual(hyb_blocked.status_code, 409)
            self.assertEqual(hyb_blocked.json()["detail"]["affected_operation"], "hybrid_search")

            # Manual index submission rejected with structured error, 0 external calls.
            idx_blocked = await self.client.post(
                f"/api/v1/knowledge-bases/{kb_id}/vector-index-jobs",
                json={"run_id": str(seeded["run"])},
            )
            self.assertEqual(idx_blocked.status_code, 409)
            self.assertEqual(idx_blocked.json()["detail"]["code"], "MODEL_DISABLED")
            self.assertEqual(idx_blocked.json()["detail"]["affected_operation"], "manual_index")

            # Scenario 4: BM25 standalone (mode="keyword") STILL WORKS while Embedding is disabled!
            bm25_ok = await self.client.post(
                f"/api/v1/knowledge-bases/{kb_id}/search",
                json={"query": "Embedding migration", "mode": "keyword", "rerank_mode": "off"},
            )
            self.assertEqual(bm25_ok.status_code, 200, bm25_ok.text)
            self.assertEqual(bm25_ok.json()["mode"], "keyword")
            self.assertEqual(len(bm25_ok.json()["matches"]), 1)
            # Scenario 13: ZERO external calls produced while Embedding was disabled!
            self.assertEqual(self.external_calls, [])

            # Scenario 10 & 11: Re-enable Embedding -> restores KB without changing binding, default, or indexes!
            reenabled_embed = await self.enable_model(disabled_embed)
            self.assertFalse(reenabled_embed["is_default"])
            restored_state = (await self.client.get(f"/api/v1/knowledge-bases/{kb_id}/embedding")).json()
            self.assertTrue(restored_state["availability"]["embedding"]["available"])
            self.assertEqual(restored_state["binding"], before_state["binding"])
            self.assertIsNone(restored_state["rebuild"])

            ok_after_reenable = await self.client.post(
                f"/api/v1/knowledge-bases/{kb_id}/search",
                json={"query": "Embedding migration", "mode": "vector", "rerank_mode": "off"},
            )
            self.assertEqual(ok_after_reenable.status_code, 200, ok_after_reenable.text)
            self.assertEqual(len(self.external_calls), 1)

            # Scenario 5 & 9 & 13: Disable Reranker -> reject rerank calls, allow base retrieval with explicit degradation!
            disabled_ranker, ranker_impact = await self.disable_with_preflight(local_ranker["id"])
            self.assertEqual(ranker_impact["counts"]["bound_knowledge_bases"], 1)
            self.assertEqual(ranker_impact["blocked_capabilities"], ["rerank"])

            self.external_calls.clear()

            # Explicit rerank_mode="default" rejected with structured MODEL_DISABLED, 0 rerank calls.
            rerank_blocked = await self.client.post(
                f"/api/v1/knowledge-bases/{kb_id}/search",
                json={"query": "Embedding migration", "mode": "hybrid", "rerank_mode": "default"},
            )
            self.assertEqual(rerank_blocked.status_code, 409)
            r_detail = rerank_blocked.json()["detail"]
            self.assertEqual(r_detail["code"], "MODEL_DISABLED")
            self.assertEqual(r_detail["model_id"], str(local_ranker["id"]))
            self.assertEqual(r_detail["capability"], "reranker")
            self.assertEqual(r_detail["affected_operation"], "rerank")
            self.assertEqual(self.external_calls, [])

            # An independently verified override does not replace the disabled binding.
            cross_override = await self.client.post(
                f"/api/v1/knowledge-bases/{kb_id}/search",
                json={
                    "query": "Embedding migration",
                    "mode": "hybrid",
                    "rerank_mode": "override",
                    "reranker_model_id": str(cloud_ranker["id"]),
                },
            )
            self.assertEqual(cross_override.status_code, 200, cross_override.text)
            self.assertEqual(cross_override.json()["reranker"]["registry_id"], str(cloud_ranker["id"]))
            self.assertTrue(cross_override.json()["reranked"])
            self.external_calls.clear()

            # Base Hybrid retrieval (rerank_mode="off") succeeds with explicit non-silent degradation metadata!
            base_hybrid = await self.client.post(
                f"/api/v1/knowledge-bases/{kb_id}/search",
                json={"query": "Embedding migration", "mode": "hybrid", "rerank_mode": "off"},
            )
            self.assertEqual(base_hybrid.status_code, 200, base_hybrid.text)
            body = base_hybrid.json()
            self.assertEqual(len(body["matches"]), 1)
            self.assertFalse(body["reranked"])
            self.assertTrue(body["reranker_degraded"])
            self.assertEqual(body["reranker_status"], "degraded_unavailable")
            self.assertEqual(body["reranker_unavailable"]["code"], "MODEL_DISABLED")
            # Only Embedding was called; Reranker had 0 calls!
            self.assertEqual([c["path"] for c in self.external_calls], ["/v1/embeddings"])

            # Explicit opt-in degradation on rerank_mode="default" also succeeds with 0 rerank calls.
            self.external_calls.clear()
            opt_in_degraded = await self.client.post(
                f"/api/v1/knowledge-bases/{kb_id}/search",
                json={
                    "query": "Embedding migration",
                    "mode": "hybrid",
                    "rerank_mode": "default",
                    "allow_reranker_degradation": True,
                },
            )
            self.assertEqual(opt_in_degraded.status_code, 200, opt_in_degraded.text)
            self.assertTrue(opt_in_degraded.json()["reranker_degraded"])
            self.assertEqual([c["path"] for c in self.external_calls], ["/v1/embeddings"])

            # Re-enable Reranker -> full Hybrid+Reranker restored cleanly.
            await self.enable_model(disabled_ranker)
            restored_rank = await self.client.post(
                f"/api/v1/knowledge-bases/{kb_id}/search",
                json={"query": "Embedding migration", "mode": "hybrid", "rerank_mode": "default"},
            )
            self.assertEqual(restored_rank.status_code, 200, restored_rank.text)
            self.assertTrue(restored_rank.json()["reranked"])
            self.assertFalse(restored_rank.json()["reranker_degraded"])

        # Scenario 11: Historical Binding, Fingerprint, Chunk, Collection, and Vector Scope unchanged!
        after_scope = await load_scope(self.db, UUID(kb_id), include_retrieval=True)
        after_index = after_scope["indexes"][0]
        self.assertEqual(after_scope["model_config"], before_scope["model_config"])
        self.assertEqual(after_index["index_id"], before_index["index_id"])
        self.assertEqual(after_index["collection_name"], before_index["collection_name"])
        self.assertEqual(after_index["chunk_build_id"], before_index["chunk_build_id"])
        # Ensure unused cloud_embed did not leak into KB binding.
        self.assertNotEqual(after_scope["model_config"]["registry_id"], str(cloud_embed["id"]))

    async def test_scenarios_6_7_vlm_disable_preserves_history_and_blocks_new_caption_and_worker(self):
        """Covers requirements 6, 7, 13, and Section 5 task stage-boundary + no infinite retry."""
        local_embed = await self.create_enabled_model("embedding", "local")
        local_ranker = await self.create_enabled_model("reranker", "local")
        from tests.fixtures.v4_s3_database import verified_vision_pair
        chat, vlm = await verified_vision_pair(self.db, self.settings, "local", "s7-" + uuid4().hex)
        kb_id, seeded = await self.create_kb_with_seeded_index(local_embed, local_ranker)

        # Prepare a live durable ProcessingRun locked to this VLM snapshot.
        batch_id, occ_id = uuid4(), uuid4()
        run_id = stable_live_run_id(batch_id, occ_id)
        async with self.db.engine.begin() as conn:
            vlm_model = await registry.select_business(conn, self.settings, "vlm_caption", model_id=vlm["id"])
            snap = caption_snapshot(vlm_model, self.settings)
            await conn.execute(
                text("INSERT INTO upload_batches(id, status, total_documents) VALUES (:b, 'local_registered', 1)"),
                {"b": batch_id},
            )
            await conn.execute(
                text("""INSERT INTO batch_documents(id, batch_id, document_id, original_filename, position, status)
                        VALUES (:occ, :b, :doc, 'fixture.pdf', 0, 'local_registered')"""),
                {"occ": occ_id, "b": batch_id, "doc": seeded["doc"]},
            )
            await conn.execute(
                text("""INSERT INTO processing_runs(id, document_id, processing_fingerprint, pipeline_version, status, max_attempts)
                        VALUES (:r, :doc, :fp, :pv, 'queued', 3)"""),
                {"r": run_id, "doc": seeded["doc"], "fp": UNPINNED_PREFIX + occ_id.hex, "pv": PIPELINE_VERSION},
            )
            await write_caption_snapshots(conn, [run_id], snap)

        # Disable VLM via preflight -> counts active processing run!
        rejected = await self.client.get(f"/api/v1/models/registry/{vlm['id']}/disable-impact", headers=AUTH)
        self.assertEqual(rejected.status_code, 422)
        self.assertEqual(rejected.json()["detail"], "MODEL_CANONICAL_ID_REQUIRED")
        disabled_vlm, impact = await self.disable_with_preflight(chat["id"])
        self.assertEqual(impact["counts"]["active_processing_runs"], 1)
        self.assertIn("new_caption", impact["blocked_capabilities"])
        self.assertIn("existing_captions_and_markdown", impact["preserved_capabilities"])

        # Scenario 6: Existing completed run & KB retrieval remain intact!
        completed_run = await self.client.get(f"/api/v1/processing-runs/{seeded['run']}")
        self.assertEqual(completed_run.status_code, 200)
        self.assertEqual(completed_run.json()["status"], "completed")
        bm25_ok = await self.client.post(
            f"/api/v1/knowledge-bases/{kb_id}/search",
            json={"query": "Embedding migration", "mode": "keyword", "rerank_mode": "off"},
        )
        self.assertEqual(bm25_ok.status_code, 200)

        # Scenario 7a: Upload with disabled VLM rejected BEFORE saving/enqueuing!
        upload_blocked = await self.client.post(
            "/api/v1/documents/upload",
            data={
                "kb_id": kb_id,
                "vlm_config": json.dumps({"provider": "local", "model": vlm["api_model_name"]}),
            },
            files={"files": ("test.pdf", b"%PDF-1.4\n%%EOF\n", "application/pdf")},
        )
        self.assertEqual(upload_blocked.status_code, 409, upload_blocked.text)
        up_detail = upload_blocked.json()["detail"]
        self.assertEqual(up_detail["code"], "MODEL_DISABLED")
        self.assertEqual(up_detail["affected_operation"], "upload_caption")
        self.assertEqual(up_detail["model_id"], str(vlm["id"]))

        # Scenario 7b: RECAPTION with disabled VLM rejected BEFORE staging!
        with patch("app.services.caption_regeneration.recaption_image_count", return_value=2), \
             patch("app.services.caption_regeneration.caption_occurrence", return_value=object()):
            async with self.db.engine.begin() as conn:
                await conn.execute(
                    text("""INSERT INTO document_artifacts
                            (id, document_id, processing_run_id, artifact_type, bucket, object_key,
                             sha256, size_bytes, status, verified_at)
                            VALUES (:id, :doc, :run, 'result_zip', 'fixture', :key, :sha, 8, 'available', now())"""),
                    {"id": uuid4(), "doc": seeded["doc"], "run": seeded["run"], "key": uuid4().hex, "sha": "a" * 64},
                )
            recaption_blocked = await self.client.post(
                f"/api/v1/processing-runs/{seeded['run']}/regenerate-captions",
                json={"provider": "local", "model": vlm["api_model_name"], "language": "auto", "request_id": str(uuid4())},
            )
            self.assertEqual(recaption_blocked.status_code, 409, recaption_blocked.text)
            self.assertEqual(recaption_blocked.json()["detail"]["code"], "MODEL_DISABLED")
            self.assertEqual(recaption_blocked.json()["detail"]["affected_operation"], "recaption")

        # Scenario 7c & Section 5: Queued ProcessingRun fails cleanly WITHOUT infinite retry & 0 VLM calls!
        async with self.db.session_factory() as session:
            async with session.begin():
                claim = await claim_next_live_run(session, worker_id="s7-test-worker")
        self.assertIsNotNone(claim)
        self.assertEqual(claim.run_id, run_id)
        with patch("app.services.document_pipeline_service.run_document_pipeline") as pipeline_mock:
            worker_res = await execute_claimed_run(db=self.db, settings=self.settings, claim=claim)
            pipeline_mock.assert_not_called()
        self.assertEqual(worker_res.status, "FAILED")
        async with self.db.engine.connect() as conn:
            row = (await conn.execute(
                text("SELECT status, next_retry_at, error_message FROM processing_runs WHERE id=:id"),
                {"id": run_id},
            )).mappings().one()
            self.assertEqual(row["status"], "failed")
            self.assertIsNone(row["next_retry_at"])  # No infinite auto-retry!
            self.assertIn("MODEL_DISABLED", row["error_message"])

        # Manual retry while disabled is ALSO rejected by backend preflight.
        retry_blocked = await self.client.post(f"/api/v1/processing-runs/{run_id}/retry")
        self.assertEqual(retry_blocked.status_code, 409)
        self.assertEqual(retry_blocked.json()["detail"]["code"], "MODEL_DISABLED")

        # Re-enable VLM -> manual retry succeeds (after restoring local upload input fixture).
        await self.enable_model(disabled_vlm)
        with patch("app.services.processing_run_retry._check_local_upload"):
            retry_ok = await self.client.post(f"/api/v1/processing-runs/{run_id}/retry")
        self.assertEqual(retry_ok.status_code, 202, retry_ok.text)
        self.assertEqual(retry_ok.json()["status"], "queued")

    async def test_section_5_queued_index_auto_index_and_rebuild_stop_without_infinite_retry(self):
        """Queued index job, auto-index request, and rebuild fail cleanly on disable & resume after re-enable."""
        embed_a = await self.create_enabled_model("embedding", "local")
        embed_b = await self.create_enabled_model("embedding", "local")
        ranker = await self.create_enabled_model("reranker", "local")
        kb_id, seeded = await self.create_kb_with_seeded_index(embed_a, ranker)

        # 1. Auto-index request for a second unindexed doc in this KB stops on MODEL_DISABLED without waiting loop.
        doc2, src2, run2 = uuid4(), uuid4(), uuid4()
        async with self.db.engine.begin() as conn:
            await conn.execute(text("INSERT INTO source_files(id, sha256, size_bytes) VALUES (:s, :h, 8)"),
                               {"s": src2, "h": src2.hex * 2})
            await conn.execute(text("INSERT INTO documents(id, source_file_id) VALUES (:d, :s)"),
                               {"d": doc2, "s": src2})
            await conn.execute(text("INSERT INTO knowledge_base_documents(kb_id, document_id) VALUES (:kb, :d)"),
                               {"kb": UUID(kb_id), "d": doc2})
            await conn.execute(text("""INSERT INTO processing_runs(id, document_id, processing_fingerprint, pipeline_version, status)
                                       VALUES (:r, :d, 'fixture2', 'test', 'completed')"""), {"r": run2, "d": doc2})
            await record_auto_index_requests(conn, UUID(kb_id), (run2,))

        # Queue a manual index job for doc2 while embed_a is still enabled, and also queue a rebuild to embed_b.
        async with self.db.engine.connect() as conn:
            binding_a = await read_binding(conn, UUID(kb_id))
        queued_job = await submit_job(
            self.db, self.settings, kb_id=UUID(kb_id), run_id=run2, snapshot=binding_a, replaces_scope_id=None,
        )
        self.assertEqual(queued_job["result"], "QUEUED")
        job_id = UUID(str(queued_job["job"]["id"]))

        # Disable embed_a -> impact counts queued index job & pending auto-index request!
        disabled_a, impact_a = await self.disable_with_preflight(embed_a["id"])
        self.assertEqual(impact_a["counts"]["queued_index_jobs"], 1)
        self.assertEqual(impact_a["counts"]["pending_auto_index_requests"], 1)

        # Auto-index transitions to failed/preflight (NOT waiting!) with 0 external calls.
        for _ in range(20):
            if not await auto_index_once(self.db, self.settings):
                break
            async with self.db.engine.connect() as conn:
                st = (await conn.execute(
                    text("SELECT status FROM auto_index_requests WHERE kb_id=:kb AND run_id=:run"),
                    {"kb": UUID(kb_id), "run": run2},
                )).scalar_one()
                if st != "pending":
                    break
        async with self.db.engine.connect() as conn:
            ai = (await conn.execute(
                text("SELECT status, reason, phase FROM auto_index_requests WHERE kb_id=:kb AND run_id=:run"),
                {"kb": UUID(kb_id), "run": run2},
            )).mappings().one()
            self.assertEqual((ai["status"], ai["reason"], ai["phase"]), ("failed", "MODEL_DISABLED", "preflight"))

        # Queued vector index job fails cleanly with MODEL_DISABLED and 0 provider calls.
        with patch("app.services.p5_vector_index.publish_vectors") as pub:
            for _ in range(20):
                if not await index_job_once(self.db, self.settings):
                    break
                async with self.db.engine.connect() as conn:
                    st = (await conn.execute(
                        text("SELECT status FROM vector_index_jobs WHERE id=:id"), {"id": job_id},
                    )).scalar_one()
                    if st != "queued":
                        break
            pub.assert_not_called()
        async with self.db.engine.connect() as conn:
            job_row = (await conn.execute(
                text("SELECT status, error_code FROM vector_index_jobs WHERE id=:id"), {"id": job_id},
            )).mappings().one()
            self.assertEqual((job_row["status"], job_row["error_code"]), ("failed", "MODEL_DISABLED"))

        # Retrying failed vector index job & auto-index while disabled are both rejected with 409 MODEL_DISABLED!
        self.assertEqual((await self.client.post(f"/api/v1/vector-index-jobs/{job_id}/retry")).status_code, 409)
        self.assertEqual(
            (await self.client.post(f"/api/v1/processing-runs/{run2}/auto-index/{kb_id}/retry")).status_code, 409,
        )

        # Re-enable embed_a -> retrying auto-index succeeds cleanly!
        await self.enable_model(disabled_a)
        ai_retry = await self.client.post(f"/api/v1/processing-runs/{run2}/auto-index/{kb_id}/retry")
        self.assertEqual(ai_retry.status_code, 202, ai_retry.text)
        self.assertEqual(ai_retry.json()["status"], "pending")

        # 2. Rebuild targeting embed_b stops cleanly if embed_b is disabled before worker stages vectors.
        rebuild_res = await self.client.post(
            f"/api/v1/knowledge-bases/{kb_id}/embedding/rebuild",
            json={"embedding_model_id": str(embed_b["id"])},
        )
        self.assertEqual(rebuild_res.status_code, 202, rebuild_res.text)
        rebuild_id = UUID(rebuild_res.json()["id"])

        disabled_b, impact_b = await self.disable_with_preflight(embed_b["id"])
        self.assertEqual(impact_b["counts"]["active_rebuild_jobs"], 1)

        with patch("app.services.p5_vector_index.publish_vectors") as pub:
            for _ in range(20):
                if not await embedding_rebuild_once(self.db, self.settings):
                    break
                async with self.db.engine.connect() as conn:
                    st = (await conn.execute(
                        text("SELECT status FROM knowledge_base_embedding_rebuilds WHERE id=:id"), {"id": rebuild_id},
                    )).scalar_one()
                    if st not in ("queued", "running"):
                        break
            pub.assert_not_called()
        async with self.db.engine.connect() as conn:
            rb_row = (await conn.execute(
                text("SELECT status, error_code FROM knowledge_base_embedding_rebuilds WHERE id=:id"),
                {"id": rebuild_id},
            )).mappings().one()
            self.assertEqual((rb_row["status"], rb_row["error_code"]), ("failed", "MODEL_DISABLED"))
            # Original KB binding preserved!
            self.assertEqual((await read_binding(conn, UUID(kb_id)))["registry_id"], str(embed_a["id"]))
        await self.enable_model(disabled_b)

    async def test_scenario_12_concurrent_change_between_preflight_and_disable_is_rejected(self):
        """Covers requirement 12: race between GET /disable-impact and PATCH disable commit."""
        embed = await self.create_enabled_model("embedding", "local")
        ranker = await self.create_enabled_model("reranker", "local")

        # Step 1: Preflight shows 0 bound KBs.
        impact_before = await self.get_impact(embed["id"])
        self.assertEqual(impact_before["counts"]["bound_knowledge_bases"], 0)

        # Step 2: Concurrent KB creation binds this model BEFORE admin confirms disable!
        kb_id, _ = await self.create_kb_with_seeded_index(embed, ranker)
        self.assertTrue(kb_id)

        # Step 3: Admin submits disable with stale expected_impact_digest -> backend rejects with 409!
        stale_disable = await self.client.patch(
            f"/api/v1/models/{embed['id']}",
            headers=AUTH,
            json={
                "row_version": impact_before["row_version"],
                "enabled": False,
                "confirm_disable": True,
                "expected_impact_digest": impact_before["impact_digest"],
            },
        )
        self.assertEqual(stale_disable.status_code, 409, stale_disable.text)
        detail = stale_disable.json()["detail"]
        self.assertEqual(detail["code"], "MODEL_DISABLE_IMPACT_CHANGED")
        fresh_impact = detail["impact"]
        self.assertEqual(fresh_impact["counts"]["bound_knowledge_bases"], 1)
        self.assertEqual(fresh_impact["counts"]["active_vector_indexes"], 1)
        self.assertNotEqual(fresh_impact["impact_digest"], impact_before["impact_digest"])

        # Model MUST still be enabled after the rejected race!
        current = (await self.client.get(f"/api/v1/models/{embed['id']}")).json()
        self.assertTrue(current["configured_enabled"])

        # Step 4: confirm_disable=False is explicitly rejected with 422.
        unconfirmed = await self.client.patch(
            f"/api/v1/models/{embed['id']}",
            headers=AUTH,
            json={"row_version": current["row_version"], "enabled": False, "confirm_disable": False},
        )
        self.assertEqual(unconfirmed.status_code, 422)
        self.assertEqual(unconfirmed.json()["detail"], "MODEL_DISABLE_CONFIRMATION_REQUIRED")

        # Step 5: Re-confirming with the fresh impact_digest succeeds cleanly!
        confirmed = await self.client.patch(
            f"/api/v1/models/{embed['id']}",
            headers=AUTH,
            json={
                "row_version": fresh_impact["row_version"],
                "enabled": False,
                "confirm_disable": True,
                "expected_impact_digest": fresh_impact["impact_digest"],
            },
        )
        self.assertEqual(confirmed.status_code, 200, confirmed.text)
        self.assertFalse(confirmed.json()["configured_enabled"])

    async def test_provider_unavailable_diagnostics_and_structured_kb_rejection(self):
        """Provider misconfigured/disabled reports all affected models & bindings and blocks KB operations."""
        cloud_embed = await self.create_enabled_model("embedding", "cloud")
        cloud_ranker = await self.create_enabled_model("reranker", "cloud")
        kb_id, _ = await self.create_kb_with_seeded_index(cloud_embed, cloud_ranker)

        # Simulate Cloud provider losing credentials (PROVIDER_NOT_CONFIGURED).
        self.settings = self.settings.model_copy(update={
            "VLM_API_KEY": SecretStr(""),
            "CDP_CLOUD_RETRIEVAL_API_KEY": SecretStr(""),
        })
        providers_res = await self.client.get("/api/v1/providers")
        self.assertEqual(providers_res.status_code, 200)
        cloud_info = next(item for item in providers_res.json()["providers"] if item["id"] == "cloud")
        self.assertFalse(cloud_info["available"])
        self.assertIn("PROVIDER_NOT_CONFIGURED", cloud_info["errors"])
        self.assertGreaterEqual(cloud_info["bound_knowledge_bases_count"], 1)
        affected_ids = {item["id"] for item in cloud_info["affected_models"]}
        self.assertIn(str(cloud_embed["id"]), affected_ids)
        self.assertIn(str(cloud_ranker["id"]), affected_ids)

        kb_state = (await self.client.get(f"/api/v1/knowledge-bases/{kb_id}/embedding")).json()
        self.assertFalse(kb_state["availability"]["embedding"]["available"])
        self.assertEqual(kb_state["availability"]["embedding"]["code"], "PROVIDER_NOT_CONFIGURED")
        self.assertFalse(kb_state["availability"]["reranker"]["available"])
        self.assertEqual(kb_state["availability"]["reranker"]["code"], "PROVIDER_NOT_CONFIGURED")

        search_res = await self.client.post(
            f"/api/v1/knowledge-bases/{kb_id}/search",
            json={"query": "test", "mode": "vector", "rerank_mode": "off"},
        )
        self.assertEqual(search_res.status_code, 503)
        self.assertEqual(search_res.json()["detail"]["code"], "PROVIDER_NOT_CONFIGURED")
        self.assertEqual(search_res.json()["detail"]["provider_id"], "cloud")
