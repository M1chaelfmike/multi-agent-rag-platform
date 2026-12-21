"""Retrieval binding through the public API and worker services on disposable PostgreSQL."""
import asyncio
import os
from unittest import IsolatedAsyncioTestCase, TestCase, skipUnless
from unittest.mock import patch
from uuid import UUID, uuid4

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from app.api import knowledge_bases, model_dispatch
from app.core.config import Settings, get_settings
from app.db.session import get_db_session
from app.schemas.model_dispatch import ModelDraft, ModelPatch, SearchSelection
from app.services import model_directory as registry
from app.services.embedding_rebuilds import embedding_rebuild_once, embedding_state
from app.services.kb_embedding import read_binding, write_binding
from app.services.model_registry import select_model
from app.services.p5_vector_search import load_scope
from app.services.p5_vector_index import lock_key
from app.services.retrieval_binding import change_reranker
from app.services.vector_index_jobs import submit_job
from tests.fixtures.v4_s3_database import client_with_fixture
from tests.test_kb_embedding_integration import seed_index
from tests.test_v4_s3_model_registry import OPERATOR, fixture_database


class RetrievalContracts(TestCase):
    def test_rejects_mixed_override_shapes(self):
        explicit = {"provider": "local", "model": "old-ranker"}
        SearchSelection(query="test", reranker=explicit)
        SearchSelection(query="test", reranker_model_id=uuid4(), rerank_mode="override")
        for kwargs in ({"rerank_mode": "override"}, {"rerank_mode": "off", "reranker": explicit},
                       {"rerank_mode": "override", "reranker": explicit, "reranker_model_id": uuid4()}):
            with self.assertRaises(ValueError):
                SearchSelection(query="test", **kwargs)


@skipUnless(os.environ.get("CDP_S4_DB_TEST") == "1", "requires disposable S4 PostgreSQL")
class RetrievalBindingTests(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.db = fixture_database()
        self.addAsyncCleanup(self.db.dispose)
        self.settings = Settings(_env_file=None, CDP_RETRIEVAL_DEFAULT_PROVIDER="cloud")
        app = FastAPI()
        app.include_router(knowledge_bases.router, prefix="/api/v1")
        app.include_router(model_dispatch.router, prefix="/api/v1")
        app.dependency_overrides[get_settings] = lambda: self.settings

        async def db_session():
            async with self.db.session_factory() as session:
                yield session

        app.dependency_overrides[get_db_session] = db_session
        self.client = AsyncClient(transport=ASGITransport(app=app), base_url="http://fixture")
        self.addAsyncCleanup(self.client.aclose)
        for patcher in (patch.object(model_dispatch, "get_database_manager", return_value=self.db),
                        patch.object(knowledge_bases.service, "get_settings", side_effect=lambda: self.settings)):
            patcher.start()
            self.addCleanup(patcher.stop)
        async with self.db.engine.begin() as conn:
            seed = await registry.find_model(conn, "local", "embedding", "qwen3-embedding-0.6b")
            if not seed["is_default"]:
                await registry.set_default(conn, self.settings, seed["id"], OPERATOR,
                                           value=True, row_version=seed["row_version"])
            self.defaults = {(m["provider"], m["purpose"]): m["id"] for m in await registry.list_models(conn, self.settings)
                             if m["default"]}

    async def create(self, *, provider=None, **fields):
        if provider:
            fields["embedding_model_id"] = self.defaults[provider, "embedding"]
        result = await self.client.post("/api/v1/knowledge-bases", json={"name": "fixture-" + uuid4().hex,
            **{key: str(value) if isinstance(value, UUID) else value for key, value in fields.items()}})
        return result

    async def state(self, kb):
        return (await self.client.get(f"/api/v1/knowledge-bases/{kb}/embedding")).json()

    async def draft(self, provider="local", capability="reranker", *, enabled=False):
        async with self.db.engine.begin() as conn:
            row = await registry.create_model(conn, self.settings, OPERATOR,
                ModelDraft(provider_id=provider, capability=capability,
                           api_model_name="s4-" + uuid4().hex, display_name="S4 fixture"))
        if not enabled:
            return row
        with patch("app.services.model_registry.httpx.AsyncClient", client_with_fixture):
            verified = await registry.verify(self.db, self.settings, row["id"], OPERATOR, uuid4())
        self.assertEqual(verified["attempt"]["status"], "verified")
        async with self.db.engine.begin() as conn:
            return await registry.patch_model(conn, self.settings, row["id"], OPERATOR,
                ModelPatch(row_version=verified["model"]["row_version"], enabled=True))

    async def seed(self, kb):
        async with self.db.engine.begin() as conn:
            return await seed_index(conn, UUID(kb), await read_binding(conn, UUID(kb)))

    async def test_defaults_and_explicit_partial_pair_are_persistent(self):
        cloud = await self.create()
        self.assertEqual(cloud.status_code, 201, cloud.text)
        cloud_id = cloud.json()["id"]
        before = await self.state(cloud_id)
        self.assertEqual(before["binding"]["provider"], "cloud")
        self.assertEqual(before["binding"]["fingerprint_version"], 2)
        self.assertEqual(before["reranker_binding"]["model_id"], str(self.defaults["cloud", "reranker"]))
        local = await self.create(reranker_model_id=self.defaults["local", "reranker"])
        self.assertEqual(local.status_code, 201, local.text)
        self.assertEqual((await self.state(local.json()["id"]))["binding"]["provider"], "local")
        self.settings = self.settings.model_copy(update={"CDP_RETRIEVAL_DEFAULT_PROVIDER": "local"})
        changed = await self.create()
        self.assertEqual((await self.state(changed.json()["id"]))["binding"]["provider"], "local")
        self.assertEqual(await self.state(cloud_id), before)
        self.settings = self.settings.model_copy(update={"CDP_RETRIEVAL_DEFAULT_PROVIDER": "invalid"})
        rejected = await self.create()
        self.assertIn("KB_RETRIEVAL_DEFAULT_INVALID", rejected.text)
        self.assertEqual(rejected.status_code, 422)
        self.assertEqual((await self.create(provider="local")).status_code, 201)

    async def test_capability_provider_and_foreign_key(self):
        for provider, other in (("local", "cloud"), ("cloud", "local")):
            mixed = await self.create(provider=provider, reranker_model_id=self.defaults[other, "reranker"])
            self.assertEqual(mixed.status_code, 201, mixed.text)
            state = await self.state(mixed.json()["id"])
            self.assertEqual(state["binding"]["provider"], provider)
            self.assertEqual(state["reranker_binding"]["model_id"], str(self.defaults[other, "reranker"]))
        pending = await self.draft()
        for model, code in ((self.defaults["local", "embedding"], "MODEL_NOT_ALLOWED_FOR_PURPOSE"),
                            (pending["id"], "MODEL_NOT_SELECTABLE"), (uuid4(), "MODEL_NOT_FOUND")):
            self.assertEqual((await self.create(provider="local", reranker_model_id=model)).json()["detail"], code)
        kb = (await self.create(provider="local")).json()["id"]
        with self.assertRaises(IntegrityError):
            async with self.db.engine.begin() as conn:
                await conn.execute(text("UPDATE knowledge_base_reranker_bindings SET model_id=:id WHERE kb_id=:kb"),
                                   {"id": uuid4(), "kb": UUID(kb)})
        other = str(self.defaults["cloud", "reranker"])
        async with self.db.engine.begin() as conn:
            changed = await change_reranker(conn, self.settings, UUID(kb), UUID(other), 1)
            self.assertEqual(changed["model_id"], UUID(other))
            self.assertEqual(changed["version"], 2)

    async def test_reranker_update_has_no_vector_side_effect_and_version_conflict(self):
        kb = (await self.create(provider="local")).json()["id"]
        await self.seed(kb)
        before = await self.state(kb)
        scope = await load_scope(self.db, UUID(kb))
        ranker = await self.draft(enabled=True)
        pending = await self.draft()
        url = f"/api/v1/knowledge-bases/{kb}/reranker"
        rejected = await self.client.put(url, json={"reranker_model_id": str(pending["id"]), "version": 1})
        self.assertEqual(rejected.status_code, 422)
        self.assertEqual(await self.state(kb), before)
        bodies = [{"reranker_model_id": value, "version": 1} for value in (str(ranker["id"]), None)]
        with patch("app.services.p5_vector_index.get_milvus") as milvus, patch("app.services.model_registry.post_model") as provider:
            replies = await asyncio.gather(*(self.client.put(url, json=body) for body in bodies))
            self.assertEqual(sorted(reply.status_code for reply in replies), [200, 412])
            milvus.assert_not_called()
            provider.assert_not_called()
        after = await self.state(kb)
        self.assertEqual(after["binding"], before["binding"])
        self.assertIsNone(after["rebuild"])
        self.assertEqual((await load_scope(self.db, UUID(kb)))["indexes"], scope["indexes"])
        self.assertEqual(after["reranker_binding"]["version"], 2)
        async with self.db.engine.connect() as conn:
            jobs = (await conn.execute(text("SELECT count(*) FROM vector_index_jobs WHERE kb_id=:kb"), {"kb": UUID(kb)})).scalar_one()
            self.assertEqual(jobs, 0)

    async def test_search_default_override_off_and_legacy_omission(self):
        kb = (await self.create(provider="local")).json()["id"]
        await self.seed(kb)
        override = await self.draft(enabled=True)
        url = f"/api/v1/knowledge-bases/{kb}/search"
        async def search(**fields):
            return await self.client.post(url, json={"query": "fixture", "mode": "hybrid", **fields})

        match = {"chunk_id": str(uuid4()), "text": "fixture", "rank": 1, "score": .9}
        with patch.object(model_dispatch, "retrieve", return_value={"matches": [match]}), \
             patch.object(model_dispatch, "keyword_search", return_value=[]), \
             patch.object(model_dispatch, "rerank", return_value=[(0, 1.0)]) as rerank:
            self.assertEqual((await search()).json()["reranker"], None)
            self.assertEqual((await search(rerank_mode="off")).json()["reranker"], None)
            self.assertEqual(rerank.await_count, 0)
            stored = (await search(rerank_mode="default")).json()["reranker"]
            self.assertEqual(stored["registry_id"], str(self.defaults["local", "reranker"]))
            specific = (await search(rerank_mode="override", reranker_model_id=str(override["id"]))).json()["reranker"]
            self.assertEqual(specific["registry_id"], str(override["id"]))
            mixed = await search(rerank_mode="override", reranker_model_id=str(self.defaults["cloud", "reranker"]))
            self.assertEqual(mixed.status_code, 200, mixed.text)
            self.assertEqual(mixed.json()["reranker"]["provider"], "cloud")
            self.assertEqual(rerank.await_count, 3)
        self.assertEqual((await self.state(kb))["reranker_binding"]["model_id"], stored["registry_id"])

    async def test_cross_provider_rebuild_failure_then_atomic_success(self):
        kb = (await self.create(provider="local")).json()["id"]
        source = await self.seed(kb)
        old = await self.state(kb)
        url = f"/api/v1/knowledge-bases/{kb}/embedding"
        target = {"embedding_model_id": str(self.defaults["cloud", "embedding"])}
        # A changed embedding still requires an explicit rebuild even when the ranker stays local.
        self.assertEqual((await self.client.put(url, json=target)).json()["detail"], "KB_EMBEDDING_REBUILD_REQUIRED")
        target["reranker_model_id"] = str(self.defaults["cloud", "reranker"])
        self.assertEqual((await self.client.put(url, json=target)).json()["detail"], "KB_EMBEDDING_REBUILD_REQUIRED")
        accepted = await self.client.post(url + "/rebuild", json=target)
        self.assertEqual(accepted.status_code, 202, accepted.text)
        self.assertEqual((await self.client.post(url + "/rebuild", json=target)).json()["id"], accepted.json()["id"])
        self.assertEqual((await self.client.put(f"/api/v1/knowledge-bases/{kb}/reranker",
            json={"reranker_model_id": None, "version": 1})).status_code, 409)
        async with self.db.engine.begin() as conn:
            await conn.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": lock_key(UUID(kb))})
            self.assertTrue(await embedding_rebuild_once(self.db, self.settings))
            self.assertEqual((await self.state(kb))["rebuild"]["status"], "running")
        with patch("app.services.p5_vector_index.publish_vectors", side_effect=ValueError("FIXTURE_WRITE_FAILED")):
            self.assertTrue(await embedding_rebuild_once(self.db, self.settings))
        failed = await self.state(kb)
        self.assertEqual(failed["rebuild"]["status"], "failed")
        self.assertEqual((failed["binding"], failed["reranker_binding"]), (old["binding"], old["reranker_binding"]))
        self.assertEqual((await load_scope(self.db, UUID(kb)))["index_count"], 1)
        next_job = await self.client.post(url + "/rebuild", json=target)
        self.assertEqual(next_job.status_code, 202, next_job.text)
        with patch("app.services.p5_vector_index.publish_vectors") as write:
            self.assertTrue(await embedding_rebuild_once(self.db, self.settings))
            self.assertEqual(write.call_args.kwargs["embedding_model"], next_job.json()["target"]["model"])
        after = await self.state(kb)
        self.assertEqual(after["rebuild"]["status"], "completed")
        self.assertEqual(after["binding"]["provider"], "cloud")
        self.assertEqual(after["reranker_binding"]["model_id"], target["reranker_model_id"])
        self.assertNotEqual((await load_scope(self.db, UUID(kb)))["indexes"][0]["index_id"], source["index_id"])

    async def test_legacy_scope_has_no_default_and_rejects_inconsistent_index(self):
        kb = uuid4()
        legacy = select_model(self.settings, "embedding", "local", "qwen3-embedding-0.6b").snapshot()
        async with self.db.engine.begin() as conn:
            await conn.execute(text("INSERT INTO knowledge_bases(id,name) VALUES (:kb,'S4 history fixture')"), {"kb": kb})
            await write_binding(conn, kb, legacy)
            item = await seed_index(conn, kb, legacy)
        state = await embedding_state(self.db, kb)
        self.assertTrue(state["legacy_binding"])
        self.assertIsNone(state["reranker_binding"])
        self.assertEqual((await load_scope(self.db, kb, include_retrieval=True))["model_config"], legacy)
        async with self.db.engine.begin() as conn:
            await conn.execute(text("INSERT INTO knowledge_base_reranker_bindings(kb_id,model_id,source) VALUES (:kb,:id,'settings')"),
                               {"kb": kb, "id": self.defaults["cloud", "reranker"]})
        result = await submit_job(self.db, self.settings, kb_id=kb, run_id=item["run"], snapshot=legacy, replaces_scope_id=None)
        self.assertEqual(result["result"], "ALREADY_INDEXED")
        self.assertEqual((await load_scope(self.db, kb, include_retrieval=True))["model_config"], legacy)
