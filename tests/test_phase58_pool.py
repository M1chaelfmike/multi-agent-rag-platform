"""Managed PG17 regression. Only run on a disposable, explicitly marked 0045 cluster."""
import asyncio
from collections import Counter
from contextlib import AsyncExitStack, asynccontextmanager
from math import ceil
import os
from time import perf_counter
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
from sqlalchemy import event, text

from app.api import document_management, infrastructure_runtime
from app.db.session import get_database_manager
from app.main import app
from app.schemas.dynamic_configuration import Save, Replace
from app.schemas.providers import PROVIDERS, ProviderSettings, provider_config_id
from app.services import model_directory, model_registry, provider_configuration as providers
from app.services import retrieval_runtime
from app.services.document_management import enabled_embeddings
from app.services.document_storage import DocumentBlobStore
from app.services.document_update_worker import DocumentUpdateCoordinator
from app.services.dynamic_configuration import get_dynamic_configuration
from app.services.model_calls import record_call_async
from scripts.p3_run_worker import _worker_factory
from tests.test_phase2_knowledge_permissions import create_kb
from tests.test_phase3_document_upload import FakeMinio, upload
from tests.test_v5_assets import store  # noqa: F401
from tests.test_v5_identity import HEADERS, ORIGIN
from tests.test_v5_user_admin import create_account, ensure_super_admin

pytestmark = [pytest.mark.asyncio, pytest.mark.skipif(
    os.getenv("CDP_58G_ISOLATED") != "1", reason="requires disposable managed PG17")]


async def seed_provider(manager):
    config = get_dynamic_configuration()
    key = provider_config_id("cloud")
    if not (await config.read(key))["revision"]:
        settings = ProviderSettings(enabled=True, endpoint=PROVIDERS["cloud"].endpoint, timeout_seconds=15)
        async with manager.engine.connect() as conn:
            impact = await providers.affected_bindings(conn, "cloud", 0, {}, settings)
        draft = SimpleNamespace(expected_revision=0, impact_digest=impact.get("impact_digest"))
        await config.save(key, Save(expected_revision=0, settings=settings,
                          credentials={"api_key": Replace(action="REPLACE", value=uuid4().hex)}),
                          "fixture", policy=providers.save_policy("cloud", draft))
    async with providers.provider_operation() as scoped, manager.engine.begin() as conn:
        for purpose, name in (("embedding", "Qwen/Qwen3-Embedding-8B"), ("reranker", "Qwen/Qwen3-Reranker-8B")):
            existing = await model_directory.find_model(conn, "cloud", purpose, name)
            if existing:
                continue
            row = (await conn.execute(text("""
                INSERT INTO model_registry(id,provider_id,api_model_name,display_name,capability,origin,
                  enabled,visible,verification_status,verified_at,verified_policy,model_metadata)
                VALUES (gen_random_uuid(),'cloud',:name,:name,:purpose,'user',true,true,'verified',
                        now(),repeat('a',64),CASE WHEN :is_embedding THEN jsonb_build_object('dimension',1024)
                            ELSE '{}'::jsonb END)
                RETURNING *
            """), dict(name=name, purpose=purpose, is_embedding=purpose == "embedding"))).mappings().one()
            digest = model_directory.policy_digest(model_directory.to_model(scoped, row))
            await conn.execute(text("UPDATE model_registry SET verified_policy=:digest WHERE id=:id"),
                               dict(digest=digest, id=row["id"]))


class PoolTrace:
    def __init__(self, pool, monkeypatch):
        self.pool = pool
        self.held = {}
        self.reset()
        event.listen(pool, "checkout", self.checkout)
        event.listen(pool, "checkin", self.checkin)
        connect = pool.connect

        def timed_connect():
            if asyncio.current_task() in self.held.values():
                self.nested += 1
            started = perf_counter()
            try:
                return connect()
            finally:
                self.wait.append(perf_counter() - started)
        monkeypatch.setattr(pool, "connect", timed_connect)

    def reset(self):
        self.nested = self.peak = 0
        self.wait, self.duration = [], []

    def checkout(self, connection, record, proxy):
        self.held[record] = asyncio.current_task()
        record.record_info["start"] = perf_counter()
        self.peak = max(self.peak, len(self.held))

    def checkin(self, connection, record):
        self.held.pop(record)
        self.duration.append(perf_counter() - record.record_info["start"])

    async def batch(self, http, label, paths):
        self.reset()

        async def request(path):
            started = perf_counter()
            response = await http.get(path)
            return response.status_code, (perf_counter() - started) * 1000

        result = await asyncio.gather(*(request(path) for path in paths))
        latency = sorted(ms for _, ms in result)
        errors = Counter(status for status, _ in result if status != 200)
        print(label, len(result), dict(errors), *(round(latency[ceil(p * len(result)) - 1], 1)
              for p in (.5, .95, 1)), self.peak, self.pool.checkedout(), self.nested,
              len(self.wait), len(self.duration), round(max(self.wait)*1000), round(max(self.duration)*1000))
        return sum(errors.values()), self.nested, self.pool.checkedout(), len(self.held)


async def test_document_pool(store, monkeypatch):
    manager = get_database_manager()
    async with manager.engine.connect() as conn:
        assert await conn.scalar(text("""SELECT current_setting('cdp.isolated', true)='phase58g'
            AND current_setting('server_version_num')::int/10000=17
            AND current_user='cdp_v5_app' AND version_num='20261220_0045' FROM alembic_version"""))
    worker, factory = await _worker_factory()
    try:
        await exercise(manager, worker, factory, store, monkeypatch)
    finally:
        await worker.dispose()
        await app.state.database_runtime.close()


async def exercise(manager, worker, factory, store, monkeypatch):
    await seed_provider(manager)
    owner, employee, password = await ensure_super_admin(manager.session_factory)
    blobs = DocumentBlobStore(store.root, minio_client=FakeMinio(), bucket="pool-originals",
                              artifact_bucket="pool-artifacts")

    @asynccontextmanager
    async def storage(services, **kwargs):
        assert services == ("minio",)
        yield

    monkeypatch.setattr(infrastructure_runtime, "operation", storage)
    monkeypatch.setattr(document_management, "blobs", lambda api: blobs)
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url=ORIGIN, headers=HEADERS) as http:
        assert (await http.post("/api/v1/auth/login", json={
            "employee_id": employee, "password": password.get_secret_value()})).status_code == 204
        kb = await create_kb(http, f"pool-{uuid4().hex[:8]}", "private", False)
        response = await upload(http, "fixture.md", (uuid4().hex + "\n\n" + "Alpha paragraph.\n\n"*120).encode(),
                                kb_ids=[kb["kb_id"]], confidential=False, stage="CHUNK")
        assert response.status_code == 201
        doc = response.json()
        read = blobs.read_bytes_async
        storage_samples = []

        async def delayed_read(*args, **kwargs):
            storage_samples.append((manager.engine.pool.checkedout(), worker.pool.checkedout()))
            await asyncio.sleep(.12)
            return await read(*args, **kwargs)

        monkeypatch.setattr(blobs, "read_bytes_async", delayed_read)
        coordinator = DocumentUpdateCoordinator(factory, store, blobs, adapter=None)
        assert await coordinator.run_once()
        root = "/api/v1/v5"
        base = root + "/documents/" + doc["document_id"]
        options = root + "/retrieval/console/options"
        config = root + "/documents/configurations"
        fresh = base + "/embedding-freshness"
        selection = base + "/retrieval/options"
        async with manager.engine.connect() as conn:
            builds = (await conn.execute(text("""SELECT b.build_id,
                a.snapshot->'compute'->'model'->>'strategy_id' AS chunker_id FROM v5_chunk_builds b
                JOIN v5_artifacts a ON a.artifact_id=b.build_id AND a.doc_id=b.doc_id
                JOIN v5_documents d ON d.processing_doc_id=b.doc_id WHERE d.document_id=:doc"""),
                {"doc": doc["document_id"]})).all()
        assert builds
        candidates = [base + f"/retrieval/builds/{build}/embeddings" for build, _ in builds]
        assert (await http.get(config)).json()["embeddings"]
        trace = PoolTrace(manager.engine.sync_engine.pool, monkeypatch)
        combo = [fresh, selection, *candidates, options, config, base, base+"/markdown-versions",
                 base+"/chunks?chunker_id="+builds[0].chunker_id, base+"/history",
                 "/api/v1/models/choices", root+"/tasks/chains", base+"/source-versions"]
        results = []
        for count in (1, 5, 10, 20):
            results.append(await trace.batch(http, "freshness", [fresh]*count))
        for _ in range(3):
            results.append(await trace.batch(http, "tabs", combo))
        assert not any(any(row) for row in results)
        content = base + "/source-versions/" + doc["source_version_id"] + "/content"
        assert (await http.get(content)).status_code == 200
        assert len(storage_samples) >= 2 and not any(any(pair) for pair in storage_samples)
        assert (await http.get(root + "/documents/" + str(uuid4()))).status_code == 404
        await check_cancellation(manager, http, owner, fresh)
        assert (await http.get(fresh)).status_code == 200
        await check_statistics(manager, worker)
        await check_runtime(manager, factory, monkeypatch)
        management = ("/api/v1/models/registry", "/api/v1/settings/chunking", "/api/v1/model-calls")
        for path in management:
            assert (await http.get(path)).status_code == 200
        for role in ("ADMIN", "USER"):
            account, secret = await create_account(manager.session_factory, owner, "pool", role)
            assert (await http.post("/api/v1/auth/login", json={
                "employee_id": account.employee_id, "password": secret.get_secret_value()})).status_code == 204
            for path in management:
                assert (await http.get(path)).status_code == 403
            assert (await http.get(fresh)).status_code == 400
            assert (await http.get(fresh, params={"kb_id": kb["kb_id"]})).status_code == 404
            assert (await http.get(config)).status_code == 200
        assert not trace.held and trace.pool.checkedout() == 0
        assert worker.pool.checkedout() == 0


async def check_cancellation(manager, http, owner, path):
    # Cancel in real PG lock wait, then cancel a waiter queued behind five checkouts.
    async with manager.engine.begin() as blocker:
        await blocker.execute(text("SELECT principal_id FROM principals WHERE principal_id=:id FOR UPDATE"),
                              {"id": owner})
        pending = asyncio.create_task(http.get(path))
        try:
            async with asyncio.timeout(3):
                while not await blocker.scalar(text("""
                    SELECT EXISTS (SELECT FROM pg_stat_activity
                      WHERE pg_backend_pid()=ANY(pg_blocking_pids(pid)))
                """)):
                    await asyncio.sleep(.01)
        finally:
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
    async with AsyncExitStack() as stack:
        for _ in range(5):
            await stack.enter_async_context(manager.engine.connect())
        pending = asyncio.create_task(http.get(path))
        await asyncio.sleep(.1)
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
    assert manager.engine.pool.checkedout() == 0


async def check_runtime(manager, factory, monkeypatch):
    # Worker role cannot SELECT credentials. Its config read uses the app pool.
    async with factory.begin() as db:
        assert not await db.scalar(text("SELECT has_table_privilege('dynamic_credentials','SELECT')"))
        configs = await enabled_embeddings(db)
    assert configs and (await providers.embedding_execution(configs[0])).revision > 0
    async with manager.session_factory.begin() as db:
        info = await retrieval_runtime.resolve_reranker_info(db)
    assert info and info.admitted
    samples = []

    async def send(request):
        samples.append(manager.engine.pool.checkedout())
        await asyncio.sleep(.15)
        return httpx.Response(200, json={"results": [
            {"index": 0, "relevance_score": .7}, {"index": 1, "relevance_score": .4}]})

    @asynccontextmanager
    async def client():
        async with httpx.AsyncClient(transport=httpx.MockTransport(send)) as http:
            yield http

    monkeypatch.setattr(model_registry, "model_http_client", client)
    _, meta = await retrieval_runtime.execute_rerank(info, query="fixture", documents=["a", "b"])
    assert meta["reranked"] and samples == [0]


async def check_statistics(manager, worker):
    key = uuid4().hex
    for engine in (manager.engine, worker):
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
            await record_call_async(manager=engine, provider_id="cloud", model_id=key,
                                    purpose="embedding_build", success=True)
            await conn.rollback()
    async with manager.engine.connect() as conn:
        assert await conn.scalar(text("SELECT count(*) FROM model_calls WHERE model_id=:key"),
                                 {"key": key}) == 2
