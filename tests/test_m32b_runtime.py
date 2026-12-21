"""Disposable PG17 only. Replace the HTTP boundary, never contact a provider."""
import os
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
from sqlalchemy import text
from sqlalchemy.engine import URL
from sqlalchemy.ext.asyncio import create_async_engine

from app.db.bootstrap_store import BootstrapStore
from app.db.bootstrap_v5 import VALIDATION_DB
from app.schemas.dynamic_configuration import ConfigurationError, Save, Replace
from app.schemas.providers import PROVIDERS, ProviderSettings, DashScopeSettings, provider_config_id
from app.services import provider_configuration as pc
from app.services.dense_milvus import DATABASE, MilvusDense
from app.services.document_management import enabled_embeddings
from app.services.document_update_worker import caption_client, caption_revision, caption_identity, caption_model, DocumentWorkerError
from app.services.dynamic_configuration import DynamicConfiguration
from app.services.retrieval_runtime import default_query_embedding_transport, _dynamic_siliconflow_settings
from app.services.multi_implementation_retrieval import RetrievalUnavailable


def test_dense_timeout():
    config = SimpleNamespace(settings=SimpleNamespace(database=DATABASE, endpoint="test", timeout_seconds=17))
    scope = SimpleNamespace(services={"milvus": (config, None)}, milvus=object)
    assert MilvusDense.from_operation(scope).timeout == 17


def test_caption_identity():
    row = dict(id=uuid4(), identity_id=uuid4(), provider_id="cloud", api_model_name="same",
               model_metadata={"version": "1"})
    def digest(model=row, source="doc", data="sha", prompt="v1"):
        return caption_identity(model, "endpoint", source, "md", prompt, "en", [("image", data, "prompt")])
    assert digest() == digest(dict(row))
    assert caption_revision(row) == "1"
    assert caption_revision({"model_metadata": {}}) is None
    assert caption_revision({"model_metadata": {"version": "latest"}}) is None
    for update in (dict(id=uuid4()), dict(provider_id="dashscope"), dict(identity_id=uuid4()),
                   dict(model_metadata={"version": "2"}), dict(model_metadata={})):
        assert digest() != digest({**row, **update})
    assert digest() not in (digest(source="other"), digest(data="changed"), digest(prompt="v2"))


@pytest.mark.asyncio
async def test_managed_execution(monkeypatch):
    host = os.getenv("M32_TEST_HOST", "")
    if not host.startswith("cdp-m32a-") or not host.endswith("-pg"):
        pytest.skip("requires disposable M3.2 PG17 runner")

    def engine(role):
        return create_async_engine(URL.create("postgresql+asyncpg", host=host, database=VALIDATION_DB,
            username="cdp_v5_" + role, password=Path("/tmp", role).read_text().strip()), hide_parameters=True)

    owner, app, worker = map(engine, ("migrator", "app", "worker"))
    store = BootstrapStore(Path("/tmp/m32b-test"))
    Path("/tmp/m32b-test/bootstrap").mkdir(mode=0o700, parents=True, exist_ok=True)
    api = DynamicConfiguration(SimpleNamespace(engine=app), store)
    config_pool = engine("app")  # separate from the 0038 worker task connection
    background = DynamicConfiguration(SimpleNamespace(engine=config_pool), store)
    monkeypatch.setattr(pc, "get_dynamic_configuration", lambda: api)
    monkeypatch.setenv("CDP_SILICONFLOW_API_KEY", uuid4().hex)
    calls = []

    async def send(self, request):
        calls.append((request.url.host, request.extensions["timeout"]["read"]))
        assert request.headers.get("authorization")
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "example"}]})
        return httpx.Response(200, json={"model": "Qwen/Qwen3-Embedding-8B",
            "data": [{"index": 0, "embedding": [1.0] * 1024}]})

    monkeypatch.setattr(pc.ProviderAsyncTransport, "handle_async_request", send)

    async def change(provider, endpoint, seconds, enabled=True):
        cid = provider_config_id(provider)
        async with owner.connect() as conn:
            rev = await conn.scalar(text("SELECT revision FROM dynamic_configuration WHERE config_id=:id"), {"id": cid})
        cls = DashScopeSettings if provider == "dashscope" else ProviderSettings
        settings = cls(enabled=enabled, endpoint=endpoint, timeout_seconds=seconds)
        draft = Save(expected_revision=rev or 0, settings=settings,
                     credentials={"api_key": Replace(action="REPLACE", value=uuid4().hex)})
        async with app.connect() as conn:
            before = await api.repository.record(conn, cid)
            impact = await pc.affected_bindings(conn, provider, rev or 0, before["config"] if before else {}, settings)
        await api.save(cid, draft, "synthetic", policy=pc.save_policy(provider, SimpleNamespace(
            expected_revision=rev or 0, impact_digest=impact.get("impact_digest"))))

    try:
        async with owner.begin() as conn:
            for provider, model, cap in (("cloud", "Qwen/Qwen3-Embedding-8B", "embedding"),
                                         ("dashscope", "same", "vlm_caption"), ("cloud", "same", "vlm_caption")):
                await conn.execute(text("""
                    INSERT INTO model_registry(id,provider_id,api_model_name,display_name,capability,origin,
                        enabled,visible,is_default,verification_status,verified_at,verified_policy,model_metadata)
                    SELECT gen_random_uuid(),CAST(:p AS varchar),CAST(:m AS varchar),'synthetic',:c,'user',true,true,false,'verified',clock_timestamp(),repeat('a',64),'{"dimension": 1024}'
                    WHERE NOT EXISTS (SELECT 1 FROM model_registry WHERE provider_id=:p AND api_model_name=:m)
                """), dict(p=provider, m=model, c=cap))
        async with worker.connect() as conn:
            profile = (await enabled_embeddings(conn))[0]
            ids = (await conn.execute(text("SELECT id FROM model_registry WHERE capability='vlm_caption'"))).scalars()
            rows = [await caption_model(conn, str(mid)) for mid in ids]
            assert {r["provider_id"] for r in rows} == {"cloud", "dashscope"}
            with pytest.raises(DocumentWorkerError):
                await caption_model(conn, str(uuid4()))
        query = await default_query_embedding_transport()
        cloud = PROVIDERS["cloud"].endpoint
        await change("cloud", cloud, 300)
        assert (await _dynamic_siliconflow_settings())[2] == 90
        assert (await pc.execution_provider("cloud", "vlm_caption")).timeout == 240
        record = await api.resolve("provider.siliconflow")
        await pc.probe("cloud", record.settings, record.credentials)
        assert len(await query.embed(profile, "hello")) == 1024
        assert calls == [("api.siliconflow.cn", 8), ("api.siliconflow.cn", 120)]
        monkeypatch.setattr(pc, "get_dynamic_configuration", lambda: background)
        build = await pc.embedding_execution(profile)
        assert build.timeout == 120 and build.key == record.credentials["api_key"]
        a = PROVIDERS["dashscope"].endpoint
        b = a.replace("dashscope.", "dashscope-intl.")
        await change("dashscope", a, 15)
        first = await pc.execution_provider("dashscope", "vlm_caption")
        await change("dashscope", b, 41)
        second = await pc.execution_provider("dashscope", "vlm_caption")
        assert first.endpoint == a and first.timeout == 15
        assert second.endpoint == b and second.timeout == 41 and second.revision == first.revision + 1
        assert second.key != first.key
        for captured in (first, second):
            async with caption_client(captured) as client:
                assert client.timeout.connect == 15 and client.timeout.pool == 15
                assert client.timeout.write == captured.timeout
                await client.post(captured.endpoint + "/chat/completions", json={})
        assert calls[2:] == [("dashscope.aliyuncs.com", 15), ("dashscope-intl.aliyuncs.com", 41)]
        monkeypatch.setattr(pc, "get_dynamic_configuration", lambda: api)
        assert second == await pc.execution_provider("dashscope", "vlm_caption")
        with pytest.raises(ConfigurationError):
            await pc.execution_provider("dashscope", "embedding")
        await change("cloud", "https://denied.invalid/v1", 25)
        with pytest.raises(RetrievalUnavailable):
            await query.embed(profile, "blocked")
        await change("cloud", cloud, 25, False)
        with pytest.raises(ConfigurationError, match="DISABLED"):
            await _dynamic_siliconflow_settings()
        with pytest.raises(RetrievalUnavailable):
            await query.embed(profile, "blocked")
        await change("cloud", cloud, 25)
        async with owner.begin() as conn:
            await conn.execute(text("""UPDATE dynamic_credentials SET ciphertext=set_byte(ciphertext,0,
                get_byte(ciphertext,0) # 1) WHERE config_id='provider.siliconflow'"""))
        with pytest.raises(RetrievalUnavailable):
            await query.embed(profile, "blocked")
        assert len(calls) == 4
        await change("cloud", cloud, 25)
        async with owner.begin() as conn:
            await conn.execute(text("DELETE FROM dynamic_credentials WHERE config_id='provider.siliconflow'"))
        with pytest.raises(RetrievalUnavailable):
            await query.embed(profile, "missing")
        assert len(calls) == 4
        await change("cloud", cloud, 25)
        assert len(await query.embed(profile, "new")) == 1024
        assert calls[-1] == ("api.siliconflow.cn", 25)
    finally:
        for pool in (owner, app, worker, config_pool):
            await pool.dispose()
