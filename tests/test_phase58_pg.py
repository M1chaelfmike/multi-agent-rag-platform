"""Disposable PG17 only. No external model calls."""
import os
from uuid import uuid4

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker
from pydantic import SecretStr

from app.api.model_calls import model_calls
from app.core.config import get_settings
from app.services import default_models as defaults, model_directory
from app.services.canonical_model_management import lifecycle_impact
from app.services.model_availability import model_policy_digest
from app.services.model_calls import record_call_async, call_context
from app.services.model_registry import Model
from app.services.retrieval_binding import choose_pair

pytestmark = [pytest.mark.asyncio, pytest.mark.skipif(
    os.getenv("CDP_PHASE58_PG") != "cdp-m32a-phase58-pg", reason="requires isolated PG17")]


def engine(role):
    return create_async_engine(f"postgresql+asyncpg://cdp_v5_{role}@cdp-m32a-phase58-pg/cdp_v5_s6_check2")


async def test_worker_and_api_persist_safe_attempts():
    worker, api = engine("worker"), engine("app")
    key = uuid4().hex
    try:
        with call_context(provider_id="cloud", model_id=key, purpose="embedding_build"):
            for manager in (worker, api):
                await record_call_async(manager=manager, attempt_id=key, success=True, input_tokens=8)
            await record_call_async(manager=api, success=False, error_code="PROVIDER_TIMEOUT", retry_count=1)
        async with worker.connect() as c:
            assert not await c.scalar(text("SELECT has_table_privilege('model_calls','SELECT')"))
        await api.dispose()
        async with AsyncSession(api) as session:
            result = await model_calls("fixture", session, model=key)
            assert result["summary"]["requests"] == 2
            assert result["summary"]["logical_requests"] == 1
            assert {r["input_tokens"] for r in result["items"]} == {8, None}
            assert all(r["output_tokens"] is None for r in result["items"])
            from app.services.model_egress import current_restriction
            assert not await current_restriction(session, [], [])
            assert await current_restriction(session, [uuid4()], [uuid4()])
            assert not await session.scalar(text("SELECT has_table_privilege('model_calls','DELETE,UPDATE')"))
    finally:
        await api.dispose()
        await worker.dispose()


async def test_cross_provider_defaults_and_reference_sql(monkeypatch):
    api = engine("app")
    settings = get_settings()
    models = {}
    def resolve(settings, provider, purpose, name, **kwargs):
        return models[kwargs["registry_id"]]
    from app.services import model_availability
    monkeypatch.setattr(model_directory, "provider_model", resolve)
    monkeypatch.setattr(model_availability, "provider_model", resolve)
    try:
        async with api.connect() as c:
            ids = []
            for purpose, provider, adapter in [("embedding", "cloud", "openai_embedding"),
                                                ("reranker", "local", "llama_cpp_rerank")]:
                mid = uuid4()
                ids.append(mid)
                name = "fixture-" + purpose
                model = Model(provider, name, purpose, adapter, "https://fixture.invalid/v1",
                              SecretStr(""), registry_id=mid, dimension=1024 if purpose == "embedding" else None)
                models[mid] = model
                await c.execute(text("""
                    INSERT INTO model_registry(id,provider_id,api_model_name,display_name,capability,origin,
                       enabled,verification_status,verified_at,verified_policy,model_metadata)
                    VALUES (:id,:provider,:name,:name,:purpose,'user',true,'verified',now(),:policy,
                            jsonb_build_object('dimension',1024))
                """), dict(id=mid, provider=provider, name=name, purpose=purpose, policy=model_policy_digest(model)))
            version = (await defaults._load_row(c))["row_version"]
            for i, slot in enumerate(("embedding_model_id", "reranker_model_id")):
                await defaults.set_knowledge_base_default(c, settings, "fixture", row_version=version+i,
                    embedding_model_id=ids[0] if i == 0 else None,
                    reranker_model_id=ids[1] if i == 1 else None, changed={slot})
            snapshot, ranker, _ = await choose_pair(c, settings, None, None)
            assert snapshot["provider"] == "cloud" and ranker.provider == "local"
            impact = await lifecycle_impact(c, ids[0])
            assert impact["global_default_slots"] and impact["references"]["embedding_builds"] == 0
            await defaults.set_knowledge_base_default(c, settings, "fixture", row_version=version+2,
                embedding_model_id=None, reranker_model_id=None, changed={"reranker_model_id"})
            assert (await choose_pair(c, settings, None, None))[:2] == (snapshot, None)
            for table in ("v5_embeddings", "v5_index_current_versions", "v5_index_version_resources"):
                assert await c.scalar(text(f"SELECT count(*) FROM {table}")) == 0
            await c.rollback()
    finally:
        await api.dispose()

async def test_gateway_uses_worker_role_and_persists_one_identity(monkeypatch):
    from contextlib import asynccontextmanager
    import httpx
    from app.services import model_registry
    from app.services.model_egress import worker_resource, content_scope, recheck_worker, restricted

    worker, api = engine("worker"), engine("app")
    seen = []
    async def respond(request):
        seen.append(request.url.path)
        return httpx.Response(200, json={"usage": {"prompt_tokens": 9}})

    @asynccontextmanager
    async def client():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
            yield http

    monkeypatch.setattr(model_registry, "model_http_client", client)
    try:
        with worker_resource(async_sessionmaker(worker), uuid4()), content_scope(False):
            await recheck_worker()
            assert restricted()
        async with api.begin() as c:
            mid = uuid4()
            name = "fixture-" + mid.hex
            identity = await c.scalar(text("""
                INSERT INTO model_registry(id,provider_id,api_model_name,display_name,capability,origin)
                VALUES (:id,'local',:name,:name,'chat','user') RETURNING identity_id
            """), dict(id=mid, name=name))
        model = Model("local", name, "chat", "llama_cpp", "https://fixture.invalid", SecretStr(""),
                      registry_id=mid, verify_once=True)
        with call_context(manager=worker, actor_id="fixture"):
            await model_registry.post_model(model, "chat/completions", {"prompt":"synthetic"}, 5)
        async with AsyncSession(api) as session:
            result = await model_calls("fixture", session, model=str(identity))
            assert seen == ["/chat/completions"]
            assert result["summary"]["requests"] == 1
            assert result["items"][0]["verification"]
            assert result["items"][0]["input_tokens"] == 9
            assert "synthetic" not in str(result)
    finally:
        await worker.dispose()
        await api.dispose()
