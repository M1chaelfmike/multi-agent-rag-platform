"""Foundation contracts plus a disposable PG17/ASGI acceptance exercise."""
import asyncio
import hashlib
import os
import secrets
from types import SimpleNamespace
from typing import get_args
from uuid import uuid4

import pytest
from fastapi import FastAPI, HTTPException
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.api.authentication import COOKIE
from app.api.infrastructure_runtime import dependencies
from app.api.workflows import router
from app.db.session import get_db_session
from app.schemas.workflow import Evidence, NodeKey, PromptKey, RunCreate, SchemeCreate, WorkflowConfig
from app.services.workflow.prompts import TEMPLATES
from app.services.authentication import authenticate
from app.services.model_attempt import token_fields
from app.services.model_calls import record_call_async
from app.services.private_assets import Assets
from app.services.workflow import configuration
from app.services.workflow.journal import Journal
from app.services.workflow.retention import Retention, maintain


def test_contracts():
    cfg = WorkflowConfig()
    assert cfg.retrieval.top_k == 20 and cfg.rerank.threshold is None
    assert cfg.context.budget == 8192 and cfg.max_corrections == 1
    for field in ("actor_id", "endpoint", "token", "question", "result"):
        with pytest.raises(ValidationError):
            SchemeCreate(name="x", config={field: "forbidden"})
    with pytest.raises(ValidationError):
        RunCreate(question="x", scheme_id=uuid4())
    with pytest.raises(ValidationError):
        WorkflowConfig(max_corrections=4)
    with pytest.raises(ValueError):
        configuration.validate_prompt("generation", "{{secret}}")
    with pytest.raises(ValueError):
        Retention(30, 7, 90)
    assert token_fields({})["cached_input_tokens"] is None
    assert token_fields({"completion_tokens_details": {"reasoning_tokens": 0}})["reasoning_tokens"] == 0
    assert dependencies("POST", "/api/v1/workflows/runs") == ()
    for key, template in configuration.templates().items():
        configuration.validate_prompt(key, template)


@pytest.mark.parametrize("base,child,slot", [("generation", "correction", "P06"), ("direct", "system", "P08")])
def test_prompt_inheritance(base, child, slot):
    assert set(get_args(PromptKey)) == {spec.key for spec in TEMPLATES.values()}
    assert "correction" not in get_args(NodeKey)
    primary, secondary = uuid4(), uuid4()
    cfg = WorkflowConfig(nodes={base: dict(model_id=primary, temperature=0.6, max_tokens=200,
                                         streaming=False, prompt="parent")})
    inherited = configuration.resolve_options(cfg, child)
    assert inherited.model_id == primary and inherited.temperature == 0.6 and not inherited.streaming
    assert inherited.prompt == TEMPLATES[slot].business and inherited.max_tokens == 200
    changed = configuration.effective(cfg.model_dump(), {"nodes": {child: {
        "model_id": secondary, "temperature": 0, "streaming": True, "prompt": "child {{query}}"}}})
    resolved = configuration.resolve_options(changed, child)
    assert resolved.model_id == secondary and resolved.temperature == 0 and resolved.streaming
    assert resolved.max_tokens == 200 and resolved.prompt == "child {{query}}"
    restored = configuration.effective(changed.model_dump(), {"nodes": {child: {"prompt": None}}})
    assert configuration.resolve_options(restored, child).prompt == TEMPLATES[slot].business
    assert configuration.resolve_options(restored, base).prompt == "parent"


@pytest.mark.asyncio
@pytest.mark.skipif(os.getenv("CDP_S81_TEST") != "cdp-s81a-pg", reason="requires isolated PG17 fixture")
async def test_pg_workflow(monkeypatch):
    from tests.s81_pg_fixture import prepare
    db = await prepare()
    url = f"postgresql+asyncpg://cdp_v5_app@cdp-s81a-pg/{db}"
    engine = create_async_engine(url)
    admin = create_async_engine(url.replace("cdp_v5_app@", "cdp_v5_migrator@"))
    factory = async_sessionmaker(engine, expire_on_commit=False)
    app = FastAPI()
    app.include_router(router, prefix="/api/v1")
    assert "RunDetail" in app.openapi()["components"]["schemas"]

    async def session():
        async with factory() as db_session:
            yield db_session
    app.dependency_overrides[get_db_session] = session
    clients = []
    tokens = []
    async with admin.begin() as conn:
        for role in ("ADMIN", "ADMIN", "SUPER_ADMIN", "USER"):
            actor, token = uuid4(), secrets.token_urlsafe(32)
            await conn.execute(text("""INSERT INTO principals(principal_id,issuer,subject,kind,status)
                VALUES(:id,'local',:name,'user','active')"""), dict(id=actor, name=actor.hex))
            await conn.execute(text("""INSERT INTO user_accounts(user_id,name,role,status)
                VALUES(:id,:name,:role,'ACTIVE')"""), dict(id=actor, name=role, role=role))
            await conn.execute(text("""INSERT INTO identity_sessions(session_id,user_id,token_digest,epoch,expiry)
                VALUES(gen_random_uuid(),:id,:digest,0,now()+interval '1 hour')"""),
                               dict(id=actor, digest=hashlib.sha256(token.encode()).digest()))
            tokens.append(token)
            clients.append(AsyncClient(transport=ASGITransport(app=app), base_url="https://test/api/v1/workflows/",
                                       cookies={COOKIE: token}, headers={"Origin": "https://test", "X-CDP-CSRF": "1"}))
        assert not await conn.scalar(text("SELECT has_table_privilege('cdp_v5_worker','v5_workflow_runs','SELECT')"))
        assert not await conn.scalar(text("SELECT has_column_privilege('cdp_v5_app','v5_workflow_runs','actor_id','UPDATE')"))
        from app.db import bootstrap_v5
        await conn.execute(text("GRANT SELECT ON v5_workflow_runs TO cdp_v5_worker"))
        assert not await bootstrap_v5.permissions(conn, chunk_foundation=True, index_versions=True, user_admin=True,
            knowledge_completion=True, document_management=True, confidential_view=True,
            task_center=True, document_retrieval=True)
        await conn.execute(text("REVOKE SELECT ON v5_workflow_runs FROM cdp_v5_worker"))

    async def execute(method, *args, **kwargs):
        async with factory() as session:
            actor = await authenticate(session, tokens[0])
            api = Assets(session, actor, tokens[0], None)
            async with api.transaction(share_identity=True):
                return await getattr(Journal(api), method)(*args, **kwargs)

    a, b, sa, user = clients
    try:
        assert (await user.get("schemes")).status_code == 403
        assert (await user.post("runs", json={})).status_code == 403
        capabilities = (await a.get("capabilities")).json()
        assert capabilities["prompt_ids"] == {spec.key: spec.id for spec in TEMPLATES.values()}
        assert "system" in capabilities["prompts"] and not capabilities["executor_available"]
        assert set(capabilities["variables"]["system"]) == {"query", "results"}
        prompts = {spec.key: {"prompt": spec.id + " {{query}}"} for spec in TEMPLATES.values()}
        prompts["generation"].update(thinking="enabled", reasoning_effort="high")
        created = await a.post("schemes", json={"name": "Shared", "config": {"nodes": prompts, "thinking": "disabled"}})
        assert created.status_code == 201, created.text
        original = created.json()
        for name, item in prompts.items():
            assert original["config"]["nodes"][name]["prompt"] == item["prompt"]
        path = "schemes/" + original["scheme_id"]
        assert (await b.get(path)).json() == original
        update = {"row_version": 1, "name": "Edited", "config": original["config"]}
        edits = await asyncio.gather(*(b.put(path, json=update) for _ in range(2)))
        assert sorted(x.status_code for x in edits) == [200, 409]
        edited = (await a.get(path)).json()
        assert edited["created_by"] == original["created_by"] != edited["updated_by"]
        copied = await sa.post(path + "/copy", json={"name": "Copy", "row_version": 2})
        assert copied.status_code == 201
        assert copied.json()["config"] == original["config"]
        assert edited["config"]["nodes"]["generation"]["reasoning_effort"] == "high"
        trial = {"scheme_id": original["scheme_id"], "expected_row_version": 2,
                 "overrides": {"retrieval": {"top_k": 17}}}
        invalid = await a.post("validate", json=trial)
        assert invalid.status_code == 200 and not invalid.json()["valid"], invalid.text

        async def simulated_binding(db, settings, key, options):
            return {"model": "fixture", "capability": "chat"}

        async def simulated_profiles(db):
            return SimpleNamespace(profiles=[SimpleNamespace(key="fixture", public=lambda: {"profile_key": "fixture"})])
        # No external models on the ephemeral cluster. All persistence below uses real App grants.
        monkeypatch.setattr(configuration, "chat_binding", simulated_binding)
        monkeypatch.setattr(configuration, "load_embedding_profile_catalog", simulated_profiles)
        trial["overrides"].update(nodes={"correction": {"prompt": None, "reasoning_effort": "low"}},
                                  thinking="provider_default", rerank={"enabled": False})
        headers = {"Idempotency-Key": str(uuid4())}
        body = dict(trial, question="trial")
        receipts = await asyncio.gather(*(a.post("runs", json=body, headers=headers) for _ in range(4)))
        assert all(r.status_code == 202 for r in receipts), receipts[0].text
        assert len({r.json()["run_id"] for r in receipts}) == 1
        assert (await a.post("runs", json=dict(body, question="different"), headers=headers)).status_code == 409
        run = receipts[0].json()["run_id"]
        route = "runs/" + run
        with pytest.raises(IntegrityError):
            async with engine.begin() as conn:
                await conn.execute(text("UPDATE v5_workflow_runs SET snapshot='{}'::jsonb WHERE run_id=:id"),
                                   {"id": run})
        assert (await a.get(route + "/evidence/0")).status_code == 422
        assert (await b.get("runs")).json() == []
        assert (await b.get(route)).status_code == 404
        assert (await sa.get(route)).status_code == 200
        assert (await b.post(route + "/cancel")).status_code == 404
        assert (await user.get(route + "/events")).status_code == 403
        assert (await b.get(route + "/events")).status_code == 404
        assert (await a.get(path)).json()["config"]["retrieval"]["top_k"] == 20
        assert (await a.get(path)).json()["config"]["thinking"] == "disabled"
        assert (await b.delete(path + "?row_version=2")).status_code == 204
        assert (await a.get(path)).status_code == 404
        snapshot = (await a.get(route)).json()["snapshot"]
        assert snapshot["graph_version"] == "s8.1-f"
        assert snapshot["config"]["retrieval"]["top_k"] == 17
        assert snapshot["requested_generation"]["thinking"] == "provider_default"
        assert snapshot["requested_generation"]["nodes"]["correction"]["thinking"] == "inherit"
        assert snapshot["config"]["nodes"]["correction"]["thinking"] == "enabled"
        assert snapshot["config"]["nodes"]["correction"]["reasoning_effort"] == "low"
        assert "prompt" not in snapshot["requested_generation"]["nodes"]["correction"]
        assert snapshot["prompt_ids"] == capabilities["prompt_ids"]
        assert snapshot["config"]["nodes"]["correction"]["prompt"] == TEMPLATES["P06"].business
        assert snapshot["config"]["nodes"]["system"]["prompt"] == prompts["system"]["prompt"]
        assert (await a.post("runs", json=body, headers=headers)).json()["run_id"] == run

        await execute("start", run)
        first = await execute("begin_node", run, "generation")
        await execute("signal", run, first, "node.delta", delta="sample")
        with await execute("call", run, first):
            attempt = uuid4()
            for _ in range(2):
                await record_call_async(attempt_id=attempt, purpose="chat", success=True, ttft_ms=21,
                                        **token_fields({"prompt_tokens_details": {"cached_tokens": 7}}))
        await execute("finish_node", run, first, "completed")
        second = await execute("begin_node", run, "generation", 2)
        assert second != first
        await asyncio.gather(*(execute("signal", run, second, "node.progress", progress=p) for p in range(5)))
        results = await asyncio.gather(*(a.post(route + "/cancel") for _ in range(3)))
        assert {r.json()["status"] for r in results} == {"cancelled"}
        with pytest.raises(HTTPException):
            await execute("finish_node", run, second, "completed")
        with pytest.raises(HTTPException):
            await execute("begin_node", run, "verification")
        usage = (await a.get(route + "/nodes/" + str(first))).json()
        assert usage["usage"]["attempts"] == 1 and usage["calls"][0]["ttft_ms"] == 21
        assert usage["usage"]["cached_input_tokens"] == 7 and usage["usage"]["reasoning_tokens"] is None
        stream = await a.get(route + "/events", headers={"Last-Event-ID": "2"})
        seq = [int(line[4:]) for line in stream.text.splitlines() if line.startswith("id: ")]
        assert seq == list(range(3, results[0].json()["last_seq"] + 1))
        assert stream.text.count("event: run.cancelled") == 1
        # A second, unsaved trial. No ACL fixture exists for this random document.
        other = (await a.post("runs", headers={"Idempotency-Key": str(uuid4())}, json={
            "question": "unsaved", "overrides": {"rerank": {"enabled": False}}})).json()["run_id"]
        await execute("start", other)
        node = await execute("begin_node", other, "context")
        item = Evidence(evidence_id=uuid4(), document_id=uuid4(), source_version_id=uuid4(),
                        markdown_id=uuid4(), build_id=uuid4(), chunk_id=uuid4(), seq=0,
                        index_version_id=uuid4(), kb_ids=[uuid4()], provenance={})
        with pytest.raises(HTTPException) as denied:
            await execute("evidence", other, node, item)
        assert denied.value.status_code == 404
        # Isolate numbering from resource admission. Delivery must still deny these synthetic references.
        async def synthetic_access(api, items):
            return None
        with monkeypatch.context() as admission:
            admission.setattr("app.services.workflow.history.check_evidence", synthetic_access)
            assert await execute("evidence", other, node, item) == 1
            assert await execute("evidence", other, node, item.model_copy(update={"evidence_id": uuid4()})) == 2
        for suffix in ("", "/nodes", "/events", "/evidence/1"):
            assert (await a.get("runs/" + other + suffix)).status_code == 404
        async with admin.begin() as conn:
            await conn.execute(text("UPDATE v5_workflow_runs SET lease_until=now()-interval '1 minute' WHERE run_id=:id"),
                               {"id": other})
        with pytest.raises(HTTPException):
            await execute("heartbeat", other)
        async with engine.begin() as conn:
            await maintain(conn)
            await maintain(conn)
            assert await conn.scalar(text("SELECT count(*) FROM v5_workflow_events WHERE kind='run.failed'")) == 1
        assert (await a.get("runs")).json()[0]["error_code"] == "EXECUTION_INTERRUPTED"
        async with admin.begin() as conn:
            await conn.execute(text("UPDATE v5_workflow_events SET created_at=now()-interval '8 days'"))
        async with engine.begin() as conn:
            await maintain(conn)
        assert (await a.get(route + "/events")).status_code == 410
        for days in (31, 91):
            async with admin.begin() as conn:
                await conn.execute(text("UPDATE v5_workflow_runs SET finished_at=now()-make_interval(days=>:n)"),
                                   {"n": days})
            async with engine.begin() as conn:
                await maintain(conn)
            response = await a.get(route)
            if days == 31:
                assert response.json()["snapshot"] is None and (await a.get(route + "/nodes")).json() == []
                assert response.json()["usage"]["attempts"] == 1
            else:
                assert response.status_code == 404
        async with engine.connect() as conn:
            assert await conn.scalar(text("SELECT count(*) FROM model_calls")) == 1
    finally:
        for client in clients:
            await client.aclose()
        await engine.dispose()
        await admin.dispose()
