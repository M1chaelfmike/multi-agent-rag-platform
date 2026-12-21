"""Exercise the host, retry accounting, delivery and replay. Only the provider is scripted."""
import asyncio
from collections import Counter
from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.api import node_model_profiles
from app.services import chat_gateway
from app.services.workflow.agents.execution import Budget
from app.services.workflow.output_retry import OutputRecovery
from app.services.workflow.policies._model import OutputError
from tests.fixtures.s82_model import INPUT, MULTI, SINGLE
from tests.test_s82_acceptance import (
    OPTIONS, client, events, finished, lab, pytestmark, read, retrieval_allowed, submit, wait,
)


def corrupt(lab, monkeypatch, fail):
    attempts = Counter()
    requests = []

    async def invoke(model, request, params, invocation, **kwargs):
        key, values = INPUT.get()
        state = values.get("state", {})
        branch = state.get("task_id", "")
        attempts[key, branch] += 1
        requests.append((key, branch, invocation, request))
        result = await lab.model.invoke(model, request, params, invocation, **kwargs)
        if fail(key, branch, attempts[key, branch]):
            return result.model_copy(update={"content": '{"unexpected_DUMMY":0}'})
        return result

    monkeypatch.setattr(chat_gateway, "invoke_chat", invoke)
    return attempts, requests


@pytest.mark.parametrize("key", ["intent", "rewrite", "evaluation", "verification", "orchestrator",
                                 "research", "analysis"])
async def test_recover_one_call_and_replay(lab, monkeypatch, key):
    fixed = key in ("intent", "rewrite", "evaluation", "verification")
    branch = {"research": "r1", "analysis": "a1"}.get(key, "")
    attempts, requests = corrupt(lab, monkeypatch, lambda k, b, n: (k, b, n) == (key, branch, 1))
    body = dict(question=SINGLE if fixed else MULTI, overrides=dict(OPTIONS, mode="workflow" if fixed else "agents"))
    path = await submit(lab, body=body)
    run, nodes = await finished(lab, path)
    assert "120" in run["result"]["answer"]
    calls = [r for r in requests if r[:2] == (key, branch)]
    (_, _, first, original), (_, _, second, retry) = calls[:2]
    assert first.invocation_id == second.invocation_id and first.node_execution_id == second.node_execution_id
    assert (first.attempt, second.attempt) == (1, 2)
    assert original[1] == retry[1] and retry[0].content.startswith(original[0].content)
    assert "unexpected_DUMMY" not in retry[0].content
    detail = await read(lab, path + "/nodes/" + first.node_execution_id)
    rejected, = detail["outputs"]["rejected_outputs"]
    assert rejected["attempt"] == 1 and "DUMMY" not in str(detail)
    rows = [c for c in detail["calls"] if c["logical_id"] == rejected["logical_id"]]
    assert len(rows) == len({c["attempt_id"] for c in rows}) == 2
    assert all(c["success"] for c in rows) and sorted(c["retry_count"] for c in rows) == [0, 1]
    usage = run["usage"]
    assert usage["logical_calls"] == (5 if fixed else 10)
    assert usage["attempts"] == len(requests) == usage["logical_calls"] + 1
    assert usage["retry_count"] == 1 and usage["total_tokens"] == 30 * len(requests)
    if not fixed:
        assert attempts["research", "r2"] == 2
        assert sum(n["node_key"] == "research" for n in nodes) == 2
        for n in nodes:
            if n["node_key"] in ("research", "analysis"):
                report = await read(lab, path + "/nodes/" + n["execution_id"])
                assert len(report["outputs"]["tools"]) == 1
    size = len(requests)
    stream = await events(lab, path)
    assert sum(event["kind"] == "node.retry" for event in stream) == 1
    assert await events(lab, path, headers={"Last-Event-ID": "2"}) == stream[2:]
    assert await read(lab, path) == run and len(requests) == size


@pytest.mark.parametrize("key", ["intent", "rewrite", "orchestrator"])
async def test_second_bad_output(lab, key, monkeypatch):
    attempts, requests = corrupt(lab, monkeypatch, lambda k, b, n: k == key)
    path = await submit(lab, body=dict(question=SINGLE, overrides=dict(
        OPTIONS, mode="agents" if key == "orchestrator" else "workflow")))
    await wait(lab, path)
    run = await read(lab, path)
    assert attempts[key, ""] == 2 and run["usage"]["retry_count"] == 1
    if key == "rewrite":
        assert run["status"] == "completed" and "120" in run["result"]["answer"]
        assert any(n["node_key"] == key and n["status"] == "degraded" for n in await read(lab, path + "/nodes"))
    else:
        assert run["status"] == "failed" and run["error_code"] == "WORKFLOW_INVALID_OUTPUT"
        assert len(requests) == 2 and not run["result"]


async def test_three_branches_racing_last_slot(lab):
    batch = OutputRecovery()
    budget = Budget(steps=4)
    error = OutputError("OUTPUT_TYPE_INVALID", stage="schema")
    assert batch.reserve(uuid4(), uuid4(), 1, error, budget)
    gate = asyncio.Barrier(3)

    async def reserve():
        await gate.wait()
        return batch.reserve(uuid4(), uuid4(), 1, error, budget)
    assert sum(await asyncio.gather(*(reserve() for _ in range(3)))) == 1
    assert batch.remaining == 0 and budget.steps == 2


async def test_parallel_invalid_steps_share_run_allowance(lab, monkeypatch):
    attempts, _ = corrupt(lab, monkeypatch, lambda k, b, n: n == 1 and k in {"orchestrator", "research"})
    path = await submit(lab)
    await wait(lab, path)
    run = await read(lab, path)
    assert run["usage"]["retry_count"] == 2
    assert sum(e["kind"] == "node.retry" for e in await events(lab, path)) == 2
    assert sorted(attempts["research", b] for b in ["r1", "r2"]) == [1, 3]


async def test_no_replay_after_draft(lab, monkeypatch):
    attempts, _ = corrupt(lab, monkeypatch, lambda k, b, n: k == "verification")
    path = await submit(lab, body=dict(question=SINGLE, overrides=dict(OPTIONS, mode="workflow", streaming=True)))
    await wait(lab, path)
    run = await read(lab, path)
    assert run["status"] == "failed" and run["usage"]["retry_count"] == 0
    assert attempts["verification", ""] == 1 and not run["result"]
    assert any(e["kind"] == "node.delta" for e in await events(lab, path))


@pytest.mark.parametrize("action", ["revoke", "cancel"])
async def test_interrupted_attempt(lab, action, monkeypatch):
    pending, resume = asyncio.Event(), asyncio.Event()

    async def invoke(*args, **kwargs):
        result = await lab.model.invoke(*args, **kwargs)
        if INPUT.get()[0] == "rewrite":
            pending.set()
            await resume.wait()
            return result.model_copy(update={"content": "{}"})
        return result

    monkeypatch.setattr(chat_gateway, "invoke_chat", invoke)
    path = await submit(lab, body=dict(question=SINGLE, overrides=dict(OPTIONS, mode="workflow")))
    await asyncio.wait_for(pending.wait(), 20)
    try:
        if action == "cancel":
            assert (await lab.client.post(path + "/cancel")).json()["status"] == "cancelled"
        else:
            await retrieval_allowed(lab, False)
        resume.set()
        await wait(lab, path)
    finally:
        resume.set()
        if action == "revoke":
            await retrieval_allowed(lab, True)
    run = await read(lab, path)
    assert run["status"] == ("cancelled" if action == "cancel" else "failed")
    assert not run["result"] and run["usage"]["retry_count"] == 0
    assert len(lab.model.calls[path[5:]]) == 2


async def test_admin_route_guards(lab, monkeypatch):
    from app.services import workflow_manifests
    from tests.fixtures.workflows import register_fixtures
    monkeypatch.setattr(workflow_manifests, "_manifests", {})
    register_fixtures()
    lab.app.include_router(node_model_profiles.router, prefix="/api/v1")
    monkeypatch.setattr(node_model_profiles, "get_database_manager", lambda: SimpleNamespace(engine=lab.engine))
    for actor in [lab.user, lab.admin, lab.sa]:
        async with client(lab.app, actor) as session:
            response = await session.get("https://s82/api/v1/agent/workflows")
            assert response.status_code == (200 if actor == lab.sa else 403)
            if actor == lab.sa:
                assert {item["title"] for item in response.json()["workflows"]} == {
                    "Fixture Workflow A", "Fixture Workflow B"}
            assert (await session.get("capabilities")).status_code == (403 if actor == lab.user else 200)
    async with client(lab.app, SimpleNamespace(token="")) as session:
        assert (await session.get("capabilities")).status_code == 401
        assert (await session.get("https://s82/api/v1/agent/workflows")).status_code == 401
