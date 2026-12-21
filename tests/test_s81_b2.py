"""Offline integration. Real StateGraph and B1 policies, no server, database or provider."""
import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace as Obj
from typing import get_args
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from app.schemas.workflow import ChunkRange, NodeKey, Provenance, WorkflowConfig
from app.services.workflow import host, tools
from app.services.workflow.graph import EDGES, Workflow
from app.services.workflow.interfaces import Halt, Scope, Step
from app.services.workflow.journal import Journal
from app.services.workflow.policies.evaluation import Evaluation
from app.services.workflow.policies.intent import ACTIONS, parse_intent
from app.services.workflow.policies.verification import Verification
from app.services.workflow.runtime import Runtime, Ticket


class Recorder:
    question = "测试问题"

    def __init__(self, kind="rag_qa", action="answer", **config):
        self.snapshot = Obj(config=WorkflowConfig(**config))
        self.raw = dict(intent=kind, action=action)
        self.scope = Scope((uuid4(),), (uuid4(),))
        self.calls, self.started, self.disabled, self.outputs = [], [], [], []
        self.delivery = None
        self.facts = tools.Facts(action, 1, [{"name": "KB"}])
        self.selection = None

    async def begin(self, key, number):
        self.started.append((key, number))

    async def done(self, data, **kwargs):
        self.outputs.append(data)

    async def skip(self, key, reason):
        assert reason == "disabled"
        self.disabled.append(key)

    async def resolve(self, intent, selection):
        self.selection = selection
        return self.scope

    async def chat(self, key, values, **kwargs):
        self.calls.append(key)
        return self.raw if key == "intent" else "回答"

    async def query(self, intent):
        return self.facts

    async def register(self, evidence):
        return tuple(range(1, 1 + len(evidence)))

    async def deliver(self, source, result, skipped):
        visited = {k for k, n in self.started} | set(self.disabled)
        assert set(skipped) == set(EDGES) - visited
        assert len(self.started) == len(self.outputs)
        self.delivery = source, result


class Steps:
    def __init__(self, decision="generate", corrections=0):
        self.requests = []
        self.decision = decision
        self.corrections = corrections
        self.check_delivery = AsyncMock()

    async def execute(self, key, request, runtime):
        self.requests.append((key, request.round_no))
        if key == "context":
            return Step(evidence=(object(), object()))
        if key == "evaluation":
            return Step(evaluation=Evaluation(self.decision, "test", supporting_refs=(2,)))
        if key in ("generation", "verification"):
            assert request.refs == (1, 2)
            n = request.round_no
            if key == "generation":
                if n > 1:
                    assert request.verification.round_no == n - 1 and request.draft
                return Step(draft=f"第{n}轮[2]")
            retry = n <= self.corrections
            return Step(verification=Verification("correct" if retry else "accept", "passed",
                                                 "failed" if retry else "passed", n))
        return Step()


def drive(rt, steps=None):
    asyncio.run(Workflow(rt, steps or Steps()).run())
    return rt.delivery


@pytest.mark.parametrize("kind,action,branch", [
    ("general_chat", "chat", "direct"), ("system_help", "help", "direct"),
    ("clarification", "clarify", "clarify"), ("unsupported", "unsupported", "unsupported"),
    ("document_compare", "compare", "clarify"), ("kb_query", "list", "system"),
])
def test_fixed_paths(kind, action, branch):
    assert set(get_args(NodeKey)) == set(EDGES)
    rt = Recorder(kind, action)
    source, result = drive(rt)
    assert [k for k, n in rt.started] == ["intent", "route", branch]
    assert rt.calls == (["intent", "direct"] if branch == "direct" else ["intent"])
    assert source == {"direct": "LLM", "system": "SYSTEM"}.get(branch)
    assert result["answer"]


def test_system_summary_and_clarification():
    rt = Recorder("task_query", "list")
    rt.question = "分析失败任务"
    assert drive(rt)[0] == "SYSTEM"
    assert rt.calls == ["intent", "system"]
    rt = Recorder("kb_query", "detail")
    rt.raw["kb_names"] = ["a"]
    rt.facts = tools.Facts("detail", 0, [], clarification="请确认名称")
    assert drive(rt)[1]["kind"] == "clarification"
    assert rt.calls == ["intent"]


def test_selection_and_disabled_nodes():
    rt = Recorder("document_summary", "select_documents", rewrite_mode="disabled", rerank={"enabled": False})
    steps = Steps()
    assert drive(rt, steps)[0] == "RAG"
    assert rt.selection and rt.disabled == ["rewrite", "rerank"]
    assert steps.requests[0] == ("retrieval", 1)
    steps.check_delivery.assert_awaited_once()


@pytest.mark.parametrize("limit,retries", [(0, 1), (1, 1), (1, 2), (3, 3), (3, 5)])
def test_controlled_correction(limit, retries):
    rt = Recorder(max_corrections=limit)
    source, result = drive(rt, Steps(corrections=retries))
    rounds = min(limit, retries) + 1
    assert result["round_no"] == rounds
    assert rt.started[-2 * rounds:] == [(k, n) for n in range(1, rounds + 1)
                                       for k in ("generation", "verification")]
    if limit >= retries:
        assert source == "RAG" and result["refs"] == [2]
    else:
        assert source is None and "answer" not in result and result["kind"] == "verification_failed"


@pytest.mark.parametrize("decision,limited,expected", [
    ("fallback", False, "LLM_FALLBACK"), ("fallback", True, "INSUFFICIENT_EVIDENCE"),
    ("insufficient", False, "INSUFFICIENT_EVIDENCE"),
])
def test_sources(decision, limited, expected):
    rt = Recorder()
    if limited:
        rt.raw["kb_names"] = ["kb"]
    assert drive(rt, Steps(decision))[0] == expected
    assert ("direct" in rt.calls) == (expected == "LLM_FALLBACK")


def test_delivery_and_empty_scope_are_fail_closed():
    rt, steps = Recorder(), Steps()
    steps.check_delivery.side_effect = Halt("REVOKED")
    with pytest.raises(Halt, match="REVOKED"):
        drive(rt, steps)
    assert rt.delivery is None
    rt = Recorder()
    rt.scope = Scope()
    with pytest.raises(Halt, match="EMPTY_SCOPE"):
        drive(rt)
    assert rt.calls == ["intent"]
    rt = Recorder()
    rt.scope = Scope(clarification="请补充范围")
    assert drive(rt)[1]["kind"] == "clarification"


def test_registry_and_role():
    intent = parse_intent({"intent": "kb_query", "action": "list"})
    assert set(tools.REGISTRY) == {(k, a) for k, actions in ACTIONS.items() if k.endswith("_query") for a in actions}
    with pytest.raises(TypeError):
        tools.REGISTRY["kb_query", "delete"] = object()
    for role, change in [("USER", False), ("ADMIN", True)]:
        api = Obj(actor=Obj(role=role, password_change_required=change))
        with pytest.raises(HTTPException) as err:
            asyncio.run(tools.query(api, intent))
        assert err.value.status_code == 403
    api = Obj(actor=Obj(role="ADMIN", password_change_required=False))
    with pytest.raises(Halt, match="ACTION_NOT_ALLOWED"):
        asyncio.run(tools.query(api, intent.model_copy(update={"action": "delete"})))
    assert tools._match(["same"], [{"name": "same"}] * 2, "name")[1].clarification


def test_contract_legacy_and_roundtrip():
    rank = dict(query_id="q", space="s", rank=1)
    old = Provenance(ranks=[rank])
    assert old.chunk_ranges == [] and old.ranks[0].index_version_id is None
    doc = uuid4()
    p = Provenance(ranks=[dict(rank, index_version_id=uuid4()) for _ in range(2)],
                   chunk_ranges=[dict(chunk_id=doc, start=1, end=5, passage_start=0)])
    assert Provenance.model_validate_json(p.model_dump_json()) == p
    assert p.ranks[0].index_version_id != p.ranks[1].index_version_id
    r = p.chunk_ranges[0]
    assert "A😀中e\u0301Z"[r.start:r.end] == "😀中e\u0301"
    for start, end in [(1, 1), (2, 1), (-1, 1), (False, 1)]:
        with pytest.raises(ValidationError):
            ChunkRange(chunk_id=doc, start=start, end=end)


@pytest.mark.asyncio
async def test_host_slots_duplicate_and_close(monkeypatch):
    entered, release = asyncio.Event(), asyncio.Event()
    runs = []

    async def execute(rt, adapter):
        runs.append(rt.run_id)
        entered.set()
        await release.wait()

    monkeypatch.setattr(host, "execute", execute)
    service = host.Host(Steps(), concurrency=1, factory=lambda ticket: ticket)
    one, two = [Obj(run_id=uuid4(), start=AsyncMock(), fail=AsyncMock()) for _ in range(2)]
    assert service.submit(one) and not service.submit(one) and service.submit(two)
    await asyncio.wait_for(entered.wait(), 1)
    assert runs == [one.run_id] and not two.start.called
    release.set()
    await asyncio.gather(*service.tasks.values())
    assert runs == [one.run_id, two.run_id]
    await service.close()
    assert not service.submit(one)
    async with host.workflow_host(Obj(state=Obj())) as disabled:
        assert not disabled.available and not disabled.submit(two)


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["timeout", "lost", "cancel"])
async def test_interrupt_fences_late_result(monkeypatch, reason):
    entered, fenced = asyncio.Event(), asyncio.Event()
    rt = Runtime(Obj(run_id=uuid4()))
    rt.start, rt.fail, rt.heartbeat = AsyncMock(), AsyncMock(), AsyncMock()
    if reason == "lost":
        rt.heartbeat.side_effect = Halt("LEASE_LOST")

    async def slow(runtime, adapter):
        entered.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            with pytest.raises(Halt, match="EXECUTION_INTERRUPTED"):
                await runtime.checkpoint(force=True)
            fenced.set()

    monkeypatch.setattr(host, "execute", slow)
    service = host.Host(Steps(), timeout=0.08 if reason == "timeout" else 2, heartbeat=0.01,
                        factory=lambda ticket: ticket)
    service.submit(rt)
    task = service.tasks[rt.run_id]
    await asyncio.wait_for(entered.wait(), 1)
    if reason == "cancel":
        service.cancel(rt.run_id)
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        await task
        assert rt.heartbeat.await_count
    assert fenced.is_set()
    rt.fail.assert_awaited_once_with({"timeout": "WORKFLOW_TIMEOUT", "lost": "LEASE_LOST",
                                     "cancel": "EXECUTION_INTERRUPTED"}[reason])


@pytest.mark.asyncio
async def test_journal_terminal_ownership_and_usage(monkeypatch):
    from app.services import model_calls
    actor, run, execution = uuid4(), uuid4(), uuid4()
    db = Obj(bind=object(), scalar=AsyncMock(), execute=AsyncMock())
    journal = Journal(Obj(actor=Obj(principal_id=actor, role="ADMIN", password_change_required=False), db=db))
    journal.run = AsyncMock()
    for who, state, valid in [(uuid4(), "running", True), (actor, "cancelled", True),
                              (actor, "completed", True), (actor, "running", False)]:
        journal.run.return_value = dict(actor_id=who, status=state)
        db.scalar.return_value = valid
        for action in (journal.heartbeat(run), journal.signal(run, execution, "node.delta", delta="late"),
                       journal.call(run, execution), journal.start(run)):
            with pytest.raises(HTTPException) as err:
                await action
            assert err.value.status_code == 409
    assert db.execute.await_count == 0
    db.scalar.return_value = True
    journal._active = AsyncMock(return_value=execution)
    write = AsyncMock()
    monkeypatch.setattr(model_calls, "_write", write)
    with await journal.call(run, execution):
        await model_calls.record_call_async(agent_node_id="other", input_tokens=3, output_tokens=1)
        await model_calls.record_call_async(retry_count=1)
    first, retry = [c.args[1] for c in write.await_args_list]
    assert first["actor_id"] == str(actor) and first["agent_node_id"] == str(execution)
    assert retry["logical_id"] == first["logical_id"] and retry["attempt_id"] != first["attempt_id"]
    assert retry["input_tokens"] is None and first["input_tokens"] == 3


@pytest.mark.asyncio
async def test_deltas_and_final_reference(monkeypatch):
    from app.services.workflow import runtime
    rt = Runtime(Obj(run_id=uuid4()))
    rt.key, rt.current = "generation", uuid4()
    eid = rt.current
    journal = Obj(api=Obj(), signal=AsyncMock(), finish_node=AsyncMock(), _owned=AsyncMock(), finish=AsyncMock())

    @asynccontextmanager
    async def tx():
        yield journal

    rt.transaction = tx
    monkeypatch.setattr(runtime, "History", lambda api: Obj(authorized=AsyncMock()))
    monkeypatch.setattr(runtime, "check_resources", AsyncMock())
    text = "漢" * 9000
    await rt.delta(text)
    rt.node_started = 10.0
    monkeypatch.setattr(runtime, "monotonic", lambda: 12.375)
    await rt.done(dict(draft=text))
    assert journal.finish_node.await_args.kwargs["elapsed_ms"] == 2375
    await rt.deliver("RAG", dict(kind="answer", answer=text, round_no=1), [])
    events = journal.signal.await_args_list
    assert [len(c.kwargs["delta"]) for c in events] == [4096, 4096, 808]
    assert all(c.args == (rt.run_id, eid, "node.delta") for c in events)
    result = journal.finish.await_args.kwargs["result"]
    assert result["answer_execution_id"] == str(eid) and "answer" not in result
    from app.services.workflow.history import History
    history = Obj(authorized=AsyncMock(return_value=(dict(status="completed", source="RAG", result=result), [])),
                  db=Obj(scalar=AsyncMock(return_value=text)), usage=AsyncMock())
    assert (await History.detail(history, rt.run_id))["result"]["answer"] == text


@pytest.mark.asyncio
async def test_validate_provenance():
    chunk, index = uuid4(), uuid4()
    p = Provenance(ranks=[dict(query_id="q", space="s", rank=1, index_version_id=index)],
                   chunk_ranges=[dict(chunk_id=chunk, start=0, end=2)])
    item = Obj(chunk_id=chunk, build_id=uuid4(), provenance=p)
    sizes = Obj(all=lambda: [(chunk, 2)])
    j = Obj(query=AsyncMock(side_effect=[sizes, Obj(scalars=lambda: [index]), sizes,
                                        Obj(scalars=lambda: []), sizes]))
    await Journal._check_provenance(j, item)
    with pytest.raises(HTTPException) as err:
        await Journal._check_provenance(j, item)
    assert err.value.detail["code"] == "INVALID_RANK_VERSION"
    p.chunk_ranges[0].end = 3
    with pytest.raises(HTTPException) as err:
        await Journal._check_provenance(j, item)
    assert err.value.detail["code"] == "INVALID_CHUNK_RANGES"


@asynccontextmanager
async def transaction(**kwargs):
    yield


@pytest.fixture
def api():
    owner = uuid4()
    return Obj(owner=owner, actor=Obj(role="ADMIN", password_change_required=False, principal_id=owner),
               db=Obj(execute=AsyncMock()), token="private-cookie", transaction=transaction,
               policy=Obj(actor=owner, library_read=lambda: True, library_search=lambda: True))


@pytest.mark.asyncio
async def test_only_new_committed_run_is_submitted(api, monkeypatch):
    from unittest.mock import Mock
    from app.api import workflows
    from app.schemas.workflow import RunCreate
    from app.services.workflow import store, journal
    from hashlib import sha256

    state = []

    @asynccontextmanager
    async def tx(**kwargs):
        yield
        state.append("commit")

    api.transaction = tx
    submit = Mock(side_effect=lambda ticket: state.append("submit"))
    request = Obj(app=Obj(state=Obj(workflow_host=Obj(available=True, submit=submit))))
    monkeypatch.setattr(workflows, "get_database_manager", lambda: Obj(session_factory=object()))
    monkeypatch.setattr(store.Store, "validate", AsyncMock(return_value=dict(valid=True, snapshot={})))
    monkeypatch.setattr(journal, "append", AsyncMock(return_value=1))
    monkeypatch.setattr(store, "audit", AsyncMock())
    body, key = RunCreate(question="test"), uuid4()
    previous = None
    api.db.execute.return_value = Obj(mappings=lambda: Obj(first=lambda: previous))
    receipt = await workflows.enqueue(api, request, body, key)
    digest = sha256(store.encode(body.model_dump(mode="json", exclude_unset=True)).encode()).hexdigest()
    previous = dict(receipt, request_digest=digest)
    assert await workflows.enqueue(api, request, body, key) == receipt
    assert state == ["commit", "submit", "commit"]
    ticket = submit.call_args.args[0]
    assert ticket.run_id == receipt["run_id"] and api.token not in repr(ticket)
    with pytest.raises(HTTPException) as err:
        await workflows.enqueue(api, request, RunCreate(question="different"), key)
    assert err.value.detail["code"] == "IDEMPOTENCY_KEY_REUSED"
    submit.assert_called_once()


@pytest.mark.asyncio
async def test_scope_resolution_and_revoked_search(api, monkeypatch):
    from app.services.workflow.history import check_resources
    kb, other, a, b = uuid4(), uuid4(), uuid4(), uuid4()
    libraries = [dict(kb_id=kb, name="K"), dict(kb_id=other, name="L")]
    monkeypatch.setattr(tools, "_libraries", AsyncMock(return_value=libraries))
    authorized = AsyncMock(return_value=[Obj(document_id=a, kb_ids={kb}), Obj(document_id=b, kb_ids={other})])
    monkeypatch.setattr(tools.RetrievalConsoleService, "_authorized_documents", authorized)
    async def published(service, ids, **kwargs):
        docs = await service._authorized_documents(ids, {kb: "K", other: "L"})
        return {(k, d.document_id) for d in docs for k in d.kb_ids}
    monkeypatch.setattr(tools.RetrievalConsoleService, "searchable_pairs", published)
    docs = [dict(document_id=a, name="paper", created_at=1), dict(document_id=b, name="paper", created_at=2)]
    api.db.execute.return_value = Obj(mappings=lambda: Obj(all=lambda: docs))
    intent = parse_intent(dict(intent="rag_qa", action="answer", document_names=["paper"]))
    ambiguous = await tools.resolve_scope(api, intent)
    assert ambiguous.clarification and len(set(ambiguous.candidates)) == 2 and not ambiguous.document_ids
    unknown = intent.model_copy(update={"kb_names": ["private"]})
    assert (await tools.resolve_scope(api, unknown)).clarification
    authorized.assert_awaited_once()
    intent = parse_intent(dict(intent="document_summary", action="select_documents", limit=1))
    scope = await tools.resolve_scope(api, intent, select_recent=True)
    assert scope.kb_ids == (other,) and scope.document_ids == (b,)
    api.db.execute.return_value = Obj(scalars=lambda: [other])
    monkeypatch.setattr(tools.RetrievalConsoleService, "_authorized_kbs", AsyncMock(return_value={other: libraries[1]}))
    await check_resources(api, scope.resources)
    authorized.return_value = []
    with pytest.raises(HTTPException) as err:
        await check_resources(api, scope.resources)
    assert err.value.status_code == 404


@pytest.mark.asyncio
async def test_read_only_tools_limit_and_projection(api, monkeypatch):
    kb, a, b = uuid4(), uuid4(), uuid4()
    libraries = [dict(kb_id=kb, name="K", updated_at=1), dict(kb_id=uuid4(), name="L", updated_at=2)]
    monkeypatch.setattr(tools, "_libraries", AsyncMock(return_value=libraries))
    facts = await tools.query(api, parse_intent(dict(intent="kb_query", action="list", limit=1)))
    assert facts.total == 2 and facts.items == [{"name": "L"}]
    docs = [dict(kb_id=kb, document_id=d, name="paper", updated_at=1, latest_source_revision=1) for d in (a, b)]
    api.db.execute.return_value = Obj(mappings=lambda: docs)
    monkeypatch.setattr(tools.DocumentAccessService, "can_view_document", AsyncMock(side_effect=lambda d, k: d == a))
    facts = await tools.query(api, parse_intent(dict(intent="document_query", action="count")))
    assert facts.total == 1 and facts.items == [] and facts.resources[0]["document_id"] == a
    chains = [dict(latest_run=True, document_id=d, context_kb_id=kb, uploaded_at=1, updated_at=2,
                   document_name="paper", source_version_label="V1", status="failed") for d in (a, b)]
    listing = AsyncMock(return_value=dict(items=chains, total=2))
    monkeypatch.setattr(tools.TaskCenterService, "list_chains", listing)
    facts = await tools.query(api, parse_intent(dict(intent="task_query", action="failed")))
    assert facts.total == 1 and facts.resources[0]["task"] and listing.await_args.kwargs["status"] == "failed"
    monkeypatch.setattr(tools, "provider_operation", transaction)
    monkeypatch.setattr(tools, "business_choices", AsyncMock(return_value=[
        dict(display_name="M", purpose="chat", endpoint="hidden", provider_id="private")]))
    facts = await tools.query(api, parse_intent(dict(intent="model_query", action="capabilities")))
    assert facts.items == [dict(name="M", capability="chat")]


@pytest.mark.asyncio
async def test_session_epoch_changed_before_heartbeat(monkeypatch):
    from app.services import private_assets
    from app.services.authentication import PrincipalContext
    actor = PrincipalContext(uuid4(), 1, "ADMIN")
    stale = PrincipalContext(actor.principal_id, 2, "ADMIN")
    db = Obj(begin=transaction, execute=AsyncMock())

    @asynccontextmanager
    async def sessions():
        yield db

    resolve = AsyncMock(return_value=stale)
    monkeypatch.setattr(private_assets, "resolve_context", resolve)
    rt = Runtime(Ticket(uuid4(), actor, "cookie", sessions))
    with pytest.raises(private_assets.Unauthorized):
        await rt.heartbeat()
    resolve.assert_awaited_once_with(db, "cookie", share=True)
    assert not any("workflow_runs" in str(c.args[0]) for c in db.execute.await_args_list)


@pytest.mark.asyncio
async def test_production_executor_requires_explicit_managed_opt_in(monkeypatch, caplog):
    from app.services.workflow.adapter import ServiceAdapter
    monkeypatch.setenv("CDP_DEPLOYMENT_TARGET", "production")
    monkeypatch.setenv("CDP_WORKFLOW_EXECUTOR_ENABLED", "1")
    monkeypatch.delenv("CDP_PRODUCTION_WORKFLOW_EXECUTOR_ENABLED", raising=False)
    monkeypatch.setenv("CDP_DATABASE_BOOTSTRAP", "1")
    assert host._load_adapter() is None
    monkeypatch.setenv("CDP_PRODUCTION_WORKFLOW_EXECUTOR_ENABLED", "1")
    monkeypatch.setenv("CDP_DATABASE_BOOTSTRAP", "0")
    assert host._load_adapter() is None
    monkeypatch.setenv("CDP_DATABASE_BOOTSTRAP", "1")
    monkeypatch.setenv("CDP_DEPLOYMENT_TARGET", "unknown")
    assert host._load_adapter() is None
    monkeypatch.setenv("CDP_DEPLOYMENT_TARGET", "production")
    async with host.workflow_host(Obj(state=Obj())) as enabled:
        assert enabled.available and isinstance(enabled.adapter, ServiceAdapter)
        assert not enabled.tasks
    assert not enabled.available
    for error in (ImportError("private-failure"), RuntimeError("private-failure")):
        def fail():
            raise error
        monkeypatch.setattr(Workflow, "graph", staticmethod(fail))
        async with host.workflow_host(Obj(state=Obj())) as offline:
            assert not offline.available and not offline.tasks
        assert type(error).__name__ in caplog.text and "private-failure" not in caplog.text



@pytest.mark.asyncio
async def test_development_activation_compiles_and_isolates_runs(monkeypatch):
    from app.services.workflow.adapter import ServiceAdapter
    monkeypatch.delenv("CDP_PRODUCTION_WORKFLOW_EXECUTOR_ENABLED", raising=False)
    monkeypatch.setenv("CDP_WORKFLOW_EXECUTOR_ENABLED", "1")
    monkeypatch.setenv("CDP_DEPLOYMENT_TARGET", "production")
    async with host.workflow_host(Obj(state=Obj())) as service:
        assert not service.available
    monkeypatch.setenv("CDP_DEPLOYMENT_TARGET", "development")
    async with host.workflow_host(Obj(state=Obj())) as service:
        assert service.available and isinstance(service.adapter, ServiceAdapter)
        assert not service.tasks
        a, b = Recorder("kb_query", "list"), Recorder("general_chat", "chat")
        await asyncio.gather(*(host.execute(rt, service.adapter) for rt in (a, b)))
        assert a.delivery[0] == "SYSTEM" and b.delivery[0] == "LLM"
        assert a.calls == ["intent"] and b.calls == ["intent", "direct"]
    assert not service.available


def test_workflow_final_payload_guard(caplog):
    from app.services.chat_gateway import ModelError, _check_workflow_payload
    ctx = Obj(graph_key="workflow", node_execution_id=str(uuid4()))
    messages = [Obj(role="user", content="private input")]
    wire = dict(messages=[dict(role="user", content="private input")], enable_thinking=False)
    args = ctx, messages, Obj(thinking="disabled"), Obj(adapter="openai_vision")
    with caplog.at_level("INFO", logger="uvicorn.error"):
        _check_workflow_payload(*args, wire)
    assert ctx.node_execution_id in caplog.text and "private input" not in caplog.text
    for bad in (dict(wire, enable_thinking=True), dict(messages=wire["messages"]),
                dict(wire, messages=[dict(role="user", content="stale")])):
        with pytest.raises(ModelError):
            _check_workflow_payload(*args, bad)


def test_safe_rejection_and_error_codes():
    from app.schemas.dynamic_configuration import ConfigurationError
    from app.services.model_registry import ModelError
    assert host.public_code(ConfigurationError("CONFIDENTIAL_TARGET_DENIED", 403)) == "CONFIDENTIAL_TARGET_DENIED"
    assert host.public_code(ModelError("private provider response")) == "MODEL_UNAVAILABLE"
    assert host.public_code(RuntimeError("raw exception")) == "WORKFLOW_EXECUTION_FAILED"


@pytest.mark.asyncio
async def test_rag_only_uses_supported_thinking_opt_out(monkeypatch):
    from app.services.workflow import configuration as cfg
    model = Obj(provider="siliconflow", adapter="openai_vision", metadata={"features": {"reasoning": "verified"}})
    monkeypatch.setattr(cfg, "resolve_global_default_chat", AsyncMock(return_value=model))
    monkeypatch.setattr(cfg, "binding", AsyncMock(return_value={}))
    monkeypatch.setattr(cfg.chat_gateway, "validate_options", lambda *args: None)
    states = dict(reasoning="verified", json_object="verified", streaming="verified")
    monkeypatch.setattr(cfg.chat_gateway, "feature_states", lambda m: states)

    async def options(key):
        selected = cfg.resolve_options(WorkflowConfig(), key)
        return (await cfg.chat_binding(None, None, key, selected))["parameters"]

    assert (await options("intent"))["thinking"] == "disabled"
    rewrite = await options("rewrite")
    assert rewrite["thinking"] == "disabled" and rewrite["max_tokens"] == 512
    for key in ("evaluation", "generation", "verification", "correction"):
        assert (await options(key))["thinking"] == "disabled"
    for key in ("direct", "system"):
        assert (await options(key))["thinking"] is None
    model.metadata["generation_parameters"] = ["max_tokens"]
    assert (await options("intent"))["thinking"] is None
    model.metadata.pop("generation_parameters")
    states["reasoning"] = "declared"
    assert (await options("intent"))["thinking"] is None


@pytest.mark.parametrize("policy,visible", [("report_only", True), ("reject", False)])
def test_unverified_draft_never_becomes_final(policy, visible):
    class Invalid(Steps):
        async def execute(self, key, request, runtime):
            if key == "verification":
                from app.services.workflow.policies.verification import verify
                verdict = verify("no citation", (2,), config=request.snapshot.config)
                return Step(verification=verdict)
            return await super().execute(key, request, runtime)

    source, result = drive(Recorder(failure_policy=policy), Invalid())
    assert result["kind"] == "verification_failed" and result["draft_available"] is visible
    assert source is None and "answer" not in result
