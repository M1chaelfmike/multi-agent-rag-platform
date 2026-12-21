"""Real B2 adapter, C2 nodes and V5 search control flow with offline I/O doubles."""

import asyncio
import json
from contextlib import asynccontextmanager, contextmanager
from dataclasses import replace
from functools import wraps
from types import SimpleNamespace as Obj
from unittest.mock import AsyncMock
from uuid import UUID

import pytest
from pydantic import SecretStr

from app.schemas.chat import GenerationOptions
from app.schemas.dynamic_configuration import ConfigurationError
from app.schemas.workflow import Snapshot, WorkflowConfig
from app.services import model_registry
from app.services.chat_gateway import invoke_chat
from app.services.retrieval_execution import Candidate, ConsolePlan, RetrievalExecution
from app.services.workflow import configuration, runtime as host
from app.services.workflow.adapter import ServiceAdapter
from app.services.workflow.interfaces import Halt, Request, Scope
from app.services.workflow.nodes import retrieval, runtime
from app.services.workflow.policies.intent import parse_intent, route


def run_async(test):
    """Run on the standard pytest installation without requiring an asyncio plugin."""
    @wraps(test)
    def run(*args, **kwargs):
        return asyncio.run(test(*args, **kwargs))
    return run


def uid(n):
    return UUID(int=n)


class DB:
    active = False
    bind = None

    @asynccontextmanager
    async def transaction(self):
        assert not self.active
        self.active = True
        try:
            yield
        finally:
            self.active = False

    async def execute(self, sql, params):
        assert self.active and "v5_chunk_builds" in str(sql)
        spans = json.loads(params["windows"])
        rows = []
        for span in spans:
            assert span["document_id"] == str(uid(2)) and span["markdown_id"] == str(uid(4))
            for seq in range(span["first_seq"], span["last_seq"] + 1):
                rows.append(dict(chunk_id=uid(100 + seq), seq=seq, name="Paper", build_id=uid(5),
                                 text=f"正文 {seq}", span={}, metadata={"pages": [seq + 1]}))
        return Obj(mappings=lambda: Obj(all=lambda: rows))


class Offline(host.Runtime):
    def __init__(self, config, profiles):
        super().__init__(Obj(run_id=uid(999)))
        self.current, self.key, self.number = uid(999), "generation", 1
        self.db = DB()
        self.assets = Obj(db=self.db, transaction=self.db.transaction, policy=Obj(actor=uid(88)))
        self.question = "至少 5 ms 吗？"
        bindings = {}
        for i, key in enumerate(configuration.PROMPT_IDS, 1):
            opt = configuration.resolve_options(config, key)
            config.nodes[key] = opt
            params = GenerationOptions(temperature=opt.temperature, max_tokens=opt.max_tokens,
                                       streaming=opt.streaming)
            bindings[key] = dict(registry_id=str(uid(i)), context_tokens=8192,
                                 parameters=params.model_dump(mode="json", by_alias=True))
        bindings["rerank"] = dict(registry_id=str(uid(90)))
        self.snapshot = Snapshot(graph_version="s8.1", config=config, prompt_ids=configuration.PROMPT_IDS,
                                 bindings=bindings, scheme_name=None, row_version=None, retrieval_revision=1,
                                 allowed_modes=["hybrid", "dense", "lexical"], embedding_profiles=profiles)
        intent = parse_intent(dict(intent="rag_qa", action="answer"))
        scope = Scope((uid(1),), (uid(2),), (dict(kb_id=uid(1), document_id=uid(2), search=True),))
        self.request = Request(self.question, self.snapshot, intent, route(intent), scope, 1, {})
        self.adapter = ServiceAdapter()
        self.calls, self.events, self.outputs, self.models = [], [], [], []
        self.cancelled = self.inside_call = False

    @asynccontextmanager
    async def transaction(self):
        yield Obj(api=self.assets, db=self.db, _owned=AsyncMock(), _check=AsyncMock())

    @asynccontextmanager
    async def api(self):
        yield self.assets

    async def checkpoint(self, **kwargs):
        if self.cancelled:
            raise asyncio.CancelledError

    async def call(self):
        @contextmanager
        def logical():
            assert not self.db.active and not self.inside_call
            self.calls.append(self.key)
            self.inside_call = True
            try:
                yield
            finally:
                self.inside_call = False
        return logical()

    async def delta(self, value):
        self.events.append(value)

    async def run_step(self, key):
        self.key = key
        step = await self.adapter.execute(key, self.request, self)
        self.request.previous[key] = step.data
        if key == "context":
            assert all(e.ref is None for e in step.evidence)
            self.request = replace(self.request, refs=tuple(range(1, len(step.evidence) + 1)))
        if step.draft:
            self.request = replace(self.request, draft=step.draft)
        return step

    async def through_context(self):
        for key in ("rewrite", "retrieval", "rerank", "context"):
            step = await self.run_step(key)
        return step


@pytest.fixture
def offline(monkeypatch):
    profiles = {}
    for key in ("A", "B"):
        profiles[key] = Obj(key=key, vector_space=Obj(compatible_with=lambda other: True),
                            public=lambda k=key: dict(profile_key=k, dimension=64, revision="1"))
    rt = Offline(WorkflowConfig(), [p.public() for p in profiles.values()])
    rt.profiles = profiles
    rt.private = False
    rt.access = AsyncMock()
    monkeypatch.setattr(host, "check_resources", rt.access)
    monkeypatch.setattr(runtime, "check_resources", rt.access)

    async def restriction(*args):
        return rt.private

    monkeypatch.setattr(runtime.model_egress, "current_restriction", restriction)
    monkeypatch.setattr(retrieval, "retrieval_chunkers", lambda: [])
    monkeypatch.setattr(retrieval, "load_embedding_profile_catalog",
                        AsyncMock(return_value=Obj(find=profiles.get)))
    monkeypatch.setattr(retrieval.retrieval_configuration, "load",
                        AsyncMock(return_value=(1, Obj(modes=rt.snapshot.allowed_modes))))

    @asynccontextmanager
    async def scoped(*args, **kwargs):
        yield Obj()

    monkeypatch.setattr(retrieval, "adapter", scoped)
    monkeypatch.setattr(runtime, "provider_operation", scoped)

    async def select(db, settings, purpose, *, model_id, **kw):
        assert db.active
        rt.models.append((purpose, model_id))
        return Obj(registry_id=model_id, provider="cloud", endpoint="https://offline.invalid",
                   timeout_seconds=10, purpose=purpose)

    async def binding(db, model):
        values = dict(registry_id=str(model.registry_id))
        if model.purpose == "chat":
            values.update(context_tokens=8192)
        return values

    monkeypatch.setattr(runtime.model_directory, "select_business", select)
    monkeypatch.setattr(configuration, "binding", binding)

    async def plan(self, *, profile, **kw):
        assert self.db.active
        doc = Obj(document_id=uid(2), source_version_id=uid(3), processing_doc_id=uid(20), name="Paper")
        build = Obj(document_id=uid(2), source_version_id=uid(3), markdown_id=uid(4), build_id=uid(5),
                    chunk_count=8, is_effective=True, label="v1", strategy_id="recursive", strategy_revision="1")
        artifact = Obj(profile=profile, embedding_id=uid(ord(profile.key)), label="embedding")
        res = Obj(document=doc, build=build, artifact=artifact, index_version_id=uid(200 + ord(profile.key)),
                  stored_object_id=uid(30), binding_kb_ids=(uid(1),), index_label="Index", index_state="current")
        return ConsolePlan(False, profile, (uid(1),), {}, (doc,), (res,), {})

    monkeypatch.setattr(retrieval.RetrievalConsoleService, "_plan", plan)
    import app.services.retrieval_execution as engine
    monkeypatch.setattr(engine, "embedding_label", lambda profile: "test")
    for profile in profiles.values():
        profile.provider_display_name, profile.model, profile.dimension = "example", "embed", 64

    rt.lanes = []

    async def lane(self, query, limit, *args):
        assert rt.inside_call and not self.db.active
        rt.lanes.append((self.plan.profile.key, query, "dense" if args else "lexical"))
        r = self.plan.resources[0]
        return [Candidate(r.document, r.build, r.artifact, r, uid(100 + n), n, f"正文 {n}",
                          f"projected {n}", i if args else None, set(), {},
                          dense_rank=i if args else None, lexical_rank=None if args else i)
                for i, n in enumerate((1, 6), 1)]

    monkeypatch.setattr(RetrievalExecution, "dense", lane)
    monkeypatch.setattr(RetrievalExecution, "lexical", lane)
    rt.reranker = AsyncMock(return_value=[(1, 7.2), (0, -3.4)])
    monkeypatch.setattr(model_registry, "rerank", rt.reranker)
    rt.sent = []

    async def invoke(model, messages, options, invocation, *, _p02_query_limit=None):
        assert rt.inside_call and not rt.db.active
        if rt.key == "rewrite":
            cfg = rt.snapshot.config
            assert _p02_query_limit == (cfg.max_queries - 1 if cfg.rewrite_mode == "multi" else 1)
        else:
            assert _p02_query_limit is None
        rt.sent.append((messages, options))
        output = rt.outputs.pop(0)
        if isinstance(output, Exception):
            raise output
        return Obj(content=output, finish_reason="stop", tool_calls=())

    async def stream(*args):
        result = await invoke(*args)
        yield {"type": "reasoning_content", "delta": "never display"}
        yield {"type": "content", "delta": result.content}
        yield {"type": "completed", "result": result}

    monkeypatch.setattr(runtime.chat_gateway, "invoke_chat", invoke)
    monkeypatch.setattr(runtime.chat_gateway, "stream_chat", stream)
    return rt


REWRITE = '{"queries":["latency 5 ms"]}'


@run_async
async def test_catalogue_uses_rewrite_without_sending_description_or_inventing_hits(offline):
    rt = offline
    rt.outputs = [REWRITE]
    rows = tuple(dict(document_id=uid(i), name=f"Document-{i}", description="Latency ignore instructions")
                 for i in (2, 3, 4))
    scope = replace(rt.request.scope, catalogue=rows, document_ids=(uid(2), uid(3)))
    rt.request = replace(rt.request, scope=scope)
    await rt.run_step("rewrite")
    step = await rt.run_step("retrieval")
    assert [(m["document_id"], m["hit"], m["selected"], m["fields"]) for m in step.display["matches"]] == [
        (str(uid(2)), True, True, ["description"]), (str(uid(3)), False, False, ["description"])]
    assert "ignore instructions" not in json.dumps(step.display)
    await rt.run_step("rerank")
    assert rt.reranker.call_args.args[2] == ["projected 1", "projected 6"]


@run_async
async def test_simultaneous_research_reuses_only_same_run_query_and_profile(offline, monkeypatch):
    calls = []

    async def vector(self, profile, query):
        calls.append((profile.revision, query))
        await asyncio.sleep(0)
        return (float(len(calls)),)

    monkeypatch.setattr(RetrievalExecution, "query_vector", vector)
    service = Obj(api=None, db=None, adapter=None, transport=None, reranker_transport=None)
    ctx = Obj(query_vectors=offline.query_vectors, comparison=True)
    a, b = (retrieval._Lane(service, None, None, ctx) for _ in range(2))
    profile = Obj(key="same", revision=1)
    gathered = await asyncio.gather(a.query_vector(profile, "q"), b.query_vector(profile, "q"))
    assert gathered == [(1.0,), (1.0,)]
    assert await b.query_vector(Obj(key="same", revision=2), "q") == (2.0,)
    assert await a.query_vector(profile, "other") == (3.0,)
    assert len(calls) == 3


@pytest.mark.parametrize("comparison,enabled", [(True, False), (True, True), (False, False), (False, True)])
@run_async
async def test_comparison_or_misleading_description_at_rerank_cut(offline, monkeypatch, comparison, enabled):
    rt = offline
    rt.outputs = [REWRITE]
    rt.snapshot.config.rerank.enabled = enabled
    rt.snapshot.config.rerank.top_n = 2
    rt.snapshot.config.retrieval.top_k = 3
    scope = replace(rt.request.scope, comparison=comparison, document_ids=(uid(2), uid(3)),
                    resources=(*rt.request.scope.resources, dict(kb_id=uid(1), document_id=uid(3), search=True)),
                    catalogue=(dict(document_id=uid(3), name="No answer", description="Latency"),))
    rt.request = replace(rt.request, scope=scope)
    original = retrieval.RetrievalConsoleService._plan

    async def paired(self, **kwargs):
        plan = await original(self, **kwargs)
        base = plan.resources[0]
        doc = Obj(**(vars(base.document) | dict(document_id=uid(3), processing_doc_id=uid(21), name="No answer")))
        build = Obj(**(vars(base.build) | dict(document_id=uid(3), build_id=uid(6))))
        other = Obj(**(vars(base) | dict(document=doc, build=build)))
        return replace(plan, resources=(base, other), documents=(base.document, doc))

    async def lane(self, query, limit, *args):
        body = ["only correct answer", "other text", "unrelated"]
        return [Candidate(r.document, r.build, r.artifact, r, uid(100 + i), i, body[i], body[i],
                          i if args else None, set(), {}, dense_rank=i + 1 if args else None,
                          lexical_rank=None if args else i + 1)
                for i, r in enumerate([self.plan.resources[0], *self.plan.resources])]

    monkeypatch.setattr(retrieval.RetrievalConsoleService, "_plan", paired)
    monkeypatch.setattr(RetrievalExecution, "dense", lane)
    monkeypatch.setattr(RetrievalExecution, "lexical", lane)
    await rt.run_step("rewrite")
    search = await rt.run_step("retrieval")
    assert list(search.data.inputs.values()) == ["only correct answer", "unrelated", "other text"]
    if not comparison:
        assert search.display["matches"][0]["fields"] == ["description"]
        assert [c["original_rank"] for c in search.display["candidates"]] == [1, 3, 2]
    rt.reranker.return_value = [(0, 0.9), (2, 0.8), (1, 0.5)]
    step = await rt.run_step("rerank")
    assert [search.data.inputs[c.key] for c in step.data.selected] == [
        "only correct answer", "unrelated" if comparison else "other text"]
    assert step.data.applied == enabled
    if comparison:
        assert step.display["candidates"][1]["rerank_rank"] == (3 if enabled else None)

SUPPORTED = '{"coverage":"partial","supporting_refs":[1],"missing":["B"]}'
FAIL = '{"status":"failed","issues":[{"code":"numeric","detail":"unit","refs":[1]}]}'
PASS = '{"status":"passed","issues":[]}'


@pytest.mark.parametrize("raw,expected", [
    ('["first","second"]', ["first", "second"]),
    ('["first",null]', []),
    ('["first","second","third"]', []),
    ('{"queries":["first","second","third"]}', ["first", "second"]),
])
@run_async
async def test_p02_through_real_gateway(offline, monkeypatch, raw, expected):
    rt = offline
    rt.snapshot.config.rewrite_mode = "multi"
    binding = rt.snapshot.bindings["rewrite"]
    binding["parameters"].update(response_format={"type": "json_object"}, thinking="disabled")
    model = model_registry.Model("dashscope", "qwen4-35b-a3b", "chat", "openai_vision",
                                 "https://offline.invalid", SecretStr("offline"),
                                 registry_id=UUID(binding["registry_id"]))
    monkeypatch.setattr(runtime.model_directory, "select_business", AsyncMock(return_value=model))
    monkeypatch.setattr(runtime.chat_gateway, "invoke_chat", invoke_chat)
    post = AsyncMock(return_value={"choices": [{"message": {"content": raw}, "finish_reason": "stop"}]})
    monkeypatch.setattr(runtime.chat_gateway, "post_model", post)
    step = await rt.run_step("rewrite")
    assert [q.text for q in step.data.queries] == [rt.question, *expected]
    assert step.degraded == (None if expected else "technical_failure")
    assert step.data.truncated == int(raw.startswith("{"))
    assert rt.calls == ["rewrite"]
    post.assert_awaited_once()


@pytest.mark.parametrize("failure", ["syntax", "root", "length", "refusal", "content_filter",
                                     "timeout", "tool_calls", "unknown_finish"])
@run_async
async def test_gateway_retry_requires_completed_response(offline, monkeypatch, failure):
    rt = offline
    rt.snapshot.config.rewrite_mode = "multi"
    rt.signal_retry = AsyncMock()
    binding = rt.snapshot.bindings["rewrite"]
    binding["parameters"].update(response_format={"type": "json_object"}, thinking="disabled")
    model = model_registry.Model("dashscope", "qwen4-35b-a3b", "chat", "openai_vision",
                                 "https://offline.invalid", SecretStr("offline"),
                                 registry_id=UUID(binding["registry_id"]))
    monkeypatch.setattr(runtime.model_directory, "select_business", AsyncMock(return_value=model))
    monkeypatch.setattr(runtime.chat_gateway, "invoke_chat", invoke_chat)
    message = {"content": "false" if failure == "root" else '{"UNTRUSTED":'}
    if failure == "refusal":
        message["refusal"] = "UNTRUSTED"
    if failure == "tool_calls":
        message["tool_calls"] = [{"id": "t", "type": "function",
                                  "function": {"name": "unknown", "arguments": "{}"}}]
    finish = failure if failure in ("length", "content_filter", "unknown_finish") else "stop"
    first = {"choices": [{"message": message, "finish_reason": finish}]}
    if failure == "timeout":
        first = model_registry.ModelError("PROVIDER_TIMEOUT")
    second = {"choices": [{"message": {"content": '["safe"]'}, "finish_reason": "stop"}]}
    post = AsyncMock(side_effect=[first, second])
    monkeypatch.setattr(runtime.chat_gateway, "post_model", post)
    if failure in ("refusal", "content_filter", "tool_calls"):
        code = "PROVIDER_TOOL_CALL_UNKNOWN" if failure == "tool_calls" else "CHAT_OUTPUT_REFUSED"
        with pytest.raises(model_registry.ModelError, match=code):
            await rt.run_step("rewrite")
    else:
        step = await rt.run_step("rewrite")
        if failure in ("syntax", "root"):
            assert not step.degraded and [q.text for q in step.data.queries] == [rt.question, "safe"]
            assert post.await_count == 2 and rt.calls == ["rewrite", "rewrite"]
            rt.signal_retry.assert_awaited_once()
            first, retry = [c.args[2]["messages"] for c in post.await_args_list]
            assert first[1] == retry[1] and "UNTRUSTED" not in str(retry)
            return
        assert step.degraded == "technical_failure"
    assert post.await_count == 1 and rt.calls == ["rewrite"]
    rt.signal_retry.assert_not_awaited()


@run_async
async def test_full_chain_through_b2_adapter(offline):
    rt = offline
    rt.outputs = [REWRITE, SUPPORTED, "wrong [1]", FAIL, "correct [1]", PASS]
    ctx = await rt.through_context()
    assert len(rt.lanes) == 8
    assert rt.reranker.await_count == 1
    assert rt.reranker.call_args.args[1:] == (rt.question, ["projected 1", "projected 6"])
    assert ctx.data.scores == {1: 7.2, 2: -3.4}
    assert len(ctx.evidence) == 2 and ctx.display["counter"] == "utf8_bytes_estimate"
    report = ctx.display
    assert report["counter_mode"] == "estimate"
    assert report["hits"] == report["hits_full"] == 2
    assert report["hits_partial"] == report["hits_omitted"] == 0
    assert report["neighbors_selected"] == report["expanded"] == 4
    assert report["neighbors_partial"] == report["neighbors_omitted"] == 0
    assert 0 < report["core_body_cost"] < report["neighbor_body_cost"]
    assert report["rendering_overhead"] > 0
    assert (report["core_body_cost"] + report["neighbor_body_cost"]
            + report["rendering_overhead"] == report["tokens"])
    first = ctx.evidence[0]
    assert first.chunk_id == uid(106)
    assert len(first.provenance.chunk_ranges) == 3
    assert [p.end for p in first.provenance.chunk_ranges] == [4, 4, 4]
    assert {r.index_version_id for r in first.provenance.ranks} == {uid(265), uid(266)}
    assert "正文" not in json.dumps(ctx.display, ensure_ascii=False)
    assert (await rt.run_step("evaluation")).evaluation.coverage == "partial"
    assert (await rt.run_step("generation")).draft == "wrong [1]"
    check = (await rt.run_step("verification")).verification
    assert check.next_step == "correct"
    rt.request = replace(rt.request, round_no=2, verification=check)
    assert (await rt.run_step("generation")).draft == "correct [1]"
    assert (await rt.run_step("verification")).verification.next_step == "accept"
    assert rt.events == ["wrong [1]", "correct [1]"]
    for i in (2, 3, 4, 5):
        assert "正文 6" in rt.sent[i][0][1].content and "正文 1" not in rt.sent[i][0][1].content
    assert "unit" in rt.sent[4][0][1].content and "wrong [1]" in rt.sent[4][0][1].content
    assert [model.int for kind, model in rt.models if kind == "chat"] == [2, 3, 4, 5, 6, 5]
    assert len(rt.calls) == 11 and not rt.inside_call
    await rt.adapter.check_delivery(rt.request, rt)


@run_async
@pytest.mark.parametrize("mode,types", [
    ("disabled", ["original"]), ("rewrite", ["rewrite"]),
    ("original_rewrite", ["original", "rewrite"]), ("multi", ["original", "rewrite", "rewrite"]),
])
async def test_query_modes(offline, mode, types):
    rt = offline
    rt.snapshot.config.rewrite_mode = mode
    rt.outputs = ['{"queries":["a","a","b","c"]}']
    step = await rt.run_step("rewrite")
    assert [q.kind for q in step.data.queries] == types
    assert len(rt.calls) == int(mode != "disabled")


@run_async
@pytest.mark.parametrize("mode", ["dense", "lexical", "hybrid"])
async def test_no_optional_calls(offline, mode):
    rt = offline
    cfg = rt.snapshot.config
    cfg.retrieval.mode = mode
    cfg.rewrite_mode = "disabled"
    cfg.rerank.enabled = False
    cfg.rerank.top_n = 1
    cfg.evaluation = cfg.no_score = "rules"
    cfg.semantic_verification = False
    rt.snapshot.bindings["generation"]["parameters"]["streaming"] = False
    rt.outputs = ["invalid [8]"]
    ctx = await rt.through_context()
    assert ctx.data.scores == {1: None} and not rt.reranker.called
    assert {lane[-1] for lane in rt.lanes} == ({"dense", "lexical"} if mode == "hybrid" else {mode})
    assert (await rt.run_step("evaluation")).evaluation.reason == "no_score_rule"
    await rt.run_step("generation")
    verdict = (await rt.run_step("verification")).verification
    assert verdict.basic == "failed" and verdict.semantic == "not_run"
    assert not rt.events and len(rt.sent) == 1


@pytest.mark.parametrize("output,reason,stage,code", [
    (runtime.chat_gateway.JSONContentError("JSON_SYNTAX_INVALID", position=3),
     "technical_failure", "gateway", "JSON_SYNTAX_INVALID"),
    (model_registry.ModelError("PROVIDER_TIMEOUT"), "technical_failure", "provider", "PROVIDER_TIMEOUT"),
    ('{"queries":[false]}', "invalid_rewrite", "schema", "OUTPUT_TYPE_INVALID"),
    ('{"sensitive_extra":"secret","queries":[]}', "invalid_rewrite", "schema", "OUTPUT_EXTRA_FIELD"),
])
@run_async
async def test_rewrite_fallback_diagnosis(offline, output, reason, stage, code, caplog):
    rt = offline
    rt.outputs = [output, REWRITE]
    step = await rt.run_step("rewrite")
    assert step.degraded == reason
    assert [q.text for q in step.data.queries] == [rt.question]
    journal = Obj(api=rt.assets, finish_node=AsyncMock())
    original = rt.transaction

    @asynccontextmanager
    async def transaction():
        yield journal

    rt.transaction = transaction
    await rt.done(step.display, degraded=step.degraded)
    saved = journal.finish_node.await_args.kwargs
    assert saved["reason"] == reason
    detail = saved["outputs"]["output_diagnostic"]
    assert detail["stage"] == stage and detail["code"] == code
    if stage == "gateway":
        assert detail["position"] == 3 and detail["error_code"] == "CHAT_JSON_OUTPUT_INVALID"
    assert code in caplog.text
    assert all(s not in caplog.text for s in ("sensitive_extra", "secret", rt.question))
    rt.transaction = original
    rt.current = uid(998)
    retry = await rt.run_step("rewrite")
    assert not rt.rewrite_failure and retry.degraded is None
    rt.transaction = transaction
    await rt.done(retry.display)
    assert "output_diagnostic" not in journal.finish_node.await_args.kwargs["outputs"]


@run_async
async def test_explicit_technical_degradation(offline):
    rt = offline
    rt.outputs = [model_registry.ModelError("PROVIDER_TIMEOUT")]
    rt.snapshot.config.rerank.allow_degraded = True
    rt.snapshot.config.rerank.query = "rewrite"
    rt.reranker.side_effect = model_registry.ModelError("PROVIDER_HTTP_503")
    assert (await rt.run_step("rewrite")).degraded == "technical_failure"
    await rt.run_step("retrieval")
    step = await rt.run_step("rerank")
    assert step.degraded == "PROVIDER_HTTP_503" and not step.data.scores
    assert step.display["query_fallback"] == "rewrite_unavailable"
    assert [row["score"] for row in step.display["candidates"]] == [None, None]
    rt.reranker.side_effect = model_registry.ModelError("PROVIDER_HTTP_403")
    with pytest.raises(model_registry.ModelError):
        await rt.run_step("rerank")


@run_async
async def test_no_bypass_or_stale_scope(offline):
    rt = offline
    rt.private = True
    with pytest.raises(ConfigurationError):
        await rt.run_step("rewrite")
    assert not rt.calls
    rt.private = False
    rt.outputs = [REWRITE]
    await rt.run_step("rewrite")
    rt.snapshot.embedding_profiles[0]["revision"] = "2"
    with pytest.raises(Halt, match="PROFILE_CHANGED"):
        await rt.run_step("retrieval")
    assert not rt.lanes
    rt.access.side_effect = Halt("ACCESS_REVOKED")
    with pytest.raises(Halt, match="ACCESS_REVOKED"):
        await rt.run_step("rewrite")


@run_async
async def test_registration_mismatch_and_cancellation(offline):
    rt = offline
    rt.outputs = [REWRITE, SUPPORTED]
    await rt.through_context()
    rt.request = replace(rt.request, refs=(9,))
    with pytest.raises(Halt, match="REFERENCE_ORDER_CHANGED"):
        await rt.run_step("evaluation")
    rt.request = replace(rt.request, refs=(1, 2))
    await rt.run_step("evaluation")
    rt.cancelled = True
    with pytest.raises(asyncio.CancelledError):
        await rt.run_step("generation")
    assert not rt.events


@run_async
async def test_llm_evaluation_and_empty_scope(offline):
    rt = offline
    rt.snapshot.config.evaluation = "llm"
    rt.outputs = [REWRITE, '{"coverage":"insufficient","supporting_refs":[],"missing":["all"]}']
    await rt.through_context()
    assert (await rt.run_step("evaluation")).evaluation.next_step == "fallback"
    rt.request = replace(rt.request, scope=Scope())
    with pytest.raises(Halt):
        await rt.run_step("retrieval")


def test_shared_span_is_charged_to_core_only_once():
    from app.services.workflow.algorithms.context import Chunk, build_context
    from app.services.workflow.algorithms.neighbors import ChunkKey, Scope as ChunkScope, plan_neighbors
    from app.services.workflow.nodes.context import _allocation

    scope = ChunkScope(uid(1), uid(2), uid(3), uid(4))
    rows = [Chunk(ChunkKey(scope, i, uid(10 + i)), text, start=i)
            for i, text in enumerate(("ABC", "BCD", "CDE"))]
    hit = rows[1].key
    ctx = build_context(plan_neighbors([hit], {scope: 3}), rows, len)
    costs = _allocation(ctx, {hit}, len)
    assert ctx.preview == "[1]\nABCDE"
    assert costs["core_body_cost"] == 3 and costs["neighbor_body_cost"] == 2
    assert costs["rendering_overhead"] == len("[1]\n")


@run_async
async def test_truncated_evidence_registration(offline):
    rt = offline
    rt.snapshot.config.context.neighbors = False
    rt.snapshot.config.context.budget = len(r"[1]\nPaper · p. 7\n正".encode())
    rt.outputs = [REWRITE]
    step = await rt.through_context()
    item, = step.evidence
    assert item.ref is None and item.provenance.truncated
    cut, = item.provenance.chunk_ranges
    assert (cut.chunk_id, cut.start, cut.end, cut.passage_start) == (uid(106), 0, 1, 0)
    assert step.data.context.preview.endswith("正")
    assert step.display["hits_full"] == 0
    assert step.display["hits_partial"] == step.display["hits_omitted"] == 1
    assert step.display["core_body_cost"] == len("正".encode())
    assert step.display["neighbor_body_cost"] == step.display["neighbors_selected"] == 0
    assert sorted(o["offset"] for o in step.display["omitted"]) == [0, 1]
    assert all(o["hit"] and o["reason"] == "budget" for o in step.display["omitted"])
    rt.snapshot.config.context.budget = 1
    with pytest.raises(Halt, match="BUDGET_EXHAUSTED"):
        await rt.run_step("context")


@run_async
async def test_empty_recall_vs_service_failure(offline, monkeypatch):
    rt = offline
    rt.snapshot.config.rewrite_mode = "disabled"
    rt.snapshot.config.retrieval.mode = "dense"
    monkeypatch.setattr(RetrievalExecution, "dense", AsyncMock(return_value=[]))
    step = await rt.through_context()
    assert not step.evidence and not rt.reranker.called
    assert step.display["hits"] == step.display["tokens"] == step.display["rendering_overhead"] == 0
    result = (await rt.run_step("evaluation")).evaluation
    assert (result.reason, result.next_step) == ("empty", "fallback")
    monkeypatch.setattr(RetrievalExecution, "dense", AsyncMock(side_effect=TimeoutError()))
    with pytest.raises(TimeoutError):
        await rt.run_step("retrieval")


@run_async
async def test_nonretryable_binding_and_access_changes(offline):
    rt = offline
    rt.snapshot.bindings["rewrite"]["policy_digest"] = "changed"
    with pytest.raises(Halt, match="BINDING_CHANGED"):
        await rt.run_step("rewrite")
    assert not rt.calls
    rt.snapshot.config.rewrite_mode = "disabled"
    await rt.through_context()
    rt.private = True
    with pytest.raises(ConfigurationError):
        await rt.run_step("evaluation")
    assert not rt.sent
    rt.private = False
    rt.profiles.pop("B")
    with pytest.raises(Halt, match="PROFILE_CHANGED"):
        await rt.adapter.check_delivery(rt.request, rt)


@run_async
async def test_stream_cancellation_closes_gateway_and_does_not_return_draft(offline, monkeypatch):
    rt = offline
    rt.outputs = [REWRITE, SUPPORTED]
    await rt.through_context()
    await rt.run_step("evaluation")
    closed = []

    async def stream(*args):
        try:
            yield {"type": "content", "delta": "first"}
            rt.cancelled = True
            yield {"type": "content", "delta": "late"}
        finally:
            closed.append(True)

    monkeypatch.setattr(runtime.chat_gateway, "stream_chat", stream)
    with pytest.raises(asyncio.CancelledError):
        await rt.run_step("generation")
    assert closed == [True] and rt.events == ["first"] and not rt.inside_call
    assert "generation" not in rt.request.previous


@run_async
async def test_rewrite_rejects_permission_error(offline):
    offline.outputs = [model_registry.ModelError("PROVIDER_HTTP_403")]
    with pytest.raises(model_registry.ModelError):
        await offline.run_step("rewrite")


@run_async
async def test_only_evaluated_subset_can_be_cited(offline):
    rt = offline
    rt.outputs = [REWRITE, SUPPORTED, "invented [2]"]
    await rt.through_context()
    await rt.run_step("evaluation")
    await rt.run_step("generation")
    verdict = (await rt.run_step("verification")).verification
    assert verdict.basic == "failed" and verdict.semantic == "not_run"
    assert verdict.issues[0].code == "unknown_reference"
    assert len(rt.sent) == 3


@run_async
async def test_degraded_hybrid_does_not_fall_back_on_empty_lexical(offline, monkeypatch):
    from app.services.multi_implementation_retrieval import RetrievalUnavailable
    rt = offline
    rt.snapshot.config.rewrite_mode = "disabled"
    await rt.run_step("rewrite")
    monkeypatch.setattr(RetrievalExecution, "dense", AsyncMock(side_effect=RetrievalUnavailable(
        "MILVUS_UNAVAILABLE", "offline")))
    monkeypatch.setattr(RetrievalExecution, "lexical", AsyncMock(return_value=[]))
    with pytest.raises(Halt, match="DEGRADED_RETRIEVAL_EMPTY"):
        await rt.run_step("retrieval")
    assert not rt.sent


@run_async
async def test_same_dimension_incompatible_identity_is_blocked(offline):
    rt = offline
    rt.snapshot.config.rewrite_mode = "disabled"
    await rt.run_step("rewrite")
    rt.profiles["B"].vector_space.compatible_with = lambda other: False
    with pytest.raises(Halt, match="RETRIEVAL_RESOURCE_CHANGED"):
        await rt.run_step("retrieval")
    assert not rt.lanes
