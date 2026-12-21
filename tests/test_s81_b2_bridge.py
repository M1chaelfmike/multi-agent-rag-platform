"""Exercise the graph through C2's offline service fixture. No SQL or network I/O."""
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from app.services.workflow.graph import Workflow
from app.services.workflow.nodes.answers import NodeError, split_answer, visible_delta
from app.services.workflow.tools import Facts
from tests.workflow_nodes.test_services import FAIL, PASS, REWRITE, SUPPORTED, offline  # noqa: F401


def attach_journal(rt):
    async def begin(key, number):
        rt.current, rt.key, rt.number = uuid4(), key, number

    async def done(*args, **kwargs):
        rt.current = None

    rt.begin = begin
    rt.done = AsyncMock(side_effect=done)
    rt.skip = AsyncMock()
    rt.register = AsyncMock(return_value=(1, 2))
    rt.resolve = AsyncMock(return_value=rt.request.scope)
    rt.deliver = AsyncMock()


@pytest.mark.asyncio
async def test_graph_c2_correction(offline):
    rt = offline
    attach_journal(rt)
    rt.outputs = ['{"intent":"rag_qa","action":"answer"}', REWRITE, SUPPORTED,
                  "wrong [1]", FAIL, "correct [1]", PASS]
    await Workflow(rt, rt.adapter).run()
    source, result, skipped = rt.deliver.await_args.args
    assert source == "RAG" and result["answer"] == "correct [1]" and result["round_no"] == 2
    assert result["refs"] == [1] and "direct" in skipped
    assert len(rt.register.await_args.args[0]) == 2
    assert rt.calls.count("generation") == 2
    assert [model.int for purpose, model in rt.models if purpose == "chat"] == [1, 2, 3, 4, 5, 6, 5]
    assert rt.events == ["wrong [1]", "correct [1]"]
    retrieval = next(c.args[0] for c in rt.done.await_args_list if "lanes" in c.args[0])
    for candidate in retrieval["candidates"]:
        for query in candidate["queries"]:
            assert all(rank["index_version_id"] for rank in query["ranks"])


@pytest.mark.asyncio
@pytest.mark.parametrize("intent,key,source", [
    ('{"intent":"general_chat","action":"chat"}', "direct", "LLM"),
    ('{"intent":"kb_query","action":"list"}', "system", "SYSTEM"),
])
async def test_graph_non_rag_prompts(offline, intent, key, source):
    rt = offline
    attach_journal(rt)
    rt.question = "比较这些结果"
    rt.outputs = [intent, "answer"]
    rt.query = AsyncMock(return_value=Facts("list", 1, [{"name": "example"}], rt.request.scope.resources))
    await Workflow(rt, rt.adapter).run()
    assert rt.calls == ["intent", key]
    assert rt.deliver.await_args.args[0] == source
    assert rt.deliver.await_args.args[1]["answer"] == "answer"
    assert [model.int for _, model in rt.models] == [1, 7 if key == "direct" else 8]
    assert not rt.register.await_count


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["hybrid", "generation"])
async def test_six_node_rounds_keep_only_authorized_inputs(offline, mode):
    rt = offline
    attach_journal(rt)
    rt.snapshot.graph_version = "s8.1-f"
    rt.snapshot.config.evaluation = mode
    rt.snapshot.config.strategy = "strict_rag"
    direct = mode == "generation"
    if direct:
        del rt.snapshot.bindings["evaluation"]
    ref = 2 if direct else 1
    rt.outputs = ['{"intent":"rag_qa","action":"answer"}', REWRITE, *([] if direct else [SUPPORTED]),
                  "<answer>\nwrong [1]", FAIL, f"<partial>\npart [{ref}]", PASS]
    await Workflow(rt, rt.adapter).run()
    source, result, skipped = rt.deliver.await_args.args
    assert source == "RAG" and result["answer_status"] == "partial" and result["refs"] == [ref]
    assert result["round_no"] == 2 and result["answer"] == f"part [{ref}]" and "direct" in skipped
    assert rt.calls.count("evaluation") == int(not direct)
    assert rt.events == ["wrong [1]", f"part [{ref}]"]
    for messages, _ in rt.sent[-4:]:
        assert "正文 6" in messages[1].content
        assert ("正文 1" in messages[1].content) == direct
    gate = next(c.args[0] for c in rt.done.await_args_list if "decision" in c.args[0])
    if direct:
        assert gate["coverage"] is None and not gate["supporting_refs"] and gate["context_refs"] == (1, 2)
    else:
        assert gate["supporting_refs"] == (1,) and not gate["context_refs"]


@pytest.mark.asyncio
@pytest.mark.parametrize("body,source", [("no basis", "INSUFFICIENT_EVIDENCE"), ("wrong [99]", None)])
async def test_structured_insufficiency_no_implicit_support(offline, body, source):
    rt = offline
    attach_journal(rt)
    rt.snapshot.graph_version = "s8.1-f"
    rt.snapshot.config.evaluation = "generation"
    rt.snapshot.config.max_corrections = 0
    rt.snapshot.config.strategy = "strict_rag"
    rt.outputs = ['{"intent":"rag_qa","action":"answer"}', REWRITE, "<insufficient>\n" + body, PASS]
    await Workflow(rt, rt.adapter).run()
    actual, result, _ = rt.deliver.await_args.args
    assert actual == source and "direct" not in rt.calls
    assert result["kind"] == ("insufficient" if source else "verification_failed")


@pytest.mark.asyncio
async def test_header_is_never_in_delta_even_if_split_or_interrupted():
    send = AsyncMock()
    emit = visible_delta(send)
    await emit("<par")
    await emit("tial>\r")
    send.assert_not_awaited()
    await emit("\n正文")
    send.assert_awaited_once_with("正文")
    await emit("比较 1 < 2\n</par")
    await emit("tial>保留 <")
    await emit(None)
    status, body = split_answer("<partial>\n正文比较 1 < 2\n</partial>保留 <")
    assert (status, body) == ("partial", "正文比较 1 < 2\n保留 <")
    assert "".join(c.args[0] for c in send.await_args_list) == body
    with pytest.raises(NodeError, match="INVALID_ANSWER_STATUS"):
        await visible_delta(send)("missing status\ntext")


@pytest.mark.asyncio
@pytest.mark.parametrize("source,limited,degraded,expected", [
    ("rag_first", False, False, "LLM_FALLBACK"),
    ("rag_first", True, False, "INSUFFICIENT_EVIDENCE"),
    ("rag_first", False, True, "INSUFFICIENT_EVIDENCE"),
    ("strict_rag", False, False, "INSUFFICIENT_EVIDENCE"),
])
async def test_deferred_refusal_respects_scope_and_failures(offline, source, limited, degraded, expected):
    rt = offline
    attach_journal(rt)
    rt.snapshot.graph_version = "s8.1-f"
    cfg = rt.snapshot.config
    cfg.strategy, cfg.evaluation, cfg.semantic_verification = source, "generation", False
    cfg.allow_fallback = True
    intent = '{"intent":"rag_qa","action":"answer","kb_names":["K"]}' if limited else '{"intent":"rag_qa","action":"answer"}'
    rt.outputs = [intent, REWRITE, "<insufficient>\nEvidence is missing.", "general reply"]
    inner = rt.adapter.execute

    async def execute(key, request, runtime):
        from dataclasses import replace
        step = await inner(key, request, runtime)
        return replace(step, degraded="PROVIDER_TIMEOUT") if key == "rerank" and degraded else step

    rt.adapter.execute = execute
    await Workflow(rt, rt.adapter).run()
    assert rt.deliver.await_args.args[0] == expected
    assert ("direct" in rt.calls) == (expected == "LLM_FALLBACK")
    assert "evaluation" not in rt.calls and "verification" not in rt.calls
    assert rt.done.await_args_list[-1 if expected != "LLM_FALLBACK" else -2].args[0]["verification"]["basic"] == "passed"


@pytest.mark.asyncio
@pytest.mark.parametrize("degraded", [False, True])
async def test_supplement_only_for_healthy_hybrid_search(offline, degraded):
    from dataclasses import replace
    rt = offline
    attach_journal(rt)
    rt.snapshot.graph_version = "s8.1-f"
    cfg = rt.snapshot.config
    cfg.strategy, cfg.evaluation, cfg.semantic_verification = "hybrid_knowledge", "generation", False
    rt.outputs = ['{"intent":"rag_qa","action":"answer"}', REWRITE, "<answer>\nEvidence [1]"]
    inner = rt.adapter.execute

    async def execute(key, request, runtime):
        step = await inner(key, request, runtime)
        return replace(step, degraded="PROVIDER_TIMEOUT") if degraded and key == "rerank" else step

    rt.adapter.execute = execute
    await Workflow(rt, rt.adapter).run()
    assert rt.deliver.await_args.args[0] == "RAG"
    system = rt.sent[-1][0][0].content
    assert ("补充仅限通识" in system) is (not degraded)
    assert ("不得用模型知识补充" in system) is degraded


@pytest.mark.asyncio
async def test_restricted_scope_cannot_use_common_knowledge_fallback(offline):
    from app.services import model_egress
    rt = offline
    rt.private = True
    with pytest.raises(NodeError, match=model_egress.DENIED):
        await rt.chat("direct", {"query": rt.question, "intent": {}},
                      resources=rt.request.scope.resources, fallback=True)
    assert not rt.sent


@pytest.mark.asyncio
async def test_deferred_invalid_reference_is_rejected_even_without_p05(offline):
    rt = offline
    attach_journal(rt)
    rt.snapshot.graph_version = "s8.1-f"
    cfg = rt.snapshot.config
    cfg.evaluation, cfg.semantic_verification, cfg.max_corrections = "generation", False, 0
    rt.outputs = ['{"intent":"rag_qa","action":"answer"}', REWRITE, "<answer>\nnot visible [3]"]
    await Workflow(rt, rt.adapter).run()
    assert rt.deliver.await_args.args[1]["kind"] == "verification_failed"
    assert not {"evaluation", "verification", "direct"}.intersection(rt.calls)
