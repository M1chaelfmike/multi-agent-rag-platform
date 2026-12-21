"""Run real workflow search/context code with the S8.1 offline transport fixture."""

import asyncio
import json
from contextlib import asynccontextmanager
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest

from app.schemas.workflow import Evidence, Provenance
from app.services.multi_implementation_retrieval import RetrievalUnavailable
from app.services.workflow.agents import specialists
from app.services.workflow.agents.contracts import Passage, Task
from app.services.workflow.agents.specialist_math import Calculate, calculate
from app.services.workflow.interfaces import Halt, Scope
from tests.workflow_nodes.test_services import offline, uid  # noqa: F401

SCOPE = Scope((uid(1),), (uid(2),), (dict(kb_id=uid(1), document_id=uid(2), search=True),), ("Paper",))
RESEARCH = Task("r1", "research", "按分配文档取证", SCOPE)
ANALYSIS = Task("a1", "analysis", "核对数字并计算变化率", SCOPE, ("r1", "r2"), (8, 4))
SEARCH = dict(action="SEARCH", query="延迟 5ms")
CURRENT = dict(ref=8, value="120", unit="万元", metric="营业收入", period="2026年11月")
BASE = dict(ref=4, value="100", unit="万元", metric="营业收入", period="2026年10月")
CALC = dict(action="CALCULATE", operation="change_rate", operands=[CURRENT, BASE])


def finish(*refs, summary="已核对", gaps=()):
    return dict(action="FINISH", summary=summary, refs=list(refs), gaps=list(gaps))


def passage(ref, text):
    ev = Evidence(evidence_id=uid(10 + ref), document_id=uid(2), kb_ids=[uid(1)], source_version_id=uid(3),
                  markdown_id=uid(4), build_id=uid(5), index_version_id=uid(10), chunk_id=uid(15 + ref),
                  seq=ref, provenance=Provenance())
    return Passage(ref, text, ev)


class Context:
    question = "最近两份经营报告中的收入环比变化？"

    def __init__(self, *decisions, rt=None):
        self.rt = rt
        self.evidence = {8: passage(8, "2026年11月 营业收入 120万元"),
                         4: passage(4, "2026年10月 营业收入 100 万元"),
                         5: passage(5, "不应向此任务暴露的资料")}
        self.chat = AsyncMock(side_effect=decisions)
        self.spend = AsyncMock()
        self.checkpoint = AsyncMock()
        self.guard = AsyncMock()
        self.recheck = AsyncMock()
        self.published = []

    @asynccontextmanager
    async def node_context(self):
        async with self.rt.node_context(self.rt.request) as node:
            yield node

    async def publish(self, items):
        assert all(ev.ref is None for ev, text in items)
        self.published.extend(Passage(12 + i, text, ev) for i, (ev, text) in enumerate(items))
        return tuple(self.published)


@pytest.mark.asyncio
async def test_scoped_hybrid_rerank_context_and_structure_with_run_wide_refs(offline):
    rt = offline
    rt.snapshot.graph_version = "s8.2"
    rt.snapshot.config.mode = "agents"
    rt.snapshot.config.rerank.query = "rewrite"
    rt.snapshot.bindings.pop("generation")
    rt.snapshot.config.nodes.pop("generation")
    rt.key = "research"
    ctx = Context(SEARCH, {"action": "STRUCTURE"}, finish(12, summary="取回对应正文 [12]"), rt=rt)
    ctx.question = rt.question
    report = await specialists.execute(RESEARCH, ctx)
    assert report.refs == (12,) and not report.gaps
    assert [t["name"] for t in report.tools] == ["SEARCH", "STRUCTURE"]
    assert report.tools[0]["output"]["refs"] == [12, 13]
    assert report.tools[0]["output"]["reranked"] is True
    structure = report.tools[1]["output"]
    assert "仅限" in structure["coverage"] and structure["items"][0]["pages"] == [6, 7, 8]
    first, second, last = (call.args[0] for call in ctx.chat.await_args_list)
    assert first["evidence"] == [] and first["tools"] == []
    assert [p["ref"] for p in second["evidence"]] == [12, 13]
    assert "正文 6" in second["evidence"][0]["text"] and "[1]" not in second["evidence"][0]["text"]
    assert "不应" not in str(last) and "正文 6" not in str(report.tools)
    assert ctx.published[0].evidence.chunk_id == uid(106)
    assert len(ctx.published[0].evidence.provenance.chunk_ranges) == 3
    assert ctx.spend.await_count == 2
    assert len(rt.lanes) == 4 and {lane[1] for lane in rt.lanes} == {SEARCH["query"]}
    assert rt.reranker.await_args.args[1] == SEARCH["query"]
    ctx.guard.assert_awaited_once()
    guard = ctx.guard.await_args.args[0]
    await guard()
    rt.snapshot.retrieval_revision += 1
    with pytest.raises(Halt, match="RETRIEVAL_POLICY_CHANGED"):
        await guard()


@pytest.mark.asyncio
async def test_context_uses_research_window_and_never_publishes_when_exhausted(offline):
    ctx = Context(SEARCH, rt=offline)
    ctx.question = offline.question
    offline.snapshot.bindings["research"]["context_tokens"] = 8
    with pytest.raises(Halt, match="CONTEXT_BUDGET_EXHAUSTED"):
        await specialists.execute(RESEARCH, ctx)
    assert not ctx.published and ctx.chat.await_count == 1


@pytest.mark.asyncio
async def test_calculation_obeys_assigned_refs_and_operand_order():
    ctx = Context(json.dumps(CALC), finish(8, 4, summary="增长 20% [8][4]"))
    report = await specialists.execute(ANALYSIS, ctx)
    assert report.refs == (8, 4) and not report.gaps
    assert [p["ref"] for p in ctx.chat.await_args.args[0]["evidence"]] == [8, 4]
    assert "不应" not in str(ctx.chat.await_args_list)
    assert report.tools[0]["output"] == {"result": "20", "unit": "%", "refs": [8, 4]}
    assert report.tools[0]["input"]["operands"] == [CURRENT, BASE]
    ctx.spend.assert_awaited_once()


@pytest.mark.parametrize("operation,expected,unit", [
    ("difference", "20", "万元"), ("ratio", "1.2", "倍"), ("mean", "110", "万元"),
    ("median", "110", "万元"), ("sum", "220", "万元"), ("product", "12000", "万元²"),
    ("min", "100", "万元"), ("max", "120", "万元"),
])
def test_arithmetic(operation, expected, unit):
    result = calculate(Calculate.parse({**CALC, "operation": operation}), Context().evidence)
    assert result == {"result": expected, "unit": unit, "refs": [8, 4]}


@pytest.mark.parametrize("original,updates,reason", [
    ("2026年10月 营业收入 0万元", {"value": "0"}, "零"),
    ("2026年10月 营业收入 100元", {"unit": "元"}, "单位不一致"),
    ("2026年10月 净利润 100万元", {"metric": "净利润"}, "指标"),
    ("2026年10月 营业收入 2100万元", {}, "缺少"),
    ("2026年10月 营业收入 -100万元", {}, "缺少"),
    ("2026年10月 营业收入 110万元。2026年9月 营业收入100万元", {}, "缺少"),
    ("2026年10月 营业收入 110万元，净利润 100万元", {}, "缺少"),
    ("2026年10月 营业收入 110万元，2026年9月 营业收入100万元", {}, "缺少"),
    ("VLM 图片描述，待核验\n2026年10月 营业收入 100万元", {}, "缺少"),
    ("2026年10月 营业收入 100万元", {"value": None}, "缺少"),
    ("2026年10月 营业收入 100万元", {"period": None}, "期间不明"),
    ("2026年12月 营业收入 100万元", {"period": "2026年12月"}, "本期未晚于"),
    ("2026Q3 营业收入 100万元", {"period": "2026Q3"}, "口径不同"),
])
def test_arithmetic_reports_gaps_instead_of_guessing(original, updates, reason):
    evidence = Context().evidence
    evidence[4] = passage(4, original)
    call = Calculate.parse({**CALC, "operands": [CURRENT, {**BASE, **updates}]})
    result = calculate(call, evidence)
    assert "result" not in result and reason in result["gap"]


@pytest.mark.asyncio
@pytest.mark.parametrize("task,reply", [
    (RESEARCH, {"action": "DELEGATE", "tasks": []}), (RESEARCH, CALC), (ANALYSIS, SEARCH),
    (RESEARCH, {**SEARCH, "document_id": "invented"}), (ANALYSIS, {**CALC, "operation": "eval"}),
    (ANALYSIS, {**CALC, "operands": [{**CURRENT, "value": "1+2"}, BASE]}),
    (RESEARCH, '{"action":"FINISH","action":"SEARCH","query":"x"}'),
    (ANALYSIS, finish(True)), (RESEARCH, {**finish(), "reasoning": "private"}),
])
async def test_rejects_untrusted_actions_before_spending(task, reply):
    ctx = Context(reply)
    with pytest.raises(Halt, match="INVALID_SPECIALIST_DECISION"):
        await specialists.execute(task, ctx)
    ctx.spend.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("reply", [finish(5), finish(8, summary="越界 [4][8]"),
                                   {**CALC, "operands": [CURRENT, {**BASE, "ref": 5}]}])
async def test_rejects_unassigned_references_including_other_run_tasks(reply):
    with pytest.raises(Halt, match="SPECIALIST_REFERENCE_DENIED"):
        await specialists.execute(ANALYSIS, Context(reply))


@pytest.mark.asyncio
async def test_missing_or_wrong_scope_cannot_be_sent_to_a_model():
    ctx = Context(finish(4))
    ctx.evidence[4].evidence.document_id = uid(80)
    with pytest.raises(Halt, match="SPECIALIST_REFERENCE_DENIED"):
        await specialists.execute(ANALYSIS, ctx)
    with pytest.raises(Halt, match="SPECIALIST_SCOPE_REQUIRED"):
        await specialists.execute(replace(RESEARCH, scope=Scope()), ctx)
    ctx.chat.assert_not_awaited()


@pytest.mark.asyncio
async def test_budget_and_repeated_requests_stop_before_a_second_charge(monkeypatch):
    search = AsyncMock(return_value={"refs": []})
    monkeypatch.setattr(specialists, "_search", search)
    ctx = Context(SEARCH, {**SEARCH, "query": "  延迟  5MS "})
    assert "重复" in (await specialists.execute(RESEARCH, ctx)).gaps[0]
    assert ctx.spend.await_count == search.await_count == 1
    ctx.spend.assert_awaited_once_with("SEARCH", "延迟 5ms")
    ctx = Context(*[dict(action="SEARCH", query=f"指标{n}") for n in range(4)])
    report = await specialists.execute(RESEARCH, ctx)
    assert "额度" in report.gaps[0] and len(report.tools) == ctx.spend.await_count == 3
    ctx = Context(*[{**CALC, "operation": op} for op in ["min", "max", "mean", "sum"]])
    report = await specialists.execute(ANALYSIS, ctx)
    assert "额度" in report.gaps[0] and len(report.tools) == ctx.spend.await_count == 3


@pytest.mark.asyncio
async def test_cancellation_after_model_response_prevents_tool_execution():
    ctx = Context(SEARCH)
    ctx.checkpoint.side_effect = [None, asyncio.CancelledError]
    with pytest.raises(asyncio.CancelledError):
        await specialists.execute(RESEARCH, ctx)
    ctx.spend.assert_not_awaited()


@pytest.mark.asyncio
async def test_missing_evidence_requires_explicit_gap():
    ctx = Context(finish(gaps=["未取得单位"]))
    report = await specialists.execute(RESEARCH, ctx)
    assert not report.refs and report.gaps == ("未取得单位",)
    with pytest.raises(Halt, match="SPECIALIST_GAP_REQUIRED"):
        await specialists.execute(RESEARCH, Context(finish()))


@pytest.mark.asyncio
async def test_failed_calculation_cannot_be_overwritten_with_a_guess():
    ctx = Context({**CALC, "operands": [CURRENT, {**BASE, "value": "0"}]},
                  finish(8, 4, summary="错误的增长结果"))
    ctx.evidence[4] = passage(4, "2026年10月 营业收入 0万元")
    report = await specialists.execute(ANALYSIS, ctx)
    assert "零" in report.gaps[0] and "result" not in report.tools[0]["output"]
    assert report.refs == (8, 4) and ctx.chat.await_count == 1


@pytest.mark.asyncio
async def test_version_loss_after_chat_blocks_computation(monkeypatch):
    compute = AsyncMock()
    monkeypatch.setattr(specialists, "calculate", compute)
    ctx = Context(CALC)
    ctx.recheck.side_effect = Halt("RETRIEVAL_RESOURCE_CHANGED")
    with pytest.raises(Halt, match="RETRIEVAL_RESOURCE_CHANGED"):
        await specialists.execute(ANALYSIS, ctx)
    compute.assert_not_called()


@pytest.mark.asyncio
async def test_duplicate_calculation_preserves_the_first_call_only():
    ctx = Context(CALC, CALC)
    report = await specialists.execute(ANALYSIS, ctx)
    assert len(report.tools) == ctx.spend.await_count == 1 and "重复" in report.gaps[0]
    assert report.tools[0]["output"]["result"] == "20"


@pytest.mark.asyncio
async def test_comparison_needs_both_sources():
    with pytest.raises(Halt, match="SPECIALIST_REFERENCE_REQUIRED"):
        await specialists.execute(ANALYSIS, Context(CALC, finish(8, summary="变化率 20% [8]")))


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [403, 409, 503])
async def test_only_transient_retrieval_errors_are_local_to_a_branch(monkeypatch, status):
    error = RetrievalUnavailable("UNAVAILABLE", "private provider information", status=status)
    monkeypatch.setattr(specialists, "_search", AsyncMock(side_effect=error))
    if status == 503:
        with pytest.raises(Halt, match="^SPECIALIST_RETRIEVAL_UNAVAILABLE$"):
            await specialists.execute(RESEARCH, Context(SEARCH))
    else:
        with pytest.raises(RetrievalUnavailable) as blocked:
            await specialists.execute(RESEARCH, Context(SEARCH))
        assert blocked.value is error
