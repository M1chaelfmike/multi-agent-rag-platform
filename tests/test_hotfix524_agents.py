"""Synthetic questions only. Exercise the existing host, evidence and calculator contracts."""
from dataclasses import replace

import pytest

from app.services.workflow.agents import specialists
from app.services.workflow.agents.contracts import Card, Report, Task
from app.services.workflow.agents.decisions import Answer, Assignment, Delegate
from app.services.workflow.agents.orchestrator import Orchestrator
from app.services.workflow.agents.specialist_math import Calculate, calculate
from tests.test_s82_orchestrator import runner
from tests.test_s82_specialists import RESEARCH, SCOPE, Context, finish, passage


def count(ref, value):
    return dict(ref=ref, metric="Seats", unit="Seats", value=str(value))


def test_sum_and_share_use_only_original_operands():
    refs = {4: passage(4, "East Seats 25 Seats"), 8: passage(8, "West Seats 75 Seats")}
    call = Calculate.parse(dict(action="CALCULATE", operation="share", operands=[count(4, 25), count(8, 75)]))
    result = calculate(call, refs)
    assert result["total"] == "100" and result["result"] == "25" and result["unit"] == "%"
    assert result["refs"] == [4, 8]


def card(ref, title, body):
    return replace(passage(ref, f"# {title}\n{body}"), card=Card(title, body))


CAPTION = 'VLM 图片描述 · 待核验 · 关联区间 61–94\n> A tile labeled "Seats" with the number "24".'


def test_conditional_card_share_is_anchored_and_keeps_warning():
    evidence = {3: card(3, "East", "Rooms 2 Seats 12 Floors 3"),
                9: card(9, "West", CAPTION),
                7: card(7, "North", 'VLM 图片描述 · 待核验 · 关联区间 1–93\n> "Seats" above the number "28".')}
    call = Calculate.parse(dict(action="CALCULATE", operation="share",
                                operands=[count(3, 12), count(9, 24), count(7, 28)]))
    result = calculate(call, evidence)
    assert result["total"] == "64" and result["result"] == "18.75"
    assert [c["subject"] for c in result["items"]] == ["East", "West", "North"]
    assert "待核验" in result["warning"] and result["items"][1]["unverified"]
    flow = Orchestrator(runner())
    flow.evidence.update(evidence)
    flow.guards["a1"] = ()
    flow.tasks["a1"] = Task("a1", "analysis", "合计和占比", SCOPE)
    flow.reports["a1"] = Report("有条件计算", (3, 9, 7), tools=(dict(name="CALCULATE", output=result),))
    flow.finish("计算结果为 18.75% [3][9][7]。")
    assert "待核验" in flow.result["answer"]


@pytest.mark.parametrize("ambiguous", [
    card(9, "EAST", CAPTION),                       # repeat the first subject
    card(9, "West", "Seats 24 Seats 27"),           # conflicting values
    card(9, "West", "Seats Rooms 24"),              # wrong label
    card(9, "West", "Seats 24.5"),
    card(9, "West", "PremiumSeats 24"),
    card(9, "West", "Seats -24"),
    passage(9, "# West\n" + CAPTION),               # no reliable page binding
    passage(9, "Seats\tRooms\n18\t24"),             # ambiguous table
])
def test_refuse_conflicting_unbound_or_duplicate_counts(ambiguous):
    evidence = {3: card(3, "East", "Seats 12"), 9: ambiguous}
    call = Calculate.parse(dict(action="CALCULATE", operation="share", operands=[count(3, 12), count(9, 24)]))
    assert "gap" in calculate(call, evidence)


def test_share_rejects_zero_total():
    evidence = {3: card(3, "South", "Seats 0"), 9: card(9, "North", "Seats 0")}
    call = Calculate.parse(dict(action="CALCULATE", operation="share", operands=[count(3, 0), count(9, 0)]))
    assert "零" in calculate(call, evidence)["gap"]


def test_scoped_follow_up_has_target_previous_query_and_confirmed_refs():
    host = Orchestrator(runner())
    host.documents["d1"] = SCOPE
    host.tasks["r1"] = Task("r1", "research", "核对甲乙各区的席位数", SCOPE)
    host.evidence[4] = passage(4, "East 25 Seats")
    host.reports["r1"] = Report("甲区已确认", (4,), ("乙区缺失",),
                                 (dict(name="SEARCH", input=dict(query="Seats"), output={}),))
    result, = host.state()["results"]
    assert result["goal"] == host.tasks["r1"].goal and result["queries"] == ["Seats"]
    host.delegate([Assignment(role="research", goal="补查乙区", documents=["d1"], depends_on=["r1"])])
    assert host.tasks["r2"].refs == (4,)


def test_analysis_of_available_subset_does_not_clear_research_gap():
    host = Orchestrator(runner())
    host.tasks["r1"] = Task("r1", "research", "核对各区", SCOPE)
    host.tasks["a1"] = Task("a1", "analysis", "比较", SCOPE, ("r1",), (4,))
    host.evidence[4] = passage(4, "East 25 Seats")
    host.reports["r1"] = Report("甲区已确认 [4]", (4,), ("乙区缺失",))
    host.reports["a1"] = Report("已知甲区数字", (4,))
    host.finish("甲区 [4]。")
    assert host.result["answer_status"] == "partial"
    host.limited_answer("已达上限。")
    assert "甲区已确认 [4]" in host.result["answer"] and "乙区缺失" in host.result["answer"]


@pytest.mark.asyncio
async def test_follow_up_keeps_prior_evidence_stops_without_progress(monkeypatch):
    task = replace(RESEARCH, previous_queries=("Seats",), refs=(4,))
    ctx = Context(dict(action="SEARCH", query="West Seats"), finish(4, gaps=["待查乙区"]))

    async def repeat(*args):
        return dict(refs=[4], new_passages=0)

    monkeypatch.setattr(specialists, "_search", repeat)
    report = await specialists.execute(task, ctx)
    assert report.refs == (4,) and report.gaps
    assert ctx.chat.await_args.args[0]["remaining"] == 0
    assert ctx.chat.await_args.args[0]["previous_queries"] == ["Seats"]
    assert ctx.spend.await_count == 1


@pytest.mark.asyncio
async def test_normalized_query_cannot_spend_twice(monkeypatch):
    async def empty(*args):
        return dict(refs=[], new_passages=0)

    monkeypatch.setattr(specialists, "_search", empty)
    ctx = Context(dict(action="SEARCH", query="ＦＯＯ  bar"), dict(action="SEARCH", query="foo BAR"))
    report = await specialists.execute(RESEARCH, ctx)
    assert "重复" in report.gaps[0] and ctx.spend.await_count == 1


def test_count_breakdown_preserves_attribution_and_does_not_divide_by_zero():
    def total(a, b):
        evidence = {3: card(3, "East", f"Seats {a}"), 8: card(8, "West", f"Seats {b}")}
        call = Calculate.parse(dict(action="CALCULATE", operation="sum", operands=[count(3, a), count(8, b)]))
        return calculate(call, evidence)
    result = total(3, 5)
    assert result["result"] == "8"
    assert [(r["ref"], r["share_percent"]) for r in result["items"]] == [(3, "37.5"), (8, "62.5")]
    assert all("share_percent" not in row for row in total(0, 0)["items"])


def test_model_arithmetic_is_reviewed_once_with_only_authorized_refs():
    host = Orchestrator(runner())
    host.rt.question = "计算各区占比"
    host.tasks["r1"] = Task("r1", "research", "核对席位", SCOPE)
    host.reports["r1"] = Report("有席位 [4] [5]", (4, 5))
    host.evidence.update({4: card(4, "East", "Seats 2"), 5: card(5, "West", "Seats 3")})
    draft = Answer(action="FINISH", answer="2 [4] 加 3 [5]，东区占 88%。")
    review = host.calculation_review(draft)
    assert isinstance(review, Delegate) and "88%" not in str(review)
    assert review.tasks[0].refs == [4, 5] and review.tasks[0].depends_on == ["r1"]
    for answer in ("无法核实其余各区 [4]。", "比例 99% [8]"):
        proposal = Answer(action="FINISH", answer=answer)
        assert host.calculation_review(proposal) is proposal
    host.round = 5
    assert host.calculation_review(draft) is draft
    host.round = 3
    host.delegate(review.tasks)
    assert host.calculation_review(draft) is draft


@pytest.mark.parametrize("label, accepted", [("p. 24", True), ("p. 25", False), ("2024", False), ("24", False)])
def test_page_locator_is_not_a_report_period(label, accepted):
    evidence = {4: replace(passage(4, "Seats 21"), card=Card("East", "Seats 21", 24))}
    call = Calculate.parse(dict(action="CALCULATE", operation="sum", operands=[dict(count(4, 21), period=label)]))
    assert (calculate(call, evidence).get("result") == "21") == accepted
