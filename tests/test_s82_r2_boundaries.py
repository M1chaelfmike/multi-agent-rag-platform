"""R2 boundary cases independent of the model transport and document fixtures."""

import pytest

from app.services.chat_gateway import JSONContentError
from app.services.workflow.agents import specialists
from app.services.workflow.agents.orchestrator import Orchestrator
from app.services.workflow.agents.specialist_math import Calculate, calculate
from app.services.workflow.interfaces import Halt
from tests.test_s82_orchestrator import runner
from tests.test_s82_specialists import ANALYSIS, BASE, CALC, CURRENT, RESEARCH, Context, finish, passage


@pytest.mark.parametrize("text", [
    "2026年10月 北区营业收入 100万元，南区营业收入 80万元",
    "2026年10月 营业收入 100万元。2026年10月 营业收入 72万元",
    "2026年10月 营业收入 − 100万元",
    "2026年10月 营业收入 100万元（修订后 111万元）",
])
def test_unqualified_amount_is_not_an_operand(text):
    evidence = Context().evidence
    evidence[4] = passage(4, text)
    result = calculate(Calculate.parse(CALC), evidence, adjacent=True)
    assert "gap" in result and "result" not in result


def test_different_metric_scopes_cannot_be_combined():
    evidence = Context().evidence
    evidence[4] = passage(4, "2026年10月 母公司营业收入 100万元")
    evidence[8] = passage(8, "2026年11月 合并营业收入 120万元")
    args = [dict(CURRENT, metric="合并营业收入"), dict(BASE, metric="母公司营业收入")]
    result = calculate(Calculate.parse(dict(CALC, operands=args)), evidence, adjacent=True)
    assert "指标" in result["gap"] and "result" not in result


@pytest.mark.parametrize("period,previous,valid", [
    ("2025Q1", "2024Q4", True), ("2025Q2", "2024Q4", False),
    ("2025年", "2023年", False), ("2025-01", "2024-12", True),
])
def test_period_boundary_uses_period_type_and_calendar(period, previous, valid):
    evidence = {8: passage(8, period + " 营业收入 120万元"), 4: passage(4, previous + " 营业收入 100万元")}
    call = Calculate.parse(dict(CALC, operands=[dict(CURRENT, period=period), dict(BASE, period=previous)]))
    assert calculate(call, evidence)["result"] == "20"
    result = calculate(call, evidence, adjacent=True)
    if valid:
        assert result["result"] == "20"
    else:
        assert "不相邻" in result["gap"] and "result" not in result


@pytest.mark.parametrize("unit,value", [("元", "200000"), ("万元", "20"), ("亿元", "0.002")])
def test_decimal_conversion_preserves_original_operands(unit, value):
    evidence = Context().evidence
    evidence[4] = passage(4, "2026年10月 营业收入 1,000,000元")
    operands = [CURRENT, dict(BASE, value="1000000", unit="元")]
    call = Calculate.parse(dict(CALC, operands=operands, target_unit=unit, operation="difference"))
    assert calculate(call, evidence) == {"result": value, "refs": [8, 4], "unit": unit}
    assert [operand.model_dump() for operand in call.operands] == operands


@pytest.mark.asyncio
@pytest.mark.parametrize("task,reply,expected", [
    (RESEARCH, JSONContentError("JSON_SYNTAX"), "stage=gateway code=JSON_SYNTAX path=$"),
    (RESEARCH, dict(finish(), PRIVATE_FIELD="PRIVATE_VALUE"), "code=OUTPUT_EXTRA_FIELD path=$"),
    (RESEARCH, dict(action="PRIVATE_ACTION"), "code=OUTPUT_ENUM_INVALID path=action"),
    (ANALYSIS, dict(CALC, operands=[dict(CURRENT, ref="8"), BASE]), "code=OUTPUT_TYPE_INVALID path=operands[].ref"),
    (ANALYSIS, dict(CALC, operands=[dict(CURRENT, ref=5), BASE]), "code=SPECIALIST_REFERENCE_DENIED path=operands[].ref"),
])
async def test_rejections_only_record_known_paths(task, reply, expected, caplog):
    ctx = Context(reply)
    with pytest.raises((Halt, JSONContentError)):
        await specialists.execute(task, ctx)
    assert f"task={task.task_id} round=1" in caplog.text and expected in caplog.text
    assert "PRIVATE" not in caplog.text
    assert not ctx.published


@pytest.mark.asyncio
async def test_external_interruption_cannot_be_joined_as_business_gap(monkeypatch):
    async def interrupt(task, ctx):
        raise Halt("EXTERNAL_BUDGET_EXHAUSTED")

    monkeypatch.setattr(specialists, "execute", interrupt)
    flow = Orchestrator(runner())
    flow.tasks[RESEARCH.task_id] = RESEARCH
    with pytest.raises(Halt, match="EXTERNAL_BUDGET_EXHAUSTED"):
        await flow.execute_task(RESEARCH.task_id)
    assert not flow.reports and not flow.evidence and flow.result is None
