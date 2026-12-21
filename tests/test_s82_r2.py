"""R2 PG17 acceptance. Only the model decisions are scripted here."""
import json
import logging
import re
from decimal import Decimal

import pytest
import pytest_asyncio
from sqlalchemy import text

from app.services import chat_gateway
from tests import test_s82_acceptance as api
from tests.fixtures import s82_model

REPORTS = {
    "2024年12月": ("云桥", 200),
    "2025年1月": ("云桥", 260),
    "2023年12月": ("新竹", 440),
    "2024年1月": ("新竹", 330),
    "2022年8月": ("松泉", 0),
    "2022年9月": ("松泉", 40),
    "2022年10月": ("松泉", "2022年10月 营业收入 500000 元。"),
    "2026年5月": ("青禾", "2026年5月营业收入为 750 万元。新增订单 48 笔。2026年5月营业利润为 90 万元。"),
    "2026年4月": ("青禾", "2026年4月营业收入为 630 万元。新增订单 42 笔。"),
}
lab = api.lab
pytestmark = [*api.pytestmark, pytest.mark.parametrize(
    "lab", [tuple((p, value) for p, (_, value) in REPORTS.items())], indirect=True, ids=["pg17"]
)]


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def reports(lab):
    # A single isolated database with unrelated enterprises visible to the same principal.
    async with lab.factory.begin() as db:
        for period, doc in lab.documents.items():
            await db.execute(text("UPDATE v5_documents SET name=:name WHERE document_id=:id"),
                             dict(id=doc, name=f"{REPORTS[period][0]} · {period}经营月报.pdf"))
    return lab


def select(subject):
    return dict(action="CALL_TOOL", tool="select_documents",
                arguments=dict(subject=subject, keywords=["经营月报"], limit=8))


def delegate(state, goal):
    return dict(action="DELEGATE", tasks=[dict(role="research", documents=[d["id"]], goal=goal)
                                         for d in state["documents"]])


async def details(reports, url):
    run, nodes = await api.finished(reports, url)
    records = {n["agent"]["task_id"]: await api.read(reports, url + "/nodes/" + n["execution_id"]) for n in nodes}
    print("R2", url, [(k, v["status"]) for k, v in records.items()])
    return run["result"], records


@pytest.mark.parametrize("subject,prior,current", [("云桥", "2024年12月", "2025年1月"),
                                                    ("新竹", "2023年12月", "2024年1月")])
async def test_recover_invalid_branch_and_calculate(reports, monkeypatch, caplog, subject, prior, current):
    original, research, invoke = s82_model.decision, s82_model.research, chat_gateway.invoke_chat
    visible = {}

    def decision(state, case):
        return select(subject) if state["round"] == 1 else original(state, case)

    def probe(state, case):
        if state["tools"] and state["task_id"] == "r2":
            assert state["evidence"]  # Invalid after a successful scoped search.
            return dict(action="FINISH", summary="PRIVATE_DUMMY", refs=["SECRET_DUMMY"], gaps=[])
        if state["task_id"] == "r1" and len(state["tools"]) == 1:
            return dict(action="SEARCH", query="营业收入 单位")  # Same passage via a different query.
        return research(state, case)

    async def boundary(model, request, params, invocation, **kwargs):
        key, values = s82_model.INPUT.get()
        if key == "orchestrator":
            state = values["state"]
            # Verify the rendered input at the gateway, retaining only handles and reference numbers.
            if json.dumps(state, ensure_ascii=False) not in request[-1].content or "DUMMY" in request[-1].content:
                raise AssertionError("unexpected orchestrator projection")
            visible[state["round"]] = [(e["document"], e["ref"]) for e in state["evidence"]]
        return await invoke(model, request, params, invocation, **kwargs)

    monkeypatch.setattr(s82_model, "decision", decision)
    monkeypatch.setattr(s82_model, "research", probe)
    monkeypatch.setattr(chat_gateway, "invoke_chat", boundary)
    logger = "app.services.workflow.agents.specialists"
    with caplog.at_level(logging.WARNING, logger=logger):
        url = await api.submit(reports, f"比较{subject}{prior}和{current}经营月报的营业收入，计算环比并注明出处。",
                               case="compare")
        result, nodes = await details(reports, url)

    first, failed, retry = (nodes[k] for k in ("r1", "r2", "r3"))
    assert max(first["started_at"], failed["started_at"]) < failed["finished_at"] < first["finished_at"]
    assert nodes["o3"]["started_at"] >= first["finished_at"]
    assert set(nodes["o3"]["agent"]["depends_on"]) == {"r1", "r2"}
    assert failed["status"] == "failed" and not failed["outputs"]["refs"]
    assert retry["agent"]["documents"] == failed["agent"]["documents"] != first["agent"]["documents"]
    assert "r2" in retry["agent"]["depends_on"]
    assert len(first["outputs"]["tools"]) == 2
    assert {t["name"] for t in first["outputs"]["tools"]} == {"SEARCH"}
    assert failed["outputs"]["tools"][0]["input"] != retry["outputs"]["tools"][0]["input"]
    rejected, = failed["outputs"]["tools"][0]["output"]["refs"]
    latest, = first["outputs"]["refs"]
    earlier, = retry["outputs"]["refs"]
    assert len({latest, earlier, rejected}) == 3
    assert visible[3] == [("d1", latest)]
    assert sorted(visible[4]) == sorted(visible[5]) == [("d1", latest), ("d2", earlier)]
    assert set(result["refs"]) == {latest, earlier}
    for ref, period in ((latest, current), (earlier, prior)):
        item = await api.read(reports, f"{url}/evidence/{ref}")
        assert item["document_id"] == str(reports.documents[period])
        assert f"[{ref}]" in result["answer"] and period in item["chunks"][0]["text"]

    calc, = nodes["a1"]["outputs"]["tools"]
    assert {"r1", "r3"} <= set(nodes["a1"]["agent"]["depends_on"])
    assert calc["name"] == "CALCULATE" and calc["input"]["operation"] == "change_rate"
    assert [(v["period"], v["value"], v["ref"]) for v in calc["input"]["operands"]] == [
        (current, str(REPORTS[current][1]), latest), (prior, str(REPORTS[prior][1]), earlier)]
    expected = (Decimal(REPORTS[current][1]) / REPORTS[prior][1] - 1) * 100
    assert Decimal(calc["output"]["result"]) == expected and calc["output"]["unit"] == "%"
    assert f"{expected.normalize():f}%" in result["answer"]
    record, = [r.getMessage() for r in caplog.records if r.name == logger and "specialist_decision_rejected" in r.msg]
    assert f"run={url[5:]} execution={failed['execution_id']} task=r2 round=2" in record
    assert "action=FINISH stage=schema code=OUTPUT_TYPE_INVALID path=refs[]" in record
    assert "DUMMY" not in record
    print(record)


@pytest.mark.parametrize("question,metric,unit", [
    ("青禾 2026 年 5 月新增了多少笔订单？请注明出处。", "新增订单", "笔"),
    ("比较青禾 2026 年 4 月和 5 月的营业利润，算出环比变化率并注明出处。", "营业利润", "万元"),
])
async def test_single_order_count_and_missing_profit(reports, monkeypatch, question, metric, unit):
    def research(state, case):
        if not state["tools"]:
            return dict(action="SEARCH", query=metric)
        period = re.search(r"\d{4}年\d+月", state["documents"][0])[0]
        for item in state["evidence"]:
            if found := re.search(rf"{metric}为?\s*(\d+)\s*{unit}", item["text"]):
                return dict(action="FINISH", summary=f"{period}{metric} {found[1]} {unit}",
                            refs=[item["ref"]], gaps=[])
        gap = f"{period}资料未提供{metric}"
        return dict(action="FINISH", summary=gap, refs=[], gaps=[gap])

    def decision(state, case):
        if not state["tools"]:
            return select("青禾")
        if not state["results"]:
            return delegate(state, "核实" + metric)
        lines = [r["summary"] + "".join(f"[{ref}]" for ref in r["refs"]) for r in state["results"]]
        if any(r["gaps"] for r in state["results"]):
            lines.append("无法计算环比。")
        return dict(action="FINISH", answer="\n".join(lines))

    monkeypatch.setattr(s82_model, "research", research)
    monkeypatch.setattr(s82_model, "decision", decision)
    url = await api.submit(reports, question, case="single" if metric == "新增订单" else "compare")
    result, nodes = await details(reports, url)
    ref, = result["refs"]
    passage = await api.read(reports, f"{url}/evidence/{ref}")
    assert passage["document_id"] == str(reports.documents["2026年5月"])
    answer = result["answer"]
    assert f"[{ref}]" in answer and "a1" not in nodes and result["kind"] == "answer"
    if metric == "新增订单":
        assert "新增订单 48 笔" in answer and "新增订单 48 笔" in passage["chunks"][0]["text"]
        assert "r2" not in nodes and result["answer_status"] == "answer"
    else:
        assert "营业利润 90 万元" in answer and "营业利润为 90 万元" in passage["chunks"][0]["text"]
        assert "2026年4月资料未提供营业利润" in answer and "无法计算环比" in answer
        assert "630" not in answer and "750" not in answer and "%" not in answer
        assert nodes["r2"]["outputs"]["gaps"] and result["answer_status"] == "partial"


@pytest.mark.parametrize("months,convert,gap", [("8月和9月", False, "零"),
                                                ("9月和10月", False, "单位不一致"),
                                                ("9月和10月", True, None)])
async def test_change_rate_unit_and_base_guards(reports, monkeypatch, months, convert, gap):
    goal = ("统一换算成万元再" if convert else "按原单位") + "计算营业收入环比"

    def decision(state, case):
        if not state["tools"]:
            return select("松泉")
        if not state["results"]:
            return delegate(state, "核对当期营业收入及单位")
        analysis = [r for r in state["results"] if r["role"] == "analysis"]
        if not analysis:
            return dict(action="DELEGATE", tasks=[dict(role="analysis", goal=goal,
                        depends_on=[r["task_id"] for r in state["results"]],
                        refs=[e["ref"] for e in state["evidence"]])])
        report, = analysis
        return dict(action="FINISH", answer=report["summary"] + "".join(report["gaps"])
                    + "".join(f"[{r}]" for r in report["refs"]))

    def research(state, case):
        if not state["tools"]:
            return dict(action="SEARCH", query="营业收入")
        item, = state["evidence"]
        return dict(action="FINISH", summary=item["text"], refs=[item["ref"]], gaps=[])

    summarize = s82_model.analysis

    def analysis(state):
        if state["tools"]:
            return summarize(state)
        inputs = []
        for item in state["evidence"]:
            match = re.search(r"(\d{4}年\d+月) 营业收入 (\d+) (万元|元)", item["text"])
            inputs.append(dict(ref=item["ref"], period=match[1], metric="营业收入", value=match[2], unit=match[3]))
        inputs.sort(key=lambda v: int(re.search(r"年(\d+)月", v["period"])[1]), reverse=True)
        call = dict(action="CALCULATE", operation="change_rate", operands=inputs)
        if convert:
            call["target_unit"] = "万元"
        return call

    monkeypatch.setattr(s82_model, "decision", decision)
    monkeypatch.setattr(s82_model, "research", research)
    monkeypatch.setattr(s82_model, "analysis", analysis)
    url = await api.submit(reports, f"对比松泉2022年{months}经营月报，{goal}，注明出处。", case="compare")
    result, nodes = await details(reports, url)
    call, = nodes["a1"]["outputs"]["tools"]
    assert call["name"] == "CALCULATE" and call["input"]["operation"] == "change_rate"
    if gap:
        assert gap in call["output"]["gap"] and "result" not in call["output"]
        assert gap in result["answer"] and "%" not in result["answer"]
    else:
        assert call["input"]["target_unit"] == "万元"
        assert [(a["value"], a["unit"]) for a in call["input"]["operands"]] == [("500000", "元"), ("40", "万元")]
        assert call["output"]["unit"] == "%" and Decimal(call["output"]["result"]) == 25
        assert "25%" in result["answer"] and len(result["refs"]) == 2
