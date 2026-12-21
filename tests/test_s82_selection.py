"""Selection happens after authorization and before return truncation."""
from itertools import chain
import json

import pytest

from app.services.workflow.agents.decisions import Call, Proposal
from app.services.workflow.agents.selection import Selection, periods
from app.services.workflow.policies._model import OutputError
from app.services.workflow.policies.intent import ACTIONS
from app.services.workflow.prompts.templates import A01
from app.services.workflow.tools import _match


def intent(**conditions):
    return Call(action="CALL_TOOL", tool="select_documents",
                arguments={"limit": 8, **conditions}).validated_intent()


def report(period):
    return dict(name=f"枫桥 · {period}经营月报.pdf")


@pytest.mark.parametrize("count,expected", [("一", [12]), ("两", [12, 11]), ("3", [12, 11, 10])])
def test_rank_complete_authorized_stream_before_cap(count, expected):
    visit = []
    pages = [[report(f"2025年{i}月") for i in range(1, 9)],
             [report(f"2025年{i}月") for i in (9, 11, 10)], [report("2025年12月")]]

    def scan():
        for page in pages:
            visit.append(len(page))
            yield page
    choice = Selection(f"最近{count}份经营月报")
    docs, error = choice.choose(chain.from_iterable(scan()), intent())
    assert not error and visit == [8, 3, 1] and choice.required == len(expected)
    assert docs == [report(f"2025年{i}月") for i in expected]


@pytest.mark.parametrize("query,dates,problem", [
    ("最近两份月报环比", ["2025年1月", "2024年12月"], None),
    ("最近两份月报环比", ["2025年1月", "2024年11月"], "不连续"),
    ("对比2025年1月与3月", ["2025年1月", "2025年3月"], None),
    ("对比2025年1月与3月", ["2025年1月", "2025年2月"], "缺少"),
    ("最近一份月报", ["2025年1月", "2025年1月"], "同一期间"),
    ("最近一份月报", ["2025年1月", "2024年11月", "2024年11月"], None),
    ("最近一份月报", ["2025年1月", "未注明"], "唯一确认"),
    ("最近一份月报", ["2025年1月到2月"], "唯一确认"),
])
def test_period_safety(query, dates, problem):
    selection = Selection(query)
    docs, error = selection.choose(list(map(report, dates)), intent())
    if problem:
        assert error and problem in error.clarification and not docs
    else:
        assert not error and len(docs) == selection.required
        assert periods(docs[0]["name"]) == {max(m for date in dates for m in periods(date))}


def test_only_a_cap_and_explicit_dates():
    docs, problem = Selection("核对公开资料").choose([report("2023年12月")], intent())
    assert len(docs) == 1 and not problem
    assert periods("2024 年 08 月与 9 月") == periods("2024-08和2024/09")
    selection = Selection("查阅最近三期月报")
    assert selection.choose([report("2024年2月")], intent(limit=1))[1].clarification


@pytest.mark.parametrize("question,subject,names,visible,source", [
    ("松涛最近一份月报", None, ["松涛"], ["松涛经营报告"], "松涛经营报告"),
    ("松涛最近一份月报", "松涛", [], ["资料", "松涛-财务"], "松涛-财务"),
    ("松涛最近一份月报", "松涛", [], ["松涛-财务", "松涛-项目"], None),
    ("松涛最近一份月报", None, ["松涛"], ["松涛", "松涛经营报告"], None),
    ("从松涛知识库查月报", None, ["松涛"], ["松涛经营报告"], None),
    ("从松涛知识库查月报", "松涛", [], ["松涛经营报告"], None),
    ("松涛最近一份月报", None, ["其他来源"], ["松涛"], None),
    ("从松涛经营报告知识库查询", "松涛", ["松涛经营报告"], ["松涛经营报告", "松涛-项目"], "松涛经营报告"),
])
def test_resolve_unique_authorized_name(question, subject, names, visible, source):
    selection = Selection(question, subject)
    result, issue = selection.libraries(intent(kb_names=names), [dict(name=n) for n in visible], _match)
    if source is None:
        assert issue and not result
    else:
        assert not issue and result == [dict(name=source)]


@pytest.mark.parametrize("subject,matched", [("枫桥", True), ("青松", False), ("枫", False)])
def test_unmapped_subject_still_constrains_title(subject, matched):
    selection = Selection(subject + "最近一份月报", subject)
    args = intent(keywords=["经营月报"])
    candidates = [dict(name="公报集"), dict(name="行业周报")]
    assert selection.libraries(args, candidates, _match) == (candidates, None)
    rows, problem = selection.choose([report("2024年10月"), dict(name="他人 2025年1月经营月报")], args)
    assert (rows == [report("2024年10月")]) is matched
    assert bool(problem) != matched


def test_explicit_source_cannot_be_substituted_by_a_different_visible_library():
    selection = Selection("请从知识库「枫桥」调取最近一份月报")
    result, issue = selection.libraries(intent(kb_names=["可见资料"]), [dict(name="可见资料")], _match)
    assert issue and not result


def test_subject_in_middle_of_filename_is_a_keyword_within_scope():
    selection = Selection("查阅松涛最近一份月报", "松涛")
    args = intent()
    selection.libraries(args, [dict(name="资料汇编")], _match)
    expected = dict(name="月报 · 松涛 · 2025年2月.pdf")
    docs, problem = selection.choose([expected, report("2025年3月")], args)
    assert not problem and docs == [expected]


def test_prompt_examples_pass_real_discriminator():
    examples = [json.JSONDecoder().raw_decode(line[line.index("{"):])[0]
                for line in A01.output.splitlines() if '{"action":"' in line]
    decisions = [Proposal.parse(example).value for example in examples]
    assert [d.action for d in decisions] == ["CALL_TOOL"] * 2 + ["DELEGATE"] * 2 + ["CLARIFY", "FINISH"]
    for decision in decisions[:2]:
        decision.validated_intent()


@pytest.mark.parametrize("tool,action", [(tool, action) for tool, actions in ACTIONS.items()
                                        if tool.endswith("_query") for action in actions])
def test_read_only_action_pairs(tool, action):
    args = {"action": action}
    if tool == "kb_query" and action in ("detail", "documents"):
        args["kb_names"] = ["资料"]
    if tool == "document_query" and action in ("detail", "versions", "status"):
        args["document_names"] = ["资料.pdf"]
    decision = Proposal.parse(dict(action="CALL_TOOL", tool=tool, arguments=args)).value
    assert decision.validated_intent().action == action


@pytest.mark.parametrize("bad,code,path", [
    ({"action": []}, "OUTPUT_TYPE_INVALID", "action"),
    ({"action": "FINISH", "answer": "ok", "tasks": []}, "OUTPUT_ACTION_CONFLICT", "$"),
    ({"action": "DELEGATE", "tasks": [{"role": "research", "goal": "查", "documents": ["d9"]}]},
     "OUTPUT_RESOURCE_INVALID", "tasks[].documents[]"),
    ({"action": "DELEGATE", "tasks": [{"role": "analysis", "goal": "查"}]},
     "OUTPUT_RESOURCE_INVALID", "tasks[]"),
    ({"action": "CALL_TOOL", "tool": "kb_query", "arguments": {"action": "missing"}},
     "INTENT_ACTION_INVALID", "arguments.action"),
    ({"action": "CALL_TOOL", "tool": "select_documents", "arguments": {"action": "list"}},
     "OUTPUT_ACTION_CONFLICT", "arguments.action"),
])
def test_contract_locations(bad, code, path):
    with pytest.raises(OutputError) as rejected:
        decision = Proposal.parse(bad).value
        if isinstance(decision, Call):
            decision.validated_intent()
    assert rejected.value.diagnostic["code"] == code
    assert rejected.value.diagnostic["path"] == path
