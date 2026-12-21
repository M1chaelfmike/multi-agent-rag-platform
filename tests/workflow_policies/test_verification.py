import pytest

from app.schemas.workflow import WorkflowConfig
from app.services.workflow.policies.verification import check_citations, parse_verification, verify

PASS = {"status": "passed", "issues": []}
ERROR = {"code": "numeric", "detail": "  单位应为 ms  ", "refs": [7, 7]}
FAIL = {"status": "failed", "issues": [ERROR, ERROR]}


@pytest.mark.parametrize("marker", ["[0]", "[-1]", "[01]", "[+2]", "[ 7 ]", "[７]", "[7,2]",
                                    "[[7]]", "[7](url)", "![7](url)", "[7.0]", "【7】", "[]", "[9999999999999]", "[7"])
def test_bad_numeric_syntax(marker):
    assert check_citations("Result [2] " + marker, [2, 7])[0].code == "invalid_citation"


def test_sparse_reference_set_and_non_rag():
    assert not check_citations("结果 [2][7]，重复 [2]。", [2, 7])
    missing = check_citations("Result [2][1]", [2, 7])
    assert missing[0].refs == (1,) and missing[0].code == "unknown_reference"
    assert check_citations("Result", [2])[0].code == "missing_citation"
    assert check_citations("  ", [7])[0].code == "empty"
    for invalid in (0, -1, True, "7"):
        with pytest.raises(ValueError):
            check_citations("Result [7]", [invalid])
    direct = verify("Hello", [], rag=False)
    assert direct.basic == direct.semantic == "not_applicable"
    assert verify("fake [1]", [], rag=False).next_step == "reject"
    assert verify("fake [1]", []).next_step == "stop"


def test_semantics_and_program_checks():
    result = verify("3 ms [7]", [7])
    assert (result.next_step, result.basic, result.semantic) == ("assess", "passed", "not_run")
    passed = verify("3 ms [7]", [7], semantic=PASS)
    assert (passed.next_step, passed.semantic) == ("accept", "passed")
    disabled = WorkflowConfig(semantic_verification=False)
    result = verify("3 ms [7]", [7], config=disabled)
    assert (result.next_step, result.semantic) == ("accept", "not_run")
    result = verify("3 ms [1]", [7], config=disabled, semantic=PASS)
    assert (result.next_step, result.basic, result.semantic) == ("correct", "failed", "not_run")
    assert verify("3 ms [1]", [7], semantic=PASS).next_step == "correct"


@pytest.mark.parametrize("bad", [
    dict(PASS, status="not_run"), dict(PASS, status="failed"), dict(PASS, issues=[ERROR]),
    dict(FAIL, issues=[dict(ERROR, refs=[1])]), dict(FAIL, issues=[dict(ERROR, detail=" ")]),
    dict(FAIL, issues=[dict(ERROR, code="anything")]), "not JSON",
])
def test_invalid_semantic_results(bad):
    with pytest.raises(ValueError):
        parse_verification(bad, [7])


@pytest.mark.parametrize("policy,step", [
    ("report_only", "report"), ("self_correction", "correct"), ("reject", "reject"),
])
def test_failed_action_and_issue_normalization(policy, step):
    result = verify("3 s [7]", [7], config=WorkflowConfig(failure_policy=policy), semantic=FAIL)
    assert result.next_step == step and result.semantic == "failed"
    assert len(result.issues) == 1
    assert result.issues[0].detail == "单位应为 ms" and result.issues[0].refs == (7,)


@pytest.mark.parametrize("limit", [0, 1, 2, 3])
def test_correction_budget(limit):
    config = WorkflowConfig(max_corrections=limit)
    for number in range(1, limit + 1):
        assert verify("bad", [7], config=config, round_no=number).next_step == "correct"
    result = verify("bad", [7], config=config, round_no=limit + 1)
    assert result.next_step == "reject" and result.reason == "correction_limit"
    assert verify("good [7]", [7], config=config, round_no=limit + 1, semantic=PASS).next_step == "accept"
    for invalid in (0, True, limit + 2):
        with pytest.raises(ValueError):
            verify("bad", [7], config=config, round_no=invalid)
    for invalid in (-1, 4):
        with pytest.raises(ValueError):
            WorkflowConfig(max_corrections=invalid)


@pytest.mark.parametrize("blocked", ["permission_denied", "confidentiality_denied", "technical_failure"])
def test_blocked_cannot_resubmit_or_report(blocked):
    for policy in ("report_only", "self_correction", "reject"):
        result = verify("secret", [7], config=WorkflowConfig(failure_policy=policy), blocked=blocked)
        assert result.next_step == "stop" and result.issues == ()
        assert result.basic == result.semantic == "not_run"
