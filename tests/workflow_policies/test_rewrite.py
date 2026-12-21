import pytest

from app.schemas.workflow import WorkflowConfig
from app.services.workflow.policies.rewrite import plan_queries

QUESTION = "Does A exceed 3 ms? 不包含 B"
RAW = {"queries": [None, "  ", "A > 3 ms, excluding B", " latency ", "延迟"]}


@pytest.mark.parametrize("mode,kinds", [
    ("disabled", ["original"]),
    ("rewrite", ["rewrite"]),
    ("original_rewrite", ["original", "rewrite"]),
    ("multi", ["original", "rewrite", "rewrite"]),
])
def test_modes(mode, kinds):
    plan = plan_queries(QUESTION, RAW, config=WorkflowConfig(rewrite_mode=mode))
    assert plan.original == QUESTION and plan.fallback_reason is None
    assert [q.kind for q in plan.queries] == kinds
    assert [q.id for q in plan.queries] == ["q1", "q2", "q3"][:len(kinds)]
    assert plan.rerank_query() == (QUESTION, None)
    assert plan.rerank_query("rewrite") == ((QUESTION, "rewrite_unavailable") if mode == "disabled"
                                           else ("A > 3 ms, excluding B", None))


def test_dedupe_preserves_units_order_and_original():
    config = WorkflowConfig(rewrite_mode="multi", max_queries=2)
    raw = {"queries": [" x ", "1 mW", " 1 mW ", "1 MW"]}
    plan = plan_queries("x", raw, config=config)
    assert [q.text for q in plan.queries] == ["x", "1 mW"]
    assert plan.duplicates == ("x", "1 mW") and plan.truncated == 1
    plan = plan_queries("q", RAW, config=config, keep_original=False)
    assert [q.text for q in plan.queries] == ["A > 3 ms, excluding B", "latency"]
    assert plan.original == "q"
    assert len(plan_queries("x", {"queries": ["x"]}).queries) == 1


@pytest.mark.parametrize("raw,reason", [
    ("{}", "invalid_rewrite"), ('{"queries":[false]}', "invalid_rewrite"),
    ({"queries": [None, " "]}, "empty_rewrite"), (None, "technical_failure"),
])
def test_degraded(raw, reason):
    plan = plan_queries(QUESTION, raw, technical_failure=raw is None)
    assert plan.fallback_reason == reason
    assert [(q.kind, q.text) for q in plan.queries] == [("original", QUESTION)]
    with pytest.raises(ValueError, match=reason):
        plan_queries(QUESTION, raw, technical_failure=raw is None, fallback_on_error=False)


def test_shared_limits():
    for count in [0, 4]:
        with pytest.raises(ValueError):
            WorkflowConfig(rewrite_mode="multi", max_queries=count)
    with pytest.raises(ValueError):
        plan_queries("  ", RAW)
