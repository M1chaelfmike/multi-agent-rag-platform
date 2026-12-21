import pytest

from app.schemas.workflow import WorkflowConfig
from app.services.workflow.policies.evaluation import evaluate
from app.services.workflow.policies.intent import parse_intent, route

QUESTION = parse_intent({"intent": "rag_qa", "action": "answer"})
RAG = route(QUESTION)
SCOPED = route(parse_intent({"intent": "rag_qa", "action": "answer", "document_names": ["A"]}))
FULL = {"coverage": "sufficient", "supporting_refs": [7], "missing": []}
PARTIAL = {"coverage": "partial", "supporting_refs": [7, 7], "missing": ["B 的结果"]}
NONE = {"coverage": "insufficient", "supporting_refs": [], "missing": ["No accuracy data"]}


def test_high_score_is_not_full_coverage():
    assert evaluate(RAG, {7: 87.2}).next_step == "assess"
    result = evaluate(RAG, {7: 87.2}, semantic=PARTIAL)
    assert result.source == "RAG" and result.coverage == "partial"
    assert result.missing == ("B 的结果",) and result.supporting_refs == (7,)
    assert not result.allow_supplement
    rules = WorkflowConfig(evaluation="rules")
    assert evaluate(RAG, {7: 87.2}, config=rules).coverage == "partial"
    assert evaluate(RAG, {7: 87.2}, config=rules, rule_coverage="sufficient").coverage == "sufficient"


@pytest.mark.parametrize("mode,no_score,next_step", [
    ("rules", "rules", "generate"), ("llm", "llm", "assess"),
    ("hybrid", "rules", "generate"), ("hybrid", "llm", "assess"),
])
def test_unscored(mode, no_score, next_step):
    config = WorkflowConfig(evaluation=mode, no_score=no_score, rerank={"enabled": False})
    result = evaluate(RAG, {7: None}, config=config)
    assert result.score_state == "missing" and result.next_step == next_step
    if next_step == "generate":
        assert result.reason == "no_score_rule" and result.coverage == "partial"
    else:
        assert evaluate(RAG, {7: None}, config=config, semantic=FULL).coverage == "sufficient"


def test_threshold_uses_actual_scale_and_direction():
    config = WorkflowConfig(rerank={"threshold": -23})
    assert evaluate(RAG, {7: -800}).next_step == "assess"
    assert evaluate(RAG, {7: -24}, config=config).reason == "threshold"
    assert evaluate(RAG, {7: -23}, config=config).next_step == "assess"
    assert evaluate(RAG, {7: -24}, config=config, higher_is_better=False).next_step == "assess"
    mixed = evaluate(RAG, {7: -24, 9: None}, config=config)
    assert mixed.score_state == "incomplete" and mixed.next_step == "assess"
    with pytest.raises(ValueError):
        evaluate(RAG, {7: float("nan")})


@pytest.mark.parametrize("scope,strategy,allowed,source,supplement", [
    (RAG, "rag_first", True, "LLM_FALLBACK", False),
    (RAG, "rag_first", False, "INSUFFICIENT_EVIDENCE", False),
    (RAG, "strict_rag", True, "INSUFFICIENT_EVIDENCE", False),
    (RAG, "hybrid_knowledge", True, "LLM_FALLBACK", True),
    (SCOPED, "rag_first", True, "INSUFFICIENT_EVIDENCE", False),
    (SCOPED, "hybrid_knowledge", True, "INSUFFICIENT_EVIDENCE", False),
])
def test_answer_boundaries(scope, strategy, allowed, source, supplement):
    config = WorkflowConfig(strategy=strategy, allow_fallback=allowed)
    empty = evaluate(scope, {}, config=config)
    assert empty.reason == "empty" and empty.source == source
    weak = evaluate(scope, {7: 2}, config=config, semantic=NONE)
    assert weak.source == source and weak.reason == "semantic"
    result = evaluate(scope, {7: 2}, config=config, semantic=FULL)
    assert result.allow_supplement is supplement and result.source == "RAG"


@pytest.mark.parametrize("blocked", [
    "permission_denied", "confidentiality_denied", "resource_unavailable", "technical_failure",
])
def test_failure_is_never_empty(blocked):
    stop = route(QUESTION, blocked=blocked)
    assert stop.path == "stop"
    for result in (evaluate(stop, {}), evaluate(RAG, {}, blocked=blocked),
                   evaluate(RAG, {7: 4}, semantic=FULL, blocked=blocked)):
        assert result.reason == blocked and result.next_step == "stop"
        assert result.coverage is None and result.source is None


@pytest.mark.parametrize("bad", [
    dict(FULL, supporting_refs=[]), dict(FULL, supporting_refs=[5]),
    dict(FULL, supporting_refs=[True]), dict(FULL, conflicts=["conflict"]),
    dict(PARTIAL, missing=[]), dict(NONE, coverage="failed"), "garbage",
])
def test_malformed_is_not_insufficient(bad):
    with pytest.raises(ValueError):
        evaluate(RAG, {7: None}, semantic=bad)


def test_system_query_cannot_fallback():
    system = route(parse_intent({"intent": "task_query", "action": "status"}))
    with pytest.raises(ValueError):
        evaluate(system, {})


def test_known_gaps_survive_model_verdict():
    result = evaluate(RAG, {7: 100}, semantic=FULL, gaps=("No B evidence",))
    assert result.coverage == "partial" and result.missing == ("No B evidence",)
