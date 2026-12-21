from contextlib import asynccontextmanager
from types import SimpleNamespace as NS
from uuid import uuid4

import pytest

from app.api import v5_retrieval as routes
from app.services import retrieval_configuration as policy, retrieval_execution as core
from app.services.multi_implementation_retrieval import RetrievalUnavailable


def candidate(doc, build, chunk, *, dense=None, lexical=None):
    return core.Candidate(doc, NS(build_id=build), None, None, chunk, 1, "shared", "shared",
                          0.01 if dense else None, set(), {}, dense_rank=dense,
                          lexical_rank=lexical, lexical_score=5000 if lexical else None)


def test_document_diversity_preserves_scores_lineages_and_first_hit():
    a, b = (NS(document_id=uuid4()) for _ in range(2))
    rows = [candidate(doc, uuid4(), uuid4(), dense=i) for i, doc in enumerate([a, a, a, a, b, b], 1)]
    assert [r.dense_rank for r in core.diversify(rows)] == [1, 2, 5, 3, 6, 4]
    assert core.diversify(rows[:4]) == rows[:4]
    assert all(r.distance == 0.01 for r in rows)
    assert [r.dense_rank for r in rows] == list(range(1, 7))


def test_rrf_uses_lineage_and_ranks():
    a, b = (NS(processing_doc_id=uuid4()) for _ in range(2))
    build, first, second = uuid4(), uuid4(), uuid4()
    dense = [candidate(a, build, first, dense=1), candidate(a, build, second, dense=2)]
    lex = [candidate(b, build, first, lexical=1), candidate(a, build, second, lexical=2)]
    merged = core.fuse(dense, lex, 60)
    assert [c.rrf_rank for c in merged] == [1, 2, 3]
    assert merged[0].chunk_id == second
    assert merged[0].rrf_score == pytest.approx(2/62)
    assert merged[0].lexical_score == 5000
    assert merged[1].document != merged[2].document


def test_versioned_defaults_and_legacy_top_k():
    settings = policy.defaults()
    settings.default_mode = "hybrid"
    settings.min_rerank_score = 0.65
    resolved = policy.resolve(settings, dict(top_k=15, dense_top_k=32, rerank=False))
    assert resolved["dense_top_k"] == 32 and resolved["lexical_top_k"] == 15
    assert resolved["mode"] == "hybrid" and resolved["min_rerank_score"] is None
    settings.modes = ["hybrid"]
    with pytest.raises(RetrievalUnavailable) as denied:
        policy.resolve(settings, {"mode": "lexical"})
    assert denied.value.status == 403


def execution():
    async def recheck():
        pass

    service = NS(api=NS(policy=NS(actor=uuid4())), db=NS(bind=None), transport=None,
                 adapter=None, reranker_transport=None)
    return core.RetrievalExecution(service, NS(selected_kb_ids=[uuid4()]), recheck)


@pytest.mark.asyncio
async def test_lexical_never_opens_adapter_or_embeds(monkeypatch):
    def reject(*args):
        pytest.fail("unexpected network dependency")

    async def empty(*args):
        return []

    monkeypatch.setattr(routes, "open_milvus_adapter", reject)
    runner = execution()
    runner.dense, runner.lexical = reject, empty
    async with routes._adapter("lexical") as adapter:
        assert adapter is None
    result = await runner.search("q", 20, 10, False, mode="lexical")
    assert result["actual_mode"] == "lexical" and result["insufficient_evidence"]


@pytest.mark.asyncio
@pytest.mark.parametrize("failed,code,status,expected", [
    ("dense", "QUERY_EMBEDDING_FAILED", 502, "lexical"),
    ("lexical", "LEXICAL_NOT_PUBLISHED", 409, "dense"),
    ("dense", "CONFIDENTIAL_TARGET_DENIED", 403, None),
    ("dense", "MILVUS_DATABASE_MISMATCH", 503, None),
    ("lexical", "LEXICAL_IDENTITY_MISMATCH", 409, None),
])
async def test_only_technical_failures_can_degrade(failed, code, status, expected):
    async def broken(*args):
        raise RetrievalUnavailable(code, "failure", status=status)

    async def empty(*args):
        return []

    runner = execution()
    runner.dense = runner.lexical = empty
    setattr(runner, failed, broken)
    if not expected:
        with pytest.raises(RetrievalUnavailable):
            await runner.search("q", 20, 10, False, mode="hybrid")
        return
    with pytest.raises(RetrievalUnavailable):
        await runner.search("q", 20, 10, False, mode="hybrid", allowed_modes=("hybrid",))
    result = await runner.search("q", 20, 10, False, mode="hybrid", diversify_documents=True)
    assert not result["diversified"]
    assert result["degraded_reason"] == code and result["actual_mode"] == expected


@pytest.mark.asyncio
async def test_unscored_candidates_do_not_pass_a_reranker_threshold(monkeypatch):
    @asynccontextmanager
    async def transaction():
        yield

    async def unavailable(*args):
        return None

    async def dense(*args):
        return [NS(document=NS(document_id=uuid4()), retrieval_input="evidence", rerank_score=None)]

    runner = execution()
    runner.api.transaction, runner.api.db = transaction, runner.db
    runner.plan.confidential = False
    runner.dense = dense
    monkeypatch.setattr(core, "current_restriction", unavailable)
    monkeypatch.setattr(core, "resolve_reranker_info", unavailable)
    result = await runner.search("q", 20, 10, True, min_rerank_score=0.5)
    assert not result["items"] and result["insufficient_evidence"]
    assert not result["reranked"]
