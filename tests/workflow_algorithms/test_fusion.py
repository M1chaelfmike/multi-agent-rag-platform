from dataclasses import replace
from uuid import UUID

import pytest

from app.schemas.workflow import Evidence, Retrieval
from app.services.workflow.algorithms.context import Chunk, build_context
from app.services.workflow.algorithms.neighbors import plan_neighbors
from app.services.workflow.policies.verification import check_citations
from app.services.workflow.algorithms.fusion import Hit, fuse_queries


def hit(seq, rank, query="q1", space="A", *, doc=1, score=0.2):
    return Hit.from_item({
        "document_id": UUID(int=doc), "source_version_id": UUID(int=2),
        "markdown_id": UUID(int=3), "build_id": UUID(int=4),
        "chunk_id": UUID(int=20 + seq), "seq": seq, "rank": rank,
        "index_version_id": UUID(int=ord(space)), "source_kb_ids": [UUID(int=12)],
        "text": "Identical", "sha": "same", "dense_rank": 3, "lexical_rank": 2,
        "vector_score": score, "lexical_score": 7.4, "rrf_score": 1 / 63 + 1 / 62,
    }, query_id=query, space=space)


def test_empty_inputs_and_empty_query():
    assert fuse_queries([]).candidates == ()
    result = fuse_queries([hit(1, 1)], query_ids=["empty", "q1"])
    assert result.per_query["empty"] == ()
    assert result.candidates[0].rank == 1


def test_metadata_preference_preserves_body_pool_raw_scores_and_strongest_hit():
    rows = [hit(i, i + 1, doc=i + 1) for i in range(6)]
    options = Retrieval(candidate_limit=5)
    original = fuse_queries(rows, options)
    assert fuse_queries(rows, options, preferred=[str(UUID(int=99))]) == original
    preferred = fuse_queries(rows, options, preferred=[str(UUID(int=n)) for n in (5, 6)])
    assert [c.rank for c in preferred.candidates] == [1, 2, 5, 3, 4]
    assert tuple(sorted(preferred.candidates, key=lambda c: c.rank)) == original.candidates
    assert preferred.candidates[2].provenance() == original.candidates[4].provenance()


def test_comparison_allocates_real_hits_only_before_fusion_cut():
    rows = [hit(i, i + 1) for i in range(4)]
    options = Retrieval(top_k=3, candidate_limit=2)
    assert [c.rank for c in fuse_queries(rows, options, comparison=True).candidates] == [1, 2]
    rows.append(hit(8, 5, doc=2))
    pair = fuse_queries(rows, options, comparison=True).candidates
    assert [c.key.scope.document_id.int for c in pair] == [1, 2]
    assert pair[1].provenance().ranks[0].rank == 5


def test_hand_calculated_rrf_and_duplicate():
    hits = [hit(0, 1), hit(1, 2), hit(0, 3), hit(1, 1, "q2"), hit(2, 2, "q2")]
    result = fuse_queries(hits)
    b, a, c = result.candidates
    assert [x.key.seq for x in result.candidates] == [1, 0, 2]
    assert [x.rank for x in result.candidates] == [1, 2, 3]
    assert b.score == pytest.approx(1 / 62 + 1 / 61)
    assert a.score == 1 / 61 and c.score == 1 / 62
    assert [q.rank for q in b.queries] == [1, 2]
    assert len(a.queries[0].sources) == 1
    assert a.queries[0].sources[0].rank.rank == 1
    trace = b.provenance()
    assert trace.fusion_rank == 1 and trace.fusion_score == b.score
    assert {r.query_id: r.rank for r in trace.ranks} == {"q1": 2, "q2": 1}
    assert trace.ranks[0].rrf_score == 1 / 63 + 1 / 62


def test_separate_space_and_query_fusion():
    hits = [hit(0, 1, score=999), hit(1, 2, score=-300),
            hit(1, 1, space="B", score=0.01), hit(2, 2, space="B", score=99),
            hit(1, 3, space="B"), hit(2, 1, "q2")]
    options = Retrieval(rrf_k=5, hybrid_rrf_k=99)
    result = fuse_queries(hits, options, space_k=10)
    first = result.per_query["q1"][0]
    assert first.key.seq == 1 and first.space_score == pytest.approx(1 / 11 + 1 / 12)
    assert {h.rank.space for h in first.sources} == {"A", "B"}
    assert len({h.index_version_id for h in first.sources}) == 2
    assert result.candidates[0].key.seq == 2
    assert result.candidates[0].score == pytest.approx(1 / 8 + 1 / 6)
    assert result.candidates[1].score == 1 / 6
    changed = [replace(h, rank=h.rank.model_copy(update={"dense_score": -1e9})) for h in hits]
    assert [(c.key, c.score) for c in result.candidates] == [
        (c.key, c.score) for c in fuse_queries(changed, options, space_k=10).candidates]


def test_union_round_robin_and_limits():
    options = Retrieval(fusion="union", top_k=3, candidate_limit=4)
    hits = [hit(i, i + 1) for i in range(5)]
    hits += [hit(i, r, "q2") for r, i in enumerate([8, 0, 9], 1)]
    result = fuse_queries(hits, options)
    assert [h.key.seq for h in result.per_query["q1"]] == [0, 1, 2]
    assert [c.key.seq for c in result.candidates] == [0, 8, 1, 2]
    assert all(c.score is None for c in result.candidates)
    assert len(result.candidates[0].queries) == 2
    assert result.query_k is None


def test_ties_use_planned_order_and_lineage_not_text():
    a, b = hit(0, 1, doc=1), hit(0, 1, "q2", doc=2)
    for inputs in ([a, b], [b, a]):
        result = fuse_queries(inputs, query_ids=["q2", "q1"])
        assert [c.key for c in result.candidates] == [b.key, a.key]
        assert result.candidates[0].score == result.candidates[1].score
    tied = [hit(2, 1), hit(0, 1), hit(1, 1)]
    assert fuse_queries(tied) == fuse_queries(reversed(tied))


def test_default_candidate_limit_after_query_top_k():
    hits = [hit(i + 25 * q, i + 1, f"q{q}") for q in range(3) for i in range(25)]
    result = fuse_queries(hits)
    assert len(result.candidates) == 50
    assert all(len(rows) == 20 for rows in result.per_query.values())


def test_invalid_inputs():
    first = hit(1, 1)
    with pytest.raises(ValueError):
        fuse_queries([first, replace(first, key=replace(first.key, seq=3))])
    with pytest.raises(ValueError):
        fuse_queries([first], space_k=0)


def test_from_v5_rankings_to_server_evidence_and_b1():
    original = hit(1, 1)
    candidates = fuse_queries([original, hit(1, 1, "q2"), hit(0, 2)]).candidates
    scope = original.key.scope
    plan = plan_neighbors([c.key for c in candidates], {scope: 3})
    rows = [Chunk(c.key, f"hit {c.key.seq}") for c in candidates]
    rows.append(Chunk(hit(2, 3).key, "neighbor"))
    ctx = build_context(plan, rows, len)
    passage, = ctx.passages
    assert passage.anchor == original.key
    base = Evidence(evidence_id=UUID(int=999), document_id=scope.document_id,
                    source_version_id=scope.source_version_id, markdown_id=scope.markdown_id,
                    build_id=scope.build_id, chunk_id=original.key.chunk_id, seq=1,
                    index_version_id=original.index_version_id, kb_ids=list(original.kb_ids),
                    provenance=candidates[0].provenance())
    mapped = passage.bind_evidence(base)
    assert base.ref is None and mapped.ref == 1 and mapped.kb_ids == base.kb_ids
    assert len(mapped.provenance.ranks) == 2 and mapped.provenance.fusion_rank == 1
    assert len(mapped.provenance.hit_chunks) == 2 and len(mapped.provenance.merged_chunks) == 3
    assert Evidence.model_validate_json(mapped.model_dump_json()) == mapped
    assert not check_citations("Answer " + passage.label, [mapped.ref])
    assert check_citations("Answer [2]", ctx.references)
    for patch in ({"ref": 4}, {"build_id": UUID(int=10)}, {"seq": 0}):
        with pytest.raises(ValueError):
            passage.bind_evidence(base.model_copy(update=patch))
