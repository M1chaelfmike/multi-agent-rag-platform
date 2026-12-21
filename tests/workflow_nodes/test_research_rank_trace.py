"""Offline retrieval diagnostics for assigned searches. No database or model calls."""

import json
from dataclasses import replace

import pytest

from app.schemas.workflow import ContextOptions, Retrieval
from app.services.workflow.algorithms.context import Chunk, build_context
from app.services.workflow.algorithms.fusion import fuse_queries
from app.services.workflow.algorithms.neighbors import plan_neighbors
from app.services.workflow.nodes import retrieval
from app.services.workflow.policies.rewrite import Query, QueryPlan
from tests.workflow_algorithms.test_fusion import hit
from tests.workflow_nodes.test_services import offline, run_async  # noqa: F401


def test_research_trace_distinguishes_rerank_cut_from_document_diversity():
    hits = [hit(3, 1), hit(8, 2), hit(11, 3, doc=2), hit(3, 4, space="B"), hit(19, 5)]
    fusion = fuse_queries(hits, Retrieval(candidate_limit=3))
    a, b, c = fusion.candidates
    assert [x.key.seq for x in (a, b, c)] == [3, 8, 11]
    plan = QueryPlan("user-secret", (Query("q1", "rewrite", "tool-secret"),))
    search = retrieval.Search(plan, (), fusion, {a.key: "projection-secret"}, ())
    ranked = retrieval.Ranked(search, (b, c), {b.key: 9.3, a.key: 8.1, c.key: -2.7}, True)
    trace = retrieval.rank_trace(ranked)
    assert "secret" not in json.dumps(trace)
    assert [(r["seq"], r["fusion_rank"], r["rerank_rank"], r["selected_rank"]) for r in trace] == [
        (3, 1, 2, None), (8, 2, 1, 1), (11, 3, 3, 2)]
    assert trace[2]["rerank_score"] == -2.7
    assert [r["rank"] for r in trace[0]["ranks"]] == [1, 4]
    lane = trace[0]["ranks"][0]
    assert (lane["dense_rank"], lane["lexical_rank"], lane["lexical_score"]) == (3, 2, 7.4)
    assert "embedding_id" not in lane and "index_version_id" not in lane
    disabled = retrieval.rank_trace(retrieval.Ranked(search, (a,), {}, False))
    assert all(r["rerank_rank"] is None and r["rerank_score"] is None for r in disabled)
    assert disabled[0]["selected_rank"] == 1


@pytest.mark.parametrize("mode,term,subquery,limit,promote", [
    ("agents", "Signal Integrity", "signal INTEGRITY specifications", 2, True),
    ("agents", "Signal Integrity", "signal INTEGRITY specifications", 1, False),
    ("agents", "Signal Integrity", "signal only", 2, False),
    ("agents", "Signal Integrity", "Signal Integrities", 2, False),
    ("agents", "Signal Integrity", "xSignal Integrity", 2, False),
    ("agents", "Signal Integrity", "Signal IntegrityX", 2, False),
    ("agents", "Signal", "Signal", 2, False),
    ("workflow", "Signal Integrity", "Signal Integrity", 2, False),
])
@run_async
async def test_precise_research_phrase_survives_the_context_cut(offline, mode, term, subquery, limit, promote):
    rt = offline
    rt.snapshot.config.mode = mode
    rt.snapshot.config.rerank.top_n = limit
    rt.question = f"说明设计流程。再举出 {term} 的技术规格。"
    plan = QueryPlan(rt.question, (Query("q1", "rewrite", subquery),))
    async with rt.node_context(rt.request) as node:
        search = (await retrieval.retrieve(node, plan)).data
        a, b = (c.key for c in search.fusion.candidates)
        rows = {a: f"{term} | Voltage range 8 V", b: "System design " * 200}
        step = await retrieval.rerank(node, replace(search, inputs=rows))
    assert rt.reranker.await_count == 1
    assert rt.reranker.await_args.args[1:] == (rt.question, list(rows.values()))
    assert list(step.data.scores.items()) == [(b, 7.2), (a, -3.4)]
    selected = [c.key for c in step.data.selected]
    assert selected == ([a, b] if promote else [b, a][:limit])
    assert step.data.phrase_priority == (a if promote else None)
    options = ContextOptions(neighbors=False)
    windows = plan_neighbors(selected, {a.scope: 8}, options)
    ctx = build_context(windows, [Chunk(k, v) for k, v in rows.items() if k in selected],
                        len, options, budget=220)
    assert any("8 V" in p.text for p in ctx.passages) == promote


@pytest.mark.parametrize("lexical_rank", [None, 3])
def test_phrase_without_independent_lexical_support_does_not_change_priority(lexical_rank):
    second = hit(8, 2)
    second = replace(second, rank=second.rank.model_copy(update={"lexical_rank": lexical_rank}))
    fusion = fuse_queries([hit(1, 1), second])
    plan = QueryPlan("比较 Bus Controller 的规范", (Query("q1", "rewrite", "Bus Controller"),))
    search = retrieval.Search(plan, (), fusion, {second.key: "Bus Controller", hit(1, 1).key: "other"}, ())
    assert retrieval._research_priority(search, fusion.candidates) is None


def test_compound_research_keeps_distinct_authorized_headings_within_cut():
    fusion = fuse_queries([hit(i, i + 1) for i in range(6)], Retrieval())
    ordered = fusion.candidates
    plan = QueryPlan("比较 North、East、South 和 West 的人数", (Query("q1", "rewrite", "East members"),))
    terms = ["North", "North", "Westwood", "# East\nStaff", "West", "South"]
    search = retrieval.Search(plan, (), fusion, {c.key: s for c, s in zip(ordered, terms)}, ())
    assert [k.seq for k in retrieval._topics(search, ordered, 4)] == [3, 0, 4]
    assert not retrieval._topics(search, ordered, 1)
    unrelated = replace(search, queries=QueryPlan("区域概述", plan.queries))
    assert not retrieval._topics(unrelated, ordered, 4)
