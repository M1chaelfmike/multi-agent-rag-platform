"""Synthetic counters exercise budgeting, not the accuracy of any Chat tokenizer."""

import json
from dataclasses import replace
from uuid import UUID

import pytest

from app.schemas.workflow import ContextOptions, Provenance
from app.services.workflow.algorithms.context import Chunk, available_budget, build_context
from app.services.workflow.algorithms.neighbors import ChunkKey, Scope, plan_neighbors
from app.services.workflow.policies.verification import check_citations

SCOPE = Scope(*(UUID(int=i) for i in range(1, 5)))


def chunk(seq, text, start=None, *, scope=SCOPE, **metadata):
    return Chunk(ChunkKey(scope, seq, UUID(int=100 + seq)), text, start, **metadata)


def plan(*rows, size=10, neighbors=False):
    return plan_neighbors([row.key for row in rows], {row.key.scope: size for row in rows},
                          ContextOptions(neighbors=neighbors))


def test_comparison_reserves_both_document_prefixes_within_budget():
    rows = [chunk(0, "a" * 200), chunk(1, "b" * 200, scope=replace(SCOPE, document_id=UUID(int=9)))]
    assert len(build_context(plan(*rows), rows, len, budget=64).passages) == 1
    context = build_context(plan(*rows), rows, len, budget=64, comparison=True)
    assert context.tokens == len(context.preview) <= 64
    assert [p.anchor for p in context.passages] == [row.key for row in rows]
    assert all(p.truncated and row.text.startswith(p.body) and len(p.body) >= 20
               for p, row in zip(context.passages, rows))


def test_navigation_cannot_anchor_expand_or_bridge_an_evidence_window():
    rows = [chunk(i, str(i), navigation=i == 1) for i in range(5)]
    options = ContextOptions(before=3, after=3)
    windows = plan_neighbors([rows[3].key], {SCOPE: 5}, options)
    ctx = build_context(windows, rows, len, options)
    assert ctx.passages[0].body == "2\n3\n4"
    assert [(o.key.seq, o.reason) for o in ctx.omissions] == [(0, "navigation"), (1, "navigation")]
    with pytest.raises(ValueError, match="navigation"):
        build_context(plan(rows[1]), [rows[1]], len)


def test_annotations_are_charged_once_per_passage_outside_raw_offsets():
    notes = ("VLM · 待核验", "关联表头 · 千元")
    rows = [chunk(0, "甲🍇", 0, notes=notes), chunk(1, "乙", 2, notes=notes)]
    ctx = build_context(plan(*rows), rows, len)
    assert ctx.preview == "[1]\nVLM · 待核验\n关联表头 · 千元\n甲🍇乙"
    assert ctx.tokens == len(ctx.preview)
    assert [(p.begin, p.end) for p in ctx.passages[0].parts] == [(0, 2), (2, 3)]
    assert not build_context(plan(*rows), rows, len, budget=8).passages


def test_merge_overlapping_expansion_and_traceability():
    a = chunk(0, "第一节：A→B", 0, document_name="实验", heading_path=("Intro",), pages=(1,))
    b = chunk(1, "A→B = 3 ms", 4, document_name="实验", heading_path=("Intro",), pages=(1,))
    c = chunk(2, "3 ms。", 10, pages=(2,))
    context = build_context(plan(b, neighbors=True), [b, a, c, b], len)
    passage, = context.passages
    assert context.tokens == len(context.preview)
    assert passage.body == "第一节：A→B = 3 ms。"
    assert context.preview.count("实验 · Intro · p. 1") == 1
    assert "p. 2" in context.preview
    assert [part.hit_rank for part in passage.parts] == [None, 1, None]
    for row, part in zip((a, b, c), passage.parts):
        assert passage.body[part.begin:part.end] == row.text
        assert part.source_start == row.start and part.source_end == row.start + len(row.text)
        assert part.key.scope == SCOPE
    provenance = passage.provenance(Provenance(fusion_rank=2))
    assert provenance.hit_chunks == [b.key.chunk_id]
    assert provenance.merged_chunks == [r.key.chunk_id for r in (a, b, c)]
    assert provenance.fusion_rank == 2 and not provenance.truncated


@pytest.mark.parametrize("start", [None, 6, 20])
def test_equal_text_at_different_positions_survives(start):
    a, b = chunk(0, "repeat", 0), chunk(1, "repeat", start)
    evidence, = build_context(plan(a, b), [a, b], len).passages
    assert evidence.body.count("repeat") == 2
    assert evidence.parts[1].source_start == start
    assert evidence.parts[1].document_name is None
    assert evidence.parts[1].pages == evidence.parts[1].heading_path == ()
    assert "None" not in evidence.text


def test_contained_span_and_conflict():
    a, b, c = chunk(0, "abcdef", 10), chunk(1, "cd", 12), chunk(2, "efg", 14)
    evidence, = build_context(plan(a, b, c), [a, b, c], len).passages
    assert evidence.body == "abcdefg" and len(evidence.parts) == 3
    with pytest.raises(ValueError, match="overlapping"):
        build_context(plan(a, b), [a, replace(b, text="XX")], len)


def test_unicode_tables_and_code_preserve_exact_text():
    source = "| 名称 | Δ |\n| --- | --- |\n| e\u0301🙂 | 5 |\n~~~python\nprint('你好')\n~~~"
    a = chunk(0, source[:39], 0)
    b = chunk(1, source[30:], 30)
    evidence, = build_context(plan(a, b), [b, a], len).passages
    assert evidence.body == source
    assert evidence.parts[-1].source_end == len(source)


def test_relevance_vs_document_order_and_final_numbering():
    a, b, c = chunk(1, "a"), chunk(3, "b"), chunk(5, "c")
    windows = plan(c, a, b)
    ranked = build_context(windows, [a, b, c], len, max_evidence=2)
    assert [p.body for p in ranked.passages] == ["c", "a"]
    assert ranked.omissions[0].key == b.key and ranked.omissions[0].reason == "count"
    ordered = build_context(windows, [c, a, b], len, ContextOptions(order="document"))
    assert [p.body for p in ordered.passages] == ["a", "b", "c"]
    assert ranked.preview == "[1]\nc\n\n[2]\na"
    assert not check_citations("据此 [1][2]", ranked.references)
    assert check_citations("No [3]", ranked.references)[0].code == "unknown_reference"


def test_document_and_version_boundaries():
    other = replace(SCOPE, markdown_id=UUID(int=999))
    a, b = chunk(0, "same"), chunk(1, "same", scope=other)
    context = build_context(plan(a, b), [a, b], len)
    assert len(context.passages) == 2
    assert context.references[2].parts[0].key.scope == other


def test_budget_accounts_for_every_component():
    options = ContextOptions()
    assert available_budget(options) == available_budget(options, window_tokens=50000) == 8192
    costs = dict(system_tokens=10, prompt_tokens=20, question_tokens=12,
                 output_tokens=51, safety_tokens=5)
    assert available_budget(options, window_tokens=130, **costs) == 32
    assert available_budget(options, window_tokens=98, **costs) == 0
    with pytest.raises(ValueError):
        available_budget(options, system_tokens=-1)


def test_budget_includes_labels_metadata_and_separators():
    a = chunk(0, "甲🙂乙" * 10000, 18, document_name="Paper")
    def count(value):
        return len(value.encode("utf-8"))
    cap = count("[1]\nPaper\n甲🙂")
    context = build_context(plan(a), [a], count, budget=cap)
    evidence, = context.passages
    assert context.tokens == cap and evidence.body == "甲🙂"
    assert evidence.truncated and evidence.provenance().truncated
    assert evidence.parts[0].source_end == 20
    assert context.omissions[0].offset == 2
    assert not check_citations("[1]", context.references)
    assert check_citations("[2]", context.references)
    b, c = chunk(0, "ok"), chunk(3, "ok")
    limited = build_context(plan(b, c), [b, c], count, ContextOptions(budget=12), budget=100)
    assert limited.tokens == 6 and limited.budget == 12
    assert list(limited.references) == [1]


@pytest.mark.parametrize("cap", [0, 1, 3, 4])
def test_insufficient_budget(cap):
    a = chunk(1, "A")
    ctx = build_context(plan(a), [a], len, budget=cap)
    assert ctx.tokens == 0 and not ctx.references and ctx.preview == ""
    assert ctx.omissions[0].offset == 0


def test_skipped_group_never_gets_a_reference():
    a, b = chunk(0, "x", document_name="Too long"), chunk(3, "ok")
    ctx = build_context(plan(a, b), [a, b], len, budget=6)
    assert list(ctx.references) == [1] and ctx.references[1].body == "ok"
    assert ctx.omissions[0].key == a.key
    assert check_citations("[2]", ctx.references)[0].code == "unknown_reference"


def test_long_neighbor_cannot_displace_hit_and_no_omitted_source_in_mapping():
    a, b, c = chunk(0, "前" * 1000), chunk(1, "Hit"), chunk(2, "尾", pages=(30,))
    ctx = build_context(plan(b, neighbors=True), [a, b, c], len, budget=7)
    passage, = ctx.passages
    assert passage.body == "Hit" and passage.truncated and "30" not in passage.text
    assert passage.provenance().merged_chunks == [b.key.chunk_id]
    assert [o.key for o in ctx.omissions] == [a.key, c.key]


def test_no_context_and_count_zero():
    empty = build_context([], [], len)
    assert not empty.passages and not empty.omissions and empty.budget == 8192
    a = chunk(0, "test")
    result = build_context(plan(a), [a], len, max_evidence=0)
    assert result.omissions[0].reason == "count" and not result.references


def test_reject_inconsistent_reads_and_bad_counter():
    a, b = chunk(0, "A"), chunk(1, "B")
    for rows in ([], [a, b], [a, replace(a, text="changed")],
                 [replace(a, key=replace(a.key, chunk_id=UUID(int=222)))]):
        with pytest.raises(ValueError):
            build_context(plan(a), rows, len)
    for count in (-1, 1.5, True):
        with pytest.raises(ValueError):
            build_context(plan(a), [a], lambda _: count)


def test_whitespace_only_tail_is_not_a_citable_chunk():
    a, b = chunk(0, "A"), chunk(1, "  omitted")
    ctx = build_context(plan(a, b), [a, b], len, budget=8)
    assert ctx.references[1].provenance().merged_chunks == [a.key.chunk_id]
    assert ctx.omissions[0].key == b.key and ctx.omissions[0].offset == 0


def rendered(text):
    return len(json.dumps(text, ensure_ascii=False)[1:-1].encode("utf-8"))


@pytest.mark.parametrize("order", ["document", "relevance"])
def test_reserve_all_hits_before_earlier_windows_claim_budget(order):
    rows = [chunk(i, str(i) * (900 if i in (1, 5) else 1000)) for i in range(7)]
    options = ContextOptions(order=order, budget=4096)
    windows = plan_neighbors([rows[i].key for i in (5, 1)], {SCOPE: 7}, options)
    source = [r for r in rows if r.key.seq != 3]
    ctx = build_context(windows, source, rendered, options)
    assert ctx == build_context(reversed(windows), reversed(source), rendered, options)
    assert ctx.tokens == rendered(ctx.preview) <= options.budget
    assert [p.anchor.seq for p in ctx.passages] == ([1, 5] if order == "document" else [5, 1])
    assert {p.key.seq: (p.hit_rank, p.end - p.begin)
            for a in ctx.passages for p in a.parts if p.hit_rank} == {5: (1, 900), 1: (2, 900)}
    assert all(o.key.seq in (0, 2) for o in ctx.omissions)


def test_gap_splits_window_then_bridge_merges_and_renumbers():
    a, b, c, d = [chunk(i, t) for i, t in enumerate(("A", "X" * 100, "C", "D"))]
    windows = plan(c, d, a, size=4, neighbors=True)
    small = build_context(windows, [a, b, c, d], len, budget=14)
    assert small.preview == "[1]\nC\nD\n\n[2]\nA"
    assert [p.hit_rank for p in small.passages[0].parts] == [1, 2]
    assert [(o.key, o.offset) for o in small.omissions] == [(b.key, 0)]
    large = build_context(windows, [a, b, c, d], len, ContextOptions(budget=16384), max_evidence=1)
    assert large.passages[0].body == "A\n" + b.text + "\nC\nD"
    assert list(large.references) == [1] and not large.omissions
    assert [p.hit_rank for p in large.passages[0].parts] == [3, None, 1, 2]
    assert large.passages[0].anchor == c.key


def test_over_budget_rank_first_prefix_cannot_join_across_omitted_suffix():
    a, b, c = chunk(0, "x" * 10000), chunk(1, "best"), chunk(2, "neighbor")
    windows = plan(b, a, size=3, neighbors=True)
    for order in ("document", "relevance"):
        ctx = build_context(windows, [a, b, c], len, ContextOptions(order=order, budget=4096))
        assert ctx.tokens == len(ctx.preview) == 4096
        assert {p.body for p in ctx.passages} == {"best", "x" * 4082}
        assert [(o.key, o.offset, o.reason) for o in ctx.omissions] == [
            (a.key, 4082, "budget"), (c.key, 0, "budget")]
        assert all(p.truncated and len(p.parts) == 1 for p in ctx.passages)


def test_neighbors_follow_rank_then_distance_and_never_cross_a_gap():
    options = ContextOptions(before=3, after=0)
    rows = [chunk(i, t) for i, t in enumerate(["a", "b", "c", "D", "e", "f" * 100, "g", "H"])]
    windows = plan_neighbors([rows[7].key, rows[3].key], {SCOPE: 8}, options)
    ctx = build_context(windows, rows, len, options, budget=16)
    assert [p.body for p in ctx.passages] == ["g\nH", "c\nD"]
    assert [o.key.seq for o in ctx.omissions] == [0, 1, 4, 5]


@pytest.mark.parametrize("field", ["document_id", "source_version_id", "markdown_id", "build_id"])
def test_scope_boundaries_never_merge_identical_content(field):
    a = chunk(0, "same")
    b = chunk(1, "same", scope=replace(SCOPE, **{field: UUID(int=777)}))
    ctx = build_context(plan(b, a), [a, b], len)
    assert [p.anchor for p in ctx.passages] == [b.key, a.key]
    assert ctx.preview == "[1]\nsame\n\n[2]\nsame"


def test_json_metadata_and_double_digit_reference_are_charged():
    text = '| Δ | "图" |\n~~~py\nprint("🙂")\n~~~\nhttps://example.test/' + "a" * 350
    rows = [chunk(i * 2, text, document_name='A "table"', heading_path=("a\\b",), pages=(i + 1,))
            for i in range(10)]
    windows = plan(*rows, size=20)
    full = build_context(windows, rows, rendered, ContextOptions(budget=16384))
    assert "[10]" in full.preview and not full.omissions
    assert rendered(full.preview) == full.tokens > sum(rendered(r.text) for r in rows)
    cut = build_context(windows, rows, rendered, budget=full.tokens - 1)
    assert cut.tokens == rendered(cut.preview) == full.tokens - 1
    assert cut.passages[-1].body == text[:-1]
    assert cut.omissions[0].offset == len(text) - 1
    assert not check_citations("[1][10]", cut.references)


def test_neighbor_cannot_consume_budget_when_a_hit_cannot_fit_its_metadata():
    rows = [chunk(0, "A"), chunk(1, "b"), chunk(2, "C", document_name="x" * 100)]
    windows = plan(rows[0], rows[2], size=3, neighbors=True)
    ctx = build_context(windows, rows, len, budget=20)
    assert ctx.preview == "[1]\nA"
    assert [o.key for o in ctx.omissions] == [rows[1].key, rows[2].key]
