"""Synthetic replay. Verify the original ranked evidence and actual passage offsets."""

from dataclasses import replace
from uuid import uuid4

import pytest

from app.schemas.workflow import ContextOptions
from app.services.chunking.contracts import COMPACT_REV
from app.services.workflow import page_cards
from app.services.workflow.algorithms.context import Chunk, build_context
from app.services.workflow.algorithms.neighbors import ChunkKey, Scope, plan_neighbors


def fixture():
    scope = Scope(*(uuid4() for _ in range(4)))
    title = Chunk(ChunkKey(scope, 2, uuid4()), "# Western Division", 10, pages=(33,))
    card = Chunk(ChunkKey(scope, 8, uuid4()), "Depots 8\nTrucks 71", 150, pages=(33,))
    return title, card


def render(hits, **kwargs):
    options = ContextOptions(before=0, after=0)
    windows = plan_neighbors([r.key for r in hits], {r.key.scope: 20 for r in hits}, options)
    return build_context(windows, hits, len, options, **kwargs)


def test_page_card_preserves_real_ranges_and_both_directions():
    title, card = fixture()
    for hit in (title, card):
        assert len(render([hit]).passages[0].parts) == 1
        ctx = render([hit], page_pairs=[(title, card)])
        passage, = ctx.passages
        assert passage.page_title == "Western Division"
        assert passage.page_card == card.text
        assert passage.anchor == hit.key
        assert passage.body == title.text + "\n[...]\n" + card.text
        for part, row in zip(passage.parts, (title, card), strict=True):
            assert part.key == row.key and part.source_start == row.start
            assert passage.body[part.begin:part.end] == row.text
        assert ctx.tokens == len(ctx.preview)
        assert ctx.associations == {x.key for x in (title, card) if x != hit}


def test_clipped_adjacent_page_never_displaces_ranked_hit_or_orphans_card():
    title, card = fixture()
    prior = Chunk(ChunkKey(title.key.scope, 1, uuid4()), "Trucks 900", pages=(32,))
    bridge = Chunk(ChunkKey(title.key.scope, 3, uuid4()), "aside " * 100, pages=(33,))
    options = ContextOptions()
    plan = plan_neighbors([title.key], {title.key.scope: 10}, options)
    for budget in (21, 64, 120):
        ctx = build_context(plan, [prior, title, bridge], len, options, budget=budget, page_pairs=[(title, card)])
        assert ctx.tokens == len(ctx.preview) <= budget
        assert "900" not in ctx.preview and "aside" not in ctx.preview
        assert ctx.passages[0].anchor == title.key
        if budget >= 64:
            assert ctx.passages[0].page_card == card.text
        else:
            assert ctx.passages[0].page_card is None


def test_adjacent_independent_titles_and_single_page_vlm_notes():
    title, card = fixture()
    scope = title.key.scope
    other = Chunk(ChunkKey(scope, 9, uuid4()), "# Solar", 175, pages=(34,))
    note = "VLM 图片描述 · 待核验 · 关联区间 213–315\n> Stations 15 and vans 44."
    picture = Chunk(ChunkKey(scope, 11, uuid4()), "![](img)", 206, pages=(34,), image=True, notes=(note,))
    pairs = [(title, card), (other, picture)]
    ctx = render([title, other], page_pairs=pairs)
    assert [(p.page_title, p.page_card) for p in ctx.passages] == [
        ("Western Division", card.text), ("Solar", note)]
    assert ctx.preview.count(note) == 1
    assert [p.ref for p in ctx.passages] == [1, 2]


@pytest.mark.parametrize("field", ["document_id", "source_version_id", "markdown_id", "build_id"])
def test_no_cross_scope_page_group(field):
    title, card = fixture()
    scope = replace(title.key.scope, **{field: uuid4()})
    other = replace(card, key=replace(card.key, scope=scope))
    with pytest.raises(ValueError, match="invalid page association"):
        render([title], page_pairs=[(title, other)])


def page():
    build = uuid4()
    raw = ["# Urban & Suburban Routes\nSummary", "# Suburban\nVarious activities.",
           "![](img)", "<details>... </details>\nDepots 6\nTrucks\n71"]
    result = [dict(seq=i, build_id=build, chunk_id=uuid4(), text=t, metadata=dict(
        implementation_rev=COMPACT_REV, pages=[16])) for i, t in enumerate(raw)]
    result[2]["metadata"].update(image_links=[{}], attached_spans=[
        dict(kind="vlm", text='A card labeled "Depots" with value 6. Trucks 71.')])
    return result


def match(rows, query="请统计 Urban & Suburban Routes 的车辆总数", hit=0, **opts):
    return list(page_cards.match(rows, {rows[hit]["chunk_id"]}, query, ContextOptions(**opts)))


def test_prefer_short_original_values_over_equivalent_vlm_with_explicit_titular_match():
    rows = page()
    assert match(rows) == match(rows, hit=3) == [(rows[0], rows[3])]
    assert match(rows, hit=2) == match(rows[:-1]) == [(rows[0], rows[2])]
    assert not match(rows, query="Urban & Suburban Routes compared with Suburban")
    assert not match(rows, query="Urban & Suburban RoutesX")
    assert not match(rows, hit=1)
    assert not match(rows, after=0)
    assert not match(rows, hit=3, before=0)


@pytest.mark.parametrize("case", ["ambiguous", "cross_page", "missing", "far", "duplicate",
                                 "conflict", "navigation", "multi_column", "incorrect_build"])
def test_refuse_unreliable_card_relationship(case):
    rows = page()
    if case == "ambiguous":
        rows[1]["text"] = "# Other region"
    if case == "cross_page":
        rows[0]["metadata"]["pages"] = [15, 16]
    if case == "missing":
        rows[2]["metadata"].pop("pages")
    if case == "far":
        rows.extend(dict(rows[1], seq=i) for i in range(4, 18))
    if case == "duplicate":
        rows.append(dict(rows[3], seq=4))
    if case == "conflict":
        rows[3]["text"] = "Depots 6\nTrucks 199"
    if case == "navigation":
        rows[1]["metadata"]["retrieval_purpose"] = "navigation"
    if case == "multi_column":
        rows[2]["metadata"]["image_links"].append({})
    if case == "incorrect_build":
        rows[2]["build_id"] = uuid4()
    assert not match(rows)
