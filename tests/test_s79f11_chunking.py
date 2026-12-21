"""F1.1 source partition and td-only regressions. No service access."""
import pytest

from app.services import structure_bundle as bundle
from app.services.chunking.captions import enhance
from app.services.chunking.contracts import REPAIR_REV, REPAIR_STRATEGY_REV
from tests.test_s79e_chunking import (
    CASES_E, E, BudgetExceeded, check, corpus, inputs_e, reg,
)

F = reg.get("cdp_native", REPAIR_REV)
IMG = "![](image.png)"
PIPE = "| Month | Series |\n|---|---|\n| May | 90431 |"
GRID = "<table><tr><td>Item</td><td>90431</td></tr></table>"


def detail(value):
    return "<details>\n<summary>line</summary>\n\n" + value + "\n</details>"


def block(a, b, kind="chart", page=5):
    return dict(id=f"block:{a}", start=a, end=b, type=kind, bbox=[10, 20, 100, 110], page=page)


def report(*blocks):
    return dict(source="content_list", warnings=["partial_alignment"], blocks=list(blocks))


def test_version_and_historical_contract():
    assert reg.get("cdp_native").implementation_rev == "s7.58k.2"
    entry = dict(implementation_rev=REPAIR_REV, strategy_revision=REPAIR_STRATEGY_REV)
    assert bundle.quality_selection(bundle.BUDGET_RULES, {"cdp_native": entry})
    with pytest.raises(ValueError):
        bundle.quality_selection(bundle.BUDGET_RULES, {"cdp_native": dict(entry, strategy_revision=E.strategy_rev)})
    md = IMG + "\n\n" + detail(PIPE)
    layout = dict(report(block(0, len(md))), warnings=[])
    with pytest.raises(ValueError, match="evidence gap or overlap"):
        E.chunk(md, mineru_layout=layout)
    check(md, F.chunk(md, mineru_layout=layout))


@pytest.mark.parametrize("child", [
    PIPE, GRID, "# child\n\n" + GRID + "\n\n1. child\n\n" + PIPE,
    detail(PIPE) + GRID, PIPE * 300,
])
def test_nested_disclosure_and_adjacent_author_table(child):
    left = "Before.\n\n"
    chart = IMG + "\n\n" + detail(child)
    source = left + chart + "\n\n" + GRID.replace("90431", "75002") + "\n\nAfter."
    md, manifest = enhance(source, {"image.png": "visual 122"})
    cs = F.chunk(md, manifest=manifest, mineru_layout=report(block(len(left), len(left)+len(chart))))
    text = "\n".join(check(md, cs))
    assert all(v in text for v in ("Before", "After", "75002", "visual 122"))
    assert "90431" not in text and "child" not in text
    entries = {x["kind"]: x for c in cs for x in c.metadata.get("attached_spans", [])}
    assert md[entries["mineru"]["start"]:entries["mineru"]["end"]] == detail(child)
    assert entries["vlm"]["text"] == "visual 122"
    assert sum("table_context" in c.metadata for c in cs) == 1


def test_adjacent_disclosures_and_explicit_page_join():
    s = IMG + "\n\n" + detail(PIPE) + "\n\n" + detail(GRID)
    point = s.index("May")
    cs = F.chunk(s, mineru_layout=report(block(0, point), dict(block(point, len(s), page=6), joined_to="block:0")))
    assert "90431" not in "".join(check(s, cs))
    items = [x for c in cs for x in c.metadata.get("attached_spans", [])]
    assert len(items) == 2 and [b[1] for b in items[0]["blocks"]] == [5, 6]


@pytest.mark.parametrize("why", ["authored", "no_geometry", "overlap", "unreliable", "truncated"])
def test_no_label_trust(why):
    s = IMG + "\n\n" + detail(PIPE)
    b = block(0, len(s))
    layouts = {
        "authored": None, "no_geometry": report(dict(b, bbox=[])),
        "overlap": report(b, block(10, len(s))), "unreliable": dict(report(b), warnings=["image_count_mismatch"]),
        "truncated": report(dict(b, end=len(s)-4)),
    }
    cs = F.chunk(s, mineru_layout=layouts[why])
    assert "90431" in "".join(check(s, cs))
    assert not any(c.metadata.get("attached_spans") for c in cs)
    assert any("unverified_disclosure_origin" in c.metadata["warnings"] for c in cs)


def html(*rows):
    return "<table>" + "".join("<tr>" + "".join("<td>"+x+"</td>" for x in row) + "</tr>" for row in rows) + "</table>"


DATA = (["A", "21", "23"], ["B", "28", "30"])
TABLE = html(["Model", "Prec.", "F1."], *DATA)


def tables(s, **options):
    cs = F.chunk(s, **options)
    check(s, cs)
    return [c.metadata["table_context"] for c in cs if c.metadata.get("table_context")]


@pytest.mark.parametrize("labels,depth", [
    (["", "Sample size", "Confidence interval"], 1), (["Metric", "East", "West"], 1),
    (["Model", "10", "20"], 0), (["A", "1900", "1901"], 0),
    (["Jan", "7", "8"], 0), (["", "", "12"], 0), (["Cost", "12", "Qty"], 0),
])
def test_td_only(labels, depth):
    t, = tables(html(labels, *DATA))
    assert t["grid"]["depth"] == depth


def test_multilevel_td_geometry():
    source = ('<table><tr><td rowspan="2">Model</td><td colspan="2">Micro</td></tr>'
              '<tr><td>Prec.</td><td>F1.</td></tr>' + html(*DATA)[7:])
    t, = tables(source)
    grid = t["grid"]
    assert grid["depth"] == 2
    assert [x["text"] for x in grid["headers"][2]] == ["Micro", "F1."]
    assert grid["row_titles"]["3"][0]["text"] == "A"


@pytest.mark.parametrize("pre", [True, False])
def test_two_numbered_captions_without_layout(pre):
    captions = ["Table 6: Score", "Table 7: Quality"]
    s = "\n\n".join(x+"\n\n"+TABLE if pre else TABLE+"\n\n"+x for x in captions)
    assert [[f["text"] for f in t["fields"]] for t in tables(s)] == [[x] for x in captions]


def test_gap_without_owner_and_aligned_owner():
    a = TABLE + "\n\nTable 8: experiment"
    s = a + "\n\n" + TABLE
    assert all(not t["fields"] for t in tables(s))
    left, right = tables(s, mineru_layout=report(block(0, len(a), "table"), block(len(a)+2, len(s), "table", 6)))
    assert left["fields"][0]["text"] == "Table 8: experiment" and not right["fields"]


def test_column_evidence_and_intervening_prose():
    source = IMG + "\n\n" + detail(PIPE) + "\n\nPanel text."
    md = source + "\n\nFigure 4: Results"
    image = block(0, len(source))
    caption = block(len(source)+2, len(md), "text")
    for x, expected in [(15, True), (510, False)]:
        layout = report(image, dict(caption, bbox=[x, 120, x+90, 180]))
        cs = F.chunk(md, mineru_layout=layout)
        check(md, cs)
        assert any(c.metadata.get("figure_captions") for c in cs) == expected
    assert not any(c.metadata.get("figure_captions") for c in F.chunk(md))


def test_all_accepted_sources():
    count = 0
    for _, md, opts in corpus():
        check(md, F.chunk(md, **opts))
        count += 1
    assert count == 143


@pytest.mark.parametrize("key", list(CASES_E))
def test_budget_corpus(key):
    md, opts = inputs_e(key)
    if key == "headers":
        with pytest.raises(BudgetExceeded, match="TABLE_CONTEXT"):
            F.chunk(md, **opts)
    elif key == "invalid":
        with pytest.raises(ValueError, match="invalid retrieval input"):
            F.chunk(md, **opts)
    else:
        check(md, F.chunk(md, **opts))
