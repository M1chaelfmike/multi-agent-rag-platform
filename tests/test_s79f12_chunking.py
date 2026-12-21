"""F1.2 keeps evidence self-contained and accepts only directed, measured joins."""
import json

import pytest

from app.services import retrieval_text as rt, structure_bundle as bundle
from app.services.chunking.captions import enhance
from app.services.chunking.compact_native import restore_headings
from app.services.chunking.contracts import COMPACT_REV, COMPACT_STRATEGY_REV
from tests.test_s79_chunking import row
from tests.test_s79e_chunking import (
    CASES_E, BudgetExceeded, check, corpus, inputs_e, reg,
)
from tests.test_s79f11_chunking import F as previous, IMG, TABLE, block, report

F = reg.get("cdp_native", COMPACT_REV)


def layout(lines, kinds):
    pos = 0
    blocks = []
    for i, (line, kind) in enumerate(zip(lines, kinds, strict=True)):
        b = block(pos, pos + len(line), kind)
        blocks.append(dict(b, before=i, bbox=[10, i*50, 210, i*50+40]))
        pos += len(line)+2
    return report(*blocks)


def test_revision_and_independent_recovery():
    assert reg.get("cdp_native").implementation_rev == "s7.58k.2"
    entry = dict(implementation_rev=COMPACT_REV, strategy_revision=COMPACT_STRATEGY_REV)
    assert bundle.quality_selection(bundle.BUDGET_RULES, {"cdp_native": entry})
    with pytest.raises(ValueError):
        bundle.quality_selection(bundle.BUDGET_RULES, {"cdp_native": dict(entry, strategy_revision=previous.strategy_rev)})
    text = "# Parent\n\n## Section\n\nA long enough statement."
    old = previous.chunk(text)
    new = F.chunk(text)
    assert len(new) == len(old) == 1
    assert check(text, new) == check(text, old)
    data = row(new[0])
    saved = data["metadata"] = json.loads(json.dumps(data["metadata"]))
    assert len(json.dumps(saved["heading_sources"])) < len(json.dumps(old[0].metadata["heading_sources"]))
    assert rt.recover_evidence(data)["heading_sources"] == old[0].metadata["heading_sources"]
    assert saved["heading_path"] == ["Parent", "Section"]
    with pytest.raises(ValueError):
        restore_headings(dict(saved, heading_path=[]))


@pytest.mark.parametrize("reject", ["column", "page", "wrong", "sibling", "missing", "disabled", "budget", None])
def test_flat_appendix(reject):
    lines = ["# K Technical notes", "# K.1 Sample", "Short explanation."]
    if reject == "wrong":
        lines[1] = "# J.1 Other section"
    if reject == "sibling":
        lines[1] = "# L Different section"
    if reject == "budget":
        lines[2] *= 35
    info = layout(lines, ["title", "title", "text"])
    if reject == "column":
        info["blocks"][1]["bbox"] = [520, 50, 870, 90]
    if reject == "page":
        info["blocks"][1]["page"] += 1
    cfg = {"min_tokens": 0} if reject == "disabled" else {}
    source = "\n\n".join(lines)
    if reject == "budget":
        # Use the measured projection, including the parent and child, to exercise
        # both sides of the target without assuming a token cost per repetition.
        probe, = F.chunk(source, mineru_layout=info)
        exact = probe.metadata["projection_tokens"]
        assert exact > 32
        cfg = {"target_tokens": exact, "min_tokens": 32}
        accepted, = F.chunk(source, cfg, mineru_layout=info)
        assert accepted.metadata["projection_tokens"] == exact
        cfg["target_tokens"] = exact - 1
    cs = F.chunk(source, cfg, mineru_layout=None if reject == "missing" else info)
    values = check(source, cs)
    if reject:
        assert len(cs) >= 2 and cs[0].text == lines[0]
    else:
        assert len(cs) == 1 and cs[0].metadata["heading_path"] == ["K Technical notes", "K.1 Sample"]
        assert values[0].count("K.1 Sample") == 1 and values[0].startswith("K Technical notes")
        assert [source[slice(*h["span"])].strip() for h in restore_headings(cs[0].metadata)] == lines[:2]


@pytest.mark.parametrize("reject", ["unmatched", "missing", "prose", "financial", "article", "multipanel", None])
def test_chart_measure(reject):
    title = {"financial": "# 合并资产负债表", "article": "# 第十五条"}.get(reject, "# Survey results")
    lines = [title, "Unrelated fact." if reject == "prose" else "% of respondents", IMG]
    kinds = ["title", "text", "chart"]
    if reject == "multipanel":
        lines.insert(1, "First panel")
        kinds.insert(1, "text")
    if reject == "unmatched":
        kinds[1] = "unmatched"
    info = layout(lines, kinds)
    md, manifest = enhance("\n\n".join(lines), {"image.png": "description"})
    cs = F.chunk(md, manifest=manifest, mineru_layout=None if reject == "missing" else info)
    check(md, cs)
    if reject:
        assert not any(c.metadata.get("merge_decision") == "aligned_chart_label" for c in cs)
    else:
        assert len(cs) == 1 and cs[0].metadata["structure_type"] == "image"
        assert rt.recover_evidence(row(cs[0]))["attachments"][0]["text"] == "description"


def test_axis_label_and_table_prefix():
    for content, kind, intro in [(IMG, "chart", "distribution axis"), (TABLE, "table", "ANNUAL METRICS")]:
        lines = [intro, content]
        md = "\n\n".join(lines)
        info = layout(lines, ["text", kind]) if kind == "chart" else report(block(0, len(md), kind))
        cs = F.chunk(md, mineru_layout=info)
        assert len(cs) == 1 and intro in check(md, cs)[0]
        assert cs[0].metadata.get("table_context" if kind == "table" else "image_links")


def test_unchanged_projection_is_reused(monkeypatch):
    calls = []
    project = rt.project

    def track(*args, **kwargs):
        calls.append(args[0])
        return project(*args, **kwargs)

    monkeypatch.setattr(rt, "project", track)
    F.chunk("one short paragraph")
    assert calls == ["one short paragraph"]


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
