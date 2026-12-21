"""Native E runs offline over every accepted fixture and adversarial windows."""
import hashlib
import json
from uuid import uuid4

import pytest

from app.services import retrieval_text as rt, structure_bundle as bundle
from app.services.chunk_build_validation import output_manifest
from app.services.chunking.build_identity import BuildIdentity
from app.services.chunking.budget_cuts import safe
from app.services.chunking.configuration import execution_params
from app.services.chunking.contracts import BUDGET_REV, FIGURE_REV, StrategyConfigError
from app.services.chunking.figure_evidence import recover_figures
from app.services.chunking.markdown_input import MarkdownInput
from app.services.chunking.registry import build_default_registry
from app.services.chunking.table_semantics import table_facts
from app.services.projection_budget import BudgetExceeded
from tests.fixtures.s79_markdown import F
from tests.fixtures.s79b_markdown import EXTRA, PATHS, SEPARATE
from tests.fixtures.s79c_markdown import CASES, layout_for
from tests.fixtures.s79d_markdown import CASES_D, inputs_for
from tests.fixtures.s79e_markdown import CASES_E, inputs_e
from tests.test_s79_chunking import row

reg = build_default_registry()
D = reg.get("cdp_native", FIGURE_REV)
E = reg.get("cdp_native", BUDGET_REV)
cfg = {"merge_tokens": 80}


def corpus():
    for group in (F, EXTRA, CASES, CASES_D):
        for k, source in group.items():
            md, opts = (
                inputs_for(k)
                if group is CASES_D
                else (source, dict(mineru_layout=layout_for(k) if group is CASES else None))
            )
            yield k, md, opts


def golden():
    h = hashlib.sha256()
    for k, md, opts in corpus():
        for c in D.chunk(md, cfg, **opts):
            h.update(
                json.dumps(
                    [k, c.seq, c.text, c.sha.hex(), c.span, c.metadata, rt.project(c.text, c.metadata)],
                    sort_keys=True,
                ).encode()
            )
    return h.hexdigest()


def signature(chunks):
    def edges(key):
        return [e for c in chunks for e in c.metadata.get(key, [])]

    tables = [c.metadata["table_context"] for c in chunks if "table_context" in c.metadata]
    return dict(
        navigation=sorted(set(tuple(c.metadata["toc_span"]) for c in chunks if c.metadata.get("toc_span"))),
        facts=[
            f
            for t in tables
            for f in table_facts(t)
            if any(i.isdigit() for i in f["cell"]["text"]) and len(f["cell"]["text"]) <= 160
        ],
        tables={
            tuple(t["span"]): (t["fields"], t["grid"]["headers"], t["grid"]["continuation"]) for t in tables
        },
        links=[{k: v for k, v in e.items() if k != "remote_labels"} for e in edges("image_links")],
        refs=edges("figure_refs"),
        captions=edges("figure_captions"),
        attachments=edges("attached_spans"),
    )


def check(md, chunks, maximum=1024):
    values = rt.inputs(chunks, rt.BUDGET)
    spans = []
    for i, (c, value) in enumerate(zip(chunks, values, strict=True)):
        meta = c.metadata
        a, b = meta["source_span"]
        assert c.seq == i and c.span["start"] == a and c.span["end"] == b
        assert c.text == md[a:b] and c.sha == hashlib.sha256(c.text.encode()).digest()
        assert c.span["start_line"] == 1 + md.count("\n", 0, a)
        assert c.span["end_line"] == 1 + md.count("\n", 0, b - 1)
        assert meta["body_tokens"] == len(rt.tokenizer().encode(c.text))
        assert len(rt.tokenizer().encode(value)) == meta["projection_tokens"] <= maximum
        assert len(value.encode()) <= 32768 and value.strip()
        assert json.loads(json.dumps(meta, allow_nan=False)) == meta
        spans.append((a, b))
        for item in meta.get("attached_spans", []):
            l, r = item["start"], item["end"]
            assert rt.digest(md[l:r]) == item["sha256"] and a <= item["image_span"][0] < b
            spans.append((l, r))
        if prev := meta.get("overlap"):
            l, r = prev["span"]
            assert prev["text"] == md[l:r] and r == a and l >= chunks[i - 1].span["start"]
            assert chunks[i - 1].metadata["split"]["level"] == "token"
            assert prev["tokens"] == len(rt.tokenizer().encode(prev["text"]))
            assert meta["heading_sources"] == chunks[i - 1].metadata["heading_sources"]
            assert prev["cost"] == meta["projection_tokens"] - len(
                rt.tokenizer().encode(rt.project(c.text, dict(meta, overlap=None))[0])
            )
        if part := meta.get("split"):
            assert part["attempts"] >= 1 and part["parent"][0] <= a < b <= part["parent"][1]
    cursor = 0
    for a, b in sorted(spans):
        assert cursor <= a < b and not md[cursor:a].strip()
        cursor = b
    assert not md[cursor:].strip()
    return values


def test_accepted_d_golden():
    assert golden() == "aeb892af5c0411fc48fef42a1c4634c4a27fe479d5a4542b4661c5e208eb2ca2"


def test_all_prior_sources():
    count = 0
    for key, md, opts in corpus():
        count += 1
        before = D.chunk(md, cfg, **opts)
        after = E.chunk(md, **opts)
        assert signature(after) == signature(before), key
        check(md, after)
        if key in EXTRA and md == EXTRA[key]:
            for marker, path in PATHS.get(key, {}).items():
                rows = [c for c in after if marker in c.text]
                assert rows and all(c.metadata["heading_path"] == path.split("/") for c in rows)
            for left, right in SEPARATE.get(key, []):
                assert all(left not in c.text or right not in c.text for c in after)
        for c in after:
            for h in c.metadata["heading_sources"]:
                assert h["title"] in md[slice(*h["span"])]
    assert count == 143


@pytest.mark.parametrize("key", list(CASES_E))
def test_adversarial(key):
    md, kw = inputs_e(key)
    if key == "headers":
        with pytest.raises(BudgetExceeded, match="TABLE_CONTEXT"):
            E.chunk(md, **kw)
        return
    if key == "invalid":
        with pytest.raises(ValueError, match="invalid retrieval input"):
            E.chunk(md, **kw)
        return
    cs = E.chunk(md, **kw)
    values = check(md, cs)
    if key not in ("digits", "one_over", "ocr", "special", "term", "unicode", "chapters", "recheck", "title"):
        assert all("overlap" not in c.metadata for c in cs)
    if key == "exact":
        assert len(cs) == 1 and cs[0].metadata["projection_tokens"] == 1024
    if key in ("one_over", "recheck"):
        assert len(cs) > 1 and cs[0].metadata["split"]["cause"] == "projection_limit"
    if key in ("url", "image", "link", "html_image", "image_cell", "attributes"):
        assert len(cs) == 1 and cs[0].text == md and "example.invalid" not in values[0]
        if key not in ("link", "url"):
            assert "[系统图片@" in values[0]
    if key in ("code_line", "math", "unicode", "ocr", "term", "digits", "special"):
        assert len(cs) > 1
        for c in cs:
            assert safe(md, c.span["start"]) and safe(md, c.span["end"])
            assert c.metadata["split"]["incomplete"]
        assert cs[0].metadata["split"]["level"] == "token"
    if key in ("fence", "formula", "english", "phrase", "items", "references"):
        level = {
            "fence": "line",
            "formula": "line",
            "english": "sentence",
            "phrase": "phrase",
            "items": "item",
            "references": "item",
        }[key]
        assert all(c.metadata["split"]["level"] == level for c in cs[:-1])
    if key == "graphic":
        assert len(cs[0].metadata["figure_captions"][0]["images"]) == 2
        assert "[图注续片 1]" in values[1]
        assert sum(len(c.metadata.get("figure_refs", [])) for c in cs) == 45
    if key == "chart":
        assert cs[0].metadata["attached_spans"][0]["kind"] == "mineru"
        assert "3189" not in "".join(values)
    if key in ("vlm", "table_vlm"):
        parts = [c for c in cs if c.metadata.get("generated_by") == "vlm"]
        assert len(parts) > 1 and "9201" not in "".join(c.text for c in cs if c not in parts)
        assert "871" in "".join(values)
        source = cs[0].metadata["deferred_vlm"][0]
        assert "".join(c.text for c in parts) == md[source["start"] : source["end"]]
        assert all(c.metadata["vlm_source"] == source and "VLM · 待核验" in values[c.seq] for c in parts)
        item = row(parts[-1])
        owner = dict(row(cs[0]), build_id=item["build_id"])
        data = recover_figures(item, [owner])
        assert not data["evidence_text"] and data["derived_text"] == parts[-1].text
        assert data["figures"]["images"][0]["span"] == source["image_span"]
        if key == "table_vlm":
            assert source["logical_cell"]["column"] == 2
    if key == "row_groups":
        facts = signature(cs)["facts"]
        assert {f["cell"]["text"] for f in facts} == {str(x + i) for x in (18000, 19000) for i in range(90)}
        assert len(facts) == 180
        assert all(c.metadata["split"]["level"] == "row_group" for c in cs[:-1])
    if key == "cell":
        assert all(all(s in v for s in ("成本", "万元", "审计报告", "2025年")) for v in values)
        (amount,) = signature(cs)["facts"]
        assert amount["cell"]["text"] == "3281.29" and amount["unit"]["value"] == "万元"


@pytest.mark.parametrize("o", [0, 32, 64, 95])
def test_deterministic_near_window(o):
    conf = dict(target_tokens=96, min_tokens=20, max_tokens=128, overlap_tokens=o)
    md = "中" * 820
    cs = E.chunk(md, conf)
    assert cs == E.chunk(md, conf) and len(cs) < 20
    check(md, cs, 128)
    assert any("overlap" in c.metadata for c in cs) == bool(o)
    assert all(c.metadata.get("overlap", {}).get("tokens", 0) <= o for c in cs)


def test_identity_and_final_gate():
    p = E.normalize_config()
    snap = dict(implementation_rev=BUDGET_REV, strategy_revision=E.strategy_rev, params=p)
    assert execution_params(reg.info("cdp_native", BUDGET_REV), snap) == p
    assert bundle.quality_selection(bundle.BUDGET_RULES, {"cdp_native": snap})
    assert reg.get("cdp_native").implementation_rev == "s7.58k.2"
    assert {s.strategy_id for s in reg.list_strategies()} == {"cdp_native", "recursive", "token_window"}
    for invalid in [
        dict(min_tokens=-1),
        dict(target_tokens=True),
        dict(max_tokens=150),
        dict(overlap_tokens=512),
        dict(tokenizer="other"),
        dict(merge_tokens=0),
    ]:
        with pytest.raises(StrategyConfigError):
            E.normalize_config(invalid)
    md, kw = inputs_e("table_vlm")
    cs = E.chunk(md, p, **kw)
    source = MarkdownInput(uuid4(), uuid4(), md, hashlib.sha256(md.encode()).digest())
    assert output_manifest(BuildIdentity(source, E.strategy_id, E.strategy_rev, p, BUDGET_REV), cs)
    with pytest.raises(ValueError):
        rt.inputs(cs, rt.FIGURE)
    cs[0].metadata["max_tokens"] = 1
    with pytest.raises(BudgetExceeded, match="PROJECTION_LIMIT"):
        rt.inputs(cs, rt.BUDGET)


def test_minimum_window_and_combining_sequence():
    conf = dict(min_tokens=10, target_tokens=32, max_tokens=32, overlap_tokens=31)
    for md in ("# " + "甲" * 90 + "\n\n" + "乙" * 500, "🇭🇰" * 500, "👨‍👩‍👧‍👦" * 80):
        cs = E.chunk(md, conf)
        check(md, cs, 32)
        assert all(safe(md, c.span["end"]) for c in cs)
        if md.startswith("#"):
            assert cs[-1].metadata["heading_path"] == ["甲" * 90]
    with pytest.raises(BudgetExceeded, match="INDIVISIBLE_SOURCE"):
        E.chunk("x" + "\u0301" * 100, conf)


def test_protected_overlap_and_generated_pages():
    for hint in ("母公司", "合并", "2025年", "本期", "第一条"):
        cs = E.chunk(hint + "甲" * 1200 + "上期" + "乙" * 1100)
        assert not any(c.metadata.get("overlap") for c in cs)
    md, opts = inputs_e("vlm")
    base_end = opts["manifest"]["base_end"]
    report = dict(
        source="content_list",
        version="test",
        warnings=[],
        blocks=[
            dict(
                id="sample",
                type="image",
                page=3,
                start=0,
                end=base_end,
                raw_start=10,
                raw_end=10 + base_end,
                before=0,
                bbox=[0, 0, 800, 800],
            )
        ],
    )
    cs = bundle.annotate(E.chunk(md, mineru_layout=report, **opts), report, md, appendix=True)
    last = cs[-1]
    assert last.metadata["pages"] == [3] and last.metadata["image_raw_block_spans"] == [[10, 10 + base_end]]
    assert last.metadata["normalized_span"][0] > base_end and "raw_block_spans" not in last.metadata


def test_lexical_window_projection_mock():
    import asyncio
    from unittest.mock import MagicMock, AsyncMock
    from types import SimpleNamespace
    from app.services import lexical_index

    (c,) = E.chunk("如果![](x.png)则分红。")
    obj = row(c)
    doc = uuid4()
    build = obj["build_id"]
    db, page, missing, selected = [MagicMock() for _ in range(4)]
    page.mappings.return_value.all.return_value = [obj]
    missing.one_or_none.return_value = None
    db.execute = AsyncMock(side_effect=[None, missing, page, None, None])

    async def scalar(statement, args):
        return args.get("id", 1)

    db.scalar = scalar
    pid = asyncio.run(lexical_index.publish(db, doc, build, projection=rt.BUDGET))
    (term,) = db.execute.await_args_list[4].args[1]
    assert term["value"] == rt.rerank(obj, None) == rt.inputs([c], rt.BUDGET)[0]
    obj["input_sha"] = term["fingerprint"]
    selected.all.return_value = [SimpleNamespace(build_id=build, doc_id=doc, projection_id=pid)]
    db.execute = AsyncMock(side_effect=[selected, page])
    assert asyncio.run(lexical_index.search(db, {build: doc}, "分红", 1)) == [obj]
    sql, params = db.execute.await_args_list[0].args
    assert "p.chunk_count=b.count" in str(sql) and params["budget_rev"] == E.strategy_rev
    assert db.execute.await_args_list[1].args[1]["budget"] == rt.BUDGET
