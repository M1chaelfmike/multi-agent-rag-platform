"""Offline Native D regression. No process, model or external store is involved."""
import hashlib
import json
from types import SimpleNamespace as NS
from uuid import uuid4

import pytest

from app.services import embedding_real_contract as provider, retrieval_text as rt, structure_bundle as bundle
from app.services.chunking.captions import enhance
from app.services.chunking.configuration import execution_params
from app.services.chunking.contracts import FIGURE_REV, TABLE_REV
from app.services.chunking.figure_evidence import recover_figures
from app.services.chunking.registry import build_default_registry
from app.services.projection_budget import BudgetExceeded
from tests.fixtures.s79_markdown import F
from tests.fixtures.s79b_markdown import EXTRA
from tests.fixtures.s79c_markdown import CASES, layout_for
from tests.fixtures.s79d_markdown import (
    CASES_D,
    CAPTIONS,
    TARGETS,
    OLD_CAPTIONS,
    OLD_IMAGES,
    IMAGE_COUNTS,
    LOGICAL,
    PAGES,
    inputs_for,
)
from tests.test_s79_chunking import row

REG = build_default_registry()
C = REG.get("cdp_native", TABLE_REV)
D = REG.get("cdp_native", FIGURE_REV)
CONFIG = {"merge_tokens": 80}


def output(name):
    md, kw = inputs_for(name)
    chunks = D.chunk(md, CONFIG, **kw)
    if kw["mineru_layout"]:
        chunks = bundle.annotate(chunks, kw["mineru_layout"], md, appendix=True)
    return chunks


def records(name):
    build = uuid4()
    return [dict(row(c), build_id=build) for c in output(name)]


def links(chunks):
    return [link for c in chunks for link in c.metadata.get("image_links", [])]


def check_document(md, chunks, expected, count, logical):
    values = rt.inputs(chunks, rt.FIGURE)
    images = links(chunks)
    offsets = [x["image_span"][0] for x in images]
    assert len(set(offsets)) == len(images) == count
    coords = [l["logical_cell"] for l in images if "logical_cell" in l]
    assert [(x["row"], x["column"]) for x in coords] == logical
    ranges = []
    captions = {}
    for seq, (c, value) in enumerate(zip(chunks, values, strict=True)):
        a, b = c.metadata["source_span"]
        assert (
            c.seq == seq
            and md[a:b] == c.text
            and b - a <= 1600
            and c.sha == hashlib.sha256(c.text.encode()).digest()
        )
        assert c.span["start_line"] == 1 + md.count("\n", 0, a)
        assert c.span["end_line"] == 1 + md.count("\n", 0, b - 1)
        assert c.metadata["projection_tokens"] == len(rt.tokenizer().encode(value))
        ranges.append((a, b))
        for cap in c.metadata.get("figure_captions", []):
            title = md[slice(*cap["span"])]
            assert a <= cap["span"][0] < b and title not in captions
            captions[title] = [offsets.index(p) + 1 for p in cap["images"]]
            for index in captions[title]:
                assert cap["span"][0] in images[index - 1]["captions"]
        for link in c.metadata.get("image_links", []):
            start, stop = link["image_span"]
            assert a <= start < b and md[start:stop].startswith(("![", "<img"))
            assert f"[系统图片@{start}]" in value
        for item in c.metadata.get("attached_spans", []):
            x, y = item["start"], item["end"]
            ranges.append((x, y))
            assert rt.digest(md[x:y]) == item["sha256"]
            matches = [link for link in c.metadata["image_links"] if link["image_span"] == item["image_span"]]
            assert len(matches) == 1 and matches[0]["image_id"] == item["image_id"]
    cursor = 0
    for x, y in sorted(ranges):
        assert cursor <= x < y and not md[cursor:x].strip()
        cursor = y
    assert not md[cursor:].strip()
    assert captions == expected


def test_c_golden_and_d_source_preservation():
    h = hashlib.sha256()
    for docs in [F, EXTRA, CASES]:
        for key, source in docs.items():
            layout = layout_for(key) if docs is CASES else None
            before = C.chunk(source, CONFIG, mineru_layout=layout)
            for c in before:
                h.update(
                    json.dumps(
                        [key, c.seq, c.text, c.sha.hex(), c.span, c.metadata, rt.project(c.text, c.metadata)],
                        sort_keys=True,
                    ).encode()
                )
            after = D.chunk(source, CONFIG, mineru_layout=layout)
            # A and C each have an independent fixture called chain.
            name = "financial_chain" if docs is CASES and key == "chain" else key
            check_document(
                source, after, OLD_CAPTIONS.get(name, {}), OLD_IMAGES.get(name, 0), LOGICAL.get(name, [])
            )
            assert [c.metadata["table_context"] for c in before if "table_context" in c.metadata] == [
                c.metadata["table_context"] for c in after if "table_context" in c.metadata
            ]
            assert [c.text for c in before if not rt.knowledge_candidate(c.metadata)] == [
                c.text for c in after if not rt.knowledge_candidate(c.metadata)
            ]
    assert h.hexdigest() == "387be6cc86464ad1fcbb5ca0f2cd6b7b9bf8ea7281cd434b211590bf340e8389"


@pytest.mark.parametrize("key", list(CASES_D))
def test_multimodal_corpus(key):
    md, kw = inputs_for(key)
    chunks = output(key)
    check_document(md, chunks, CAPTIONS.get(key, {}), IMAGE_COUNTS.get(key, 1), LOGICAL.get(key, []))
    refs = [e for c in chunks for e in c.metadata.get("figure_refs", []) if e["kind"] == "explicit"]
    assert [ref["target"] for ref in refs if "target" in ref] == [md.rindex(x) for x in TARGETS.get(key, [])]
    if key in ("ambiguous", "unresolved", "reference_verb"):
        assert len(refs) == 1 and "target" not in refs[0]
        if key == "ambiguous":
            assert refs[0]["candidates"] == [md.index("图1 结果甲"), md.index("图1 结果乙")]
    else:
        assert all("target" in r for r in refs)
    if kw["mineru_layout"]:
        for c in chunks:
            a, b = c.metadata["source_span"]
            blocks = [x for x in kw["mineru_layout"]["blocks"] if x["start"] < b and a < x["end"]]
            assert c.metadata["pages"] == sorted({x["page"] for x in blocks})
            assert c.metadata["raw_block_spans"] == [[x["raw_start"], x["raw_end"]] for x in blocks]
    if key in PAGES:
        assert all(link.get("page") for link in links(chunks))


def test_position_asset_and_attributes():
    (c,) = output("inline")
    assert c.text == "如果![](image.png)则分红。"
    assert rt.project(c.text, c.metadata)[0] == "如果[系统图片@2]则分红。"
    a, b = links(output("attributes"))
    assert a.get("asset_key", a["image_id"]) == b.get("asset_key", b["image_id"])
    assert a["image_span"] != b["image_span"]
    md = CASES_D["attributes"]
    assert md[slice(*a["title_span"])] == "开关标志" and md[slice(*b["alt_span"])] == "电源"
    text = "\n".join(rt.inputs(output("attributes"), rt.FIGURE))
    assert "[alt 开关]" in text and "[title 主板]" in text and "image.png" not in text
    assert "do-not-copy" not in rt.inputs(output("url"), rt.FIGURE)[0]
    first, second = links(output("repeat_asset"))
    assert first["image_id"] == second["image_id"] and first["captions"] != second["captions"]


def test_groups_and_structural_explanations():
    group = records("panels_only")
    data = recover_figures(group[0], group)["figures"]
    assert len(data["images"]) == len(data["captions"]) == 3
    assert len({x["relation"]["group"] for x in data["captions"]}) == 1
    assert not any(
        "group" in cap for c in output("independent") for cap in c.metadata.get("figure_captions", [])
    )
    c = next(c for c in output("panel_alt") if c.metadata.get("figure_refs"))
    assert c.metadata["figure_refs"][0]["panel"] == CASES_D["panel_alt"].index("![(b)")
    cap = output("compound")[0].metadata["figure_captions"][0]
    assert cap["composite"] and "panels" not in cap and len(cap["images"]) == 1
    data = recover_figures(records("figcaption")[0])["figures"]
    assert [e["text"] for e in data["references"]] == ["Sales rose.", "Costs fell."]
    assert not any(c.metadata.get("figure_refs") for c in output("same_column"))
    assert [x["page"] for x in links(output("page_group"))] == [1, 2]


def test_limited_scope_recovery_and_reference_pages():
    rows = records("far")
    assert len(rows) > 4 and rows[0]["metadata"]["figure_refs"]
    single = recover_figures(rows[0])["figures"]
    assert single["missing_caption_ids"] and not single["images"]
    data = recover_figures(rows[0], rows + rows)["figures"]
    assert len(data["images"]) == 1 and data["captions"][0]["text"] == "图1 分布"
    assert len(data["references"]) == 3
    assert recover_figures(rows[0], rows, limit=1)["figures"]["limited"]
    for key in ("doc_id", "build_id", "markdown_id", "markdown_version_id"):
        with pytest.raises(ValueError, match="scope"):
            recover_figures(rows[0], [dict(rows[-1], **{key: uuid4()})])
    with pytest.raises(ValueError):
        recover_figures(rows[0], [dict(rows[-1], text="tampered")])
    pages = records("pages")
    result = recover_figures(pages[0], pages)["figures"]
    assert result["references"][0]["pages"] == [1] and result["images"][0]["pages"] == [2]
    assert "工艺图" not in pages[0]["text"] and "工艺图" not in rt.resolve(pages[0], None)[0]


def test_evidence_and_model_boundaries():
    (quote,) = output("quoted")
    text, warnings = rt.project(quote.text, quote.metadata)
    assert "来源未核验" in text and "unverified_quote" in warnings and "vlm_unverified" not in warnings
    assert not quote.metadata.get("attached_spans") and not quote.metadata.get("generated_by")
    assert "931" in "".join(rt.inputs(output("authored"), rt.FIGURE))
    chart = records("chart")
    result = recover_figures(chart[0], chart)
    assert {x["kind"] for x in result["attachments"]} == {"vlm", "mineru"}
    assert "931" not in result["context_text"] + result["retrieval_text"]
    assert "8888" in result["retrieval_text"] and "VLM · 待核验" in result["retrieval_text"]
    assert "8888" not in result["evidence_text"]
    assert result["figures"]["captions"][0]["text"] == "图7 业绩"
    generated = output("verified")
    assert "9988" not in "".join(c.text for c in generated)
    assert "42元" in "".join(c.text for c in generated)
    assert not any(c.metadata.get("figure_refs") for c in generated)
    chain = output("chain")
    assert [c.text for c in chain][::3] == ["若收入", "则分红。"]
    assert "55%" not in chain[1].text and "55%" in rt.inputs(chain, rt.FIGURE)[1]
    assert "42" in chain[2].text and "55%" not in rt.inputs(chain, rt.FIGURE)[2]


def test_table_reference_and_peer_ownership():
    items = records("table_ref")
    t = items[-1]
    data = recover_figures(t, items)
    ref = data["figures"]["local_refs"][0]
    assert ref["logical"] == [2, 5] and ref["target"] == CASES_D["table_ref"].index("图2 设置")
    assert len(data["images"]) == 2 and len(data["figures"]["images"]) == 1
    assert data["images"][0]["related_rows"][0]["titles"][0]["text"] == "甲型"
    assert "|871|" in data["retrieval_text"] and "901" in data["retrieval_text"]
    assert "901" not in str(data["facts"]) and "902" not in str(data["facts"])
    assert [x["titles"][0]["text"] for x in links(output("rowspan"))[0]["related_rows"]] == ["甲", "乙"]


def test_projection_budget_and_version_selection():
    params = D.normalize_config(CONFIG)
    snap = dict(strategy_revision=D.strategy_rev, implementation_rev=FIGURE_REV, params=params)
    assert bundle.quality_selection(bundle.FIGURE_RULES, {"cdp_native": snap})
    assert execution_params(REG.info("cdp_native", FIGURE_REV), snap) == params
    assert REG.get("cdp_native").implementation_rev == "s7.58k.2"
    with pytest.raises(ValueError):
        bundle.quality_selection(bundle.TABLE_RULES, {"cdp_native": snap})
    (c,) = output("inline")
    record = row(c)
    build = NS(build_id=record["build_id"], doc_id=uuid4(), count=1, artifact_sha=b"s" * 32)
    snapshot = {
        "compute": provider.computation(
            build, [NS(**record, metadata_json=c.metadata)], provider.Space(64), rt.FIGURE
        )
    }
    assert rt.version_of(snapshot) == rt.FIGURE and not rt.current(snapshot)
    assert (
        rt.rerank(record, NS(snapshot=snapshot))
        == rt.inputs([c], rt.FIGURE)[0]
        == recover_figures(record, snapshot=snapshot)["retrieval_text"]
    )
    for v in (rt.LEGACY, rt.VERSION, rt.QUALITY, rt.SECTION, rt.TABLE):
        with pytest.raises(ValueError):
            rt.inputs([c], v)
    md, manifest = enhance(CASES_D["verified"], {"a.png": "超" * 11000})
    for engine, version in [(C, rt.TABLE), (D, rt.FIGURE)]:
        cs = engine.chunk(md, CONFIG, manifest=manifest)
        assert cs[0].metadata["retained_reason"] == "budget"
        with pytest.raises(BudgetExceeded, match="TRANSPORT_BYTE_LIMIT"):
            rt.inputs(cs, version)


@pytest.mark.parametrize("page", [0, 1])
def test_normalized_column_or_page_keeps_discontinuous_raw_spans(page):
    from tests.test_phase58k_structure import repair, row as block
    from app.services.document_structure import normalize_markdown

    rows = [
        block("The results are based on", [50, 750, 430, 860]),
        block("![](a.png)\nFigure 1. Sales", [530, 80, 900, 200], page, "image"),
        block("the annual report.", [530, 230, 910, 290], page),
    ]
    raw = "\n\n".join(b["text"] for b in rows)
    assert normalize_markdown(raw, None)[0] == raw
    md, report = repair(rows)
    text, img = bundle.annotate(D.chunk(md, CONFIG, mineru_layout=report), report, md, appendix=True)
    assert text.text == "The results are based on the annual report."
    assert text.metadata["raw_block_spans"] == [[0, 24], [54, 72]]
    assert text.metadata["discontinuous"] and text.metadata["pages"] == ([1, 2] if page else [1])
    assert img.metadata["raw_block_spans"] == [[26, 52]]
    assert img.metadata["figure_captions"][0]["page"] == page + 1


def test_aligned_page_marker_only():
    source = "![](a.png)\n\n第2页\n\n图1 结果"
    _, kw = inputs_for("pages")
    report = kw["mineru_layout"]
    for block, part, kind in zip(report["blocks"], source.split("\n\n"), ["image", "page_number", "text"]):
        start = source.index(part)
        block.update(
            start=start, end=start + len(part), raw_start=start, raw_end=start + len(part), type=kind
        )
    assert links(D.chunk(source, CONFIG, **kw))[0]["captions"] == [source.index("图1")]
    report["warnings"] = ["unaligned"]
    assert "captions" not in links(D.chunk(source, CONFIG, **kw))[0]


def test_panel_conflicts_and_header_asset():
    for md in [
        "![Figure 3(a)](a.png)\n\nFig. 3(b) 统计",
        "![Figure 3(a)](a.png)\n![(a)](b.png)\n\nFigure 3. Comparison",
    ]:
        assert all("captions" not in link for link in links(D.chunk(md, CONFIG)))
    md = "|产品![](a.png)|销量|\n|---|---|\n|甲|5|"
    check_document(md, D.chunk(md, CONFIG), {}, 1, [(1, 1)])
    assert "|产品[系统图片@3]|销量|" in rt.inputs(D.chunk(md, CONFIG), rt.FIGURE)[0]


def test_nested_details_are_not_figure_authority():
    details = "<details><figcaption>Figure 99. Example</figcaption><p>Sample 900</p></details>"
    for original in ("", "<figcaption>Figure 1. Sales</figcaption>"):
        md = '<figure><img src="a.png">' + original + details + "</figure>\n\nSee Figure 99."
        chunks = D.chunk(md, CONFIG)
        assert "Sample 900" in "".join(rt.inputs(chunks, rt.FIGURE))
        refs = [ref for c in chunks for ref in c.metadata.get("figure_refs", [])]
        assert len(refs) == 1 and refs[0]["kind"] == "explicit" and "target" not in refs[0]
        caps = [cap["label"] for c in chunks for cap in c.metadata.get("figure_captions", [])]
        assert caps == (["1"] if original else [])


def test_lexical_d_identity_and_filter():
    import asyncio
    from unittest.mock import MagicMock, AsyncMock
    from app.services import lexical_index

    (obj,) = records("inline")
    doc = uuid4()
    build = obj["build_id"]
    db, page, missing, selected = [MagicMock() for _ in range(4)]
    page.mappings.return_value.all.return_value = [obj]
    missing.one_or_none.return_value = None
    db.execute = AsyncMock(side_effect=[None, missing, page, None, None])

    async def scalar(statement, args):
        return args.get("id", 1)

    db.scalar = scalar
    pid = asyncio.run(lexical_index.publish(db, doc, build, projection=rt.FIGURE))
    (term,) = db.execute.await_args_list[4].args[1]
    assert term["value"] == rt.rerank(obj, None) == "如果[系统图片@2]则分红。"
    obj["input_sha"] = term["fingerprint"]
    selected.all.return_value = [NS(build_id=build, doc_id=doc, projection_id=pid)]
    db.execute = AsyncMock(side_effect=[selected, page])
    assert asyncio.run(lexical_index.search(db, {build: doc}, "分红", 1)) == [obj]
    sql, params = db.execute.await_args_list[0].args
    assert "p.chunk_count=b.count" in str(sql) and params["figure_rev"] == D.strategy_rev
    assert db.execute.await_args_list[1].args[1]["figures"] == rt.FIGURE
