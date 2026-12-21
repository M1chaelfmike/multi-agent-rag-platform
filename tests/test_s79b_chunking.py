"""S7.9-B offline regressions. No model, service connection or persisted state."""
import asyncio
from contextlib import asynccontextmanager
import hashlib
import json
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from app.services import embedding_real_contract as provider, retrieval_text as rt, structure_bundle as bundle
from app.services.chunking.contracts import IMPLEMENTATION_REV, QUALITY_REV, SECTION_REV, StrategyConfigError
from app.services.chunking.registry import build_default_registry
from app.services.projection_budget import BudgetExceeded
from tests.fixtures.s79_markdown import F
from tests.fixtures.s79b_markdown import EXTRA, PATHS, POSITIVE, SEPARATE
from tests import test_s79_chunking as stage_a

REG = build_default_registry()
A = REG.get("cdp_native", QUALITY_REV)
B = REG.get("cdp_native", SECTION_REV)


def test_accepted_a_golden_output():
    h = hashlib.sha256()
    for name, doc in F.items():
        for c in A.chunk(doc):
            h.update(
                json.dumps(
                    [name, c.seq, c.text, c.sha.hex(), c.span, c.metadata, rt.project(c.text, c.metadata)],
                    sort_keys=True,
                ).encode()
            )
    assert h.hexdigest() == "10c466064d0618060952849250b169867546715feacfd0e927bca68d09f07198"


@pytest.mark.parametrize("target", [0, 40, 80, 120])
def test_section_corpus(target):
    assert not F.keys() & EXTRA.keys()
    for key, source in (F | EXTRA).items():
        rows = B.chunk(source, {"merge_tokens": target})
        values = rt.inputs(rows, rt.SECTION)
        cursor = 0
        start = source.index("## 目录") if key == "resume" else 0
        end = source.index(POSITIVE[key]) if key in POSITIVE else 0
        for seq, (c, value) in enumerate(zip(rows, values, strict=True)):
            meta = c.metadata
            a, b = meta["source_span"]
            assert c.seq == seq and cursor <= a < b and not source[cursor:a].strip(), key
            assert source[a:b] == c.text and b - a <= 1600
            assert c.span["start_line"] == source.count("\n", 0, a) + 1
            assert c.span["end_line"] == source.count("\n", 0, b - 1) + 1
            assert meta["projection_tokens"] == len(rt.tokenizer().encode(value))
            cursor = b
            if rt.knowledge_candidate(meta):
                assert b <= start or a >= end, key
            else:
                assert (
                    meta["structure_type"] == "toc"
                    and meta["toc_confidence"] == "high"
                    and not meta["heading_path"]
                )
                assert start <= a < b <= end, key
            for record in meta["heading_sources"]:
                l, r = record["span"]
                assert record["title"] in source[l:r]
                assert r <= start or l >= end
        assert not source[cursor:].strip()
        for marker, path in PATHS.get(key, {}).items():
            paths = [c.metadata["heading_path"] for c in rows if marker in c.text]
            assert paths and all(p == path.split("/") for p in paths), (key, marker, paths)
        for left, right in SEPARATE.get(key, []):
            assert left in source and right in source
            assert not any(left in c.text and right in c.text for c in rows), (key, left, right)
        if key in ("md", "html"):
            table = [v for c, v in zip(rows, values) if c.metadata.get("table_context")]
            assert len(table) > 1 and all("万元" in v and "2025" in v for v in table)
        if key == "finance":
            for amount, unit in (
                ("10000", "人民币 单位：万元"),
                ("10051", "人民币 单位：万元"),
                ("6881", "美元 单位：百万元"),
                ("990012", "人民币 元"),
            ):
                assert unit in next(v for v in values if amount in v)
            assert "万元" not in next(v for v in values if "54321" in v)
        if key == "finance_extra":
            assert len(values) == 2
            assert all(x in values[0] and x not in values[1] for x in ("8902", "人民币", "来源：年报", "2025"))
            assert all(x in values[1] and x not in values[0] for x in ("9306", "美元", "来源：审计", "2024"))


def test_config_identity_projection_and_manifest():
    from app.services.chunk_build_validation import output_manifest
    from app.services.chunking.configuration import execution_params, defaults
    from app.services.chunking.build_identity import BuildIdentity
    from app.services.chunking.markdown_input import MarkdownInput

    assert REG.get("cdp_native").implementation_rev == IMPLEMENTATION_REV == "s7.58k.2"
    assert "merge_tokens" not in defaults().strategies["cdp_native"].params
    doc = EXTRA["plaintext"]
    src = MarkdownInput(uuid4(), uuid4(), doc, hashlib.sha256(doc.encode()).digest())
    specs = []
    for t in (0, 40, 80, 120):
        params = B.normalize_config({"merge_tokens": t})
        frozen = dict(strategy_revision=B.strategy_rev, implementation_rev=SECTION_REV, params=params)
        assert execution_params(REG.info("cdp_native", SECTION_REV), frozen) == params
        assert bundle.quality_selection(bundle.SECTION_RULES, {"cdp_native": frozen})
        for rules in (None, bundle.RULES, bundle.QUALITY_RULES):
            with pytest.raises(ValueError):
                bundle.quality_selection(rules, {"cdp_native": frozen})
        identity = BuildIdentity(src, B.strategy_id, B.strategy_rev, params, SECTION_REV)
        assert identity.spec not in specs
        specs.append(identity.spec)
        rows = B.chunk(doc, params)
        assert output_manifest(identity, rows)
    for bad in ({"merge_tokens": True}, {"merge_tokens": 41}, {"merge_tokenizer": "unverified"}):
        with pytest.raises(StrategyConfigError):
            B.normalize_config(bad)
    for v in (rt.QUALITY, rt.VERSION, rt.LEGACY):
        with pytest.raises(ValueError):
            rt.inputs(rows, v)
    with pytest.raises(ValueError):
        rt.inputs(A.chunk(doc), rt.SECTION)
    build = NS(build_id=uuid4(), doc_id=uuid4(), count=len(rows), artifact_sha=b"s" * 32)
    records = [dict(stage_a.row(c), build_id=build.build_id) for c in rows]
    objects = [NS(**r, metadata_json=r["metadata"]) for r in records]
    snapshot = {"compute": provider.computation(build, objects, provider.Space(64), rt.SECTION)}
    assert rt.version_of(snapshot) == rt.SECTION and not rt.current(snapshot)
    assert len(snapshot["compute"]["source"]["ordered_chunk_identity"]) == len(rows)
    assert [rt.resolve(r, snapshot)[0] for r in records] == rt.inputs(rows, rt.SECTION)
    with pytest.raises(ValueError):
        provider.computation(build, objects[1:], provider.Space(64), rt.SECTION)


def test_layout_priority_page_provenance_and_alignment():
    source = "目录\n甲 1\n乙 2\n\n实际标题\n\n说明。"
    blocks = []
    for i, t in enumerate(["目录", "甲 1", "乙 2", "实际标题", "说明。"]):
        a = source.index(t)
        blocks.append(
            dict(
                type="title" if i == 3 else "text",
                start=a,
                end=a + len(t),
                page=i // 2 + 1,
                id=str(i),
                bbox=[1, 2, 3, 4],
                before=i,
                raw_start=a,
                raw_end=a + len(t),
            )
        )
    report = dict(source="content_list", version="test", warnings=[], blocks=blocks)
    rows = B.chunk(source, mineru_layout=report)
    nav, body = bundle.annotate(rows, report, source, appendix=True)
    assert nav.metadata["pages"] == [1, 2] and nav.metadata["block_ids"] == ["0", "1", "2"]
    assert body.metadata["heading_path"] == ["实际标题"]
    assert body.metadata["heading_sources"][0]["origin"] == "layout"
    assert not B.chunk(source, mineru_layout=dict(report, warnings=["alignment"]))[-1].metadata[
        "heading_path"
    ]
    assert B.chunk(EXTRA["cn"])[0].metadata["heading_sources"][-1]["origin"] == "inferred"
    assert B.chunk(EXTRA["empty"])[0].metadata["heading_sources"][0]["origin"] == "markdown"


def test_negative_controls_and_conservative_fallback():
    for key in ("numbered", "steps", "amounts", "products", "links"):
        (row,) = B.chunk(EXTRA[key])
        assert row.metadata["heading_path"] == [EXTRA[key].splitlines()[0].removeprefix("# ")]
    for source in (EXTRA["weak"], "电压 ... 220\n重量 ... 350\n功率 ... 450"):
        rows = B.chunk(source)
        assert rows[0].metadata["toc_confidence"] == "candidate"
        assert all(rt.knowledge_candidate(c.metadata) for c in rows)
    assert rt.knowledge_candidate({"implementation_rev": QUALITY_REV, "retrieval_purpose": "navigation"})
    for c in B.chunk(EXTRA["protected"]):
        assert c.metadata["heading_path"] == ["原章"]


def test_budgeted_prefix_merges_and_reasons():
    c = B.chunk(F["longtitle"])[-1]
    prefix, warnings = rt.project(c.text, c.metadata)
    assert len(prefix.splitlines()[0]) == 96 and "heading_prefix_compacted" in warnings
    assert c.metadata["heading_path"][0] in rt.project(c.text, c.metadata, context="C")[0]
    for key, threshold in (("tails", 40), ("medium", 80), ("large", 120)):
        before = B.chunk(EXTRA[key], {"merge_tokens": threshold - 40})
        after = B.chunk(EXTRA[key], {"merge_tokens": threshold})
        assert len(before) == len(after) == 2
        assert before[-1].metadata["projection_tokens"] < threshold
        assert all(
            c.metadata["merge_decision"] == "balance_tail" and c.metadata["projection_tokens"] >= threshold
            for c in after
        )
    cfg = {"merge_tokens": 80}
    assert len(B.chunk(F["pre"])) == 3
    merged, body = B.chunk(F["pre"], cfg)
    assert merged.metadata["merge_decision"] == "caption_image" and body.text == "说明一。\n\n说明二。"
    assert len(B.chunk(F["multi"], cfg)) == 3
    assert B.chunk(F["law"], cfg)[1].metadata["retained_reason"] == "article"
    for key in ("md", "html"):
        assert any(c.metadata.get("merge_decision") == "table_fields" for c in B.chunk(F[key], cfg))
    source = "图1 " + "字" * 10920 + "\n\n![图中年度收入趋势](a.png)"
    rows = B.chunk(source, dict(cfg, max_chars=15500))
    assert len(rows) == 2 and all("merge_decision" not in c.metadata for c in rows)
    assert rows[-1].metadata["retained_reason"] == "budget"
    enhanced, manifest = stage_a.enhance(stage_a.IMG, {"image.png": "汉" * 11000})
    chunks = B.chunk(enhanced, cfg, manifest=manifest)
    with pytest.raises(BudgetExceeded):
        rt.inputs(chunks, rt.SECTION)


def test_inherited_evidence_contracts(monkeypatch):
    monkeypatch.setattr(stage_a, "NEW", B)
    stage_a.test_871_and_special_caption()
    stage_a.test_inline_caption_does_not_consume_source("则分红。")
    stage_a.test_verified_chart_attachment_never_promoted_by_summary_alone()
    stage_a.test_html_physical_cells_and_conservative_unknown()
    stage_a.test_same_metric_different_owners()
    for post in [False, True]:
        stage_a.test_small_table_boundaries("合并资产负债表", post)


def test_lexical_and_dense_navigation_filter_without_services(monkeypatch):
    from app.services import lexical_index, retrieval_execution as execution

    doc, build = uuid4(), uuid4()
    nav, body, *_ = B.chunk(EXTRA["plaintext"])
    rows = [dict(stage_a.row(c), build_id=build) for c in [nav, body]]
    db = MagicMock()
    selected, page = MagicMock(), MagicMock()
    selected.all.return_value = [NS(doc_id=doc, build_id=build, projection_id=uuid4())]
    page.mappings.return_value.all.return_value = [
        dict(rows[1], input_sha=hashlib.sha256(stage_a.value(body).encode()).digest())
    ]
    db.execute = AsyncMock(side_effect=[selected, page])
    assert len(asyncio.run(lexical_index.search(db, {build: doc}, "正文", 1))) == 1
    assert db.execute.await_args_list[0].args[1]["section_rev"] == B.strategy_rev
    statement, params = db.execute.await_args_list[1].args
    assert params["section"] == rt.SECTION
    assert str(statement).index("retrieval_purpose") < str(statement).index("LIMIT :limit")

    @asynccontextmanager
    async def transaction():
        yield

    page.mappings.return_value.all.return_value = rows
    db.execute = AsyncMock(return_value=page)
    service = NS(
        api=NS(transaction=transaction), db=db, adapter=MagicMock(), transport=None, reranker_transport=None
    )
    service.adapter.filtered_search.return_value = [
        dict(distance=1.0, metadata=dict(chunk_id=str(r["chunk_id"]), seq=r["seq"], chunk_sha=r["sha"].hex()))
        for r in rows
    ]
    resource = NS(
        scope=NS(chunk_count=2),
        document=NS(document_id=uuid4(), processing_doc_id=doc),
        build=NS(build_id=build),
        artifact=NS(embedding_id=uuid4(), snapshot=None),
        source_kbs=[],
    )
    monkeypatch.setattr(execution, "build_filter_plan", lambda *args: None)
    runner = execution.RetrievalExecution(service, None, None, single=True)
    hits, _ = asyncio.run(runner._search_round([resource], (0.1,), 2))
    assert runner.navigation_filtered and [h.chunk_id for h in hits] == [rows[1]["chunk_id"]]


def test_directory_does_not_leak_back_through_table_fields():
    source = "List of Tables\n\nTable 1 Sales 3\nTable 2 Costs 4\n\n|项目|金额|\n|---|---|\n|收入|42|"
    nav, table = B.chunk(source, {"merge_tokens": 120})
    assert nav.metadata["retrieval_purpose"] == "navigation"
    assert "Table 2" not in stage_a.value(table)
    assert not table.metadata["table_context"]["fields"]


def test_cross_references_and_nonconsecutive_numbers_stay_in_prose():
    source = "# 规范\n\n第八条规定了金额。\n\n1 设备\n说明。\n\n9 技术\n说明。\n\n参考文献\n\n1 作者\n出版。\n\n2 作者\n出版。"
    body, refs = B.chunk(source)
    assert body.metadata["heading_path"] == ["规范"]
    assert refs.metadata["heading_path"] == ["参考文献"]
