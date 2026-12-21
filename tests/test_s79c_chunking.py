"""Offline evidence, dimensional correctness and compatibility contracts for Native C."""
import hashlib
import json
from types import SimpleNamespace as NS
from uuid import uuid4

import pytest

from app.services import retrieval_text as rt, structure_bundle as bundle, embedding_real_contract as provider
from app.services.chunking.captions import enhance
from app.services.chunking.configuration import execution_params
from app.services.chunking.contracts import SECTION_REV, TABLE_REV
from app.services.chunking.registry import build_default_registry
from app.services.chunking.tables import recover_table
from app.services.chunking.table_semantics import table_facts
from app.services.projection_budget import BudgetExceeded
from tests.fixtures.s79_markdown import F
from tests.fixtures.s79b_markdown import EXTRA
from tests.fixtures.s79c_markdown import (
    CASES,
    LINKS,
    NEGATIVE,
    layout_for,
    ORIGINAL,
    SECTION,
    COMPLEX,
    tr,
    table,
)
from tests.test_s79_chunking import row

REG = build_default_registry()
B = REG.get("cdp_native", SECTION_REV)
C = REG.get("cdp_native", TABLE_REV)
CONFIG = {"merge_tokens": 80}


def chunks(key):
    return C.chunk(CASES[key], CONFIG, mineru_layout=layout_for(key))


def tables(rows):
    return [c.metadata["table_context"] for c in rows if c.metadata.get("table_context")]


def facts(rows):
    return [f for t in tables(rows) for f in table_facts(t)]


def value(f, key):
    return f[key] and f[key]["value"]


def test_accepted_b_unchanged():
    h = hashlib.sha256()
    for name, doc in (F | EXTRA).items():
        for c in B.chunk(doc, CONFIG):
            h.update(
                json.dumps(
                    [name, c.seq, c.text, c.sha.hex(), c.span, c.metadata, rt.project(c.text, c.metadata)],
                    sort_keys=True,
                ).encode()
            )
    assert h.hexdigest() == "dbaee60202111db185ea52587163c518cdd5dbf154923b6cc76365a448a7c12f"


@pytest.mark.parametrize(
    "corpus,expected", [(F, ORIGINAL), (EXTRA, SECTION), (CASES, COMPLEX)], ids=["A", "B", "C"]
)
def test_all_sources_and_annotated_facts(corpus, expected):
    for key, source in corpus.items():
        rows = C.chunk(source, CONFIG, mineru_layout=layout_for(key) if corpus is CASES else None)
        texts = rt.inputs(rows, rt.TABLE)
        cursor = 0
        for i, (c, v) in enumerate(zip(rows, texts, strict=True)):
            a, b = c.metadata["source_span"]
            assert c.seq == i and cursor <= a < b and not source[cursor:a].strip(), key
            assert c.text == source[a:b] and len(c.text) <= 1600
            assert c.span["start_line"] == 1 + source.count("\n", 0, a)
            assert c.span["end_line"] == 1 + source.count("\n", 0, b - 1)
            assert c.metadata["projection_tokens"] == len(rt.tokenizer().encode(v))
            assert c.sha == hashlib.sha256(c.text.encode()).digest()
            cursor = b
        assert not source[cursor:].strip()
        observed = facts(rows)
        for name, literal, r, col, labels, path, period, currency, unit in expected:
            if name != key:
                continue
            (f,) = [f for f in observed if f["cell"]["text"] == literal]
            assert f["cell"]["logical"] == [r, col]
            assert [x["text"] for x in f["row_titles"]] == labels.split("/")
            assert [x["text"] for x in f["column_path"]] == path.split("/")
            assert [value(f, k) for k in ("period", "currency", "unit")] == [period, currency, unit]
            for x in [f["cell"], *f["row_titles"], *f["column_path"], *f["notes"], *f["sources"]]:
                assert x["text"] in source[slice(*x["span"])]
            for field in ("period", "currency", "unit", "report_scope", "report_period"):
                if value(f, field):
                    assert value(f, field) in source[slice(*f[field]["span"])]
            assert any(
                literal in text and all(token in text for token in labels.split("/") + path.split("/"))
                for text in texts
            )


@pytest.mark.parametrize("key", [*LINKS, *NEGATIVE])
def test_positive_and_negative_continuations(key):
    ts = tables(chunks(key))
    assert len(ts) == (3 if key == "chain" else 2)
    assert not ts[0]["grid"]["continuation"]
    links = [t["grid"]["continuation"] for t in ts[1:]]
    assert sum(bool(x) for x in links) == LINKS.get(key, 0)
    for i, link in enumerate(links):
        if link:
            assert link["continuation_of"] == ts[i]["span"] and link["root"] == ts[0]["span"]
            assert len(link["evidence"]) >= 2
            assert ts[i + 1]["grid"]["headers"] == ts[i]["grid"]["headers"] or ts[i + 1]["grid"]["depth"]
        else:
            assert ts[i + 1]["grid"]["diagnostics"]
            assert not any("inherited_from" in f for f in ts[i + 1]["fields"])


def test_unknown_54321_and_confirmed_counterpart():
    c = next(c for c in C.chunk(F["finance"], CONFIG) if "54321" in c.text)
    f = next(f for f in facts([c]) if f["cell"]["text"] == "(54321)")
    assert not f["period"] and not f["unit"] and not f["currency"] and not f["column_path"]
    assert "万元" not in rt.project(c.text, c.metadata)[0]
    assert "包含备件" in f["notes"][0]["text"] and "审计报告" in f["sources"][0]["text"]
    t = tables(chunks("numbered"))[-1]
    f = next(table_facts(t))
    assert value(f, "unit") == "万元" and value(f, "period") == "2025" and f["notes"]
    assert value(f, "report_period") == "2025年度"
    assert next(table_facts(tables(chunks("source"))[-1]))["sources"][0]["inherited_from"]
    report = layout_for("layout")
    report["warnings"] = ["partial_alignment"]
    assert not tables(C.chunk(CASES["layout"], mineru_layout=report))[-1]["grid"]["continuation"]


def test_scope_and_unit_conflicts_and_rate_precision():
    first, second = tables(chunks("scope"))
    assert {value(f, "report_scope") for f in table_facts(first)} == {"合并"}
    assert {value(f, "report_scope") for f in table_facts(second)} == {"母公司"}
    assert all(value(f, "report_period") == "2025年第二季度" for f in facts(chunks("quarter")))
    assert all(f["currency"] is None for f in facts(chunks("mixed")) if value(f, "unit") in ("%", "百分点"))
    data = table(tr("项目", "本期（万元）", header=True), tr("收入（千元）", "31.5"))
    (f,) = facts(C.chunk(data))
    assert f["unit"]["value"] is None and len(f["unit"]["conflict"]) == 2
    missing = facts(chunks("empty"))
    assert [f["cell"]["text"] for f in missing] == ["", "—", "0", "(待查)"]
    assert [f["missing"] for f in missing] == [True, True, False, False]


def test_single_origin_per_merged_value_and_repeated_header():
    (value,) = facts(chunks("merged_value"))
    assert value["cell"]["width"] == 2 and not value["column_path"] and value["period"] is None
    assert [f["cell"]["text"] for f in facts(chunks("repeated_in_table"))] == [
        "11021",
        "11022",
        "11023",
        "11024",
    ]
    rows = chunks("groups")
    assert len(rows) > 1
    for t in tables(rows):
        indices = {x["logical"][0] for x in t["grid"]["cells"] if not x["header"]}
        assert all((i - 1 if not i % 2 else i + 1) in indices for i in indices)
    assert len([f for f in facts(rows) if f["cell"]["text"].startswith("880")]) == 25
    assert all("合并 / 2025年" in text for text in rt.inputs(rows, rt.TABLE))


def test_paragraph_fragments_and_malformed_fallback():
    assert "文字 换行 合同 & 原文" in rt.inputs(chunks("paragraph"), rt.TABLE)[0]
    assert "表3 销售额（港币千元）" in rt.inputs(chunks("caption"), rt.TABLE)[0]
    assert not any("<td" in v or "<tr" in v or "<table" in v for v in rt.inputs(chunks("band"), rt.TABLE))
    assert rt.inputs(chunks("band"), rt.TABLE)[0].count("合并资产负债表") == 1
    assert [f["cell"]["text"] for f in facts(chunks("long"))] == ["45123", "已复核", "45124"]
    assert all("试验" in x for x in rt.inputs(chunks("long"), rt.TABLE))
    assert len(facts(chunks("wide"))) == 3
    assert not any(c["fragment"] for t in tables(chunks("wide")) for c in t["grid"]["cells"])
    assert all(not any(t["grid"]["headers"]) for t in tables(chunks("plain")))
    for key in ("broken", "uneven", "nested"):
        (t,) = tables(chunks(key))
        assert t["grid"]["diagnostics"] and not t["grid"]["cells"] and not t["header"]
    assert any("forced_char_cut" in t["grid"]["diagnostics"] for t in tables(C.chunk(F["cell"])))


def test_image_and_description_are_separate_evidence():
    source = CASES["images"]
    md, manifest = enhance(
        source, {"a.png": "外观相似 9999", "b.png": "同款 8822", "c.png": "同款", "d.png": "含税 9988"}
    )
    (c,) = C.chunk(md, CONFIG, manifest=manifest)
    data = recover_table(row(c))
    assert data["evidence_text"] == source
    assert "9999" in data["retrieval_text"] and "9999" not in str(data["facts"])
    assert "example.invalid" not in data["retrieval_text"]
    assert [f["cell"]["text"] for f in data["facts"] if "87" in f["cell"]["text"]] == [
        "871",
        "872",
        "873",
        "含税 874",
    ]
    links = data["images"]
    assert len(links) == len(data["attachments"]) == 4
    assert links[0]["logical_cell"] == dict(row=2, column=2, rowspan=2, colspan=1)
    assert [r["titles"][0]["text"] for r in links[0]["related_rows"]] == ["甲型", "乙型"]
    assert links[1]["cell_span"] == links[2]["cell_span"] and links[1]["image_span"] != links[2]["image_span"]
    assert links[3]["logical_cell"]["column"] == 3
    assert links[0]["column_paths"][0][0]["text"] == "图片"
    assert all(
        item["image_span"] == link["image_span"]
        for item, link in zip(data["attachments"], links, strict=True)
    )
    assert chunks("pipe_image")[0].metadata["image_links"][0]["logical_cell"]["column"] == 2


def test_budget_and_frozen_identity():
    params = C.normalize_config(CONFIG)
    frozen = dict(strategy_revision=C.strategy_rev, implementation_rev=TABLE_REV, params=params)
    assert bundle.quality_selection(bundle.TABLE_RULES, {"cdp_native": frozen})
    assert execution_params(REG.info("cdp_native", TABLE_REV), frozen) == params
    assert REG.get("cdp_native").implementation_rev == "s7.58k.2"
    with pytest.raises(ValueError):
        bundle.quality_selection(bundle.SECTION_RULES, {"cdp_native": frozen})
    (c,) = chunks("band")
    obj = row(c)
    build = NS(build_id=obj["build_id"], doc_id=uuid4(), count=1, artifact_sha=b"a" * 32)
    snap = {
        "compute": provider.computation(
            build, [NS(**obj, metadata_json=obj["metadata"])], provider.Space(64), rt.TABLE
        )
    }
    assert rt.version_of(snap) == rt.TABLE and not rt.current(snap)
    assert (
        rt.inputs([c], rt.TABLE)[0]
        == rt.rerank(obj, NS(snapshot=snap))
        == recover_table(obj, snap)["retrieval_text"]
    )
    for version in (rt.LEGACY, rt.VERSION, rt.QUALITY, rt.SECTION):
        with pytest.raises(ValueError):
            rt.inputs([c], version)
    assert not rt.knowledge_candidate(C.chunk(F["toc"])[0].metadata)
    md, manifest = enhance(CASES["pipe_image"], {"e.png": "超" * 11000})
    rows = C.chunk(md, CONFIG, manifest=manifest)
    assert rows[0].metadata["retained_reason"] == "budget" and rows[0].text == CASES["pipe_image"]
    with pytest.raises(BudgetExceeded, match="TRANSPORT_BYTE_LIMIT"):
        rt.inputs(rows, rt.TABLE)


def test_note_column_is_not_money():
    source = (
        "人民币 单位：万元\n\n"
        + table(tr("项目", "附注", "2025", header=True), tr("存货", "7", "378.00"), tr("商誉", "8", "550.00"))
        + "\n\n注[7]：包含备件。\n\n注[8]：减值。"
    )
    first, second = facts(C.chunk(source))
    assert first["references"][0]["text"] == "7" and [n["text"] for n in first["notes"]] == ["注[7]：包含备件。"]
    assert second["references"][0]["text"] == "8" and [n["text"] for n in second["notes"]] == ["注[8]：减值。"]
    assert value(first, "unit") == "万元" and value(second, "period") == "2025"


def test_inherited_sections_captions_and_details(monkeypatch):
    from tests import test_s79_chunking as a
    from tests import test_s79b_chunking as b

    monkeypatch.setattr(a, "NEW", C)
    a.test_871_and_special_caption()
    a.test_inline_caption_does_not_consume_source("则分红。")
    a.test_verified_chart_attachment_never_promoted_by_summary_alone()
    a.test_html_physical_cells_and_conservative_unknown()
    a.test_same_metric_different_owners()
    monkeypatch.setattr(b, "B", C)
    b.test_negative_controls_and_conservative_fallback()
    b.test_layout_priority_page_provenance_and_alignment()
    b.test_directory_does_not_leak_back_through_table_fields()
    for key, doc in (F | EXTRA).items():
        original = B.chunk(doc, CONFIG)
        current = C.chunk(doc, CONFIG)
        if not tables(original):
            assert [
                (c.text, c.span, c.metadata["heading_path"], rt.knowledge_candidate(c.metadata))
                for c in current
            ] == [
                (c.text, c.span, c.metadata["heading_path"], rt.knowledge_candidate(c.metadata))
                for c in original
            ]


def test_lexical_projection_and_count_guard():
    import asyncio
    from unittest.mock import MagicMock, AsyncMock
    from app.services import lexical_index

    (c,) = chunks("band")
    obj = row(c)
    doc = uuid4()
    build = obj["build_id"]
    db = MagicMock()
    page = MagicMock()
    page.mappings.return_value.all.return_value = [obj]
    missing = MagicMock()
    missing.one_or_none.return_value = None
    db.execute = AsyncMock(side_effect=[None, missing, page, None, None])

    async def scalar(statement, args):
        return args.get("id", 1)

    db.scalar = scalar
    pid = asyncio.run(lexical_index.publish(db, doc, build, projection=rt.TABLE))
    (term,) = db.execute.await_args_list[4].args[1]
    assert term["value"] == rt.inputs([c], rt.TABLE)[0] == rt.rerank(obj, None)
    obj["input_sha"] = term["fingerprint"]
    selected = MagicMock()
    selected.all.return_value = [NS(build_id=build, doc_id=doc, projection_id=pid)]
    db.execute = AsyncMock(side_effect=[selected, page])
    assert asyncio.run(lexical_index.search(db, {build: doc}, "金额", 1)) == [obj]
    sql, params = db.execute.await_args_list[0].args
    assert "p.chunk_count=b.count" in str(sql) and params["table_rev"] == C.strategy_rev
    assert db.execute.await_args_list[1].args[1]["tables"] == rt.TABLE


def test_td_only_header_band_and_merged_measure():
    data = table(
        '<tr><td rowspan="2">项目</td><td colspan="2">合并</td></tr>', tr("2025", "2024"), tr("库存", "120", "310")
    )
    f, g = facts(C.chunk(data))
    assert [h["text"] for h in f["column_path"]] == ["合并", "2025"]
    assert value(g, "period") == "2024"
    data = table(tr("项目", "本期", header=True), '<tr><td>甲</td><td rowspan="2">127.90</td></tr>', tr("乙"))
    (f,) = facts(C.chunk(data))
    assert f["cell"]["height"] == 2 and not f["row_titles"] and f["cell"]["text"] == "127.90"
    t = tables(C.chunk(table(tr("项目", "2025.20"), tr("收入", "15.30"))))[0]
    assert not t["grid"]["depth"]


def test_continuation_never_skips_intervening_report():
    from tests.fixtures.s79c_markdown import follow

    source = follow("母公司利润表\n\n表7（续）")
    t = tables(C.chunk(source))[-1]
    assert not t["grid"]["continuation"]
    assert not any("inherited_from" in f for f in t["fields"])
