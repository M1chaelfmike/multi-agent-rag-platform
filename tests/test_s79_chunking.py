"""S7.9-A offline regression. No fixture invokes a parser, a provider or storage."""
from copy import deepcopy
from hashlib import sha256
from types import SimpleNamespace as NS
from uuid import uuid4

import pytest

from app.services import embedding_real_contract as provider, retrieval_text as rt, structure_bundle as bundle
from app.services.chunking.captions import enhance, managed_refs, prompt_source
from app.services.chunking.contracts import IMPLEMENTATION_REV, QUALITY_REV, StrategyConfigError
from app.services.chunking.build_identity import BuildIdentity, build_request_signature
from app.services.chunking.markdown_input import MarkdownInput
from app.services.chunking.registry import build_default_registry
from app.services.projection_budget import BudgetExceeded, Limits

REGISTRY = build_default_registry()
OLD = REGISTRY.get("cdp_native")
NEW = REGISTRY.get("cdp_native", QUALITY_REV)
IMG = "![](image.png)"
HTML = "<table><tr><td>收入</td><td>42</td></tr></table>"
MD = "|图|值|\n|---|---|\n|![](image.png)|871|"
DETAILS = "<details><summary>bar</summary>Q3=931</details>"


def row(c):
    return dict(
        chunk_id=uuid4(),
        build_id=uuid4(),
        seq=c.seq,
        text=c.text,
        sha=c.sha,
        metadata=c.metadata,
        span=c.span,
    )


def value(c):
    return rt.resolve(row(c), None)[0]


def captioned(source, captions=None):
    enhanced, manifest = enhance(source, captions or {"image.png": "曲线下降"})
    assert enhanced[: len(source)] == source
    chunks = NEW.chunk(enhanced, manifest=manifest)
    for c in chunks:
        a, b = c.metadata["source_span"]
        assert c.text == source[a:b] == enhanced[a:b]
        assert [a, b] == c.metadata["normalized_span"]
        assert not c.metadata.get("generated_spans")
        for item in c.metadata.get("attached_spans", []):
            assert item["start"] > len(source)
            assert item["sha256"] == rt.digest(enhanced[item["start"] : item["end"]])
    return chunks


@pytest.mark.parametrize("tail", ["则分红。", " then pay!", "871", "|*】🧩", "！\r\n第二行"])
def test_inline_caption_does_not_consume_source(tail):
    source = "如果" + IMG + tail
    (c,) = captioned(source)
    assert c.text.endswith(tail)
    (item,) = c.metadata["attached_spans"]
    assert item["text"] == "曲线下降" and item["image_span"] == [2, 2 + len(IMG)]
    assert "曲线下降" in value(c) and tail not in item["text"]
    report = dict(
        version="layout",
        blocks=[
            dict(id="b", start=0, end=len(source), page=4, before=0, raw_start=8, raw_end=8 + len(source))
        ],
    )
    (mapped,) = bundle.annotate([c], report, "")
    assert mapped.metadata["raw_block_spans"] == [[8, 8 + len(source)]]
    assert mapped.metadata["normalized_span"] == [0, len(source)]
    assert mapped.metadata["pages"] == [4]


def test_legacy_failure_and_repeated_occurrences():
    (old,) = OLD.chunk("如果" + IMG + "\n\n> **图片解读：** 曲线下降则分红。")
    assert old.metadata["generated_spans"][0][1] == len(old.text)
    chunks = captioned("前" + IMG + IMG + "![x](b.png)尾", {"image.png": "图一", "b.png": "图二"})
    items = [a for c in chunks for a in c.metadata.get("attached_spans", [])]
    assert [a["text"] for a in items] == ["图一", "图一", "图二"]
    assert len({tuple(a["image_span"]) for a in items}) == 3
    enhanced, proof = enhance(IMG, {"image.png": "原图"})
    for key, bad in (("image_span", [1, 3]), ("sha256", "0" * 64), ("image_id", "wrong"), ("end", 1)):
        altered = deepcopy(proof)
        altered["items"][0][key] = bad
        with pytest.raises(ValueError):
            NEW.chunk(enhanced, manifest=altered)
    with pytest.raises(ValueError):
        NEW.chunk(enhanced + "尾", manifest=proof)


def test_871_and_special_caption():
    old = OLD.chunk(MD.replace(IMG, IMG + "\n\n> **Image description:** New peak."))
    assert len(old) == 2 and "|871|" in old[1].text and old[1].metadata["generated_spans"]
    caption = "曲线 | 下降\n[观察] **利润** <td> & \\*"
    (c,) = captioned(MD, {"image.png": caption})
    assert c.text == MD and [s.count("|") for s in c.text.splitlines()] == [3, 3, 3]
    (link,) = c.metadata["image_links"]
    assert link["physical_cell"] == dict(row=2, cell=1)
    assert c.metadata["attached_spans"][0]["text"] == caption
    projected = value(c)
    assert "|871|" in projected.split("[VLM")[0] and projected.count("871") == 1
    assert "第2行第1格" in projected


def test_html_physical_cells_and_conservative_unknown():
    source = (
        '<table><tr><th rowspan="2">名</th><th>图</th></tr>'
        '<tr><td colspan="2">A<img src="image.png">871<img src="b.png">元</td></tr></table>'
    )
    (c,) = captioned(source, {"image.png": "描述1", "b.png": "描述2"})
    assert c.text == source and "871" in value(c)
    assert all(it["physical_cell"] == dict(row=2, cell=1, colspan=2) for it in c.metadata["image_links"])
    assert len(c.metadata["image_links"]) == 2
    (invalid,) = captioned(source.replace("</td>", ""))
    assert invalid.metadata["image_links"][0]["physical_cell"] is None
    (malformed,) = captioned(MD.replace("871", "871|新列"))
    assert malformed.metadata["image_links"][0]["physical_cell"] is None


def test_trusted_format_only_for_worker():
    key = "documents/" + "a" * 32 + "/" + "b" * 32 + "/images/" + "c" * 64 + ".png"
    url = "/api/v1/assets/" + key
    html = f'<img src="{url}">'
    source = html + '<img src="https://example.invalid/image.png">' + "\n~~~\n" + html + "\n~~~"
    assert list(managed_refs(source)) == [(key, url)]
    assert prompt_source(source).startswith(f"![]({url})")
    assert len(enhance(source, {url: "A"})[1]["items"]) == 1


@pytest.mark.parametrize(
    "details",
    [
        "<details><summary>合同条款</summary>违约金850元</details>",
        "<details><summary>chart</summary>违约金850元</details>",
        "<details><summary>bar</summary>违约金850元</details>",
        "<details><details>违约金850元</details></details>",
        "<details><summary>table</summary>违约金850元",
        "<details-extra>违约金850元</details-extra>",
    ],
)
def test_authored_disclosure_survives_all_projections(details):
    source = IMG + "\n\n> **图片解读：** 原图\n\n" + details
    chunks = NEW.chunk(source)
    assert "违约金850元" in "".join(rt.inputs(chunks, rt.QUALITY))
    for c in chunks:
        item = row(c)
        assert rt.resolve(item, None)[0] == rt.rerank(item, None)
        assert not c.metadata.get("attached_spans")


def test_verified_chart_attachment_never_promoted_by_summary_alone():
    source = IMG + "\n\n" + DETAILS
    assert "931" in "".join(map(value, NEW.chunk(source)))
    report = dict(
        source="content_list",
        warnings=[],
        blocks=[dict(type="chart", id="chart:0", page=2, bbox=[1, 2, 3, 4], start=0, end=len(source))],
    )
    enhanced, manifest = enhance(source, {"image.png": "曲线"})
    (c,) = NEW.chunk(enhanced, manifest=manifest, mineru_layout=report)
    assert c.text == IMG and "931" not in value(c)
    evidence = rt.recover_evidence(row(c))
    assert "曲线" in evidence["context_text"] and "931" not in evidence["context_text"]
    assert {a["kind"] for a in evidence["attachments"]} == {"mineru", "vlm"}
    assert "mineru_derived_unverified" in evidence["warnings"]
    assert "vlm_unverified" in evidence["warnings"]
    assert "931" in "".join(
        map(value, NEW.chunk(source, mineru_layout=dict(report, warnings=["partial_alignment"])))
    )


@pytest.mark.parametrize("title", ["合并资产负债表", "母公司资产负债表", "利润表", "现金流量表", "表1：资产负债表"])
@pytest.mark.parametrize("post", [False, True])
def test_small_table_boundaries(title, post):
    pieces = ["2025年度", "币种：人民币", "单位：万元", HTML, "表注：未审计", "来源：年报"]
    pieces.insert(4 if post else 0, title)
    source = "\n\n".join(pieces)
    (c,) = NEW.chunk(source)
    assert c.text == source
    assert {f["role"] for f in c.metadata["table_context"]["fields"]} == {
        "title",
        "period",
        "units",
        "note",
        "source",
    }
    assert all(piece in value(c) for piece in pieces if piece != HTML)


def test_same_metric_different_owners():
    source = "\n\n".join(
        ["合并资产负债表", "2025年度", "人民币 单位：万元", HTML, "来源：合并", "母公司资产负债表", "2024年度", "美元 单位：百万元", HTML, "来源：母公司"]
    )
    first, second = NEW.chunk(source)
    assert "人民币" in value(first) and "母公司" not in value(first) and "2024" not in value(first)
    assert "美元" in value(second) and "合并" not in value(second) and "2025" not in value(second)
    for separator in ("说明正文。", IMG, "# 其他报表"):
        target = next(c for c in NEW.chunk("单位：英镑\n\n" + separator + "\n\n" + HTML) if HTML in c.text)
        assert "英镑" not in value(target)
    ambiguous = NEW.chunk(HTML + "\n\n单位：美元\n\n" + HTML)
    assert all("美元" not in value(c) for c in ambiguous if HTML in c.text)


def test_split_table_context_projection_and_context_recovery():
    source = (
        "表1 营收\n\n人民币 单位：万元\n\n|指标|2025|\n|---|---|\n"
        + "".join(f"|收入[7]|{n}|\n" for n in range(80))
        + "\n注[7]：含税\n\n来源：年报"
    )
    chunks = NEW.chunk(source, {"max_chars": 320})
    tables = [c for c in chunks if c.metadata.get("table_context")]
    assert len(tables) > 2
    for c in tables:
        v = value(c)
        assert all(s in v for s in ("表1 营收", "万元", "2025", "含税", "来源：年报"))
        assert "万元" not in c.text
        evidence = rt.recover_evidence(row(c))
        assert evidence["evidence_text"] == c.text and evidence["retrieval_text"] == v
        assert "万元" in evidence["context_text"]
        assert evidence["span"] == c.span and evidence["table"]["header"].startswith("|指标|")
        for f in evidence["table"]["fields"]:
            a, b = f["span"]
            assert source[a:b] == f["text"]
    wrong = NEW.chunk(source.replace("注[7]", "注[8]"), {"max_chars": 320})
    assert all("含税" not in value(c) for c in wrong if c.metadata.get("table_context"))


def test_actual_tokenizer_projection_budget_and_transport_ceiling():
    model = rt.tokenizer().identity
    body = "汉字" * 130
    v = rt.project(body, dict(heading_path=["币种人民币"]))[0]
    raw = len(rt.tokenizer().encode(body))
    metrics = rt.measure_input(body, v, target=raw)
    assert metrics["measurement"] == "estimate" and metrics["model"] == provider.MODEL
    assert metrics["over_target"] and metrics["retrieval_tokens"] > raw
    assert metrics["retrieval_bytes"] != metrics["retrieval_tokens"]
    exact = Limits(model.model_id, model.tokenizer_rev, raw)
    with pytest.raises(BudgetExceeded) as error:
        rt.measure_input(body, v, limits=exact, seq=7)
    assert error.value.reason == "TOKEN_LIMIT" and error.value.metrics["seq"] == 7
    assert error.value.metrics["tokenizer"]["tokenizer_asset_sha256"] == model.tokenizer_asset_sha256
    with pytest.raises(BudgetExceeded, match="ESTIMATED_TOKEN_LIMIT"):
        rt.measure_input(body, v, limits=Limits("other", "unknown", raw))
    assert not rt.measure_input(body, body, limits=exact)["over_target"]
    (huge,) = NEW.chunk("汉" * 11000, {"max_chars": 20000})
    with pytest.raises(BudgetExceeded, match="TRANSPORT_BYTE_LIMIT") as caught:
        rt.inputs([huge], rt.QUALITY)
    assert caught.value.metrics["retrieval_bytes"] == 33000
    assert huge.text == "汉" * 11000


def test_frozen_replay_versions_and_manifest_identity():
    from app.services.chunk_build_validation import output_manifest, InvalidBuild
    from app.services.chunking.configuration import execution_params
    from dataclasses import replace

    source = "表1：资产负债表\n\n" + HTML + "\n\n注：元"
    src = MarkdownInput(uuid4(), uuid4(), source, sha256(source.encode()).digest())
    assert OLD.implementation_rev == IMPLEMENTATION_REV == "s7.58k.2"
    for rev, n in [("s7.3a.1", 1), ("s7.58k.1", 3), ("s7.58k.2", 3), (QUALITY_REV, 1)]:
        engine = REGISTRY.get("cdp_native", rev)
        assert len(engine.chunk(source)) == n
        assert engine.chunk(source) == engine.chunk(source)
    with pytest.raises(StrategyConfigError):
        REGISTRY.get("recursive", QUALITY_REV)
    params = NEW.normalize_config()
    frozen = dict(strategy_revision=NEW.strategy_rev, implementation_rev=QUALITY_REV, params=params)
    assert execution_params(REGISTRY.info("cdp_native", QUALITY_REV), frozen) == params
    assert bundle.quality_selection(bundle.QUALITY_RULES, {"cdp_native": frozen})
    with pytest.raises(ValueError):
        bundle.quality_selection(bundle.RULES, {"cdp_native": frozen})
    with pytest.raises(ValueError):
        bundle.quality_selection(bundle.QUALITY_RULES, None)
    assert not bundle.quality_selection(bundle.RULES, None)

    def identity(engine):
        return BuildIdentity(src, engine.strategy_id, engine.strategy_rev, params, engine.implementation_rev)

    def request(engine):
        return build_request_signature(
            src.doc_id, src.markdown_id, engine.strategy_id, engine.strategy_rev, params, False
        )

    assert identity(OLD).spec != identity(NEW).spec and request(OLD) != request(NEW)
    (c,) = NEW.chunk(source)
    assert output_manifest(identity(NEW), [c])
    with pytest.raises(InvalidBuild):
        output_manifest(identity(NEW), [replace(c, span={**c.span, "start": 1})])
    assert REGISTRY.get("cdp_native") is OLD


def test_embedding_snapshot_and_lexical_and_rerank_use_same_projection():
    (c,) = captioned(MD)
    obj = row(c)
    chunk = NS(**obj, metadata_json=obj["metadata"])
    build = NS(build_id=chunk.build_id, doc_id=uuid4(), count=1, artifact_sha=b"s" * 32)
    spec = provider.computation(build, [chunk], provider.Space(64), rt.QUALITY)
    snapshot = {"compute": spec}
    assert rt.version_of(snapshot) == rt.QUALITY
    (dense,) = rt.inputs([chunk], rt.QUALITY)
    assert rt.resolve(obj, None)[0] == rt.rerank(obj, NS(snapshot=snapshot)) == dense
    assert rt.recover_evidence(obj, snapshot)["retrieval_text"] == dense
    assert "871" in dense and "曲线下降" in dense
    for version in [rt.VERSION, rt.LEGACY]:
        with pytest.raises(ValueError):
            provider.computation(build, [chunk], provider.Space(64), version)
    with pytest.raises(ValueError):
        rt.inputs(OLD.chunk(MD), rt.QUALITY)
    altered = deepcopy(obj)
    altered["metadata"]["attached_spans"][0]["text"] = "changed"
    with pytest.raises(ValueError, match="projection mismatch"):
        rt.resolve(altered, snapshot)


# Captured by importing the committed modules at 01e9ab3, before S7.9-A.
@pytest.mark.parametrize(
    "sid,revision,expected",
    [
        ("cdp_native", "s7.3a.1", "74147bc261da1509d60174d4985c257332aa6a12de7b8a881eee44831aea635c"),
        ("cdp_native", "s7.58k.1", "7e88f89c0012b82a9241cfecab8a63458110b60272d2a5fe9e5026c787d230ae"),
        ("cdp_native", "s7.58k.2", "3276936b25cbbb5603c698dcf835e61a8a37eec34bee9e8710a87484dc6d5910"),
        ("recursive", "s7.3a.1", "577f16bd65eecc5680a9c9d8e17549ab989d7ab668fccf8fa838d1230f15d6b3"),
        ("recursive", "s7.58k.1", "a8820f3bb1cdf744a7f3b44b7a5bd9b3ed2b37a1c500d40d5e212b7ad7712821"),
        ("recursive", "s7.58k.2", "10181cfef15812f874e5edddd4c1837f1b7a99e1af85d79ac9ea5661d24f5219"),
        ("token_window", "s7.3c.1", "45d18859f5c814103cc92c649e28f665008f0afda82007d5cebd247d3aa178f2"),
        ("token_window", "s7.58k.1", "d82838fd94be51a5369f317ec62fc1ab5e9e9c74488b4739d1b1951ac93137df"),
        ("token_window", "s7.58k.2", "9cab9b5871900bd279cf966a93c27a144eccf2bc9ca326224a3f3c8c080883fc"),
    ],
)
def test_frozen_evidence_and_retrieval_golden(sid, revision, expected):
    import json
    from tests.fixtures.s79_markdown import F

    engine = REGISTRY.get(sid, revision)
    config = {k: f["enum"][0] for k, f in engine.config_fields.items() if "enum" in f}
    h = sha256()
    for name, doc in F.items():
        for c in engine.chunk(doc, config):
            record = [name, c.seq, c.text, c.sha.hex(), c.span, c.metadata, rt.project(c.text, c.metadata)]
            h.update(json.dumps(record, sort_keys=True).encode())
    assert h.hexdigest() == expected


def test_corpus_coverage_and_table_recovery():
    from tests.fixtures.s79_markdown import F

    assert len(F) == 30 and sum(map(len, F.values())) == 51842
    for key, doc in F.items():
        cursor = 0
        chunks = NEW.chunk(doc)
        for c in chunks:
            start, end = c.metadata["source_span"]
            assert cursor <= start and not doc[cursor:start].strip()
            assert c.text == doc[start:end] and len(c.text) <= 1600
            assert c.span["start_line"] == doc.count("\n", 0, start) + 1
            assert c.span["end_line"] == doc.count("\n", 0, end - 1) + 1
            cursor = end
        assert not doc[cursor:].strip()
        texts = rt.inputs(chunks, rt.QUALITY)
        if key in ("html", "md"):
            tables = [v for c, v in zip(chunks, texts) if c.metadata.get("table_context")]
            assert len(tables) > 1
            assert all("2025" in v and "万元" in v for v in tables)
        if key == "finance":
            for amount, unit in [
                ("10000", "人民币 单位：万元"),
                ("10051", "人民币 单位：万元"),
                ("6881", "美元 单位：百万元"),
                ("990012", "人民币 元"),
            ]:
                assert unit in next(v for v in texts if amount in v)
            assert "万元" not in next(v for v in texts if "54321" in v)


def test_projection_expansion_by_caption_cannot_bypass_transport_guard():
    (c,) = captioned(IMG, {"image.png": "长" * 11000})
    assert len(c.text) == len(IMG)
    with pytest.raises(BudgetExceeded) as exc:
        rt.inputs([c], rt.QUALITY)
    assert exc.value.metrics["retrieval_bytes"] > 32768
    assert exc.value.metrics["body_tokens"] < exc.value.metrics["retrieval_tokens"]


def test_quality_build_uses_verified_layout_without_stripping_authored_quote(monkeypatch):
    import asyncio
    from unittest.mock import AsyncMock

    source = IMG + "\n\n" + DETAILS + "\n\nFigure 2. trend"
    enhanced, manifest = enhance(source, {"image.png": "曲线下降"})
    entry = MarkdownInput(
        uuid4(), uuid4(), enhanced, sha256(enhanced.encode()).digest(), bundle.CAPTION_REV, manifest
    )
    report = dict(
        version=bundle.STRUCTURE_VERSION,
        source="content_list",
        warnings=[],
        blocks=[
            dict(
                type="chart",
                id="c",
                page=7,
                bbox=[5, 5, 50, 50],
                start=0,
                end=len(source),
                before=0,
                raw_start=10,
                raw_end=10 + len(source),
            )
        ],
    )
    loader = AsyncMock(return_value=(report, "mineru"))
    monkeypatch.setattr(bundle, "_layout", loader)
    chunks = asyncio.run(bundle.quality_build(None, None, entry, NEW, {}))
    assert "931" not in "".join(map(value, chunks))
    assert "trend" in "".join(map(value, chunks))
    assert all(c.metadata["pages"] == [7] for c in chunks)
    assert chunks[0].metadata["raw_block_spans"] == [[10, 10 + len(source)]]
    loader.return_value = (report, "direct_md")
    plain = MarkdownInput(uuid4(), uuid4(), source, sha256(source.encode()).digest())
    assert "931" in "".join(map(value, asyncio.run(bundle.quality_build(None, None, plain, NEW, {}))))


def test_html_row_names_do_not_turn_data_into_column_headers():
    html = (
        "<table><tr><th>科目</th><th>2025</th></tr>"
        + "".join(f"<tr><th>收入{n}</th><td>{4000+n}</td></tr>" for n in range(45))
        + "</table>"
    )
    tables = NEW.chunk("合并资产负债表\n\n单位：元\n\n" + html, {"max_chars": 320})
    last = tables[-1]
    assert "4044" in value(last) and "4000" not in value(last)
    assert "2025" in value(last) and "单位：元" in value(last)
    assert "关联表格上下文" in rt.recover_evidence(row(last))["context_text"]


def test_disconnected_report_and_unsupported_html_do_not_invent_cells():
    malformed = "<table><tr><td><table><tr><td>" + IMG + "</td></tr></table></td></tr></table>"
    (c,) = captioned(malformed)
    assert c.metadata["image_links"][0]["physical_cell"] is None
    followed = HTML + "\n\n表2 现金流量表\n\n单位：美元\n\n" + HTML
    one, two = NEW.chunk(followed)
    assert "美元" not in value(one) and "美元" in value(two)


def test_lexical_publisher_and_reader_bind_quality_input_without_storage():
    import asyncio
    from unittest.mock import AsyncMock, MagicMock
    from app.services import lexical_index

    c, = captioned(MD)
    record = row(c)
    doc = uuid4()
    build = record["build_id"]
    db = MagicMock()
    page = MagicMock()
    page.mappings.return_value.all.return_value = [record]
    missing = MagicMock()
    missing.one_or_none.return_value = None
    db.execute = AsyncMock(side_effect=[None, missing, page, None, None])

    async def scalar(statement, args):
        return args.get("id", 1)

    db.scalar = scalar
    projection = asyncio.run(lexical_index.publish(db, doc, build, projection=rt.QUALITY))
    assert db.execute.await_args_list[3].args[1]["projection"] == rt.QUALITY
    term, = db.execute.await_args_list[4].args[1]
    assert term["value"] == rt.inputs([c], rt.QUALITY)[0] == rt.rerank(record, None)
    selected = MagicMock()
    selected.all.return_value = [NS(build_id=build, doc_id=doc, projection_id=projection)]
    record["input_sha"] = term["fingerprint"]
    db.execute = AsyncMock(side_effect=[selected, page])
    assert asyncio.run(lexical_index.search(db, {build: doc}, "871", 1)) == [record]
    assert db.execute.await_args_list[0].args[1]["quality_rev"] == NEW.strategy_rev
    db.execute = AsyncMock(side_effect=[selected, page])
    record["input_sha"] = b"0" * 32
    with pytest.raises(lexical_index.LexicalUnavailable):
        asyncio.run(lexical_index.search(db, {build: doc}, "871", 1))
