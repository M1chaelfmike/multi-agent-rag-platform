"""Phase 5.8-K. Independent fixtures, real packaged offline tokenizer."""
from hashlib import sha256
import re

import pytest

from app.services.chunking.configuration import REGISTRY, execution_params, fixed
from app.services.chunking.contracts import IMPLEMENTATION_REV, StrategyConfigError


@pytest.fixture(params=("cdp_native", "recursive", "token_window"))
def split(request):
    strategy = REGISTRY.get(request.param)
    params = {
        "cdp_native": {"max_chars": 240, "min_chars": 20},
        "recursive": {"chunk_size": 240, "overlap": 10},
        "token_window": {**fixed(REGISTRY.info("token_window")), "token_size": 80, "token_overlap": 6},
    }[request.param]

    def checked(markdown):
        chunks = strategy.chunk(markdown, params)
        cursor = 0
        for seq, chunk in enumerate(chunks):
            start, end = chunk.span["start"], chunk.span["end"]
            assert chunk.seq == seq and chunk.text == markdown[start:end]
            assert chunk.sha == sha256(chunk.text.encode()).digest()
            assert not markdown[cursor:start].strip()
            assert end > cursor
            cursor = end
            assert chunk.metadata["char_count"] == len(chunk.text)
            assert chunk.metadata["implementation_rev"] == IMPLEMENTATION_REV
            if request.param == "token_window":
                actual = len(strategy._adapter.encode(chunk.text))
                assert actual == chunk.metadata["token_count"] <= 80
            else:
                assert len(chunk.text) <= 240
        assert not markdown[cursor:].strip()
        return chunks
    return checked


def test_preserve_consecutive_and_empty_sections(split):
    source = "# 论文标题\n\n# Authors\n\n摘要\n\n## Appendix\n\n## Empty\n\n# 结尾"
    chunks = split(source)
    assert all(c.metadata["heading_path"] for c in chunks)
    assert chunks[0].metadata["heading_path"] == ["论文标题"]
    assert chunks[0].text.startswith("# 论文标题") and chunks[-1].text.endswith("# 结尾")


def test_separate_frozen_engine_and_retry_identity():
    source = "# Original title\n\n# Other heading\n\nBody\n\n# Empty appendix"
    current = REGISTRY.get("cdp_native")
    assert all(label in "".join(c.text for c in current.chunk(source))
               for label in ("Original title", "Other heading", "Empty appendix"))
    old = REGISTRY.get("cdp_native", "s7.3a.1")
    assert "Original title" not in "".join(c.text for c in old.chunk(source))
    assert old.implementation_rev != current.implementation_rev
    for sid in ("token_window", "recursive", "cdp_native"):
        legacy = "s7.3c.1" if sid == "token_window" else "s7.3a.1"
        info = REGISTRY.info(sid, legacy)
        engine = REGISTRY.get(sid, legacy)
        params = engine.normalize_config(fixed(info))
        snapshot = dict(strategy_revision=info.strategy_rev, implementation_rev=legacy, params=params)
        assert execution_params(info, snapshot) == params
        with pytest.raises(StrategyConfigError):
            execution_params(REGISTRY.info(sid), snapshot)
        assert REGISTRY.get(sid).implementation_rev == IMPLEMENTATION_REV
        assert engine.chunk(source, params)[0].metadata["implementation_rev"] == legacy


def test_html_rows_headers_and_spans(split):
    header = '<tr><th rowspan="2">城市</th><th colspan="2">收入</th></tr><tr><th>季度</th><th>合计</th></tr>'
    rows = "".join(f"<tr><td>南京</td><td>{i}</td><td>{i+1}</td></tr>" for i in range(30))
    source = "# 报告\n\n<table>" + header + rows + "</table>"
    chunks = split(source)
    assert any(header in c.text for c in chunks)
    assert any(header in c.metadata.get("table_header", "") for c in chunks)
    assert not any("html_table_budget_exception" in c.metadata["warnings"] for c in chunks)
    assert all(c.text.count("<tr>") == c.text.count("</tr>") for c in chunks)


def test_oversized_cell_and_formula_reported(split):
    source = ("# Results\n\n<table><tr><td>" + "long result 24.8 " * 120 + "</td></tr></table>\n\n"
              + "$$" + "x+1=" * 180 + "0$$")
    chunks = split(source)
    assert any(c.metadata.get("table_fragment", {}).get("continuation") for c in chunks)
    assert any("formula_budget_exception" in c.metadata["warnings"] for c in chunks)
    assert all("table_header" not in c.metadata for c in chunks)


def test_code_line_groups_and_formula(split):
    code = "~~~python\n# not a heading\n" + "".join(f"print({i})\n" for i in range(80)) + "~~~"
    formula = "$$2x + 3 = 7$$"
    source = "# 公式\n\n" + "普通文字 " * 75 + "\n\n" + formula + "\n\n" + code
    chunks = split(source)
    assert any(formula in c.text for c in chunks)
    assert any(c.metadata.get("code_fence") == "~~~python" for c in chunks)
    assert all("not a heading" not in c.metadata["heading_path"] for c in chunks)
    assert not any("code_block_budget_exception" in c.metadata["warnings"] for c in chunks)


def test_provenance_for_image_and_long_caption(split):
    filename = "a"*64
    source = ("# 模型\n\n" + "intro " * 30 + "\n\n![](images/" + filename + ".jpg)\n\n"
              + "> **图片解读（AI 生成，待核验）：** " + "trend " * 100
              + "\n\n<details><summary>chart</summary>\n\n1.3\n</details>\n\n图 1. " + "原始图注 " * 80)
    chunks = split(source)
    assert any(f"images/{filename}.jpg" in c.text for c in chunks)
    caption_chunks = [c for c in chunks if c.metadata["image_ids"]]
    assert len(caption_chunks) > 2 and len({c.metadata["parent_id"] for c in caption_chunks}) == 1
    assert {s for c in caption_chunks for s in c.metadata["sources"]} == {"image", "caption", "vlm", "mineru"}
    assert not any(c.metadata.get("exclude_spans") for c in chunks)


def test_oversized_asset_fragments_marked(split):
    path = "https://localhost/api/v1/assets/images/" + ("aba45234" * 150) + ".png"
    source = f"# Results\n\n![]({path})\n\nFigure 1: Title"
    for chunk in split(source):
        text = chunk.text
        for start, end in reversed(chunk.metadata.get("exclude_spans", [])):
            text = text[:start] + text[end:]
        assert not re.search(r"assets|aba45|localhost", text)
