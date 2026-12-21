"""Synthetic layout regressions, independent from the paper replay."""
import io
import json
import zipfile

import pytest

from app.services.document_structure import STRUCTURE_VERSION, normalize_markdown


def archive(rows, name="content_list"):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        z.writestr(f"dir/sample_{name}.json", json.dumps(rows))
    return buffer.getvalue()


def row(value, bbox, page=0, kind="text"):
    return dict(text=value.removeprefix("# "), page_idx=page, bbox=bbox, type=kind)


def repair(rows):
    raw = "\n\n".join(b["text"] if b["type"] != "title" else "# " + b["text"] for b in rows)
    new, trace = normalize_markdown(raw, archive(rows))
    for block in trace["blocks"]:
        source = raw[block["raw_start"]:block["raw_end"]]
        target = new[block["start"]:block["end"]]
        assert source == target or source == "# " + target
    assert trace["version"] == STRUCTURE_VERSION
    return new, trace


def test_transposed_columns_caption_and_notes():
    rows = [
        row("A study", [120, 30, 880, 110], kind="title"),
        row("Ada", [150, 130, 360, 140], kind="title"),
        row("a@u.cn", [100, 152, 400, 170]),
        row("Abstract", [80, 190, 230, 210], kind="title"),
        row("A complete sentence.", [80, 220, 460, 500]),
        row("1 Methods", [80, 510, 250, 525], kind="title"),
        row("Our comparison is limited", [80, 530, 460, 720]),
        row("© 2020 laboratory.", [80, 740, 460, 800]),
        row("Ben", [600, 130, 760, 140]),
        row("b@u.cn", [550, 152, 800, 170]),
        row("![](x.jpg)\nFigure 1", [530, 190, 900, 300], kind="image"),
        row("to these results $^{2}$.", [530, 330, 910, 620]),
        row("$^{2}$ Other results.", [530, 880, 910, 910], kind="page_footnote"),
    ]
    new, trace = repair(rows)
    assert new.startswith("# A study\n\nAda\n\na@u.cn\n\nBen\n\nb@u.cn\n\n# Abstract")
    assert "limited to these results" in new
    assert trace["status"] == "repaired"
    assert "© 2020 laboratory." in new and "![](x.jpg)\nFigure 1" in new
    assert trace["footnotes"][0]["reference"] == "content_list:11:0"
    assert sorted(b["before"] for b in trace["blocks"]) == list(range(len(rows)))


def test_business_report_and_paginated_chinese():
    new, trace = repair([
        row("年度工作报告", [150, 100, 850, 160], kind="title"),
        row("根据今年的实际生产情况，拟采用", [100, 710, 900, 860]),
        row("2", [490, 940, 510, 970], kind="page_number"),
        row("新版管理系统。", [100, 90, 900, 170], 1),
    ])
    assert new.endswith("拟采用新版管理系统。\n\n2")
    assert trace["blocks"][2]["page"] == 2


@pytest.mark.parametrize("end", ["finished.", "a hyphen-", "uncertain?", "a formula $x$"])
def test_conservative_boundaries(end):
    new, trace = repair([
        row("An entire sentence " + end, [100, 740, 900, 920]),
        row("new sentence", [100, 110, 900, 190], 1),
    ])
    assert end + "\n\nnew sentence" in new and trace["status"] == "unchanged"


@pytest.mark.parametrize("blob", [
    None, b"bad zip", archive({}), archive([row("Body", [10, 20, 5, 100])]),
    archive([row("Body", [10, "20", 100, 100])]), archive([row("unmatched", [0, 10, 100, 100])]),
])
def test_missing_or_untrusted_structure(blob):
    text, trace = normalize_markdown("Body\n", blob)
    assert text == "Body\n"
    assert trace["warnings"] and trace["status"] == "insufficient"


@pytest.mark.parametrize("blob", [
    archive({"pdf_info": [{"page_idx": 0, "page_size": [500, 800], "para_blocks": [
        {"type": "text", "bbox": [50, 80, 450, 160], "lines": [{"spans": [{"content": "Body"}]}]}
    ]}]}, "middle"),
    archive([[{"type": "paragraph", "content": {"paragraph_content": [{"content": "Body"}]},
               "bbox": [100, 100, 900, 200]}]], "content_list_v2"),
])
def test_sidecar_variants(blob):
    text, trace = normalize_markdown("Body", blob)
    assert text == "Body"
    assert trace["blocks"][0]["bbox"] == [100, 100, 900, 200]
    assert trace["status"] == "unchanged"


def test_preserves_unsupported_and_empty_headings_and_reference_section():
    new, trace = repair([
        row("报告", [100, 120, 600, 180], kind="title"),
        row("空章节", [100, 200, 340, 220], kind="title"),
        row("参考文献", [100, 230, 340, 260], kind="title"),
        row("[1] Original.", [100, 270, 800, 400]),
        row("附录", [100, 410, 800, 430], kind="title"),
    ])
    assert new.startswith("# 报告\n\n# 空章节")
    assert trace["status"] == "unchanged"
    assert [b["role"] for b in trace["blocks"][-2:]] == ["references", "appendix"]
