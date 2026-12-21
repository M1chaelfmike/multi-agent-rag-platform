"""Native V2 annotations for an authorized chunk. Never fetch additional candidates."""

from app.services import retrieval_text
from app.services.chunking.contracts import COMPACT_REV
from app.services.chunking.figure_evidence import recover_figures


def native_notes(row, snapshot):
    """Keep related spans separate from the chunk's raw Unicode range and label derived text."""
    meta, span = row["metadata"], row["span"]
    if (meta["implementation_rev"] != COMPACT_REV or span.get("unit") != "unicode_codepoint"
            or [span["start"], span["end"]] != meta["source_span"]
            or span["end"] - span["start"] != len(row["text"])):
        raise ValueError("inconsistent native evidence span")
    # resolve() inside recover_figures checks the body and the delivered projection.
    # Limit the operation to this row. Adjacent hits are independently numbered.
    view = recover_figures(row, snapshot=snapshot)
    if view["projection_version"] != retrieval_text.BUDGET:
        raise ValueError("inconsistent native projection")
    notes = {}
    if view["provenance"]["body"] == "vlm_unverified":
        notes[f"Chunk {row['seq']} · VLM 图片描述，待核验，非作者原文"] = None
    for item in view["attachments"]:
        location = f"关联区间 {item['start']}–{item['end']}"
        if item["kind"] == "vlm":
            caption = retrieval_text.ASSET.sub("", retrieval_text.IMAGE.sub(r"\1", item["text"]))
            notes[f"VLM 图片描述 · 待核验 · {location}\n> " + caption.replace("\n", "\n> ")] = None
        elif item["kind"] == "mineru":
            notes[f"MinerU 附件 · 未核验，已隔离 · {location}"] = None
    table = view.get("table")
    if table:
        def annotate(label, field):
            start, end = field["span"]
            if span["start"] <= start and end <= span["end"]:
                return
            value = retrieval_text.ASSET.sub("", field["text"]).strip()
            if value:
                notes[f"关联{label} · 区间 {start}–{end} · {value}"] = None

        for field in table["fields"]:
            annotate("表格说明", field)
        grid = table.get("grid") or {}
        for path in grid.get("headers", []):
            for header in path:
                annotate("表头", header)
        for titles in grid.get("row_titles", {}).values():
            for title in titles:
                annotate("行标题", title)
    return tuple(notes)
