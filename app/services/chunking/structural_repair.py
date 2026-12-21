"""Opt-in F1.1. Plan outer structures on a coordinate-preserving view of owned ranges."""
import re
from bisect import bisect_right

from .budget_native import BudgetNative, _Layout
from .captions import digest
from .contracts import REPAIR_REV, REPAIR_STRATEGY_REV
from .figure_links import Relations
from .structures import _IMAGE, _VLM
from .table_repairs import infer_header, resolve_title

_OPEN = re.compile(r"<details>\s*<summary>([\w-]+)</summary>", re.I)
_TAG = re.compile(r"</?details\b[^>]*>", re.I)
_KINDS = {
    "chart": {"line", "bar", "bar_stacked", "heatmap", "pie", "scatter", "bubble", "geo",
              "chart", "table", "图表", "表格", "flowchart", "mermaid", "text_image"},
    "image": {"flowchart", "text_image", "natural_image", "mermaid"},
}


def aligned(report, size):
    """The immutable parse bundle is the authority, never Markdown labels alone."""
    if (not report or report.get("source") not in ("content_list", "content_list_v2", "middle")
            or set(report.get("warnings", ())) - {"partial_alignment"}):
        return []
    blocks = report["blocks"]
    if any(not 0 <= b["start"] < b["end"] <= size for b in blocks):
        return []
    if any(x["end"] > y["start"] for x, y in zip(blocks, blocks[1:])):
        return []
    result = []
    for b in blocks:
        box = b.get("bbox")
        if (b["type"] != "unmatched" and b.get("id") and type(b.get("page")) is int and b["page"] > 0
                and isinstance(box, list) and len(box) == 4
                and all(type(n) in (int, float) and 0 <= n <= 1000 for n in box)
                and box[0] < box[2] and box[1] < box[3]):
            result.append(b)
    return result


def _after_space(source, pos, end):
    while pos < end and source[pos].isspace():
        pos += 1
    return pos


def _close(source, start, end):
    depth = 0
    for tag in _TAG.finditer(source, start, end):
        depth += -1 if tag[0].startswith("</") else 1
        if not depth:
            return tag.end()


def _ranges(source, blocks):
    blocks = list(blocks)
    for i, block in enumerate(blocks):
        kinds = _KINDS.get(block["type"])
        if not kinds:
            continue
        pos, end = block["start"], block["end"]
        # Only an explicit parse-side join permits crossing a block/page boundary.
        j = i + 1
        while j < len(blocks):
            other = blocks[j]
            if (other.get("joined_to") != blocks[j-1]["id"] or other["type"] not in ("chart", "image")
                    or other["page"] not in (blocks[j-1]["page"], blocks[j-1]["page"] + 1)
                    or source[end:other["start"]].strip()):
                break
            end = other["end"]
            j += 1
        image = _IMAGE.match(source, pos, end)
        if not image:
            continue
        start = _after_space(source, image.end(), end)
        # A legacy offset map can contain one insertion. Leave the quote itself in
        # the body, untrusted. Never bridge an arbitrary authored paragraph.
        quote = _VLM.match(source, start, end)
        if quote and "raw_end" in block and "raw_start" in block:
            delta = end - pos - (block["raw_end"] - block["raw_start"])
            if quote.end() - image.end() == delta:
                start = _after_space(source, quote.end(), end)
        while (header := _OPEN.match(source, start, end)) and header[1].lower() in kinds:
            stop = _close(source, start, end)
            if not stop or not source[header.end():stop].removesuffix("</details>").strip():
                break
            yield start, stop, image.span(), block["id"]
            start = _after_space(source, stop, end)


class _LocalRelations(Relations):
    def _connected(self, left, right):
        if self.section(left.start) != self.section(right.start):
            return False
        if left.kind == "image" and right.kind == "caption":
            by = self.layout.local
            b = by.get(left.start)
            c = by.get(right.start)
            if b and c and b["type"] in _KINDS and c["type"] == "text":
                # An image block can include its own OCR text after a disclosure.
                # Bridge it only to an aligned caption immediately below in the same column.
                x, _, u, bottom = b["bbox"]
                l, top, r, _ = c["bbox"]
                overlap = min(u, r) - max(l, x)
                if b["page"] == c["page"] and overlap < .6 * min(u-x, r-l):
                    return False
                if (b["page"] == c["page"] and 0 <= top-bottom <= 60
                        and not self.source[b["end"]:c["start"]].strip()
                        and any(v["block_id"] == b["id"] for v in self.layout.attachments.values())
                        and not _IMAGE.search(self.source, left.end, right.start)):
                    return True
        return super()._connected(left, right)


class _Outer(_Layout):
    infer_header = staticmethod(infer_header)
    resolve_title = resolve_title
    relation_class = _LocalRelations

    def __init__(self, source, size, owners, report):
        self.original = source
        self.local = {b["start"]: b for b in aligned(report, len(source))}
        self.owned = list(_ranges(source, self.local.values()))
        if any(x[1] > y[0] for x, y in zip(self.owned, self.owned[1:])):
            raise ValueError("overlapping attachment claims")
        # Child tables, headings, formulas and references must never enter the
        # outer scanner. Preserve every line start and every original offset.
        parts = []
        cursor = 0
        for start, stop, _, _ in self.owned:
            parts.extend((source[cursor:start], re.sub(r"[^\r\n]", " ", source[start:stop])))
            cursor = stop
        parts.append(source[cursor:])
        super().__init__("".join(parts), size, owners, report)
        self.source = source
        self.unresolved = [m.start() for m in _OPEN.finditer("".join(parts))
                           if m[1].lower() in _KINDS["chart"] | _KINDS["image"]]

    def metadata(self, start, end, reason):
        meta = super().metadata(start, end, reason)
        if any(start <= p < end for p in self.unresolved):
            meta.setdefault("warnings", []).append("unverified_disclosure_origin")
        return meta

    def disclosures(self, source, report, images):
        for a, b, (pos, end), block in self.owned:
            image = images.get(pos)
            if not image or image.end != end:
                continue
            item = dict(kind="mineru", start=a, end=b, sha256=digest(self.original[a:b]),
                        image_id=image.image, image_span=[pos, end], block_id=block)
            if b > self.local[pos]["end"]:
                item["blocks"] = [[v["id"], v["page"]] for v in self.local.values()
                                  if v["start"] < b and a < v["end"]]
            yield item

    def section_edges(self, boundaries):
        edges = set(super().section_edges(boundaries))
        for start, item in self.attachments.items():
            edges.update((start, item["end"]))
        return sorted(p for p in edges if not self._inside(p))

    def _inside(self, p):
        i = bisect_right(self.edges, p) - 1
        return i >= 0 and self.edges[i] < p < self.attachments[self.edges[i]]["end"]


class RepairedNative(BudgetNative):
    implementation_rev = REPAIR_REV
    strategy_rev = REPAIR_STRATEGY_REV
    budget_layout = _Outer
