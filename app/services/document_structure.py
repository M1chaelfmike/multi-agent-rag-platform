"""Lossless MinerU layout repair. Locations are half-open Unicode offsets.

The Markdown is the source of truth. Sidecars provide anchors and geometry,
never replacement prose. Only complete anchored blocks may be moved.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import zipfile
import zlib
from collections import defaultdict
from dataclasses import dataclass

STRUCTURE_VERSION = "mineru-layout-v1"
_LIMIT = 64 * 1024 * 1024
_MARGINS = {"header", "footer", "page_number", "page_footnote", "aside_text",
            "page_header", "page_footer", "page_aside_text"}
_FIGURES = {"image", "chart", "table"}
_HEADING = re.compile(r"^#{1,6}[ \t]+")
_IMAGE = re.compile(r"(?m)^!\[[^\n]*?\]\(")
_AFFILIATION = re.compile(r"@|\b(university|institute|laborator(?:y|ies)|school|department)\b|大学|学院|研究所|研究院|有限公司", re.I)
_ABSTRACT = re.compile(r"^(?:abstract|摘\s*要)\s*[:：]?\s*$", re.I)
_COPYRIGHT = re.compile(r"^(?:©|copyright\b|permission to make digital|版权所有)", re.I)
_FOOTNOTE = re.compile(r"^(?:\$\^\{(\d{1,4})\}\$|\[\^(\d{1,4})\])")
_SPACE = re.compile(r"\s*")


@dataclass
class _Block:
    id: str
    page: int | None
    bbox: list | None
    kind: str
    anchor: str
    raw_start: int = 0
    raw_end: int = 0
    text: str = ""
    role: str = ""
    joined_to: str | None = None
    caption: str = ""


def _bbox(box, size):
    if not isinstance(box, list) or len(box) != 4:
        return None
    if not isinstance(size, list) or len(size) != 2:
        return None
    if any(type(v) not in (int, float) or not 0 <= v <= 1e9 for v in box + size):
        return None
    x, y, r, b = box
    w, h = size
    if x < r <= w and y < b <= h:
        return [round(v * 1000 / scale, 3) for v, scale in zip(box, (w, h, w, h))]
    return None


def _plain(value):
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        return "".join(part.get("content", "") for part in value
                       if isinstance(part, dict) and isinstance(part.get("content"), str)).strip()
    return ""


def _adapt(rows, source):
    """Normalize classic, v2 (by page), and middle (PDF units) to 0..1000."""
    if source == "middle":
        rows = rows["pdf_info"]
    if not isinstance(rows, list):
        raise TypeError
    for idx, entry in enumerate(rows):
        size = [1000, 1000]
        if source == "middle":
            page = entry.get("page_idx", idx)
            size = entry.get("page_size", size)
            items = entry.get("para_blocks", entry.get("preproc_blocks", [])) + entry.get("discarded_blocks", [])
        elif source == "content_list_v2":
            page = idx
            items = entry if isinstance(entry, list) else entry.get("blocks", [])
        else:
            page = entry.get("page_idx")
            items = [entry]
        if type(page) is not int or page < 0 or page > 10**7:
            page = None
        else:
            page += 1
        for ordinal, item in enumerate(items):
            kind = item.get("type")
            if not isinstance(kind, str) or not re.fullmatch(r"[a-z_]{1,48}", kind):
                continue
            anchor = _plain(item.get("text"))
            if source == "content_list_v2":
                content = item.get("content", {})
                anchor = _plain(content.get(kind + "_content") or content.get("html") or content.get("code_content"))
                if kind == "list" and content.get("list_items"):
                    anchor = _plain(content["list_items"][0].get("item_content"))
            elif source == "middle":
                lines = item.get("lines", [])
                anchor = _plain(lines[0].get("spans", [])) if lines else ""
            elif kind == "list" and item.get("list_items"):
                anchor = _plain(item["list_items"][0])
            elif kind == "code":
                anchor = _plain((item.get("code_caption") or [""])[0]) or _plain(item.get("code_body"))
            if kind == "table":
                anchor = "<table"
            elif kind in {"equation", "equation_interline", "interline_equation"}:
                anchor = anchor if anchor.startswith("$$") else "$$"
                kind = "equation"
            elif kind == "paragraph":
                kind = "text"
            elif item.get("text_level"):
                kind = "title"
            caption = ""
            if kind == "table":
                if source == "content_list_v2":
                    caption = _plain(content.get("table_caption"))
                elif item.get("table_caption"):
                    caption = _plain(item["table_caption"][0])
            yield _Block(f"{source}:{idx}:{ordinal}", page, _bbox(item.get("bbox"), size),
                         kind, anchor, caption=caption)


def _sidecar(archive, warnings):
    if not archive:
        return [], None
    try:
        with zipfile.ZipFile(io.BytesIO(archive)) as z:
            best = ([], None)
            for source in ("content_list", "content_list_v2", "middle"):
                matches = [i for i in z.infolist() if re.search(
                    rf"(?:^|[/_]){source}\.json$", i.filename, re.I)]
                if not matches:
                    continue
                if len(matches) != 1 or matches[0].file_size > _LIMIT:
                    warnings.append("ambiguous_or_oversize_" + source)
                    continue
                try:
                    records = list(_adapt(json.loads(z.read(matches[0])), source))
                except (KeyError, IndexError, TypeError, AttributeError, ValueError, RecursionError):
                    warnings.append("invalid_" + source)
                    continue
                if not best[0] or sum(1 for b in records if b.page and b.bbox) > sum(
                        1 for b in best[0] if b.page and b.bbox):
                    best = (records, source)
                if records and all(b.page and b.bbox for b in records):
                    break
            return best
    except (zipfile.BadZipFile, RuntimeError, EOFError, zlib.error):
        warnings.append("invalid_archive")
        return [], None


def _align(md, records, report):
    # CDP may rewrite image paths. Match by ordinal only with equal counts,
    # and keep captions and generated details with the image.
    images = [m.start() for m in _IMAGE.finditer(md)]
    if len(images) != sum(b.kind in {"image", "chart"} for b in records):
        report["warnings"].append("image_count_mismatch")
        images = []
    image_iter = iter(images)
    cursor = 0
    aligned = []
    missed = 0
    for b in records:
        table_end = -1
        if b.kind in _MARGINS:
            # MinerU usually omits these in Markdown. Never mistake a page
            # number in a formula for a discarded page-number block.
            pos = _SPACE.match(md, cursor).end()
            end = pos + len(b.anchor)
            if not b.anchor or not md.startswith(b.anchor, pos) or md[end:end+1] not in ("", "\n", "\r"):
                report["discarded"].append(dict(id=b.id, page=b.page, bbox=b.bbox, type=b.kind))
                continue
        elif b.kind in {"image", "chart"}:
            pos = next(image_iter, -1)
        elif b.anchor:
            pos = md.find(b.anchor, cursor)
            if b.kind == "table" and pos >= 0:
                closing = md.find("</table>", pos)
                if closing >= 0:
                    table_end = closing + len("</table>")
            if b.caption and pos >= 0:
                caption = md.rfind(b.caption, cursor, pos)
                if caption >= 0 and not md[caption+len(b.caption):pos].strip():
                    pos = caption
            if pos >= 0:
                start = md.rfind("\n", 0, pos) + 1
                prefix = md[start:pos]
                if _HEADING.fullmatch(prefix):
                    b.kind = "title"
                    pos = start
                elif prefix.strip() and not (b.kind == "list" and prefix.strip() in ("-", "*")):
                    pos = -1
                else:
                    pos = start
        else:
            # Empty placeholders occur after MinerU merges columns.
            if b.kind != "text":
                missed += 1
            continue
        if pos < cursor:
            missed += 1
            continue
        b.raw_start = pos
        cursor = max(table_end, pos + (1 if b.kind in {"image", "chart"} else len(b.anchor)))
        aligned.append(b)

    blocks = []
    for i, b in enumerate(aligned):
        limit = aligned[i+1].raw_start if i + 1 < len(aligned) else len(md)
        b.text = md[b.raw_start:limit].rstrip()
        b.raw_end = b.raw_start + len(b.text)
        if b.kind in {"text", "title"} and _HEADING.sub("", b.text, count=1) != b.anchor:
            b.kind = "unmatched"
            missed += 1
        if b.kind == "table" and "</table>" not in b.text:
            missed += 1
        blocks.append(b)
    if missed or (blocks and md[:blocks[0].raw_start].strip()):
        report["warnings"].append("partial_alignment")
    return blocks


def _record(report, rule, blocks):
    report["repairs"].append(dict(type=rule, page=blocks[0].page,
                                  ids=[b.id for b in blocks], confidence="high"))


def _link_footnotes(records, blocks, report):
    """Reference even omitted MinerU footnotes, without injecting new text."""
    by_page = defaultdict(list)
    for b in blocks:
        if b.page and b.kind in {"text", "list"}:
            by_page[b.page].append(b)
    for note in records:
        if note.kind != "page_footnote":
            continue
        marker = _FOOTNOTE.match(note.anchor)
        if marker:
            references = [b.id for b in by_page.get(note.page, ()) if marker[0] in b.text]
            if len(references) == 1:
                report["footnotes"].append(dict(id=note.id, page=note.page, reference=references[0]))


def _author_columns(authors):
    # A row-major export of two or more name / institution / e-mail
    # columns. Require distinct aligned contact anchors before regrouping.
    contacts = sorted([b for b in authors if "@" in b.text and "\n" not in b.text],
                      key=lambda b: b.bbox[0])
    if len(contacts) < 2 or any(
        a.bbox[2] >= b.bbox[0] or abs(a.bbox[1] - b.bbox[1]) > 15
        for a, b in zip(contacts, contacts[1:])
    ):
        return authors
    groups = {c.id: [] for c in contacts}
    for b in authors:
        matches = [c for c in contacts if c.bbox[0] <= (b.bbox[0] + b.bbox[2]) / 2 <= c.bbox[2]]
        if len(matches) != 1:
            return authors
        groups[matches[0].id].append(b)
    return [b for group in groups.values() for b in sorted(group, key=lambda b: b.bbox[1])]


def _front(blocks, report):
    title = blocks[0]
    if title.kind != "title" or not title.bbox:
        return
    title.role = "document_title"
    abstract = next((b for b in blocks if _ABSTRACT.fullmatch(_HEADING.sub("", b.text))), None)
    if not abstract or not abstract.bbox:
        return
    abstract.role = "abstract"
    authors = [b for b in blocks if b.bbox and b.kind in {"text", "title"}
               and title.bbox[3] <= b.bbox[1] and b.bbox[3] <= abstract.bbox[1]]
    if not authors or not any(_AFFILIATION.search(b.text) for b in authors):
        return
    # A matching author band above the abstract may extend into columns
    # that MinerU emits only after the entire left body column.
    if not all(b in authors for b in blocks[1:blocks.index(abstract)]) or len(authors) > 100:
        return
    if any(b.text.endswith(("。", "!", "？", "?")) or len(b.text) > 500 for b in authors):
        return
    regrouped = _author_columns(authors)
    if blocks[1:1+len(authors)] != regrouped:
        if title.bbox[2] - title.bbox[0] < 500 or not any(
                a.bbox[2] < b.bbox[0] and a.bbox[1] < b.bbox[3] and b.bbox[1] < a.bbox[3]
                for a in authors for b in authors):
            return
        blocks[1:] = regrouped + [b for b in blocks[1:] if b not in authors]
        _record(report, "author_band", regrouped)
    for b in authors:
        b.role = "author_affiliation"
        if b.kind == "title" and _HEADING.match(b.text):
            b.text = _HEADING.sub("", b.text, count=1)
            _record(report, "author_heading", [b])


def _classify(blocks):
    section = ""
    for b in blocks:
        if b.kind == "title" and not b.role:
            title = _HEADING.sub("", b.text)
            if re.match(r"^(?:references\b|bibliography\b|参考文献)", title, re.I):
                section = "references"
            elif re.match(r"^(?:appendix\b|appendices\b|附录)", title, re.I):
                section = "appendix"
            elif section == "references":
                section = ""
        if section and not b.role:
            b.role = section
        if b.kind == "text" and b.bbox and b.bbox[1] > 650 and _COPYRIGHT.match(b.text):
            b.role = "copyright"
    for i, b in enumerate(blocks):
        if b.role != "copyright":
            continue
        for j, other in enumerate(blocks[i+1:i+4], i+1):
            if (other.kind != "text" or not other.bbox or other.page != b.page
                    or other.bbox[1] < b.bbox[3] or len(other.text) > 180):
                break
            if other.role == "copyright" or re.match(r"^(?:DOI:|ISBN)", other.text, re.I):
                for part in blocks[i+1:j+1]:
                    part.role = "copyright"


def _continuations(blocks, report):
    # Never interleave the two body columns by y. Cross a column/page
    # boundary only at a strong continuation and only over known floats.
    for i, left in enumerate(blocks):
        if left.kind != "text" or left.role or not left.bbox or not left.page:
            continue
        j = i + 1
        while j < len(blocks) and (blocks[j].kind in _FIGURES | _MARGINS or blocks[j].role == "copyright"):
            j += 1
        if j >= len(blocks):
            continue
        right = blocks[j]
        if right.kind != "text" or right.role or not right.bbox or not right.page:
            continue
        cross_page = right.page == left.page + 1 and left.bbox[3] >= 760 and right.bbox[1] <= (720 if j > i+1 else 230)
        cross_column = (left.page == right.page and left.bbox[2] < right.bbox[0]
                        and left.bbox[3] >= 650 and right.bbox[1] < left.bbox[1])
        if not (cross_page or cross_column):
            continue
        if len(left.text) < 12 or not re.search(r"[\w，,、]$", left.text):
            continue
        if not re.match(r"[a-z\u3400-\u9fff]", right.text):
            continue
        right.joined_to = left.id
        floats = blocks[i+1:j]
        if floats:
            blocks[i+1:j+1] = [right, *floats]
        _record(report, "page_continuation" if cross_page else "column_continuation", [left, right, *floats])


def normalize_markdown(markdown: str, archive: bytes | None) -> tuple[str, dict]:
    """Repair only evidenced boundaries, leaving the original archive intact."""
    report = dict(version=STRUCTURE_VERSION, status="insufficient", warnings=[], repairs=[],
                  blocks=[], discarded=[], footnotes=[], bbox_unit="page_1000",
                  raw_sha256=hashlib.sha256(markdown.encode()).hexdigest())
    records, report["source"] = _sidecar(archive, report["warnings"])
    if not records:
        report["warnings"].append("missing_layout")
        return markdown, report
    blocks = _align(markdown, records, report)
    if not blocks:
        report["warnings"].append("no_aligned_blocks")
        return markdown, report
    _link_footnotes(records, blocks, report)
    gaps = [markdown[a.raw_end:b.raw_start] for a, b in zip(blocks, blocks[1:])]
    prefix = markdown[:blocks[0].raw_start]
    suffix = markdown[blocks[-1].raw_end:]
    before = {b.id: i for i, b in enumerate(blocks)}
    if any(not b.bbox or not b.page for b in blocks):
        report["warnings"].append("incomplete_geometry")
    if any((a.page or 0) > (b.page or 0) for a, b in zip(blocks, blocks[1:])):
        report["warnings"].append("invalid_page_order")
    if not report["warnings"] or all(w.startswith(("invalid_content_list", "invalid_middle")) for w in report["warnings"]):
        front = [b for b in blocks if b.page == blocks[0].page]
        _front(front, report)
        blocks[:len(front)] = front
        _classify(blocks)
        _continuations(blocks, report)
    parts = [prefix]
    start = len(prefix)
    for i, b in enumerate(blocks):
        if i:
            gap = gaps[i-1]
            if b.joined_to:
                gap = "" if re.search(r"[\u3400-\u9fff，、]$", blocks[i-1].text) else " "
            parts.append(gap)
            start += len(gap)
        parts.append(b.text)
        report["blocks"].append(dict(id=b.id, page=b.page, bbox=b.bbox, type=b.kind,
                                     role=b.role or b.kind, before=before[b.id], after=i,
                                     raw_start=b.raw_start, raw_end=b.raw_end,
                                     start=start, end=start + len(b.text), joined_to=b.joined_to))
        start += len(b.text)
    normalized = "".join(parts) + suffix
    if report["repairs"]:
        report["status"] = "repaired"
    elif not report["warnings"]:
        report["status"] = "unchanged"
    return normalized, report
