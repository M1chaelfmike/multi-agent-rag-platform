"""Source-anchored Markdown structures common to all three splitters.

Boundaries are suggestions within each strategy's own budget. Nothing is
inserted into evidence. Continuations reference their parent and carry only
small context (header, opening fence or associated image identity).
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from hashlib import sha256
import re


_IMAGE = re.compile(r"!\[[^\]\r\n]*\]\(((?:[^()\r\n]|\([^()\r\n]*\))+)\)|<img\b[^>]*>", re.I)
_DISPLAY = re.compile(r"(?s)\$\$.*?\$\$|\\\[.*?\\\]|\\\([^\n]*?\\\)")
_DETAILS = re.compile(r"<details\b[^>]*>.*?</details\s*>", re.I | re.S)
_VLM = re.compile(
    r"(?im)^>[ \t]*\*\*(?:image description|图片解读(?:（AI 生成，待核验）)?|图片描述|图片说明)"
    r"[:：]?\*\*.*(?:\n>[^\n]*)*"
)
_CAPTION = re.compile(r"(?im)^(?:Fig(?:ure)?\.?|图)\s*[A-Z]?\d+[^\n]*")
_ROW = re.compile(r"(?is)<tr\b.*?</tr\s*>")
_CELL = re.compile(r"(?i)<t[hd]\b")
_ROWSPAN = re.compile(r'''(?i)\browspan\s*=\s*["']?(\d+)''')
_REF = re.compile(r"^(?:\d+\.?\s*)?(?:references|bibliography|参考文献)\b", re.I)


@dataclass(frozen=True)
class Region:
    start: int
    end: int
    kind: str
    cuts: tuple[int, ...] = ()
    header: str = ""
    fence: str = ""
    image: str = ""
    cells: tuple[int, ...] = ()


def _table(source, block):
    start, end = block.start, block.end
    cuts = []
    cells = []
    if block.kind == "html_table":
        # Keep every group connected by a rowspan together. A zero rowspan
        # extends through all remaining rows. Colspans stay in their row.
        until = 0
        header_end = None
        for i, row in enumerate(_ROW.finditer(source, start, end)):
            if i and i >= until:
                cuts.append(row.start())
            cells.extend(cell.start() for cell in list(_CELL.finditer(source, row.start(), row.end()))[1:])
            for span in _ROWSPAN.finditer(row[0]):
                length = int(span[1][:10])
                until = max(until, i + length if length else end)
            if re.search(r"(?i)<th\b", row[0]) or (i < until and not cuts):
                header_end = row.end()
            elif not i and len(row[0]) <= 512 and not re.search(r"(?i)colspan=", row[0]):
                # MinerU commonly emits td for every cell, including headers.
                # Avoid repeating a verbose data row as column names.
                labels = re.findall(r"(?is)<td\b[^>]*>(.*?)</td>", row[0])
                if len(labels) > 1 and all(len(label) <= 60 and not re.fullmatch(
                        r"[\d.,% +−-]+", label) for label in labels):
                    header_end = row.end()
            elif not cuts and header_end:
                header_end = row.end()
        header = source[start:header_end] if header_end and cuts else ""
    else:
        rows = list(re.finditer(r"[^\r\n]+", source[start:end]))
        cuts = [start + row.start() for row in rows[2:]]
        header = source[start:cuts[0]] if cuts else ""
    return Region(start, end, block.kind, tuple(cuts), header=header.strip(), cells=tuple(cells))


def _image_id(match):
    # Never copy a storage path, signed URL or arbitrary alt text into metadata.
    url = match[1] or match[0]
    name = re.search(r"(?i)([0-9a-f]{32,64})\.(?:jpg|jpeg|png|webp|gif)\b", url)
    return name[1] if name else sha256(url.encode()).hexdigest()


class Structures:
    def __init__(self, source, layout, *, infer_generated=True):
        self.source = source
        regions = []
        for block in layout.blocks:
            if block.kind == "code_block":
                fence = source[block.start:block.end].splitlines()[0]
                rows = [m.end() for m in re.compile("\n").finditer(source, block.start, block.end)]
                regions.append(Region(block.start, block.end, block.kind, tuple(rows[1:-1]), fence=fence))
            else:
                regions.append(_table(source, block))

        def outside_code(m):
            return not any(b.kind == "code_block" and b.start <= m.start() < b.end for b in layout.blocks)

        images = [Region(m.start(), m.end(), "image", image=_image_id(m))
                  for m in _IMAGE.finditer(source) if outside_code(m)]
        regions.extend(images)
        regions.extend(Region(m.start(), m.end(), "formula") for m in _DISPLAY.finditer(source)
                       if outside_code(m))
        self.sources = []
        # Keep the caption, optional description and MinerU disclosure attached
        # to a figure even when one component cannot fit a single chunk.
        media = list(images)
        for pattern, kind in ((_DETAILS, "mineru"), (_VLM, "vlm"), (_CAPTION, "caption")):
            if not infer_generated:
                if kind == "mineru":
                    continue
                if kind == "vlm":
                    # Preserve adjacent authored quotes without granting generated provenance.
                    kind = "quoted_description"
            for m in pattern.finditer(source):
                if not outside_code(m):
                    continue
                part = Region(m.start(), m.end(), kind)
                self.sources.append(part)
                media.append(part)
                regions.append(part)
        media.sort(key=lambda r: r.start)
        self.figures = []
        for i, item in enumerate(media):
            if item.kind != "image":
                continue
            end = item.end
            for j in range(i+1, len(media)):
                part = media[j]
                if part.kind == "image" or source[end:part.start].strip():
                    break
                end = max(end, part.end)
            self.figures.append(Region(item.start, end, "figure", image=item.image))
        self.regions = sorted(regions, key=lambda r: (r.start, -r.end))
        self.headings = [h for h in layout.headings if not any(
            r.start <= h.start < r.end for r in self.sources)]
        self.heading_starts = [h.start for h in self.headings]

    def cut(self, start, limit, proposed):
        """Move a cut to an intact block edge or a safe internal row boundary."""
        source = self.source
        if limit == len(source):
            return limit
        for region in self.figures:
            if region.start < limit < region.end and start < region.start and source[start:region.start].strip():
                return region.start
        for region in self.regions:
            a, b = region.start, region.end
            if not (a < limit < b or a < proposed < b):
                continue
            if b <= limit:
                return b
            if start < a and source[start:a].strip():
                return a
            if region.kind == "mineru":
                # Nested tables/fences take precedence over disclosure markup.
                continue
            index = bisect_right(region.cuts, limit)
            if index and region.cuts[index - 1] > start:
                return region.cuts[index - 1]
            index = bisect_right(region.cells, limit)
            if index and region.cells[index - 1] > start:
                return region.cells[index - 1]
            # Atomic region exceeds the hard budget. Prefer a word boundary
            # and explicitly mark the continuation, never truncate the source.
            tail = source[max(start, limit - 96):limit]
            gap = max(tail.rfind(" "), tail.rfind("\n"))
            return limit - len(tail) + gap + 1 if gap > len(tail) // 2 else limit
        return proposed

    def overlap_start(self, proposed, end):
        for region in self.regions:
            if region.start < proposed < region.end:
                return min(end, next((c for c in region.cuts if c >= proposed), region.end))
        return proposed

    def metadata(self, start, end, reason):
        source = self.source
        first = start
        while first < end and source[first].isspace():
            first += 1
        hi = bisect_right(self.heading_starts, first)
        path = list(self.headings[hi - 1].path) if hi else []
        regions = [r for r in self.regions if r.start < end and start < r.end]
        figures = [r for r in self.figures if r.start < end and start < r.end]
        kinds = list(dict.fromkeys(r.kind for r in regions))
        heading = any(start <= h.start < end for h in self.headings)
        if heading:
            kinds.insert(0, "heading")
        parent = next(iter(figures or regions), None)
        kind = next((r.kind for r in regions if r.kind in ("html_table", "table", "code_block", "formula")),
                    "image" if figures else "references" if any(_REF.match(x) for x in path)
                    else "caption" if regions else "heading" if heading else "paragraph")
        warnings, exclude = [], []
        sources = list(dict.fromkeys(r.kind for r in regions if r.kind in ("mineru", "vlm", "caption", "image")))
        meta = dict(heading_path=path, structure_type=kind, block_kinds=kinds or [kind],
                    parent_id=f"{parent.kind}:{parent.start}" if parent else None,
                    image_ids=[r.image for r in figures], sources=sources, warnings=warnings,
                    split_reason=reason, char_count=end-start, span_mode="continuous")
        for r in regions:
            if r.kind in ("mineru", "vlm"):
                meta.setdefault("generated_spans", []).append(
                    [max(0, r.start-start), min(end, r.end)-start, r.kind]
                )
                if not source[start:r.start].strip() and not source[r.end:end].strip():
                    meta["generated_by"] = r.kind
            partial = r.start < start or end < r.end and source[end:r.end].strip()
            if not partial:
                continue
            if r.kind == "image":
                exclude.append([max(0, r.start-start), min(end, r.end)-start])
                warnings.append("image_url_fragment")
            if r.kind in ("table", "html_table", "code_block", "formula"):
                meta["split_reason"] = "structure_continuation"
                if r.fence:
                    meta["code_fence"] = r.fence[:128]
                # Native evidence trims a separating line break. It remains a
                # safe line cut even though the break lies outside the slice.
                unsafe = any(
                    r.start < edge < r.end and edge not in r.cuts and source[edge:r.end].strip()
                    and not any(edge < c <= edge+2 and not source[edge:c].strip() for c in r.cuts)
                    for edge in (start, end)
                )
                if unsafe:
                    warnings.append(f"{r.kind}_budget_exception")
                    if r.kind == "html_table":
                        for i, row in enumerate(_ROW.finditer(source, r.start, r.end), 1):
                            if row.start() <= max(start, r.start) < row.end() or start <= row.start() < end:
                                cells = [c.start() for c in _CELL.finditer(source, row.start(), row.end())]
                                meta["table_fragment"] = dict(
                                    row=i, cell=max(1, bisect_right(cells, start)),
                                    continuation=start > row.start() and start not in cells,
                                )
                                break
                elif r.header and start > r.start:
                    if len(r.header) <= 1024:
                        meta["table_header"] = r.header
                    else:
                        warnings.append("see_parent_for_header")
        if exclude:
            meta["exclude_spans"] = exclude
        return meta
