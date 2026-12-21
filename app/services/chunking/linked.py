"""K2 indexes contiguous evidence and links derived material in the same MarkdownVersion."""
from bisect import bisect_left, bisect_right
from dataclasses import replace
from hashlib import sha256
import re

from .structures import Structures

_GENERATED = re.compile(
    r"<details>\s*<summary>(?:flowchart|text_image|line|bar|heatmap|pie|scatter|mermaid)"
    r"</summary>\s*\S.*</details>", re.S | re.I,
)
_NUMBERED = re.compile(r"^(?:Appendix\s+)?((?:[A-Z]|\d+)(?:\.\d+)*)[.:]?\s+\S")
_CITATION = re.compile(r"(?i)^(?:(?:ACM|IEEE)\s+)?(?:reference format|how to cite|cite as)\s*[:：]?$")
_COPYRIGHT = re.compile(r"(?i)^(?:permission to make (?:digital|hard)|copyright\b|©\s*\d{4})")
_CONTENT = re.compile(r"\S")


def _hierarchy(headings):
    """Use only an active, exact parent prefix. Never invent missing levels."""
    stack = []
    numbers = {}
    for heading in headings:
        match = _NUMBERED.match(heading.title)
        key = tuple(match[1].split(".")) if match else ()
        while stack and stack[-1].level >= heading.level:
            stack.pop()
        parent = stack[-1].path if stack else ()
        if len(key) > 1 and key[:-1] in numbers:
            parent = numbers[key[:-1]]
        path = (*parent, heading.title) if not _CITATION.match(heading.title) else ()
        item = replace(heading, path=path)
        stack.append(item)
        numbers = {k: p for k, p in numbers.items() if k == key[:len(k)] and len(k) < len(key)}
        if key:
            numbers[key] = path
        yield item


def _disclosures(structures):
    """Only a complete recognized MinerU disclosure following the same image's VLM."""
    source = structures.source
    descriptions = {r.end: r for r in structures.sources if r.kind == "vlm"}
    for region in structures.sources:
        if region.kind != "mineru" or not _GENERATED.fullmatch(source, region.start, region.end):
            continue
        pos = region.start
        while pos and source[pos - 1].isspace():
            pos -= 1
        description = descriptions.get(pos)
        if not description:
            continue
        for figure in structures.figures:
            if figure.start <= description.start and region.end <= figure.end:
                yield dict(kind="mineru", start=region.start, end=region.end,
                           image_id=figure.image, sha256=sha256(source[region.start:region.end].encode()).hexdigest())
                break


class LinkedStructures(Structures):
    def __init__(self, source, layout, *, infer_generated=True):
        super().__init__(source, layout, infer_generated=infer_generated)
        self.headings = list(_hierarchy(self.headings))
        self.attachments = {a["start"]: a for a in _disclosures(self)}
        self.edges = sorted(self.attachments)
        self.images = {r.start: r.end for r in self.regions if r.kind == "image"}

    def resume(self, start, previous_end):
        # Do not overlap a disclosure or emit its separator on its own.
        index = bisect_left(self.edges, previous_end)
        if index < len(self.edges):
            edge = self.edges[index]
            if not _CONTENT.search(self.source, previous_end, edge):
                after = self.attachments[edge]["end"]
                return after if _CONTENT.search(self.source, after) else len(self.source)
        return start

    def only_headings(self, start, end):
        index = bisect_left(self.heading_starts, start)
        pos = start
        while index < len(self.headings):
            heading = self.headings[index]
            if heading.start >= end or self.source[pos:heading.start].strip():
                break
            pos = heading.end
            index += 1
        return pos > start and not self.source[pos:end].strip()

    def section_edges(self, boundaries):
        edges = []
        for edge in sorted(boundaries):
            if edge < len(self.source) and edges and self.only_headings(edges[-1], edge):
                continue
            edges.append(edge)
        return edges

    def cut(self, start, limit, proposed):
        source = self.source
        index = bisect_right(self.edges, start)
        if index < len(self.edges) and self.edges[index] <= limit:
            return self.edges[index]
        end = super().cut(start, limit, proposed)
        # Keep the heading or image reference with the first body words.
        while end < limit and (self.only_headings(start, end) or any(
            start <= a < b <= end and not source[b:end].strip()
            and (not source[start:a].strip() or self.only_headings(start, a))
            for a, b in self.images.items()
        )):
            body = end
            while body < limit and source[body].isspace():
                body += 1
            if body == limit:
                break
            space = max(source.rfind(" ", body, limit), source.rfind("\n", body, limit))
            end = super().cut(body, limit, space + 1 if space > body else limit)
        return end

    def metadata(self, start, end, reason):
        meta = super().metadata(start, end, reason)
        first = bisect_right(self.heading_starts, start) - 1
        last = bisect_left(self.heading_starts, end)
        # Prefer the section carrying most of the body over a short overlap.
        # Preserve the leading document title across consecutive title lines.
        sections = self.headings[max(first, 0):last]
        if len(sections) > 1 and not (start == 0 and self.only_headings(start, sections[1].start)):
            candidates = []
            for i, heading in enumerate(sections):
                stop = sections[i+1].start if i+1 < len(sections) else end
                text = self.source[max(start, heading.end):stop].strip()
                if text and heading.path:
                    candidates.append((len(text), heading.path))
            if candidates:
                meta["heading_path"] = list(max(candidates, key=lambda p: p[0])[1])
            meta["section_paths"] = [list(h.path) for h in sections if h.path]
        if _COPYRIGHT.match(self.source[start:end].lstrip()) and len(sections) <= 1:
            meta["heading_path"] = []
        # Native trims separating newlines. Attach the disclosure to its VLM once.
        pos = end
        while pos < len(self.source) and self.source[pos].isspace():
            pos += 1
        if pos in self.attachments and "vlm" in meta["sources"]:
            meta["attached_spans"] = [self.attachments[pos]]
            meta["sources"].append("mineru")
            meta["discontinuous"] = True
        return meta


def validate_attachments(markdown, chunks):
    """Verify coverage and ownership against source, independently of caller metadata."""
    from .recursive import _analyze_source

    expected = {a["start"]: a for a in _disclosures(Structures(markdown, _analyze_source(markdown)))}
    cursor = floor = 0
    for index, chunk in enumerate(chunks):
        start, end = chunk.span["start"], chunk.span["end"]
        if (chunk.seq != index or markdown[cursor:start].strip() or end <= cursor or start < floor
                or chunk.text != markdown[start:end]):
            raise ValueError("invalid chunk coverage")
        cursor = end
        spans = chunk.metadata.get("attached_spans", [])
        if not isinstance(spans, list):
            raise ValueError("invalid attachment list")
        for span in spans:
            if (not isinstance(span, dict) or type(span.get("start")) is not int
                    or type(span.get("end")) is not int or expected.pop(span["start"], None) != span
                    or cursor > span["start"] or markdown[cursor:span["start"]].strip()
                    or not chunk.text.strip() or "vlm" not in chunk.metadata.get("sources", [])
                    or span["image_id"] not in chunk.metadata.get("image_ids", [])
                    or not chunk.metadata.get("discontinuous")):
                raise ValueError("invalid figure attachment")
            cursor = floor = span["end"]
    if expected or markdown[cursor:].strip():
        raise ValueError("incomplete chunk coverage")
