"""Bounded descent over one Native structural span. All cuts refer to source offsets."""
from bisect import bisect_left, bisect_right
import re
import unicodedata

from app.services.projection_budget import BudgetExceeded

LINK = re.compile(r"(?<!!)\[([^\]\r\n]*)\]\((?:[^()\r\n]|\([^()\r\n]*\))+\)|https?://[^\s<>，。；！？]+", re.I)
_PARAGRAPH = re.compile(r"\r?\n[ \t]*\r?\n|</p\s*>|<br\s*/?>", re.I)
_ITEM = re.compile(r"\n(?=[ \t]*(?:[-+*]|\d+[.)、]|\[\d+\]|第[一二三四五六七八九十百千万零〇\d]+条)\s*)")
_SENTENCE = re.compile(r"[。！？]+|[.!?]+(?=\s)")
_LINE = re.compile(r"\n")
_PHRASE = re.compile(r"[，；、：]|[,;:](?=\s)")
_SPACE = re.compile(r"\s+")
_TAG = re.compile(r"</?[a-zA-Z][^<>]*>")
_NUMBER = re.compile(r"[\s()（）%％+.,\-−\d]+")
_LEVELS = (
    ("paragraph", _PARAGRAPH),
    ("item", _ITEM),
    ("sentence", _SENTENCE),
    ("line", _LINE),
    ("phrase", _PHRASE),
    ("space", _SPACE),
)


def safe(text, p, flag_interiors=None):
    """Never cut through a combining sequence, CRLF, modifier, flag pair or joiner."""
    if p <= 0 or p >= len(text):
        return True
    prev, nxt = text[p - 1 : p + 1]
    if prev == "\r" and nxt == "\n" or "\u200d" in (prev, nxt):
        return False
    if unicodedata.category(nxt).startswith("M") or "\U0001f3fb" <= nxt <= "\U0001f3ff":
        return False
    if "\U0001f1e6" <= prev <= "\U0001f1ff" and "\U0001f1e6" <= nxt <= "\U0001f1ff":
        if flag_interiors is not None:
            return p not in flag_interiors
        # Regional indicators are paired from the beginning of the run.
        j = p - 1
        while j and "\U0001f1e6" <= text[j - 1] <= "\U0001f1ff":
            j -= 1
        return (p - j) % 2 == 0
    return True


def barriers(seed, layout):
    """Keep asset syntax, monetary cells, references and tag attributes atomic."""
    meta = seed.metadata
    if meta.get("vlm_source") or meta["structure_type"] in ("code_block", "formula"):
        return []
    ranges = [tuple(x["image_span"]) for x in meta.get("image_links", [])]
    ranges.extend(tuple(x["span"]) for x in meta.get("figure_refs", []) if x["kind"] == "explicit")
    ranges.extend(map(tuple, meta.get("link_spans", [])))
    a, b = meta["source_span"]
    ranges.extend(m.span() for m in _TAG.finditer(layout.source, a, b))
    table = meta.get("table_context")
    if table:
        ranges.extend(m.span() for m in LINK.finditer(layout.source, a, b) if m[1] is not None)
        for cell in table["grid"]["cells"]:
            if cell["header"] or _NUMBER.fullmatch(cell["text"]):
                ranges.append(tuple(cell["node_span"]))
        ranges.extend(tuple(f["span"]) for f in table["fields"])
    merged = []
    for x, y in sorted(ranges):
        if merged and merged[-1][1] > x:
            merged[-1] = (merged[-1][0], max(merged[-1][1], y))
        else:
            merged.append((x, y))
    return merged


class Cuts:
    def __init__(self, seed, layout, adapter):
        self.a, self.b = seed.metadata["source_span"]
        self.text = seed.text
        self.kind = seed.metadata["structure_type"]
        self.table = seed.metadata.get("table_context")
        spans = barriers(seed, layout)
        self.ends = [t.end + self.a for t in adapter.encode(seed.text)]
        flags = {m.start() + 1 for m in re.finditer(r"[\U0001f1e6-\U0001f1ff]{2}", self.text)}
        self.tokens = []
        i = 0
        for p in self.ends:
            while i < len(spans) and spans[i][1] <= p:
                i += 1
            if i < len(spans) and spans[i][0] < p < spans[i][1]:
                continue
            if (not self.tokens or self.tokens[-1] != p) and safe(self.text, p - self.a, flags):
                self.tokens.append(p)
        # A merged BPE token may straddle a legal structure boundary. Re-encode
        # the actual slice, never reconstruct the source by decoding a token ID.
        if spans:
            self.tokens = sorted(
                set(self.tokens).union(
                    p
                    for pair in spans
                    for p in pair
                    if self.a < p <= self.b and safe(self.text, p - self.a, flags)
                )
            )
        self.levels = []
        self.first_data = self.a
        if self.table:
            grid = layout.by_start[self.table["span"][0]]
            if grid.depth < len(grid.rows):
                self.first_data = grid.rows[grid.depth].start
            cuts = layout.cuts[grid.start]
            for name, points in zip(("row_group", "row", "cell"), cuts):
                self.levels.append((name, points))
        levels = _LEVELS
        if self.kind in ("code_block", "formula"):
            levels = (("line", _LINE), ("space", _SPACE))

        def legal(offset):
            i = bisect_left(spans, (offset,)) - 1
            return (i < 0 or spans[i][1] <= offset) and safe(self.text, offset - self.a, flags)

        for name, pattern in levels:
            positions = [m.end() + self.a for m in pattern.finditer(self.text) if legal(self.a + m.end())]
            if positions:
                self.levels.append((name, positions))
        self.reason = "TABLE_CONTEXT" if self.table else "INDIVISIBLE_SOURCE"

    def boundary(self, start, cap):
        """Select the highest-priority usable boundary under this window."""
        for label, points in self.levels:
            n = bisect_right(points, cap)
            if not n or points[n - 1] <= start:
                continue
            point = points[n - 1]
            if self.table and point <= self.first_data:
                continue
            if label not in ("row_group", "row") and point - start < (cap - start) // 3:
                continue
            return label, point
        return "token", cap

    def plan(self, make, target, maximum, minimum):
        start = self.a
        previous = None
        while start < self.b:
            index = bisect_right(self.ends, start)
            first = bisect_right(self.tokens, start)
            if first == len(self.tokens) or index == len(self.ends):
                raise BudgetExceeded(self.reason, dict(start=start, max_tokens=maximum))
            hi = bisect_right(self.tokens, self.ends[min(index + target, len(self.ends)) - 1]) - 1
            if len(self.ends) - index <= target + minimum:
                hi = len(self.tokens) - 1
            hi = max(first, hi)
            if self.table and self.levels[0][1]:
                # HTML can cost many raw tokens per visible column. Try a complete
                # logical group before relaxing it to rows and then cells.
                positions = self.levels[0][1]
                n = bisect_right(positions, start)
                group_end = positions[n] if n < len(positions) else self.b
                if group_end <= self.ends[min(index + maximum * 3, len(self.ends)) - 1]:
                    hi = max(hi, bisect_right(self.tokens, group_end) - 1)
            tries = 0
            hard_seen = False
            while hi >= first:
                cap = self.tokens[hi]
                if cap == self.b:
                    label, cut = "end", cap
                else:
                    label, cut = self.boundary(start, cap)
                if not self.text[start - self.a : cut - self.a].strip():
                    start = cut
                    break
                candidate, count, byte_count = make(start, cut, label, previous)
                tries += 1
                hard = count > maximum or byte_count > 32768
                if not hard and (
                    count <= target or label in ("row_group", "row", "cell", "end") or hi == first
                ):
                    candidate.metadata["split"] = dict(
                        level=label,
                        attempts=tries,
                        cause="projection_limit" if hard_seen else "target",
                        parent=[self.a, self.b],
                        continuation=start != self.a,
                        incomplete=cut != self.b or start != self.a,
                    )
                    yield candidate
                    start = cut
                    previous = candidate if label == "token" else None
                    break
                hard_seen |= hard
                # A strict decrease, even for non-monotonic token counts or
                # non-shrinking headers. Do not repeatedly scan the whole suffix.
                ceiling = bisect_left(self.tokens, cut) - 1
                ratio = min(0.9, target / max(count, 1), 32768 / max(byte_count, 1))
                hi = min(ceiling, first + int((hi - first) * ratio))
            else:
                raise BudgetExceeded(self.reason, dict(start=start, max_tokens=maximum, attempts=tries))
