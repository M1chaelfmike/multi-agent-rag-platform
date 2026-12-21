"""Conservative td-only bands and numbered caption ownership for F1.1."""
import re
from bisect import bisect_left

from .table_semantics import _NUMBER, _field

_YEAR = re.compile(r"(?:19|20)\d\d(?:[-–/]\d{2,4}|年|Q[1-4])?")
_VALUE = re.compile(r"^(?:[±+\-−(￥$]|\\|[0-9])")
_AXIS = re.compile(r"(?:model|metric|setting|method|measure|parameter|category|group|type|variable|score)\b", re.I)


def infer_header(grid):
    rows = grid.rows
    if len(rows) < 3 or grid.width < 3:
        return 0
    anchor = rows[0].cells[0]
    depth = anchor.height
    if depth > 3 or len(rows) < depth + 2 or anchor.width != 1:
        return 0
    band = [c for row in rows[:depth] for c in row.cells]
    if any(c.kind != "td" or c.scope or len(c.text) > 90 or c.row+c.height-1 > depth for c in band):
        return 0
    labels = [c.text for c in band[1:]]
    if not labels or not all(labels) or len(set(labels)) < 2:
        return 0
    data = rows[depth:depth+2]
    if any(not r.slots[0].text or r.group.startswith("tfoot") for r in data):
        return 0
    if all(_YEAR.fullmatch(v) for v in labels):
        # Require a series, not just two adjacent amounts that resemble years.
        return int((len(labels) >= 3 or _AXIS.match(anchor.text) is not None)
                   and bool(re.search(r"[^\W\d_]", anchor.text))
                   and not any(_YEAR.fullmatch(r.slots[0].text) for r in data)
                   and all(r.slots[0].text != anchor.text for r in data)
                   and all(any(c.text and not _YEAR.fullmatch(c.text) for c in r.cells[1:]) for r in data)
                   and [int(v[:4]) for v in labels] in (
                       list(range(int(labels[0][:4]), int(labels[0][:4])+len(labels))),
                       list(range(int(labels[0][:4]), int(labels[0][:4])-len(labels), -1))))
    if any(_VALUE.match(v) and not _YEAR.fullmatch(v) for v in labels):
        return 0
    if depth > 1 and not any(c.width > 1 for c in rows[0].cells):
        return 0
    evidence = (not anchor.text or _AXIS.match(anchor.text) or depth > 1
                or sum(v.endswith(".") and len(v) < 12 for v in labels) >= 2)
    if not evidence or _VALUE.match(anchor.text):
        return 0
    for row in data:
        values = [c.text for c in row.cells if c.col > 1 and c.text]
        if len(values) < 2 or sum(bool(_VALUE.match(v)) for v in values)*2 <= len(values):
            return 0
    return depth


def resolve_title(self, grid, context):
    """Settle competing main titles before continuation inheritance."""
    numbered = [f for f in grid.fields if f["role"] == "title" and _NUMBER.match(f["text"])]
    # Include titles omitted by the historical 'between tables' gap rule.
    for side, edge in ((-1, grid.start), (1, grid.end)):
        i = bisect_left(self.starts, edge) - (side < 0)
        while 0 <= i < len(self.starts):
            line = self.scan.lines[i]
            text = line.text.strip()
            if text:
                if _field(text) == "title" and _NUMBER.match(text) and not any(
                    a <= line.start < b for a, b in self.toc
                ):
                    if not any(f["span"][0] == line.start for f in numbered):
                        numbered.append(dict(role="title", text=text,
                                             span=[line.start, line.start+len(line.text)]))
                break
            i += side
    if not numbered:
        return

    def contains(block, span):
        return block["start"] <= span[0] and span[1] <= block["end"]

    owner = next((b for b in self.local.values() if b["type"] == "table"
                  and contains(b, context["span"])), None)
    local = [f for f in numbered if owner and contains(owner, f["span"])]
    candidates = local or numbered
    chosen = None
    # With no local owner, orient only an uninterrupted, numbered series
    # anchored by an outside caption. A lone shared gap stays unresolved.
    if not owner and len(self.tables) > 1:
        series = []
        for t in self.tables:
            if series and self.source[series[-1].end:t.start].strip().count("\n") > 1:
                break
            series.append(t)
        if len(series) == len(self.tables):
            gaps = [self.source[t.end:u.start].strip() for t, u in zip(series, series[1:])]
            before = self.source[:series[0].start].strip().splitlines()
            after = self.source[series[-1].end:].strip().splitlines()
            first = before[-1].strip() if before else ""
            last = after[0].strip() if after else ""
            if bool(_NUMBER.match(first)) != bool(_NUMBER.match(last)):
                labels = [first, *gaps] if _NUMBER.match(first) else [*gaps, last]
                numbers = [_NUMBER.match(v) for v in labels]
                if (all(m and m[1].isascii() and len(m[1]) <= 6 for m in numbers)
                        and all(_field(v) == "title" for v in labels)
                        and all(int(y[1]) == int(x[1])+1 for x, y in zip(numbers, numbers[1:]))):
                    target = next(text for text, t in zip(labels, series) if t.start == grid.start)
                    chosen = next((f for f in candidates if f["text"] == target), None)
    if len(candidates) == 1:
        field = candidates[0]
        a, b = field["span"]
        shared_gap = any(
            (t.end <= a and b <= grid.start and not self.source[t.end:a].strip())
            or (grid.end <= a and b <= t.start and not self.source[b:t.start].strip())
            for t in self.tables
        )
        foreign = any(z["type"] == "table" and z != owner and contains(z, field["span"])
                      for z in self.local.values())
        if not foreign and (local or not shared_gap):
            chosen = field
    if not chosen:
        grid.diagnostics.append("unresolved_numbered_title")
    keep = []
    for f in grid.fields:
        if f in numbered:
            continue
        if owner and not contains(owner, f["span"]) and any(
            z["type"] == "table" and z != owner and contains(z, f["span"]) for z in self.local.values()
        ):
            continue
        if f["role"] in ("units", "period") and any(
            title != chosen and title["span"][0] < f["span"][0] < grid.start for title in numbered
        ):
            continue
        keep.append(f)
    if chosen and not any(f["role"] == "title" for f in keep):
        keep.append(chosen)
    grid.fields = sorted(keep, key=lambda f: f["span"][0])
    context["fields"] = grid.fields
