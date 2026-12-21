"""Source-anchored table geometry. Slots point at owners, never at copied facts."""
from dataclasses import dataclass, field
from html import unescape
from html.parser import HTMLParser
import re

from .structures import _IMAGE

_TAG = re.compile(r"""<(?:[a-zA-Z/!])(?:[^<>"']|"[^"]*"|'[^']*')*>""")
_LINK = re.compile(r"\[([^\]\n]+)\]\((?:[^()\n]|\([^()\n]*\))*\)")
_AXIS = re.compile(
    r"^(?:项目|科目|指标|名称|类别|分类|品名|产品|型号|地区|业务|年度|期间|年份|报告期|序号|附注|图|图片|item|name|year|product)(?:名称|编号)?(?:[（(].*[）)])?$",
    re.I,
)
_VALUE_HEADER = re.compile(
    r"^(?:金额|营业收入|注释|数值|单位|说明|值|合并|本期.*|上期.*|期初.*|期末.*|(?:19|20)\d\d(?:年.*|Q[1-4]|[（(].*[）)])?|同比.*|环比.*|经营现金流)$"
)


def visible(raw):
    value = _IMAGE.sub("", raw)
    value = _LINK.sub(r"\1", value)
    value = re.sub(r"(?is)<(script|style)\b[^>]*>.*?</\1\s*>", "", value)
    value = re.sub(r"(?i)<(?:br\b[^>]*|/p)>", " ", value)
    return " ".join(unescape(_TAG.sub("", value)).replace(r"\|", "|").split())


@dataclass
class Cell:
    start: int
    end: int
    a: int
    b: int
    kind: str
    height: int = 1
    width: int = 1
    scope: str = ""
    row: int = 0
    physical: int = 0
    col: int = 0
    text: str = ""

    def ref(self):
        return dict(text=self.text, span=[self.a, self.b], row=self.row, column=self.col)


@dataclass
class Row:
    start: int
    end: int
    group: str
    cells: list = field(default_factory=list)
    slots: list = field(default_factory=list)
    repeated: bool = False


@dataclass
class Grid:
    start: int
    end: int
    rows: list = field(default_factory=list)
    width: int = 0
    schema: list = field(default_factory=list)
    depth: int = 0
    headers: list = field(default_factory=list)
    diagnostics: list = field(default_factory=list)
    caption: dict | None = None
    layout: dict | None = None
    fields: list = field(default_factory=list)
    continuation: dict | None = None
    heading: list = field(default_factory=list)

    def map_slots(self, source, infer_header=None):
        if not self.rows:
            raise ValueError("no_rows")
        for i, row in enumerate(self.rows):
            col = 0
            for j, c in enumerate(row.cells):
                while col < len(row.slots) and row.slots[col]:
                    col += 1
                c.row, c.physical, c.col = i + 1, j + 1, col + 1
                c.text = visible(source[c.a : c.b])
                if c.height == 0:
                    c.height = 1
                    while i + c.height < len(self.rows) and self.rows[i + c.height].group == row.group:
                        c.height += 1
                if c.width < 1 or col + c.width > 512 or i + c.height > len(self.rows):
                    raise ValueError("invalid_span")
                for target in self.rows[i : i + c.height]:
                    if target.group != row.group:
                        raise ValueError("span_crosses_group")
                    if len(target.slots) < col + c.width:
                        target.slots.extend([None] * (col + c.width - len(target.slots)))
                    if any(target.slots[col : col + c.width]):
                        raise ValueError("overlapping_span")
                    target.slots[col : col + c.width] = [c] * c.width
                col += c.width
            if i == 0:
                self.width = len(row.slots)
            if not self.width or len(row.slots) != self.width or None in row.slots:
                raise ValueError("inconsistent_width")
        for row in self.rows:
            if (
                row.group.startswith("thead")
                or row.group == "header"
                or (
                    row.cells
                    and all(c.kind == "th" and c.scope not in ("row", "rowgroup") for c in row.cells)
                    and not row.group.startswith("tfoot")
                )
            ):
                self.depth += 1
            else:
                break
        # All-td headers need corroboration from a recognised dimension AND other labels.
        first = self.rows[0].cells
        if (
            not self.depth
            and len(self.rows) > 1
            and len(first) > 1
            and _AXIS.fullmatch(first[0].text)
            and first[0].height < len(self.rows)
            and all(
                _VALUE_HEADER.fullmatch(c.text) or _AXIS.fullmatch(c.text)
                for band in self.rows[: first[0].height]
                for c in band.cells
            )
        ):
            self.depth = first[0].height
        if not self.depth and infer_header:
            self.depth = infer_header(self)
            if self.depth:
                self.diagnostics.append("inferred_td_header")
        if self.depth and any(
            c.row + c.height - 1 > self.depth for r in self.rows[: self.depth] for c in r.cells
        ):
            raise ValueError("header_overlaps_data")
        self.schema = [[(c.col, c.height, c.width) for c in row.cells] for row in self.rows[: self.depth]]
        if self.depth:

            def signature(row):
                return [(c.text, c.col, c.height, c.width) for c in row.cells]

            first_band = [signature(r) for r in self.rows[: self.depth]]
            for i, row in enumerate(self.rows[self.depth :], self.depth):
                if row.repeated or signature(row) != first_band[0]:
                    continue
                band = self.rows[i : i + self.depth]
                if [signature(r) for r in band] == first_band and all(
                    c.kind == "th" or r.group.startswith("thead") for r in band for c in r.cells
                ):
                    for item in band:
                        item.repeated = True
        for col in range(self.width):
            path = []
            for row in self.rows[: self.depth]:
                c = row.slots[col]
                if c.text and (not path or path[-1]["span"] != [c.a, c.b]):
                    path.append(c.ref())
            self.headers.append(path)
        if not self.depth:
            self.diagnostics.append("missing_header")


class _TableParser(HTMLParser):
    """Small strict structural grammar. Ignore inline formatting, fail closed on repair."""

    def __init__(self, grid, source):
        super().__init__(convert_charrefs=False)
        self.grid = grid
        self.source = source
        self.lines = [grid.start] + [m.end() for m in re.compile("\n").finditer(source, grid.start, grid.end)]
        self.opened = self.closed = False
        self.group = ""
        self.row = self.cell = self.caption_start = None

    def source_position(self):
        line, col = self.getpos()
        return self.lines[line - 1] + col

    def handle_starttag(self, tag, attrs):
        pos = self.source_position()
        inner = pos + len(self.get_starttag_text())
        if tag == "table":
            if self.opened:
                raise ValueError("nested_or_multiple_tables")
            self.opened = True
        elif not self.opened or self.closed:
            raise ValueError("outside_table")
        elif tag in ("thead", "tbody", "tfoot"):
            if self.group or self.row or self.caption_start:
                raise ValueError("invalid_row_group")
            self.group = f"{tag}:{pos}"
        elif tag == "caption":
            if self.row or self.caption_start or self.grid.caption:
                raise ValueError("invalid_caption")
            self.caption_start = inner
        elif tag == "tr":
            if self.row or self.caption_start:
                raise ValueError("nested_row")
            self.row = Row(pos, 0, self.group)
        elif tag in ("th", "td"):
            if not self.row or self.cell:
                raise ValueError("invalid_cell")
            options = dict(attrs)

            def size(name):
                raw = options.get(name, "1")
                if not raw or not re.fullmatch(r"[0-9]{1,5}", raw) or sum(k == name for k, v in attrs) > 1:
                    raise ValueError("invalid_span")
                return int(raw)

            self.cell = Cell(
                pos, 0, inner, 0, tag, size("rowspan"), size("colspan"), (options.get("scope") or "").lower()
            )

    def handle_endtag(self, tag):
        pos = self.source_position()
        stop = self.source.find(">", pos, self.grid.end) + 1
        if tag in ("td", "th"):
            if not self.cell or self.cell.kind != tag:
                raise ValueError("mismatched_cell")
            self.cell.end, self.cell.b = stop, pos
            self.row.cells.append(self.cell)
            self.cell = None
        elif tag == "tr":
            if not self.row or self.cell:
                raise ValueError("incomplete_row")
            self.row.end = stop
            self.grid.rows.append(self.row)
            self.row = None
        elif tag in ("thead", "tbody", "tfoot"):
            if not self.group.startswith(tag) or self.row:
                raise ValueError("mismatched_group")
            self.group = ""
        elif tag == "caption":
            if not self.caption_start:
                raise ValueError("invalid_caption")
            self.grid.caption = dict(
                role="title",
                text=visible(self.source[self.caption_start : pos]),
                span=[self.caption_start, pos],
            )
            self.caption_start = None
        elif tag == "table":
            if self.row or self.group or self.caption_start or self.closed:
                raise ValueError("incomplete_table")
            self.closed = True

    def handle_data(self, data):
        if data.strip() and not self.cell and not self.caption_start:
            raise ValueError("unplaced_text")


def _pipe(grid, source):
    for i, m in enumerate(re.compile(r"[^\r\n]+").finditer(source, grid.start, grid.end)):
        line = m[0]
        if chr(96) in line or any("|" in x[0] for x in _IMAGE.finditer(line)):
            raise ValueError("ambiguous_pipe")
        cuts = [x.start() for x in re.finditer(r"(?<!\\)\|", line)]
        if not cuts:
            raise ValueError("missing_divider")
        if line[: cuts[0]].strip():
            cuts.insert(0, -1)
        if line[cuts[-1] + 1 :].strip():
            cuts.append(len(line))
        if i == 1:
            if len(cuts) - 1 != len(grid.rows[0].cells):
                raise ValueError("divider_width")
            continue
        row = Row(m.start(), m.end(), "body" if i else "header")
        for left, right in zip(cuts, cuts[1:]):
            a, b = m.start() + left + 1, m.start() + right
            row.cells.append(Cell(a, b, a, b, "td" if i else "th"))
        grid.rows.append(row)


def parse_grid(source, region, infer_header=None):
    grid = Grid(region.start, region.end)
    try:
        if region.kind == "html_table":
            parser = _TableParser(grid, source)
            parser.feed(source[grid.start : grid.end])
            parser.close()
            if not parser.closed:
                raise ValueError("missing_table_close")
        else:
            _pipe(grid, source)
        grid.map_slots(source, infer_header)
    except (ValueError, AssertionError) as exc:
        return Grid(
            region.start,
            region.end,
            diagnostics=[str(exc) if isinstance(exc, ValueError) else "malformed_html"],
        )
    return grid
