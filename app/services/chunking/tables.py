"""Opt-in Native C: preserve source slices, derive bounded table views separately."""
from bisect import bisect_right
from collections import defaultdict
import re

from .contracts import TABLE_REV, TABLE_STRATEGY_REV
from .sections import SectionNative, _Sections
from .table_grid import visible
from .table_semantics import resolve_tables, row_titles, table_facts, reference_cells

_BREAKS = (
    re.compile(r"(?:\r?\n){2,}|</p\s*>|<br\s*/?>", re.I),
    re.compile(r"[。！？；]|[.!?;](?=\s)"),
    re.compile(r"\s+"),
)
_TAG_OR_IMAGE = re.compile(r"<[^>]+>|!\[[^\]\n]*\]\([^\n)]*\)")


def _boundaries(g):
    groups, rows, cells = [], [], []
    until = g.depth
    for i, row in enumerate(g.rows):
        if i:
            rows.append(row.start)
            if i >= until and i != g.depth:
                groups.append(row.start)
        for c in row.cells:
            until = max(until, i + c.height)
            if c.physical > 1:
                cells.append(c.start)
    return groups, rows, cells


def _slice(grid, source, a, b, *, row_cache=None):
    cells = []
    titles = {}
    refs = {}
    reference_map = {}
    diagnostics = list(grid.diagnostics)
    first = 0 if row_cache is None else bisect_right(grid.rows, a, key=lambda item: item.end)
    for index in range(first, len(grid.rows)):
        row = grid.rows[index]
        if row.start >= b:
            break
        if row.end <= a:
            continue
        if index >= grid.depth and not row.repeated:
            titles[str(index + 1)] = row_titles(grid, row)
            if references := reference_cells(grid, row):
                reference_map[str(index + 1)] = references
            markers = row_cache.get(row.start) if row_cache is not None else None
            if markers is None:
                markers = re.findall(r"\[\d+\]", source[row.start : row.end])
                if row_cache is not None:
                    row_cache[row.start] = markers
            if markers:
                refs[str(index + 1)] = markers
        for c in row.cells:
            if c.start >= b or c.end <= a:
                continue
            fragment = c.a < a or c.b > b
            left, right = max(c.a, a), min(c.b, b)
            if left > right:
                continue
            text = visible(source[left:right]) if fragment else c.text
            if fragment and "cell_fragment" not in diagnostics:
                diagnostics.append("cell_fragment")
            flags = {}
            if re.search(r"(?im)>\s*\*\*(?:图片解读|Image description)", text):
                flags["unverified"] = True
                diagnostics.append("unverified_inline_caption")
            if any(
                c.a <= m.start() < c.b for m in re.compile(r"!\[|<img\b", re.I).finditer(source, left, right)
            ):
                flags["image"] = True
            cells.append(
                dict(
                    **flags,
                    physical=[c.row, c.physical],
                    logical=[c.row, c.col],
                    height=c.height,
                    width=c.width,
                    span=[c.a, c.b],
                    part=[left, right],
                    text=text,
                    node_span=[c.start, c.end],
                    header=index < grid.depth or row.repeated,
                    fragment=fragment,
                    group=row.group.split(":")[0],
                )
            )
    return dict(
        width=grid.width,
        depth=grid.depth,
        headers=grid.headers,
        row_titles=titles,
        cells=cells,
        report_headings=[h for h in grid.heading if re.search(r"报表|资产负债表|利润表|现金流量表|权益变动表", h["title"])],
        row_refs=refs,
        reference_cells=reference_map,
        diagnostics=diagnostics,
        layout=grid.layout,
        continuation=grid.continuation,
    )


def _link_images(meta, g):
    for link in meta.get("image_links", []):
        start, end = link["image_span"]
        if not g.start <= start < end <= g.end:
            continue
        for i, row in enumerate(g.rows):
            if not row.start <= start < end <= row.end:
                continue
            for owner in row.cells:
                if not owner.a <= start < end <= owner.b:
                    continue
                link.update(
                    physical_cell=dict(link.get("physical_cell") or {}, row=owner.row, cell=owner.physical),
                    logical_cell=dict(
                        row=owner.row, column=owner.col, rowspan=owner.height, colspan=owner.width
                    ),
                    cell_span=[owner.a, owner.b],
                    column_paths=g.headers[owner.col - 1 : owner.col - 1 + owner.width],
                    related_rows=[
                        dict(
                            row=j + 1,
                            titles=row_titles(g, g.rows[j]),
                            peer_spans=[[c.a, c.b] for c in g.rows[j].cells if c is not owner],
                        )
                        for j in range(i, i + owner.height)
                    ],
                )
                break
            break


class _Tables(_Sections):
    def __init__(self, source, size, owners, report):
        super().__init__(source, size, owners, report)
        self.grids = resolve_tables(self, report)
        self.cuts = {g.start: _boundaries(g) for g in self.grids}
        self.by_start = {g.start: g for g in self.grids}
        self.forced = set()

    def cut(self, start, limit, proposed):
        for g in self.grids:
            if not g.rows or not g.start <= start < limit < g.end:
                continue
            for level, options in enumerate(self.cuts[g.start]):
                n = bisect_right(options, limit)
                if not n or options[n - 1] <= start:
                    continue
                edge = options[n - 1]
                # Keep the legend and short row label with the first piece of an oversized cell.
                if (
                    level == 1
                    and g.depth < len(g.rows)
                    and edge <= g.rows[g.depth].start
                    and edge - start < self.size // 3
                ):
                    continue
                if level == 2 and edge - start < self.size // 3:
                    continue
                return edge
            # A single cell exceeds the character budget. Do not parse a partial value as a fact.
            for m in _TAG_OR_IMAGE.finditer(self.source, start, g.end):
                if m.start() >= limit:
                    break
                if m.start() < limit < m.end() and m.start() > start:
                    limit = m.start()
                    break
            for pattern in _BREAKS:
                matches = list(pattern.finditer(self.source, start, limit))
                if matches and matches[-1].end() - start >= self.size // 3:
                    return matches[-1].end()
            self.forced.add(limit)
            return limit
        return super().cut(start, limit, proposed)

    def metadata(self, start, end, reason):
        meta = super().metadata(start, end, reason)
        table = meta.get("table_context")
        if table:
            g = self.by_start[table["span"][0]]
            grid = _slice(g, self.source, start, end, row_cache=getattr(self, "row_cache", None))
            for cell in grid["cells"]:
                if cell["fragment"]:
                    x, y = cell["part"]
                    for image in self.image_regions.values():
                        if image.start < y and x < image.end and not x <= image.start < image.end <= y:
                            cell["text"] = visible(
                                self.source[x : max(x, image.start)] + self.source[min(y, image.end) : y]
                            )
                            grid["diagnostics"].append("image_fragment")
            if start in self.forced or end in self.forced:
                grid["diagnostics"].append("forced_char_cut")
            meta["table_context"] = dict(table, fields=g.fields, header="", grid=grid)
            meta.pop("table_header", None)
            if g.rows:
                meta.pop("table_fragment", None)
                _link_images(meta, g)
        return meta


class TableNative(SectionNative):
    implementation_rev = TABLE_REV
    strategy_rev = TABLE_STRATEGY_REV
    layout_class = _Tables


def render_table(body, meta, context, fallback):
    """One compact column legend per slice. Preserve explicit slots, including blanks."""
    from app.services.retrieval_text import ASSET, _prose

    table = meta["table_context"]
    grid = table["grid"]
    if not grid["width"]:
        return fallback
    a, b = meta["source_span"]
    start, end = table["span"]
    before = _prose(body[: max(0, start - a)]).strip()
    after = _prose(body[max(0, end - a) :]).strip()
    lines = [before]
    lines.extend(
        f["text"]
        for f in table["fields"]
        if f["role"] == "title"
        and start <= f["span"][0] < f["span"][1] <= end
        and a <= f["span"][0]
        and f["span"][1] <= b
    )
    if context == "C":
        lines.append(f"[表格 {start}–{end}]")

    def render_row(items):
        if meta["structure_type"] == "table":
            return "|" + "|".join(item.replace("|", r"\|") for item in items) + "|"
        return " | ".join(items)

    images = {tuple(x["cell_span"]) for x in meta.get("image_links", []) if x.get("cell_span")}
    image_cells = {}
    if images:
        from .contracts import FIGURE_REV, BUDGET_REV, REPAIR_REV, COMPACT_REV
        if meta.get("implementation_rev") in (FIGURE_REV, BUDGET_REV, REPAIR_REV, COMPACT_REV):
            from .figure_evidence import render_cell
            image_cells = {
                tuple(cell["span"]): render_cell(body, meta, cell)
                for cell in grid["cells"] if tuple(cell["span"]) in images
            }
    if any(grid["headers"]):
        def legend(path):
            return " / ".join(image_cells.get(tuple(h["span"]), h["text"]) for h in path)
        lines.append(render_row(legend(path) for path in grid["headers"]))
    rows = defaultdict(dict)
    for cell in grid["cells"]:
        if cell["header"]:
            continue
        r, c = cell["logical"]
        rows[r][c] = cell
    for r, owners in rows.items():
        slots = [""] * grid["width"]
        for label in grid["row_titles"].get(str(r), []):
            slots[label["column"] - 1] = label["text"]
        for col, cell in owners.items():
            value = cell["text"]
            if tuple(cell["span"]) in images:
                value = image_cells.get(tuple(cell["span"]), value + " [图片]")
            if cell.get("unverified"):
                value = "[引用描述待核验] " + value
            if cell["fragment"]:
                value = "[单元格片段] " + value
            if cell["height"] > 1:
                value = f"[行{r}–{r+cell['height']-1}] " + value
            if cell["width"] > 1:
                value = f"[列{col}–{col+cell['width']-1}] " + value
            slots[col - 1] = value
        lines.append(render_row(slots))
    lines.append(after)
    return ASSET.sub("", "\n".join(x for x in lines if x)).strip()


def recover_table(row, snapshot=None):
    """Pure Context Builder input for one delivery-checked Chunk mapping."""
    from app.services.retrieval_text import recover_evidence

    result = recover_evidence(row, snapshot)
    table = result["table"]
    if table and table.get("grid"):
        result["facts"] = list(table_facts(table))
    return result
