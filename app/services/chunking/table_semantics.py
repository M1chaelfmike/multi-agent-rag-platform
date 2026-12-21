"""Evidence rules for financial dimensions and adjacent table fragments."""
from bisect import bisect_left, bisect_right
import re

from .table_context import _role
from .table_grid import parse_grid

_REPORT = re.compile(r"(?:合并|母公司|公司)?(?:资产负债表|利润表|现金流量表|损益表|(?:股东|所有者)权益变动表)")
_SCOPE = re.compile("母公司|合并")
_NUMBER = re.compile(r"^(?:表|Table)\s*([一二三四五六七八九十\d]+)(?!\d)", re.I)
_CONT = re.compile(r"(?:续表|接上表|[（(]续[）)]|\bcontinued\b)", re.I)
_CURRENCY = re.compile(r"人民币|美元|港币|港元|\b(?:USD|CNY|RMB|HKD)\b", re.I)
_UNIT = re.compile(r"百分点|百分比|[%％]|(?:百万元|亿元|万元|千元|(?<!美)(?<!港)(?<!单)元)(?!素|件|格|数据)")
_PERIOD = re.compile(
    r"(?:19|20)\d{2}(?:年(?:度|第?[一二三四1-4]季度|上半年|下半年|半年度?|[0-9]{1,2}月(?:[0-9]{1,2}日)?)?|Q[1-4]|[./-]\d{1,2}(?:[./-]\d{1,2})?)?|(?:本期|上期|期初|期末|本年度|上年度|上半年|下半年|半年度|第?[一二三四1-4]季度)"
)
_NOTE = re.compile(r"\[\d+\]")
_NOTE_COL = re.compile(r"^(?:附注|注释编号|附注编号|注号|Notes?)$", re.I)
_MARGIN = re.compile(r"^(?:第\s*\d+\s*页|page\s+\d+|[-–]\s*\d+\s*[-–])$", re.I)
_RATES = {"%", "％", "百分比", "百分点"}
_DIMENSION = re.compile(
    r"^(?:项目|科目|类别|产品|指标|业务|地区|期间|报告期|年份|年度|名称|型号|分类|item|product|name|year)(?:名称)?(?:[（(].*[）)])?$", re.I
)


def _field(text):
    if (
        _CONT.search(text)
        and len(text) <= 100
        and (_NUMBER.match(text) or _CONT.match(text) or _REPORT.match(text))
    ):
        return "continuation"
    if _REPORT.fullmatch(text):
        return "title"
    if re.fullmatch(r"(?:报告期[：:]\s*)?(?:19|20)\d{2}年(?:度|第?[一二三四1-4]季度|[上下]半年|半年度)?", text):
        return "period"
    return _role(text)


def _local_fields(layout, g, original):
    # A's fields remain authoritative for backward notes, e.g. ambiguous shared gaps.
    fields = list(original)
    if g.caption:
        fields.append(g.caption)
    pos = bisect_left(layout.starts, g.start) - 1
    pending = []
    while pos >= 0:
        line = layout.scan.lines[pos]
        pos -= 1
        text = line.text.strip()
        if not text:
            continue
        if any(a <= line.start < b for a, b in layout.toc):
            break
        role = _field(text)
        if role not in ("period", "units", "title", "continuation"):
            break
        pending.append(dict(role=role, text=text, span=[line.start, line.start + len(line.text)]))
        if role in ("title", "continuation"):
            break
    if any(f["role"] in ("title", "continuation") for f in pending) or not any(
        t.end <= g.start for t in layout.tables
    ):
        fields.extend(reversed(pending))
    # A labelled reference column may contain a bare number instead of a bracketed marker.
    note_columns = [i for i, p in enumerate(g.headers) if p and _NOTE_COL.fullmatch(p[-1]["text"])]
    if note_columns:
        numbers = {
            c.text for r in g.rows[g.depth :] for i in note_columns if (c := r.slots[i]).text.isdecimal()
        }
        pos = bisect_left(layout.starts, g.end)
        for line in layout.scan.lines[pos:]:
            text = line.text.strip()
            if not text:
                continue
            if _role(text) not in ("note", "source", "footnote"):
                break
            marker = _NOTE.search(text)
            if marker and marker[0][1:-1] in numbers:
                fields.append(
                    dict(role="footnote", text=text, span=[line.start, line.start + len(line.text)])
                )
    # Deduplicate by occurrence. A marker is not a new report title.
    fields = {f["span"][0]: f for f in fields if f["span"][0] < g.end or not _CONT.search(f["text"])}
    return [fields[a] for a in sorted(fields)]


def _signature(g):
    return [[h["text"] for h in path] for path in g.headers]


def _labels(g, pattern):
    return set(
        pattern.findall(
            "\n".join(
                f["text"] for f in g.fields if f["role"] in ("title", "units", "period", "continuation")
            )
        )
    )


def _bridge(source, prev, g):
    gap = source[prev.end : g.start]
    lines = [t.strip() for t in gap.splitlines() if t.strip()]
    marked = any(_field(x) == "continuation" for x in lines) or bool(
        g.caption and _CONT.search(g.caption["text"])
    )
    if any(
        _field(x) in ("title", "continuation", "units", "period")
        and not any(f["text"] == x for f in g.fields)
        for x in lines
    ):
        return "unassigned_declaration"
    if not (prev.width and g.width):
        return "unreliable_grid"
    if prev.heading != g.heading:
        return "different_section"
    prior_notes = {f["text"] for f in prev.fields if f["role"] in ("source", "note", "footnote")}
    if any(
        x not in prior_notes
        and not _MARGIN.fullmatch(x)
        and _field(x) not in ("title", "continuation", "units", "period")
        for x in lines
    ):
        return "intervening_content"
    if prev.width != g.width:
        return "column_count_conflict"
    if not any(prev.headers):
        return "no_prior_schema"
    repeated = g.depth and _signature(prev) == _signature(g) and prev.schema == g.schema
    if g.depth and not repeated:
        return "column_path_conflict"
    for pattern, reason in (
        (_SCOPE, "scope"),
        (_REPORT, "report"),
        (_CURRENCY, "currency"),
        (_UNIT, "unit"),
        (_PERIOD, "period"),
    ):
        a, b = _labels(prev, pattern), _labels(g, pattern)
        if a and b and a != b:
            return reason + "_conflict"

    def title(grid):
        return next((f["text"] for f in grid.fields if f["role"] == "title"), "")

    prior, current = title(prev), title(g)
    if current and current != prior and not _CONT.search(current):
        return "new_title"
    a = _NUMBER.match(prior)
    b = next((m for f in g.fields if (m := _NUMBER.match(f["text"]))), None)
    if b and (not a or a[1] != b[1]):
        return "table_number_conflict"
    numbered = bool(a and b)
    if numbered:
        rest = _CONT.sub("", b.string[b.end() :]).strip(" \t:：()（）")
        if rest and rest != prior[a.end() :].strip(" \t:：()（）"):
            return "title_conflict"
    aligned = False
    if prev.layout and g.layout:
        x, y = prev.layout, g.layout
        if y["page"] != x["page"] + 1:
            return "page_order_conflict"
        if any(abs(x["bbox"][k] - y["bbox"][k]) > 35 for k in (0, 2)):
            return "layout_width_conflict"
        aligned = x["bbox"][3] >= 700 and y["bbox"][1] <= 300
    if not (marked and (repeated or numbered or aligned) or aligned and repeated):
        return "insufficient_continuation_evidence"
    if not g.depth:
        for col, path in enumerate(prev.headers):
            # An explicitly numeric dimension drifting into a previously textual row key
            # may mean the continuation dropped a label column.
            if (
                path
                and path[-1]["text"] in ("项目", "指标", "科目")
                and re.fullmatch(r"[\d,.()]+", g.rows[0].slots[col].text)
            ):
                return "row_key_conflict"
        # A merged data band spanning distinct columns has no unambiguous mapping.
        if any(c.width > 1 for row in g.rows for c in row.cells):
            return "ambiguous_missing_header"
        if not all(prev.headers):
            return "incomplete_prior_schema"
        g.headers = prev.headers
        g.schema = prev.schema
        g.diagnostics.remove("missing_header")
    evidence = [
        name
        for ok, name in (
            (marked, "marker"),
            (numbered, "same_number"),
            (repeated, "matching_headers"),
            (aligned, "aligned_pages"),
        )
        if ok
    ]
    g.continuation = dict(
        continuation_of=[prev.start, prev.end],
        gap_span=[prev.end, g.start],
        evidence=evidence,
        previous_layout=prev.layout,
        root=prev.continuation["root"] if prev.continuation else [prev.start, prev.end],
    )
    local_roles = {f["role"] for f in g.fields}
    for f in prev.fields:
        if f["role"] in ("title", "period", "units", "source") and f["role"] not in local_roles:
            g.fields.append(dict(f, inherited_from=f.get("inherited_from", [prev.start, prev.end])))
    return None


def resolve_tables(layout, report):
    blocks = {}
    if report and report.get("source") and not report.get("warnings"):
        blocks = {
            b["start"]: b
            for b in report["blocks"]
            if b["type"] == "table"
            and b.get("id")
            and type(b.get("page")) is int
            and b["page"] > 0
            and isinstance(b.get("bbox"), list)
            and len(b["bbox"]) == 4
            and all(type(n) in (float, int) and 0 <= n <= 1000 for n in b["bbox"])
            and b["bbox"][0] < b["bbox"][2]
            and b["bbox"][1] < b["bbox"][3]
        }
    grids = []
    for region, context in zip(layout.tables, layout.contexts, strict=True):
        g = parse_grid(layout.source, region, getattr(layout, "infer_header", None))
        i = bisect_right(layout.heading_starts, g.start)
        g.heading = layout.paths[layout.heading_starts[i - 1]] if i else []
        block = blocks.get(g.start)
        if block and not layout.source[min(block["end"], g.end) : max(block["end"], g.end)].strip():
            g.layout = {k: block[k] for k in ("page", "bbox", "id")}
        g.fields = _local_fields(layout, g, context["fields"])
        if hasattr(layout, "resolve_title"):
            layout.resolve_title(g, context)
        if grids:
            issue = _bridge(layout.source, grids[-1], g)
            if issue:
                g.diagnostics.append(issue)
        elif any(f["role"] == "continuation" for f in g.fields):
            g.diagnostics.append("no_predecessor")
        grids.append(g)
    return grids


def reference_cells(grid, row):
    return [
        c.ref()
        for c in row.cells
        if grid.headers[c.col - 1] and _NOTE_COL.fullmatch(grid.headers[c.col - 1][-1]["text"])
    ]


def row_titles(grid, row):
    result = []
    if "inferred_td_header" in grid.diagnostics:
        # Preserve the original stub anchor through rowspans and cell splits.
        stub = row.slots[0]
        if stub.text and stub.width == 1 and len(stub.text) <= 160 and not re.fullmatch(r"[0-9.,% +-]+", stub.text):
            result.append(stub.ref())
    for col, c in enumerate(row.slots):
        if c.col != col + 1 or not c.text or len(c.text) > 160:
            continue
        label = grid.headers[col][-1]["text"] if grid.headers[col] else ""
        if c.kind == "th" and c.scope not in ("col", "colgroup") or _DIMENSION.fullmatch(label):
            if c.ref() not in result:
                result.append(c.ref())
    return result


def _choose(pattern, levels):
    for scope, items in levels:
        hits = [
            dict(value=m[0], span=f["span"], scope=scope) for f in items for m in pattern.finditer(f["text"])
        ]
        if hits:
            if len({x["value"] for x in hits}) != 1:
                return dict(value=None, conflict=hits)
            return hits[0]
    return None


def table_facts(table):
    """Pure slice-local semantic view. Cell text is source-derived, never generated."""
    grid = table["grid"]
    declarations = [f for f in table["fields"] if f["role"] in ("title", "units", "period")]
    titles = [f for f in table["fields"] if f["role"] == "title"]
    reports = titles + [dict(text=h["title"], span=h["span"]) for h in grid["report_headings"]]
    sources = [f for f in table["fields"] if f["role"] == "source" or re.search("来源[:：]", f["text"])]
    for cell in grid["cells"]:
        if (
            cell["header"]
            or cell["fragment"]
            or cell.get("unverified")
            or (cell.get("image") and not cell["text"])
        ):
            continue
        r, c = cell["logical"]
        row = grid["row_titles"].get(str(r), [])
        if any(x["span"] == cell["span"] for x in row):
            continue
        path = grid["headers"][c - 1] if cell["width"] == 1 else []
        if path and _NOTE_COL.fullmatch(path[-1]["text"]):
            continue
        # Do not attribute a merged measure to only its first row or first period.
        if cell["height"] > 1:
            row = []
        local = declarations if cell["height"] == cell["width"] == 1 else []
        levels = [("cell", [cell]), ("axis", row + path), ("table", local)]
        unit = _choose(_UNIT, levels)
        currency = _choose(_CURRENCY, levels)
        # A bare amount is not a year. Year labels must belong to an axis or declaration.
        dated = [cell] if re.match(r"^(?:19|20)\d{2}年[^：: ]{0,8}[：: ]", cell["text"]) else []
        period = _choose(_PERIOD, [("cell", dated), ("axis", path + row), ("table", local)])
        report_period = _choose(_PERIOD, [("table", declarations)])
        scope = _choose(_SCOPE, [("axis", path + row), ("table", reports)])
        if currency and currency.get("scope") == "cell" and unit and unit.get("scope") == "table":
            default = _choose(_CURRENCY, [("table", declarations)])
            if default and currency["value"] != default["value"]:
                unit = None
        rate = any(re.search(r"同比|环比|百分比|百分点|%", f["text"]) for f in row + path)
        if (
            unit
            and unit.get("value") in _RATES
            or rate
            and (not unit or unit.get("scope") in (None, "table"))
        ):
            currency = None
            if unit and unit.get("scope") == "table":
                unit = None
        refs = set(_NOTE.findall(" ".join(x["text"] for x in [*row, *path, cell])))
        references = grid["reference_cells"].get(str(r), []) if cell["height"] == 1 else []
        for ref in references:
            if ref["text"].isdecimal():
                refs.add("[" + ref["text"] + "]")
            refs.update(_NOTE.findall(ref["text"]))
        if not path and not row:
            refs.update(grid["row_refs"].get(str(r), []))
        notes = [
            f
            for f in table["fields"]
            if f["role"] in ("note", "footnote")
            and (not _NOTE.search(f["text"]) or refs.intersection(_NOTE.findall(f["text"])))
        ]
        yield dict(
            cell=cell,
            row_titles=row,
            column_path=path,
            unit=unit,
            currency=currency,
            period=period,
            table_span=table["span"],
            titles=titles,
            report_scope=scope,
            report_period=report_period,
            sources=sources,
            notes=notes,
            references=references,
            missing=cell["text"].strip() in ("", "-", "—", "–", "--"),
        )
