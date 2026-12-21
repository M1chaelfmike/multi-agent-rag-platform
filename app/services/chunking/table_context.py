"""Local evidence for Native S7.9 tables. All coordinates refer to the same Markdown."""
from bisect import bisect_left
import re

from .structures import _ROW, _IMAGE

_TITLE = re.compile(
    r"^(?:(?:表\s*[一二三四五六七八九十\d]+|Table\s+\d+)(?:\b.*|(?:合并|母公司)?(?:资产负债表|利润表|现金流量表))|"
    r"(?:合并|母公司|公司)?(?:资产负债表|利润表|现金流量表|损益表|所有者权益变动表)(?:[（(].*?[）)])?)$",
    re.I,
)
_UNITS = re.compile(
    r"^(?:(?:金额|货币|计量)?单位|币种|Currency|Unit[s]?)\s*[:：]\s*\S|"
    r"^(?:人民币|美元|港币|USD|CNY|RMB)(?:\s*(?:单位\s*[:：])?\s*(?:百万元|亿元|万元|千元|元|million))?$",
    re.I,
)
_PERIOD = re.compile(r"^(?:报告期(?:间)?\s*[:：]\s*\S|(?:截至\s*)?(?:19|20)\d{2}(?:年|年度|[./-])[\d年月日度 ./至—-]*$)")
_NOTE = re.compile(r"^(?:表注|注释?|脚注|Notes?|Footnote)\s*(?:\[\d+\]|\d+)?\s*[:：]", re.I)
_SOURCE = re.compile(r"^(?:数据来源|资料来源|来源|Source)\s*[:：]", re.I)
_FOOT = re.compile(r"^(\[\d+\]|[*†‡])\s+\S")
_CELL = re.compile(r"(?is)<(td|th)\b([^>]*)>(.*?)</\1\s*>")
_SPAN = re.compile(r"""(?i)\b(rowspan|colspan)\s*=\s*["']?(\d+)""")


def _role(text):
    if len(text) > 256 or _IMAGE.search(text) or "|" in text or "<" in text:
        return None
    for pattern, name in (
        (_TITLE, "title"),
        (_UNITS, "units"),
        (_PERIOD, "period"),
        (_NOTE, "note"),
        (_SOURCE, "source"),
        (_FOOT, "footnote"),
    ):
        if pattern.match(text):
            return name
    return None


def _header(source, table):
    if table.kind != "html_table":
        return table.header
    # A th in a body row may label that row. Never copy the intervening data
    # into every continuation when a parser uses row headers throughout.
    end = None
    for row in _ROW.finditer(source, table.start, table.end):
        if not re.search(r"(?i)<th\b", row[0]) or re.search(r"(?i)<td\b", row[0]):
            break
        end = row.end()
    if end:
        return source[table.start : end].strip()
    return "" if re.search(r"(?i)<th\b", table.header) else table.header


def contexts(source, layout, tables):
    """Only an uninterrupted run of recognized labels may join a table.

    A gap touching two tables is ambiguous. Notes/sources point backward.
    A new named report followed by units/period points forward. Never share a gap.
    """
    starts = [line.start for line in layout.lines]
    bounds = {b.start for b in layout.blocks}
    result = []
    for table in tables:
        first = bisect_left(starts, table.start)
        last = bisect_left(starts, table.end)
        fields = []
        data = source[table.start : table.end]
        for direction, pos in ((-1, first - 1), (1, last)):
            run = []
            while 0 <= pos < len(starts):
                line = layout.lines[pos]
                text = line.text.strip()
                if text:
                    role = _role(text)
                    if line.start in bounds or not role:
                        break
                    run.append(dict(role=role, text=text, span=[line.start, line.start + len(line.text)]))
                pos += direction
            between = 0 <= pos < len(starts) and any(
                other.start <= starts[pos] < other.end for other in tables if other != table
            )
            if direction < 0:
                run.reverse()
            if between:
                split = next((i for i, f in enumerate(run) if f["role"] == "title"), len(run))
                if direction < 0:
                    run = run[split:] if any(f["role"] in ("period", "units") for f in run[split:]) else []
                else:
                    run = run[:split]
            for field in reversed(run) if direction < 0 else run:
                role, text = field["role"], field["text"]
                if direction < 0 and role in ("note", "source", "footnote"):
                    break
                if direction > 0 and between and role not in ("note", "source", "footnote"):
                    break
                marker = re.match(r"^(?:注|脚注)?(\[\d+\]|[*†‡])", text)
                if marker and marker[1] not in data:
                    break
                if role == "title" and any(f["role"] == "title" for f in fields):
                    break
                fields.append(field)
        fields.sort(key=lambda f: f["span"][0])
        result.append(dict(span=[table.start, table.end], fields=fields, header=_header(source, table)))
    return result


def cell_at(source, table, image):
    """One-based physical coordinates only. No logical column inference across merged cells."""
    start, end = table.start, table.end
    if table.kind == "html_table":
        data = source[start:end]
        if len(re.findall(r"(?i)<table\b", data)) != 1 or not re.search(r"(?i)</table\s*>", data):
            return None
        rows = list(_ROW.finditer(source, start, end))
        if not len(rows) == len(re.findall(r"(?i)<tr\b", data)) == len(re.findall(r"(?i)</tr\s*>", data)):
            return None
        for row, match in enumerate(rows, 1):
            if not match.start() <= image.start < match.end():
                continue
            cells = list(_CELL.finditer(source, match.start(), match.end()))
            if (
                not len(cells)
                == len(re.findall(r"(?i)<t[dh]\b", match[0]))
                == len(re.findall(r"(?i)</t[dh]\s*>", match[0]))
            ):
                return None
            for cell, value in enumerate(cells, 1):
                if value.start(3) <= image.start and image.end <= value.end(3):
                    spans = {k.lower(): int(n) for k, n in _SPAN.findall(value[2]) if len(n) <= 9}
                    return dict(row=row, cell=cell, **spans)
        return None
    # Count physical Markdown rows excluding the divider. Reject ambiguous inline pipes.
    lines = list(re.finditer(r"[^\r\n]+", source[start:end]))

    def columns(line):
        if chr(96) in line or any("|" in m[0] for m in _IMAGE.finditer(line)):
            return []
        cuts = [m.start() for m in re.finditer(r"(?<!\\)\|", line)]
        if not cuts:
            return []
        if line[: cuts[0]].strip():
            cuts.insert(0, -1)
        if line[cuts[-1] + 1 :].strip():
            cuts.append(len(line))
        return cuts

    width = len(columns(lines[0][0]))
    if width < 3 or len(lines) < 2 or len(columns(lines[1][0])) != width:
        return None
    for i, match in enumerate(lines):
        offset = start + match.start()
        if i == 1 or not offset <= image.start < offset + len(match[0]):
            continue
        cuts = columns(match[0])
        if len(cuts) != width:
            return None
        for cell, (left, right) in enumerate(zip(cuts, cuts[1:]), 1):
            if offset + left < image.start and image.end <= offset + right:
                return dict(row=max(1, i), cell=cell)
    return None
