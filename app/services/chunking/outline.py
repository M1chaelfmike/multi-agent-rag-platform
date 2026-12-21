"""Source-based section scan for the opt-in Native B revision."""
from collections import Counter
from dataclasses import dataclass
import re

from .recursive import _Heading

_TOC = re.compile(
    r"(?:目\s*录|图目[录次]|表目[录次]|contents|table of contents|list of (?:figures|tables))(?:\s*[（(]?续[）)]?)?", re.I
)
_LINK = re.compile(r"\[([^\]]+)\]\(#[^)]+\)")
_PAGE = re.compile(r"(?P<leader>[.…·_]{2,}|(?:\.\s+){3,})?\s*(?P<page>\d{1,5}|[ivxlcdm]{1,7})$", re.I)
_MARGIN = re.compile(r"^(?:页[眉脚]|第\s*\d+\s*页|page\s+\d+\b|[-–]\s*\d+\s*[-–]$)", re.I)
_CHINESE = r"零〇一二三四五六七八九十百千万两"
_CHAPTER = re.compile(rf"^第[{_CHINESE}0-9]+([章节条])")
_SUB = re.compile(rf"^([{_CHINESE}]+、|[（(][{_CHINESE}]+[）)])")
_NUMBER = re.compile(r"^(\d{1,3}(?:\.\d{1,3}){0,6})(?:[.、]?\s+|、)(?=\S)")
_BACK = re.compile(r"^(?:references|bibliography|参考文献|appendix(?:\s+.*)?|附录.*)$", re.I)
_SENTENCE = re.compile(r"[。！？；，;!?]|[.]$|https?://|[%％]|[|<>]")
_CONTAINER = re.compile(r"<(figure|details|pre|table)\b[^>]*>.*?</\1\s*>", re.I | re.S)


@dataclass(frozen=True)
class Line:
    start: int
    end: int
    title: str
    markdown: int
    block: dict
    protected: bool
    caption: bool

    @property
    def explicit(self):
        return self.markdown or self.block.get("type") == "title"


def lines_for(source, layout, report):
    scan = layout.scan
    headings = {h.start: h for h in scan.headings}
    trusted = {}
    if report and report.get("source") and not report.get("warnings"):
        trusted = {b["start"]: b for b in report["blocks"] if b.get("page") and b.get("bbox") and b.get("id")}
    protected = [(r.start, r.end) for r in layout.regions if r.kind != "caption"]
    captions = {r.start for r in layout.regions if r.kind == "caption"}
    protected.extend(m.span() for m in _CONTAINER.finditer(source))
    protected.sort(reverse=True)
    stop = skip = 0
    for line in scan.lines:
        a = line.start
        if a < skip or not line.text.strip():
            continue
        h = headings.get(a)
        skip = h.end if h else line.end
        end = skip
        while end > a and source[end - 1] in "\r\n":
            end -= 1
        while protected and protected[-1][0] < end:
            stop = max(stop, protected.pop()[1])
        block = trusted.get(a, {})
        if block and (block["end"] < end or source[end : block["end"]].strip()):
            block = {}
        yield Line(
            a, end, h.title if h else line.text.strip(), h.level if h else 0, block, stop > a, a in captions
        )


@dataclass(frozen=True)
class Entry:
    label: str
    leader: bool
    page: bool
    anchor: bool
    numbered: bool
    explicit: bool
    trusted: bool

    @property
    def styled(self):
        return self.leader or self.page or self.anchor or self.trusted


def _entry(line):
    text = re.sub(r"^[-*+]\s+", "", line.title)
    page = _PAGE.search(text)
    leader = bool(page and page["leader"])
    if page and (leader or page.start() and text[page.start()].isspace()):
        text = text[: page.start()].rstrip()
    else:
        page = None
    anchor = bool(_LINK.fullmatch(text))
    label = _LINK.sub(r"\1", text)
    number = bool(_NUMBER.match(label) or _CHAPTER.match(label) or _SUB.match(label))
    return Entry(
        label,
        leader,
        bool(page),
        anchor,
        number,
        bool(line.explicit),
        line.block.get("role") in ("toc", "index"),
    )


def directories(lines):
    """An isolated label only creates a candidate. Match runs, then trim the body."""
    high, candidates = [], set()
    last_label = {x.title: i for i, x in enumerate(lines) if not x.protected}
    i = 0
    while i < len(lines):
        first = lines[i]
        named = bool(_TOC.fullmatch(first.title))
        if first.protected or len(first.title) > 140 or not (
            named or _entry(first).page or first.block.get("role") in ("toc", "index")
        ):
            i += 1
            continue
        j = i + int(named)
        entries = []
        seen = set()
        while j < len(lines):
            line = lines[j]
            if entries and named and _TOC.fullmatch(line.title) and re.search(r"续", line.title):
                j += 1
                continue
            if (
                line.protected
                or (line.caption and first.title.lower() not in ("list of figures", "图目录"))
                or len(line.title) > 140
                or _TOC.fullmatch(line.title)
            ):
                break
            if _MARGIN.match(line.title):
                if entries and j + 1 < len(lines) and _entry(lines[j + 1]).page:
                    j += 1
                    continue
                break
            entry = _entry(line)
            label = entry.label
            if not label or label in seen or _SENTENCE.search(label) or re.match(r"^\[\d+\]", label):
                break
            if not named and not (entry.page or entry.trusted):
                break
            if entries and not entry.styled and entries[-1].styled:
                break
            if entries and entry.explicit and not entries[-1].explicit and not entry.styled:
                break
            # A new heading followed by prose belongs to the body.
            if (
                entries
                and j + 1 < len(lines)
                and not entry.styled
                and (_SENTENCE.search(lines[j + 1].title) or lines[j + 1].protected)
            ):
                break
            entries.append(entry)
            seen.add(label)
            j += 1
        if len(entries) >= 2:
            repeated = any(last_label.get(label, -1) >= j for label in seen)
            supported = all(e.leader or e.numbered for e in entries)
            titled_run = sum(e.styled for e in entries) >= 2 or all(
                e.explicit and e.numbered for e in entries
            )
            if (
                sum(e.trusted for e in entries) >= 2
                or (repeated and (named or supported))
                or named
                and titled_run
            ):
                high.append((first.start, lines[j - 1].end))
                i = j
                continue
        if named or len(entries) >= 2 and all(e.leader for e in entries):
            candidates.add(first.start)
        i = max(i + 1, j)
    return high, candidates


def _family(title):
    if m := _CHAPTER.match(title):
        return m[1], ()
    if m := _SUB.match(title):
        return ("sub" if m[1].endswith("、") else "paren"), ()
    if m := _NUMBER.match(title):
        return "decimal", tuple(m[1].split("."))
    if _BACK.match(title):
        return "back", ()
    return "", ()


def scan_outline(source, layout, report):
    lines = list(lines_for(source, layout, report))
    toc, candidates = directories(lines)
    body = [
        x for x in lines if not x.protected and not x.caption and not any(a <= x.start < b for a, b in toc)
    ]
    families = [_family(x.title) for x in body]
    counts = Counter(f for f, _ in families)
    # A later bibliography or a different chapter must not corroborate a stray number.
    adjacent = set()
    previous = {}
    for i, (family, key) in enumerate(families):
        if not key:
            if family or body[i].explicit:
                previous.clear()
            continue
        prefix, n = key[:-1], int(key[-1])
        if prefix in previous:
            last, pos = previous[prefix]
            if last + 1 == n:
                adjacent.update((pos, i))
        previous[prefix] = n, i
    stack = []
    headings = []
    paths = {}
    for i, line in enumerate(body):
        title = line.title
        family, key = families[i]
        following = body[i + 1] if i + 1 < len(body) else None
        parent = next((h for h in reversed(stack) if key and h["number"] == key[:-1] and h["number"]), None)
        layout_title = line.block.get("type") == "title"
        if family == "条" and not re.match(rf"^第[{_CHINESE}0-9]+条(?:$|\s|[：:【])", title):
            family = ""
        if not line.explicit:
            if (
                family != "back"
                and stack
                and stack[-1]["title"].lower() in ("references", "参考文献", "bibliography")
            ):
                continue
            if not family or line.block.get("role") in (
                "header",
                "footer",
                "reference",
                "footnote",
                "references",
                "author_affiliation",
            ):
                continue
            isolated = not i or "\n\n" in source[body[i - 1].end : line.start].replace("\r", "")
            has_body = following and not following.explicit and not families[i + 1][0]
            child = following and key and families[i + 1][1][:-1] == key
            if family == "条":
                if not (counts["条"] > 1 or stack or isolated and has_body):
                    continue
            elif len(title) > 72 or _SENTENCE.search(title):
                continue
            elif family == "decimal":
                prose = (
                    has_body
                    and not following.title.startswith(("- ", "* "))
                    and _SENTENCE.search(following.title)
                )
                if not (parent or child or isolated and i in adjacent and prose):
                    continue
            elif family in ("sub", "paren"):
                if not (
                    (
                        has_body
                        and (isolated or _SENTENCE.search(following.title))
                        or following
                        and families[i + 1][0] == "paren"
                    )
                    and (stack or isolated and counts[family] > 1)
                ):
                    continue
            elif family in ("章", "节") and not (stack or counts[family] > 1 or following):
                continue
        level = line.markdown or 1
        if family == "back" or line.block.get("role") == "document_title":
            level = 1
        elif parent:
            level = parent["level"] + 1
        elif family in ("章", "节", "条", "sub", "paren"):
            ranks = {"章": 1, "节": 2, "sub": 3, "paren": 4, "条": 5}
            previous = next(
                (h for h in reversed(stack) if h["family"] in ranks and ranks[h["family"]] < ranks[family]),
                None,
            )
            if previous:
                level = previous["level"] + 1
            elif not line.markdown:
                base = next((h for h in reversed(stack) if not h["family"]), None)
                level = base["level"] + 1 if base else 1
        elif key:
            sibling = next((h for h in reversed(stack) if h["number"] and len(h["number"]) == len(key)), None)
            if sibling:
                level = sibling["level"]
            elif not line.markdown and stack and not stack[-1]["number"]:
                level = stack[-1]["level"] + 1
        while stack and stack[-1]["level"] >= level:
            stack.pop()
        record = dict(
            title=title,
            span=[line.start, line.end],
            level=level,
            family=family,
            number=key,
            origin="layout" if layout_title else "markdown" if line.markdown else "inferred",
            markdown_level=line.markdown or None,
            block_id=line.block.get("id"),
        )
        stack.append(record)
        paths[line.start] = [{k: v for k, v in h.items() if k != "number"} for h in stack]
        headings.append(_Heading(line.start, line.end, level, title, tuple(h["title"] for h in stack)))
    return headings, paths, toc, candidates
