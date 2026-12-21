"""Local author labels and citation grammar. All IDs are offsets in one Markdown source."""
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
import re

from .figure_evidence import attributes
from .structures import _IMAGE, _VLM
from .table_grid import visible

_PREFIX = r"(?<![A-Za-z])(?:Figures?|Figs?\.?|图表?)[ \t]*"
_BASE = r"(?:[A-Z]\.)?\d{1,6}(?:\.\d+)*"
_NUMBER = rf"{_BASE}(?:[（(][a-z][)）]|[a-z](?![a-z]))?"
_LABEL = re.compile(_PREFIX + rf"({_NUMBER})(?![A-Za-z0-9])", re.I)
_PART = re.compile(r"^[（(]([a-z])[)）](?=\s|[.:：]|$)", re.I)
_TAIL = re.compile(rf"\s*(and|,|、|和|及|[-–—至])\s*({_NUMBER})(?![a-z0-9])", re.I)
_CUE = re.compile(r"(?:参见|见|如|根据|详见|对照|参考|比较|\b(?:shown in|see|refer to|in|from|compare|using))\s*$", re.I)
_VERB = re.compile(
    r"^[，,]?\s*(?:所示|中|显示|说明了|展示|表明|可见|给出|描述了|为|和图|与图|shows?\b|represents?\b|compares?\b|illustrates?\b|depicts?\b|is\b|are\b|presents?\b|gives?\b)",
    re.I,
)
_FIGURE = re.compile(r"<figure\b[^>]*>(.*?)</figure\s*>", re.S | re.I)
_CAP = re.compile(r"<figcaption\b[^>]*>(.*?)</figcaption\s*>", re.S | re.I)
_PARAGRAPH = re.compile(r"<p\b[^>]*>(.*?)</p\s*>", re.S | re.I)
_SKIP = re.compile(
    r"(?is)<(?:pre|code|details|script|style)\b[^>]*>.*?</(?:pre|code|details|script|style)\s*>|\x60[^\x60\n]*\x60|<[^>]+>|https?://\S+|\$\S[^$\n]*\$"
)
_SHARE = re.compile(r"共享图注|共用图注|两图|各子图|\b(?:shared|panels|subfigures)\b", re.I)


def canonical(raw):
    return re.sub(r"[（()）]", "", raw).lower()


def base(label):
    return re.sub(r"[a-z]$", "", label)


def labels(text, match):
    """Keep a range as one source span with independently resolved targets."""
    values = [canonical(match[1])]
    end = match.end()
    while len(values) < 16 and (tail := _TAIL.match(text, end)):
        nxt = canonical(tail[2])
        if tail[1] in ("-", "–", "—", "至"):
            if not (
                values[-1].isdigit() and nxt.isdigit() and 0 < int(nxt) - int(values[-1]) <= 16 - len(values)
            ):
                return [], tail.end()
            values.extend(str(n) for n in range(int(values[-1]) + 1, int(nxt) + 1))
        else:
            values.append(nxt)
        end = tail.end()
    return values, end


def caption_label(text):
    if part := _PART.match(text):
        return part[1].lower()
    m = _LABEL.match(text)
    if not m or _TAIL.match(text, m.end()) or _VERB.match(text[m.end() :]):
        return None
    return canonical(m[1])


@dataclass
class Event:
    start: int
    end: int
    kind: str
    label: str = ""


class Relations:
    def __init__(self, layout, report):
        self.layout = layout
        self.source = layout.source
        self.blocks = []
        if report and report.get("source") and not report.get("warnings"):
            self.blocks = [
                b
                for b in report["blocks"]
                if b.get("id")
                and type(b.get("page")) is int
                and b["page"] > 0
                and isinstance(b.get("bbox"), list)
                and len(b["bbox"]) == 4
                and all(type(n) in (int, float) and 0 <= n <= 1000 for n in b["bbox"])
                and b["bbox"][0] < b["bbox"][2]
                and b["bbox"][1] < b["bbox"][3]
                and 0 <= b["start"] < b["end"] <= len(self.source)
            ]
            if any(x["end"] > y["start"] for x, y in zip(self.blocks, self.blocks[1:])):
                self.blocks = []
        self.block_starts = [b["start"] for b in self.blocks]
        self.captions = {}
        self.by_image = defaultdict(list)
        self.refs = []
        self.index = defaultdict(list)
        self.packs = []
        self.boundaries = set()
        self.skip = [
            *layout.toc,
            *[
                (r.start, r.end)
                for r in layout.regions
                if r.kind in ("code_block", "formula", "quoted_description")
            ],
            *((h.start, h.end) for h in layout.headings),
            *((k, v["end"]) for k, v in layout.attachments.items()),
        ]
        self.skip.extend(
            m.span()
            for m in re.finditer(
                r"(?is)<(?:code|pre|details|script|style)\b.*?</(?:code|pre|details|script|style)\s*>|\x60[^\x60\n]*\x60",
                self.source,
            )
        )
        self.html = []
        if layout.image_regions:
            self._containers()
            self._runs()
        self._references()

    def page(self, a, b):
        i = bisect_right(self.block_starts, a) - 1
        if i >= 0 and b <= self.blocks[i]["end"]:
            return self.blocks[i]["page"]
        return None

    def section(self, pos):
        i = bisect_right(self.layout.heading_starts, pos)
        return self.layout.heading_starts[i - 1] if i else -1

    def ignored(self, a, b):
        return any(left < b and a < right for left, right in self.skip)

    def in_table(self, a):
        return any(t.start <= a < t.end for t in self.layout.tables)

    def _bind(self, cap, images, method, parent=None):
        spans = [im.start for im in images]
        relation = dict(span=[cap.start, cap.end], images=spans, method=method)
        if page := self.page(cap.start, cap.end):
            relation["page"] = page
        if cap.label:
            relation["label"] = cap.label
            self.index[cap.label].append(cap.start)
        if parent is not None:
            relation["group"] = parent
        self.captions[cap.start] = relation
        for pos in spans:
            self.by_image[pos].append(cap.start)
        return relation

    def _containers(self):
        for m in _FIGURE.finditer(self.source):
            if (
                self.ignored(m.start(), m.start() + 1)
                or self.in_table(m.start())
                or re.search(r"(?i)<(?:figure|table)\b", m[1])
            ):
                continue
            imgs = [
                r for r in self.layout.image_regions.values()
                if m.start() <= r.start < r.end <= m.end() and not self.ignored(r.start, r.end)
            ]
            if not imgs:
                continue
            self.html.append(m.span())
            self.packs.append(m.span())
            caps = [
                c for c in _CAP.finditer(self.source, m.start(), m.end())
                if not self.ignored(c.start(), c.end())
            ]
            if len(caps) != 1:
                continue
            item = caps[0]
            title = visible(item[1])
            if not title:
                continue
            label = _LABEL.match(title)
            cap = Event(*item.span(1), "caption", canonical(label[1]) if label else "")
            self._bind(cap, imgs, "figcaption")
            for p in _PARAGRAPH.finditer(self.source, m.start(), m.end()):
                if (not self.ignored(p.start(), p.end())
                        and not (p.start() < item.end() and item.start() < p.end())
                        and not _IMAGE.search(p[1])):
                    self.refs.append(dict(span=list(p.span(1)), kind="figure_paragraph", target=cap.start))

    def _events(self):
        for line in self.layout.scan.lines:
            a = line.start
            text = line.text.strip()
            if not text or self.in_table(a) or any(x <= a < y for x, y in self.html):
                continue
            if self.ignored(a, a + len(line.text)):
                continue
            if _IMAGE.search(text) and not _IMAGE.sub("", text).strip():
                for m in _IMAGE.finditer(line.text):
                    pos = a + m.start()
                    if pos not in self.layout.image_regions:
                        continue
                    raw = m[0]
                    alt = attributes(raw).get("alt")
                    value = raw[slice(*alt)] if alt else ""
                    label = _LABEL.match(value) or _PART.match(value)
                    yield Event(pos, a + m.end(), "image", canonical(label[1]) if label else "")
            elif label := caption_label(text):
                if not _IMAGE.search(text):
                    yield Event(a, a + len(line.text), "caption", label)

    def _connected(self, left, right):
        if self.section(left.start) != self.section(right.start):
            return False
        gap = self.source[left.end : right.start]
        p, q = self.page(left.start, left.end), self.page(right.start, right.end)
        if p and q == p + 1 and gap.strip():
            # Page separators are transparent only when an aligned margin block accounts for them.
            first = bisect_right(self.block_starts, left.start)
            if first < len(self.blocks):
                margin = self.blocks[first]
                if (
                    margin.get("type") == "page_number"
                    and left.end <= margin["start"] < margin["end"] <= right.start
                    and not (
                        self.source[left.end : margin["start"]] + self.source[margin["end"] : right.start]
                    ).strip()
                ):
                    return True
        if gap.strip() and not _VLM.fullmatch(gap.strip()):
            if not any(
                left.end <= x["start"] < x["end"] <= right.start
                and not (self.source[left.end : x["start"]] + self.source[x["end"] : right.start]).strip()
                for x in self.layout.attachments.values()
            ):
                return False
        return not (p and q) or q in (p, p + 1)

    def _runs(self):
        events = []
        for event in self._events():
            if events and not self._connected(events[-1], event):
                self._run(events)
                events = []
            events.append(event)
        if events:
            self._run(events)

    def _run(self, events):
        imgs = [e for e in events if e.kind == "image"]
        caps = [e for e in events if e.kind == "caption"]
        if not imgs or not caps:
            return
        self.boundaries.update(p for e in events for p in (e.start, e.end))
        if len(caps) == 1:
            cap = caps[0]
            title = self.source[cap.start : cap.end]
            parts = re.findall(r"[（(]([a-z])[)）]", title, re.I)
            alt = [im.label for im in imgs]
            if not base(cap.label):
                return
            bare = _LABEL.fullmatch(title.strip())
            if bare and len(imgs) == 1 and cap.start < imgs[0].start:
                # A bare citation before an unrelated image is not a title.
                if imgs[0].label != cap.label:
                    return
            if len(imgs) > 1:
                distinct = len(set(alt)) == len(imgs) and all(alt)
                aligned = distinct and all(base(x) in ("", cap.label) and x != cap.label for x in alt)
                if aligned and len({x[-1] for x in alt}) != len(imgs):
                    return
                panel_list = len(set(parts)) == len(imgs)
                if (
                    not (aligned or panel_list or _SHARE.search(title))
                    or len(alt) != len(set(alt))
                    and all(alt)
                ):
                    return
                if any(x and base(x) not in ("", cap.label) for x in alt):
                    return
                rel = self._bind(cap, imgs, "shared_caption")
                if aligned:
                    rel["panels"] = {cap.label + key[-1]: im.start for key, im in zip(alt, imgs)}
                    for label in rel["panels"]:
                        self.index[label].append(cap.start)
            else:
                if alt[0] and (
                    base(alt[0]) not in ("", base(cap.label))
                    or (alt[0][-1].isalpha() and cap.label[-1].isalpha() and alt[0][-1] != cap.label[-1])
                ):
                    return
                rel = self._bind(cap, imgs, "before" if events[0] is cap else "after")
                if len(set(parts)) >= 2:
                    rel["composite"] = True
            self.packs.append((events[0].start, events[-1].end))
            return

        # Pair a complete alternating sequence. Standalone adjacency is never a group cue.
        main = None
        if len(caps) == len(imgs) + 1:
            for candidate in (events[-1], events[0]):
                if (
                    candidate.kind == "caption"
                    and candidate.label == base(candidate.label)
                    and all(
                        x is candidate or x.label[-1].isalpha() and base(x.label) in ("", candidate.label)
                        for x in caps
                    )
                ):
                    main = candidate
                    break
        rest = [e for e in events if e is not main]
        if len(rest) != 2 * len(imgs):
            return
        pairs = []
        for left, right in zip(rest[::2], rest[1::2]):
            if left.kind == right.kind:
                return
            cap, im = (left, right) if left.kind == "caption" else (right, left)
            label = cap.label if base(cap.label) else main.label + cap.label if main else ""
            if not label or im.label and im.label not in (label, base(label), label[-1]):
                return
            cap.label = label
            pairs.append((cap, im))
        if main:
            if len({c.label for c, i in pairs}) != len(pairs):
                return
            self._bind(main, imgs, "panel_group")
        group = main.start if main else None
        unique = {cap.label for cap, im in pairs}
        if (
            main is None
            and len(pairs) > 1
            and len(unique) == len(pairs)
            and len({base(x) for x in unique}) == 1
            and all(x[-1].isalpha() for x in unique)
        ):
            group = pairs[0][0].start
        for cap, im in pairs:
            self._bind(cap, [im], "before" if cap.start < im.start else "after", group)
            self.packs.append((min(cap.start, im.start), max(cap.end, im.end)))

    def _references(self):
        text = self.source
        blocked = [
            *self.skip,
            *(x["span"] for x in self.captions.values()),
            *((r.start, r.end) for r in self.layout.image_regions.values()),
        ]
        blocked.extend(m.span() for m in _SKIP.finditer(text))
        for m in _LABEL.finditer(text):
            if any(x <= m.start() < y for x, y in blocked):
                continue
            section = self.section(m.start())
            if section >= 0 and any(
                h["title"].strip().lower() in ("references", "参考文献", "bibliography", "list of figures", "图目录")
                for h in self.layout.paths[section]
            ):
                continue
            start = text.rfind("\n", 0, m.start()) + 1
            stop = text.find("\n", m.end())
            stop = len(text) if stop < 0 else stop
            before = text[start : m.start()].rstrip()
            keys, end = labels(text, m)
            after = text[end:stop]
            if not keys or not (
                _CUE.search(before)
                or _VERB.match(after)
                or len(keys) > 1
                or not before.strip()
                and not after.strip(" .。！!?")
            ):
                continue
            if (
                not before.strip()
                and not self.in_table(m.start())
                and not any(a <= m.start() < b for a, b in self.html)
            ):
                self.boundaries.add(start)
            for key in keys:
                edge = dict(kind="explicit", span=[m.start(), end], label=key)
                if page := self.page(m.start(), end):
                    edge["page"] = page
                candidates = self.index.get(key, [])
                local = [x for x in candidates if self.section(x) == self.section(m.start())]
                options = local or candidates
                if len(options) == 1:
                    edge["target"] = options[0]
                    panel = self.captions[options[0]].get("panels", {}).get(key)
                    if panel is not None:
                        edge["panel"] = panel
                elif options:
                    edge["candidates"] = options[:8]
                self.refs.append(edge)
