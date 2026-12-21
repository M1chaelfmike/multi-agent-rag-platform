"""F1.2: local source-backed joins and reversible per-row heading storage."""
import re
from bisect import bisect_right

from .budget_native import _Planner
from .contracts import COMPACT_REV, COMPACT_STRATEGY_REV
from .sections import _barrier
from .structural_repair import RepairedNative

_BOUNDARY = re.compile(
    r"合并|母公司|资产负债表|现金流量表|利润表|第[\d一二三四五六七八九十百零〇]+条|参考文献|附录\s*\d"
    r"|\b(?:Article|References|Bibliography|Consolidated|Balance Sheet|Income Statement)\b", re.I
)


def restore_headings(meta):
    """Decode a single persisted row, without a document lookup or a shared cache."""
    if meta.get("implementation_rev") != COMPACT_REV:
        return meta["heading_sources"]
    result = []
    for title, entry in zip(meta["heading_path"], meta["heading_sources"], strict=True):
        item = dict(entry, title=title)
        item.setdefault("markdown_level", item["level"])
        item.setdefault("block_id", None)
        result.append(item)
    return result


def _compact(meta):
    packed = []
    for title, src in zip(meta["heading_path"], meta["heading_sources"], strict=True):
        item = src.copy()
        if item.pop("title") != title:
            raise ValueError("inconsistent heading path")
        if item["markdown_level"] == item["level"]:
            del item["markdown_level"]
        if item["block_id"] is None:
            del item["block_id"]
        packed.append(item)
    meta["heading_sources"] = packed


class _CompactPlanner(_Planner):
    def __init__(self, markdown, layout, params):
        super().__init__(markdown, layout, params)
        self.starts = sorted(layout.local)
        self.last = None
        self.preserved = {}

    def projection(self, chunk):
        # split() passes an unchanged seed directly to finish() when it fits.
        # Keep just that object. Slices and detached VLM rows have new identities.
        if chunk is not self.last:
            self.preview = super().projection(chunk)
            self.last = chunk
        return self.preview

    def block(self, pos):
        i = bisect_right(self.starts, pos) - 1
        if i >= 0:
            block = self.layout.local[self.starts[i]]
            if pos < block["end"]:
                return block

    @staticmethod
    def aligned(left, right):
        if not left or not right or left["page"] != right["page"]:
            return False
        if right.get("before", 0) != left.get("before", -1) + 1:
            return False
        x, _, u, bottom = left["bbox"]
        l, top, r, _ = right["bbox"]
        return (0 <= top - bottom <= 40
                and min(u, r) - max(x, l) >= .8 * min(u - x, r - l))

    def _appendix(self, left, right):
        # Flattened ATX levels need independent evidence of a parent / first child.
        parent, child = left.metadata["heading_sources"], right.metadata["heading_sources"]
        if not parent or not child or parent[:-1] != child[:-1]:
            return False
        a, b = parent[-1], child[-1]
        mark = re.match(r"^(?:Appendix\s+)?([A-Z])\s+\S", a["title"])
        if not mark or not re.match(re.escape(mark[1]) + r"\.1\s+\S", b["title"]):
            return False
        p, q = self.block(a["span"][0]), self.block(b["span"][0])
        return (self.aligned(p, q) and p["type"] == q["type"] == "title"
                and left.span["start"] == a["span"][0] and right.span["start"] == b["span"][0]
                and self.layout.only_headings(left.span["start"], left.span["end"])
                and not self.layout.only_headings(right.span["start"], right.span["end"]))

    def _image(self, left, right):
        m = right.metadata
        if (m["block_kinds"] != ["image"] or len(m.get("image_links", [])) != 1
                or m["image_links"][0].get("captions") or m.get("deferred_vlm")):
            return False
        lines = [s.strip() for s in left.text.splitlines() if s.strip()]
        pos = left.span["start"]
        first, last = self.block(pos), self.block(left.span["end"]-1)
        image = self.block(right.span["start"])
        if not self.aligned(last, image) or image["type"] not in ("chart", "image"):
            return False
        if last["type"] != "text" or not first:
            return False
        if left.metadata["structure_type"] == "heading":
            # A chart heading and a single aligned measure, not a multi-panel legend.
            return (len(lines) == 2 and lines[-1].startswith(("%", "％"))
                    and first["type"] == "title" and self.aligned(first, last))
        # A short, otherwise isolated axis label over a chart of the same width.
        return (len(lines) == 1 and first == last and image["type"] == "chart"
                and re.fullmatch(r"[^\W\d_]+(?: +[^\W\d_]+){1,5}", lines[0])
                and all(abs(last["bbox"][i]-image["bbox"][i]) <= 15 for i in (0, 2)))

    def _table_label(self, left, right):
        table = right.metadata["table_context"]
        start, end = table["span"]
        owner = self.block(start)
        if (not owner or owner["type"] != "table" or end > owner["end"]
                or start != right.span["start"] or not table["grid"]["depth"]
                or any(f["role"] not in ("source", "note", "footnote") for f in table["fields"])):
            return False
        a, b = owner["start"], left.span["end"]
        if not left.span["start"] <= a < b or self.layout.source[b:start].strip():
            return False
        label = self.layout.source[a:b].strip()
        if (not label or len(label) > 100 or re.search(r"[\n<>|。!?！？]", label)
                or not (label.startswith(("%", "％")) or label.isupper())):
            return False
        return a == left.span["start"] or self.layout.only_headings(left.span["start"], a)

    def candidate(self, left, right):
        m, n = left.metadata, right.metadata
        if (m["structure_type"] not in ("paragraph", "heading") or _barrier(left)
                or n.get("toc_confidence") or m.get("figure_refs") or n.get("figure_refs")
                or m.get("image_ids") or m.get("link_spans") or m.get("merge_decision")
                or _BOUNDARY.search(left.text) or any(h["family"] == "条" for h in n["heading_sources"])
                or self.layout.source[left.span["end"]:right.span["start"]].strip()):
            return
        if n["structure_type"] == "heading" and not _barrier(right) and self._appendix(left, right):
            reason = "appendix_first_child"
        elif m["heading_sources"] != n["heading_sources"]:
            return
        elif n["structure_type"] == "image" and self._image(left, right):
            reason = "aligned_chart_label"
        elif n.get("table_context") and self._table_label(left, right):
            reason = "aligned_table_label"
        else:
            return
        if self.count(self.projection(left)[0]) >= self.minimum:
            return
        merged = self.layout.slice(left, left.span["start"], right.span["end"], reason)
        meta = merged.metadata
        if reason == "appendix_first_child":
            path = [*m["heading_sources"], n["heading_sources"][-1]]
            meta.update(heading_sources=path, heading_path=[h["title"] for h in path])
        else:
            # Retain the atomic owner's type and links, even with a prefixed title.
            meta["structure_type"] = n["structure_type"]
            for key in ("attached_spans", "image_links", "table_context", "heading_sources"):
                if meta.get(key) != n.get(key):
                    return
        value = self.projection(merged)[0]
        if self.count(value) <= self.target and len(value.encode()) <= 32768:
            return merged
        self.preserved[left.span["start"]] = "combined_projection_over_target"

    def finish(self, c, seq):
        row = super().finish(c, seq)
        m = row.metadata
        if m.get("retained_reason") == "no_safe_neighbor":
            if row.span["start"] in self.preserved:
                m["retained_reason"] = self.preserved[row.span["start"]]
            elif m["structure_type"] == "heading":
                m["retained_reason"] = (
                    "no_confirmed_child" if self.layout.only_headings(row.span["start"], row.span["end"])
                    else "section_with_content"
                )
        return row

    def merge(self, seeds):
        rows = []
        for row in super().merge(seeds):
            if rows and self.minimum:
                merged = self.candidate(rows[-1], row)
                if merged:
                    rows[-1] = merged
                    continue
            rows.append(row)
        return rows


class CompactNative(RepairedNative):
    implementation_rev = COMPACT_REV
    strategy_rev = COMPACT_STRATEGY_REV
    planner_class = _CompactPlanner

    def chunk(self, markdown, config=None, *, manifest=None, mineru_layout=None):
        rows = super().chunk(markdown, config, manifest=manifest, mineru_layout=mineru_layout)
        # Defer packing until all splitting, overlap and coverage checks are complete.
        for row in rows:
            _compact(row.metadata)
        return rows
