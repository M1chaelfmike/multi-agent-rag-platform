"""Native B. Decisions are local to one source and a frozen tokenizer identity."""
from bisect import bisect_left, bisect_right
from collections.abc import Mapping
from dataclasses import replace
from hashlib import sha256
import re

from app.services import retrieval_text
from app.services.chunk_processor import ChunkConfig
from app.services.projection_budget import BudgetExceeded, Limits

from .captions import unpack
from .contracts import SECTION_REV, SECTION_STRATEGY_REV, StrategyConfigError
from .native import _line_start_offsets
from .outline import scan_outline
from .quality import QualityNative, _EvidenceLayout, _validate
from .tokenizer import QWEN3_EMBEDDING_0_6B as SPEC

_LIMITS = Limits(SPEC.model_id, SPEC.tokenizer_rev, 32768, 32768)
_IDENTITY = (
    f"{SPEC.tokenizer_id}@{SPEC.tokenizer_rev}/{SPEC.asset_sha256}/{SPEC.library}-{SPEC.library_version}"
)
_BREAK = re.compile(r"\r?\n[ \t]*\r?\n|[。！？]|[.!?](?=\s)|\n(?=[ \t]*(?:[-*+]|\d+[.)])\s)")
_REPORT = re.compile(r"(?m)^[ \t]*(?:合并|母公司|公司)?(?:资产负债表|利润表|现金流量表|所有者权益变动表)[ \t]*\r?$")


class _Sections(_EvidenceLayout):
    def __init__(self, source, size, owners, report):
        super().__init__(source, size, owners, report)
        self.headings, self.paths, self.toc, self.candidates = scan_outline(source, self, report)
        self.heading_starts = [h.start for h in self.headings]
        # A list-of-tables entry can look exactly like a caption next to the first table.
        for context in self.contexts:
            context["fields"] = [
                f for f in context["fields"] if not any(a <= f["span"][0] < b for a, b in self.toc)
            ]
        self.starts = _line_start_offsets(source)

    def section_edges(self, boundaries):
        edges = set(super().section_edges(boundaries))
        for a, b in self.toc:
            edges.difference_update(e for e in tuple(edges) if a < e < b)
            edges.update((a, b))
        attributed = {f["span"][0] for item in self.contexts for f in item["fields"]}
        for m in _REPORT.finditer(self.source):
            if m.start() in attributed:
                continue
            if not any(r.start <= m.start() < r.end for r in self.regions) and not any(
                a <= m.start() < b for a, b in self.toc
            ):
                edges.add(m.start())
        previous = None
        for h in self.headings:
            # Never collapse empty siblings. A chain of parent titles may introduce a child.
            if previous is None or previous.level >= h.level or self.source[previous.end : h.start].strip():
                edges.add(h.start)
            previous = h
        return sorted(edges)

    def metadata(self, start, end, reason):
        meta = super().metadata(start, end, reason)
        meta.pop("section_paths", None)
        idx = bisect_left(self.heading_starts, end) - 1
        path = self.paths[self.heading_starts[idx]] if idx >= 0 else []
        meta.update(
            heading_path=[h["title"] for h in path], heading_sources=path, retrieval_purpose="knowledge"
        )
        if any(start <= p < end for p in self.candidates):
            meta["toc_confidence"] = "candidate"
        for a, b in self.toc:
            if a < end and start < b:
                if not a <= start < end <= b:
                    raise ValueError("mixed navigation and evidence")
                meta.update(
                    structure_type="toc",
                    toc_confidence="high",
                    toc_span=[a, b],
                    retrieval_purpose="navigation",
                    heading_path=[],
                    heading_sources=[],
                    block_kinds=["toc"],
                )
                break
        return meta

    def slice(self, template, a, b, decision):
        text = self.source[a:b]
        span = dict(
            template.span,
            start=a,
            end=b,
            start_line=bisect_right(self.starts, a),
            end_line=bisect_right(self.starts, b - 1),
        )
        meta = self.metadata(a, b, decision)
        for key in (
            "metadata_schema_rev",
            "strategy_id",
            "strategy_rev",
            "implementation_rev",
            "chunker_version",
            "text_mode",
        ):
            meta[key] = template.metadata[key]
        if meta["block_kinds"] == ["heading"] and not self.only_headings(a, b):
            meta["block_kinds"].append("paragraph")
        meta.update(is_oversized=False, merge_decision=decision)
        return replace(template, text=text, sha=sha256(text.encode()).digest(), span=span, metadata=meta)


def _measure(chunk):
    if "projection_tokens" not in chunk.metadata:
        value, _ = retrieval_text.project(chunk.text, chunk.metadata)
        chunk.metadata["projection_tokens"] = retrieval_text.measure_input(chunk.text, value, limits=_LIMITS)[
            "retrieval_tokens"
        ]
    return chunk.metadata["projection_tokens"]


def _barrier(chunk):
    meta = chunk.metadata
    kind = meta["structure_type"]
    if meta.get("attached_spans") or meta.get("table_context") or meta.get("toc_confidence"):
        return "evidence_boundary"
    if any(h["family"] == "条" for h in meta["heading_sources"]):
        return "article"
    if kind not in ("paragraph", "heading", "caption", "image") or _REPORT.search(chunk.text):
        return "atomic"
    if set(meta["block_kinds"]) - {"heading", "paragraph", "image", "caption"}:
        return "atomic"
    return None


def _table_fields(layout, left, right):
    """Only join a field when its entire source is attributed to this one table."""
    table, other = (left, right) if left.metadata.get("table_context") else (right, left)
    if _barrier(other) or other.metadata["structure_type"] != "paragraph":
        return False
    if table.metadata.get("attached_spans") or table.metadata.get("image_ids"):
        return False
    pos, stop = other.metadata["source_span"]
    for item in sorted(table.metadata["table_context"]["fields"], key=lambda f: f["span"]):
        a, b = item["span"]
        if pos <= a < b <= stop and not layout.source[pos:a].strip():
            pos = b
    return not layout.source[pos:stop].strip()


def _pair(layout, left, right, target, previous, following):
    a, b = left.metadata, right.metadata
    if a["heading_sources"] != b["heading_sources"]:
        return
    start, end = left.span["start"], right.span["end"]
    if layout.source[left.span["end"] : right.span["start"]].strip():
        return
    if a.get("table_context") or b.get("table_context"):
        if end - start <= layout.size and _table_fields(layout, left, right):
            merged = layout.slice(left, start, end, "table_fields")
            _measure(merged)
            return [merged]
        return
    if _barrier(left) or _barrier(right):
        return
    media = a["structure_type"] == "caption" and b["block_kinds"] == ["image"]
    if media:
        if (
            len(b["image_ids"]) != 1
            or previous
            and previous.metadata["image_ids"]
            or following
            and following.metadata["image_ids"]
        ):
            return
    elif any(m["structure_type"] not in ("heading", "paragraph") for m in (a, b)):
        return
    if end - start <= layout.size:
        merged = layout.slice(left, start, end, "caption_image" if media else "same_section")
        _measure(merged)
        return [merged]
    if media or a["structure_type"] == "caption" or b["structure_type"] != "paragraph":
        return
    # A full neighbour cannot absorb a tail. Move complete sentences / list items
    # across the old cut, keeping both sides above target when possible.
    middle = (start + end) // 2
    cuts = sorted(
        (
            m.end()
            for m in _BREAK.finditer(layout.source, start, end)
            if end - layout.size <= m.end() <= start + layout.size and m.end() < left.span["end"]
        ),
        key=lambda x: abs(x - middle),
    )
    for cut in cuts[:4]:
        stop = cut
        while stop > start and layout.source[stop - 1] in "\r\n":
            stop -= 1
        if (
            stop <= start
            or layout.only_headings(start, stop)
            or any(start <= h.start and stop < h.end for h in layout.headings)
        ):
            continue
        head = layout.slice(left, start, stop, "balance_tail")
        tail = layout.slice(right, cut, end, "balance_tail")
        if min(_measure(head), _measure(tail)) >= target:
            return [head, tail]


def _pack(layout, chunks, target):
    rows = []
    for i, current in enumerate(chunks):
        if target and rows:
            try:
                if min(_measure(rows[-1]), _measure(current)) < target:
                    pair = _pair(
                        layout,
                        rows[-1],
                        current,
                        target,
                        rows[-2] if len(rows) > 1 else None,
                        chunks[i + 1] if i + 1 < len(chunks) else None,
                    )
                    if pair:
                        rows[-1:] = pair
                        continue
            except BudgetExceeded:
                # Original evidence remains available. Embedding preflight will reject it.
                current.metadata["retained_reason"] = "budget"
        rows.append(current)
    for seq, c in enumerate(rows):
        try:
            count = _measure(c)
            if count < (target or 120) and "merge_decision" not in c.metadata:
                c.metadata.setdefault(
                    "retained_reason", _barrier(c) or ("disabled" if not target else "no_safe_neighbor")
                )
        except BudgetExceeded as exc:
            c.metadata.update(projection_tokens=exc.metrics["retrieval_tokens"], retained_reason="budget")
        yield replace(c, seq=seq)


class SectionNative(QualityNative):
    layout_class = _Sections
    implementation_rev = SECTION_REV
    strategy_rev = SECTION_STRATEGY_REV
    config_fields = {
        **QualityNative.config_fields,
        "merge_tokens": dict(type="integer", minimum=0, maximum=120, default=0, unit="token"),
        "merge_tokenizer": dict(type="string", default=_IDENTITY),
    }

    def normalize_config(self, config=None):
        if config is not None and not isinstance(config, Mapping):
            raise StrategyConfigError("config must be a mapping")
        raw = dict(config or {})
        target = raw.pop("merge_tokens", 0)
        if (
            type(target) is not int
            or target not in (0, 40, 80, 120)
            or raw.pop("merge_tokenizer", _IDENTITY) != _IDENTITY
        ):
            raise StrategyConfigError("invalid experimental merge settings")
        return dict(super().normalize_config(raw), merge_tokens=target, merge_tokenizer=_IDENTITY)

    def chunk(self, markdown, config=None, *, manifest=None, mineru_layout=None):
        params = self.normalize_config(config)
        target = params.pop("merge_tokens")
        params.pop("merge_tokenizer")
        config = ChunkConfig(**params)
        source, owners = unpack(markdown, manifest)
        layout = self.layout_class(source, config.max_chars, owners, mineru_layout)
        chunks = tuple(_pack(layout, self._sections(source, config, structures=layout), target))
        expected = {a["start"]: a for a in [*owners.values(), *layout.attachments.values()]}
        _validate(markdown, chunks, expected)
        return chunks
