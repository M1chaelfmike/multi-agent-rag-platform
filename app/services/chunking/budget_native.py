"""Native E: one structure scan, immutable evidence and a measured retrieval window."""
from bisect import bisect_right
from collections.abc import Mapping
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256
from types import SimpleNamespace
import re

from app.services import retrieval_text as rt
from app.services.chunk_processor import CHUNKER_VERSION
from app.services.projection_budget import Limits, BudgetExceeded, measure

from .budget_cuts import Cuts, LINK, safe
from .captions import unpack
from .contracts import BUDGET_REV, BUDGET_STRATEGY_REV, StrategyConfigError
from .figures import FigureNative, _Figures
from .native import _line_start_offsets
from .quality import _validate
from .sections import _barrier, _pair, _IDENTITY, SPEC


def _field(default, minimum, maximum):
    return dict(type="integer", unit="token", default=default, minimum=minimum, maximum=maximum)


def compact_links(text):
    def display(m):
        if m[1] is not None:
            return m[1] or "[链接]"
        return "[链接]" if len(m[0]) > 128 else m[0]

    return LINK.sub(display, text)


def generated_projection(body, meta):
    source = meta["vlm_source"]
    value = body.removeprefix("> **图片解读：** ").replace("\n> ", "\n")
    value = rt.ASSET.sub("", rt.IMAGE.sub(r"\1", value))
    return f"[VLM · 待核验 · 系统图片@{source['image_span'][0]}] " + value


class _Layout(_Figures):
    def metadata(self, start, end, reason):
        meta = super().metadata(start, end, reason)
        if self.heading_cap < 96:
            meta["prefix_chars"] = self.heading_cap
        if meta["structure_type"] not in ("code_block", "formula") and not meta.get("table_context"):
            images = [link["image_span"] for link in meta.get("image_links", [])]
            for match in LINK.finditer(self.source, start, end):
                if (match[1] is not None or len(match[0]) > 128) and not any(
                    a <= match.start() < b for a, b in images
                ):
                    meta.setdefault("link_spans", []).append(list(match.span()))
        for link in meta.get("image_links", []):
            if item := self.detached.get(link["image_span"][0]):
                coords = {k: link[k] for k in ("logical_cell", "table_span", "captions", "page") if k in link}
                meta.setdefault("deferred_vlm", []).append(dict(item, **coords))
        for cap in self.relations.captions.values():
            a, b = cap["span"]
            if a < start < b:
                meta["caption_source"] = {"span": [a, b], "label": cap.get("label")}
                break
        return meta


class _Planner:
    def __init__(self, markdown, layout, params):
        self.markdown = markdown
        self.layout = layout
        self.lines = _line_start_offsets(markdown)
        self.minimum = params["min_tokens"]
        self.target = params["target_tokens"]
        self.maximum = params["max_tokens"]
        self.overlap = params["overlap_tokens"]
        tokenizer = rt.tokenizer()
        self.adapter = SimpleNamespace(
            identity=tokenizer.identity, encode=lru_cache(maxsize=12)(tokenizer.encode)
        )
        self.limits = Limits(SPEC.model_id, SPEC.tokenizer_rev, self.maximum, 32768)
        self.count = lambda value, adapter=self.adapter: len(adapter.encode(value))

    def merge(self, seeds):
        """Reuse B's semantic rules, admitting only complete pairs within target."""
        out = []
        for i, c in enumerate(seeds):
            if out and self.minimum and min(out[-1].metadata["char_count"], len(c.text)) < self.minimum * 8:
                left = out[-1]
                if (
                    len(left.text) + len(c.text) <= self.maximum * 8
                    and min(self.count(rt.project(x.text, x.metadata)[0]) for x in (left, c)) < self.minimum
                ):
                    try:
                        pair = _pair(
                            self.layout,
                            left,
                            c,
                            self.minimum,
                            out[-2] if len(out) > 1 else None,
                            seeds[i + 1] if i + 1 < len(seeds) else None,
                        )
                    except BudgetExceeded:
                        pair = None
                    if pair and len(pair) == 1 and pair[0].metadata["projection_tokens"] <= self.target:
                        out[-1] = pair[0]
                        continue
            out.append(c)
        return out

    def derived(self, template, source, start, end):
        text = self.markdown[start:end]
        meta = {
            k: template.metadata[k]
            for k in (
                "metadata_schema_rev",
                "strategy_id",
                "strategy_rev",
                "implementation_rev",
                "chunker_version",
                "text_mode",
                "retrieval_purpose",
                "heading_sources",
                "heading_path",
            )
        }
        meta.update(
            source_span=[start, end],
            normalized_span=[start, end],
            generated_by="vlm",
            generated_spans=[[0, len(text), "vlm"]],
            vlm_source=source,
            structure_type="vlm",
            block_kinds=["vlm"],
            image_ids=[source["image_id"]],
            sources=["vlm"],
            char_count=len(text),
            split_reason="attachment",
            is_oversized=False,
            warnings=["vlm_unverified"],
        )
        span = dict(
            template.span,
            start=start,
            end=end,
            start_line=bisect_right(self.lines, start),
            end_line=bisect_right(self.lines, end - 1),
        )
        return replace(template, text=text, sha=sha256(text.encode()).digest(), span=span, metadata=meta)

    def tail(self, previous):
        if not self.overlap or previous is None:
            return None
        m = previous.metadata
        if (
            m["structure_type"] != "paragraph"
            or m["block_kinds"] != ["paragraph"]
            or _barrier(previous)
            or any(m.get(x) for x in ("link_spans", "figure_refs", "image_links", "generated_by"))
        ):
            return None
        tokens = self.adapter.encode(previous.text)
        # A large requested overlap must never consume the progress budget.
        n = min(self.overlap, len(tokens) // 2, self.target // 2)
        if not n:
            return None
        p = tokens[-n].start
        while p < len(previous.text) and not safe(previous.text, p):
            p += 1
        text = previous.text[p:]
        if text.strip() and self.count(text) <= n:
            return dict(
                span=[previous.span["start"] + p, previous.span["end"]], text=text, tokens=self.count(text)
            )

    def projection(self, chunk):
        context = []
        value, warnings = rt.project(chunk.text, chunk.metadata, _context_parts=context)
        return value, warnings, context

    def split(self, seed):
        value = self.projection(seed)[0]
        count = self.count(value)
        hard = count > self.maximum or len(value.encode()) > 32768
        if count <= self.target and not hard:
            yield seed
            return
        cuts = Cuts(seed, self.layout, self.adapter)
        if not hard and (
            cuts.table or cuts.kind in ("formula", "code_block", "image", "heading") or not cuts.levels
        ):
            yield seed
            return
        origin = seed.metadata.get("vlm_source")
        plain = (
            not origin
            and not cuts.table
            and not seed.metadata.get("image_ids")
            and not seed.metadata.get("link_spans")
            and not seed.metadata.get("toc_confidence")
            and not re.search(
                r"合并|母公司|资产负债表|现金流量表|利润表|本期|上期|期初|期末|季度|年度|(?:19|20)\d\d(?:年|Q[1-4])|第[一二三四五六七八九十百零〇\d]+条",
                seed.text,
            )
        )
        last = None

        def make(a, b, label, previous):
            nonlocal last
            if origin:
                c = self.derived(seed, origin, a, b)
            else:
                c = self.layout.slice(seed, a, b, label)
            m = c.metadata
            if last is None or last[0] is not previous:
                last = (previous, self.tail(previous) if plain else None)
            overlap = last[1]
            if (
                overlap
                and overlap["span"][1] == a
                and not _barrier(c)
                and m["structure_type"] == "paragraph"
                and m["heading_sources"] == previous.metadata["heading_sources"]
                and not m.get("link_spans")
                and not m.get("figure_refs")
            ):
                m["overlap"] = overlap
            rendered = rt.project(c.text, m)[0]
            length = self.count(rendered)
            if m.get("overlap") and (length > self.maximum or len(rendered.encode()) > 32768):
                m.pop("overlap")
                rendered = rt.project(c.text, m)[0]
                length = self.count(rendered)
            return c, length, len(rendered.encode())

        for piece in cuts.plan(make, self.target, self.maximum, self.minimum):
            if hard:
                piece.metadata["split"]["cause"] = "projection_limit"
            yield piece

    def finish(self, c, seq):
        m = c.metadata
        value, warnings, context = self.projection(c)
        measured = measure(c.text, value, self.adapter, self.limits, seq=seq, target=self.target)
        total = measured["retrieval_tokens"]
        m.update(
            projection_tokens=total,
            body_tokens=measured["body_tokens"],
            token_size=self.target,
            max_tokens=self.maximum,
        )
        if not value.strip() or any(ord(x) < 32 and x not in "\t\n\r" for x in value):
            raise ValueError("invalid retrieval input")
        if m.get("overlap"):
            a, b = m["overlap"]["span"]
            if not 0 <= a < b == c.span["start"] or self.markdown[a:b] != m["overlap"]["text"]:
                raise ValueError("invalid overlap")
            prior = rt.project(c.text, dict(m, overlap=None))[0]
            m["overlap"]["cost"] = total - self.count(prior)
        if m.get("attached_spans"):
            prior = rt.project(c.text, dict(m, attached_spans=[]))[0]
            m["attachment_tokens"] = total - self.count(prior)
        if m.get("vlm_source"):
            m["attachment_tokens"] = total
        if context:
            m["structural_tokens"] = self.count("\n".join(context))
        if total > self.target and "split" not in m:
            m["retained_reason"] = "complete_structure"
        if total < self.minimum:
            m["retained_reason"] = _barrier(c) or ("tail" if m.get("split") else "no_safe_neighbor")
        if warnings:
            m["projection_warnings"] = sorted(set(warnings))
        return replace(c, seq=seq)


class BudgetNative(FigureNative):
    budget_layout = _Layout
    planner_class = _Planner
    strategy_rev = BUDGET_STRATEGY_REV
    implementation_rev = BUDGET_REV
    config_fields = dict(
        min_tokens=_field(80, 0, 4096),
        target_tokens=_field(512, 32, 8192),
        max_tokens=_field(1024, 32, 16384),
        overlap_tokens=_field(32, 0, 8191),
        tokenizer=dict(type="string", default=_IDENTITY),
        special_tokens=dict(type="string", default="add_special_tokens=False"),
        measurement=dict(type="string", default="exact_pinned_projection"),
    )

    def normalize_config(self, config=None):
        if config is not None and not isinstance(config, Mapping):
            raise StrategyConfigError("invalid budget settings")
        p = {k: v["default"] for k, v in self.config_fields.items()}
        if set(config or {}) - set(p):
            raise StrategyConfigError("unsupported budget parameter")
        p.update(config or {})
        for k, spec in self.config_fields.items():
            if spec["type"] == "integer":
                if type(p[k]) is not int or not spec["minimum"] <= p[k] <= spec["maximum"]:
                    raise StrategyConfigError("invalid token limit")
            elif p[k] != spec["default"]:
                raise StrategyConfigError("tokenizer mismatch")
        if (
            not p["min_tokens"] <= p["target_tokens"] <= p["max_tokens"]
            or p["overlap_tokens"] >= p["target_tokens"]
        ):
            raise StrategyConfigError("inconsistent token limits")
        return p

    def chunk(self, markdown, config=None, *, manifest=None, mineru_layout=None):
        p = self.normalize_config(config)
        source, owners = unpack(markdown, manifest)
        # A single pass through Native yields whole structural seeds, without a character window.
        size = max(1, len(source))
        layout = self.budget_layout(source, size, dict(owners), mineru_layout)
        layout.detached = {}
        layout.row_cache = {}
        layout.heading_cap = min(96, p["max_tokens"] // 4)
        planner = self.planner_class(markdown, layout, p)
        seeds = self._sections(
            source, SimpleNamespace(max_chars=size, version=CHUNKER_VERSION), structures=layout
        )
        # Standalone generated slices must be exact positions in the authenticated appendix.
        for c in seeds:
            items = [x for x in c.metadata.get("attached_spans", []) if x["kind"] == "vlm"]
            if not items:
                continue
            value = rt.project(c.text, c.metadata)[0]
            if planner.count(value) <= p["max_tokens"] and len(value.encode()) <= 32768:
                continue
            for item in items:
                pos = item["image_span"][0]
                layout.detached[pos] = {k: v for k, v in layout.owners.pop(pos).items() if k != "text"}
        if layout.detached:
            seeds = [
                layout.slice(c, *c.metadata["source_span"], "detach_vlm")
                if any(x["image_span"][0] in layout.detached for x in c.metadata.get("image_links", []))
                else c
                for c in seeds
            ]
        rows = []
        pending = {}
        for seed in planner.merge(seeds):
            for piece in planner.split(seed):
                rows.append(planner.finish(piece, len(rows)))
                for item in piece.metadata.get("deferred_vlm", []):
                    pending[item["start"]] = (piece, item)
        if len(pending) != len(layout.detached):
            raise ValueError("missing generated source")
        for start, (piece, item) in sorted(pending.items()):
            generated = planner.derived(piece, item, start, item["end"])
            for part in planner.split(generated):
                rows.append(planner.finish(part, len(rows)))
        expected = {a["start"]: a for a in [*layout.owners.values(), *layout.attachments.values()]}
        _validate(markdown, rows, expected)
        return tuple(rows)
