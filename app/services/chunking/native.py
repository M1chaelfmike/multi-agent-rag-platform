"""Section-aware native chunks with replay of the frozen v1.4 adapter."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import re
from bisect import bisect_right

from app.services.chunk_processor import CHUNKER_VERSION, ChunkConfig, chunk_markdown
from app.services.chunking.contracts import (
    IMPLEMENTATION_REV,
    LEGACY_IMPLEMENTATION_REV,
    METADATA_SCHEMA_REV,
    SPAN_UNIT,
    ChunkOutput,
    StrategyConfigError,
)


class CdpNativeStrategy:
    """Thin adapter around the existing Native Chunker algorithm."""

    strategy_id = "cdp_native"
    strategy_rev = "1"
    implementation_rev = IMPLEMENTATION_REV
    display_name = "CDP Native Chunker"
    description = (
        "Existing CDP structure-aware Markdown chunker; preserves headings, "
        "paragraphs, media blocks, and its native normalization behavior."
    )
    available = True
    unavailable_reason = None
    config_fields = {
        "max_chars": {
            "type": "integer",
            "default": ChunkConfig().max_chars,
            "minimum": 200,
            "editable_minimum": ChunkConfig().min_chars + 1,
            "maximum": 20000,
            "unit": "unicode_codepoint",
        },
        "min_chars": {
            "type": "integer",
            "default": ChunkConfig().min_chars,
            # v1.4 chunk_sections ignores this legacy fingerprint field.
            "editable": False,
            "minimum": 0,
            "constraint": "less than max_chars",
            "unit": "unicode_codepoint",
        },
        "version": {
            "type": "string",
            "default": CHUNKER_VERSION,
            "description": "Existing Native Chunker algorithm version.",
        },
    }

    def normalize_config(
        self, config: Mapping[str, object] | None = None
    ) -> dict[str, object]:
        if config is not None and not isinstance(config, Mapping):
            raise StrategyConfigError("config must be a mapping")
        raw = dict(config or {})
        unknown = sorted(set(raw) - set(self.config_fields))
        if unknown:
            raise StrategyConfigError(f"Unsupported cdp_native config keys: {', '.join(unknown)}")
        defaults = ChunkConfig()
        max_chars = raw.get("max_chars", defaults.max_chars)
        min_chars = raw.get("min_chars", defaults.min_chars)
        version = raw.get("version", defaults.version)
        for name, value in (("max_chars", max_chars), ("min_chars", min_chars)):
            if isinstance(value, bool) or not isinstance(value, int):
                raise StrategyConfigError(f"{name} must be an integer")
        if not isinstance(version, str):
            raise StrategyConfigError("version must be a string")
        try:
            normalized = ChunkConfig(
                max_chars=max_chars,
                min_chars=min_chars,
                version=version,
            )
        except (TypeError, ValueError) as exc:
            raise StrategyConfigError(str(exc)) from exc
        return {
            "max_chars": normalized.max_chars,
            "min_chars": normalized.min_chars,
            "version": normalized.version,
        }

    def chunk(
        self, markdown: str, config: Mapping[str, object] | None = None
    ) -> tuple[ChunkOutput, ...]:
        if not isinstance(markdown, str):
            raise TypeError("markdown must be str")
        normalized = self.normalize_config(config)
        native_config = ChunkConfig(
            max_chars=normalized["max_chars"],
            min_chars=normalized["min_chars"],
            version=normalized["version"],
        )
        if self.implementation_rev != LEGACY_IMPLEMENTATION_REV:
            return self._sections(markdown, native_config)
        native_chunks = chunk_markdown(markdown, native_config)
        line_starts = _line_start_offsets(markdown)

        output: list[ChunkOutput] = []
        for expected_seq, native in enumerate(native_chunks):
            if native.index != expected_seq:
                raise RuntimeError("Native Chunker returned non-contiguous sequence numbers")
            start, end = _source_span_from_lines(
                markdown, line_starts, native.start_line, native.end_line
            )
            output.append(
                ChunkOutput(
                    text=native.text,
                    seq=native.index,
                    sha=hashlib.sha256(native.text.encode("utf-8")).digest(),
                    span={
                        "start": start,
                        "end": end,
                        "start_line": native.start_line,
                        "end_line": native.end_line,
                        "unit": SPAN_UNIT,
                    },
                    metadata={
                        "metadata_schema_rev": METADATA_SCHEMA_REV,
                        "strategy_id": self.strategy_id,
                        "strategy_rev": self.strategy_rev,
                        "implementation_rev": self.implementation_rev,
                        "chunker_version": normalized["version"],
                        "heading_path": list(native.heading_path),
                        "block_kinds": list(native.block_kinds),
                        "is_oversized": native.is_oversized,
                        "text_mode": "native_normalized",
                    },
                )
            )
        return tuple(output)

    def _sections(self, source, config, *, structures=None):
        """Pack paragraphs within sections, preserving even a trailing heading."""
        from .recursive import _analyze_source
        from .structures import Structures
        from .linked import LinkedStructures

        linked = structures is not None or self.implementation_rev == IMPLEMENTATION_REV
        if structures is None:
            structures = (LinkedStructures if linked else Structures)(source, _analyze_source(source))
        starts = _line_start_offsets(source)
        size = config.max_chars
        # Headings start new sections. Consecutive titles remain in source
        # order without replacing any not yet consumed by a body paragraph.
        boundaries = {0, len(source)}
        last = None
        for heading in structures.headings:
            if last is None or source[last.end:heading.start].strip():
                boundaries.add(heading.start)
            last = heading
        covered_until = 0
        for r in sorted(structures.figures + structures.regions, key=lambda x: (x.start, -x.end)):
            if r.end <= covered_until:
                continue
            covered_until = r.end
            line_end = source.find("\n", r.end)
            if r.kind in ("formula", "figure", "image") and (
                source[source.rfind("\n", 0, r.start) + 1:r.start].strip()
                or source[r.end:line_end if line_end >= 0 else len(source)].strip()
            ):
                continue
            boundaries.update((r.start, r.end))
        result = []
        edges = structures.section_edges(boundaries) if linked else sorted(boundaries)
        for left, right in zip(edges, edges[1:]):
            start = left
            while start < right:
                if linked:
                    start = structures.resume(start, start)
                    if start >= right:
                        break
                while start < right and source[start] in "\r\n":
                    start += 1
                if start == right:
                    break
                limit = min(right, start + size)
                end, reason = limit, "section"
                if linked and any(start < edge <= limit for edge in structures.edges):
                    end = structures.cut(start, limit, end)
                elif limit < right:
                    reason = "character"
                    for label, pattern in _BREAKS:
                        matches = list(pattern.finditer(source, start, limit))
                        if matches and matches[-1].end() - start >= size // 3:
                            end, reason = matches[-1].end(), label
                            break
                    end = structures.cut(start, limit, end)
                stop = end
                while stop > start and source[stop - 1] in "\r\n":
                    stop -= 1
                if stop > start and source[start:stop].strip():
                    value = source[start:stop]
                    meta = structures.metadata(start, stop, reason)
                    kinds = meta["block_kinds"]
                    if "code_block" in kinds:
                        kinds[kinds.index("code_block")] = "fence"
                    if kinds == ["heading"] and any(
                        start <= h.start < stop and source[h.end:stop].strip()
                        for h in structures.headings
                    ):
                        kinds.append("paragraph")
                    meta.update(metadata_schema_rev=METADATA_SCHEMA_REV, strategy_id=self.strategy_id,
                                strategy_rev=self.strategy_rev, implementation_rev=self.implementation_rev,
                                chunker_version=config.version, text_mode="native_normalized",
                                is_oversized=len(value) > size)
                    result.append(ChunkOutput(value, len(result), hashlib.sha256(value.encode()).digest(),
                                              dict(start=start, end=stop, unit=SPAN_UNIT,
                                                   start_line=bisect_right(starts, start),
                                                   end_line=bisect_right(starts, stop - 1)), meta))
                start = end
        return tuple(result)


_BREAKS = (
    ("paragraph", re.compile(r"\n[ \t]*\r?\n")),
    ("sentence", re.compile(r"[。！？]|[.!?](?=\s)")),
    ("word", re.compile(r"\s+")),
)


def _line_start_offsets(markdown: str) -> tuple[int, ...]:
    starts = [0]
    starts.extend(index + 1 for index, char in enumerate(markdown) if char == "\n")
    return tuple(starts)


def _source_span_from_lines(
    markdown: str,
    line_starts: tuple[int, ...],
    start_line: int,
    end_line: int,
) -> tuple[int, int]:
    if start_line < 1 or end_line < start_line or end_line > len(line_starts):
        raise RuntimeError(
            f"Native Chunker returned an invalid line range {start_line}..{end_line}"
        )
    start = line_starts[start_line - 1]
    if end_line < len(line_starts):
        end = line_starts[end_line] - 1
        if end > start and markdown[end - 1] == "\r":
            end -= 1
    else:
        end = len(markdown)
    if start >= end:
        raise RuntimeError(
            f"Native Chunker returned an empty source span {start_line}..{end_line}"
        )
    return start, end
