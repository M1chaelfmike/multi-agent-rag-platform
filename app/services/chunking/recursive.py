"""Deterministic Markdown-aware recursive text splitter."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Mapping
from dataclasses import dataclass
import re
from app.services.chunking.structures import Structures
from app.services.chunking.linked import LinkedStructures

from app.services.chunking.contracts import (
    IMPLEMENTATION_REV,
    LEGACY_IMPLEMENTATION_REV,
    METADATA_SCHEMA_REV,
    SPAN_UNIT,
    ChunkOutput,
    StrategyConfigError,
    sha256_bytes,
)


_ATX_HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+?)\s*#*\s*$")
_SETEXT_HEADING = re.compile(r"^ {0,3}(=+|-+)\s*$")
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_TABLE_DIVIDER = re.compile(
    r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)*\|?\s*$"
)
_PARAGRAPH_BREAK = re.compile(r"\r?\n[ \t]*\r?\n[ \t]*")
_WHITESPACE = re.compile(r"\s+")

_HEADING_PRIORITY = "heading"
_PARAGRAPH_PRIORITY = "paragraph"
_LINE_PRIORITY = "line"
_SPACE_PRIORITY = "space"
_CHAR_PRIORITY = "character"
_BLOCK_PRIORITY = "protected_block"
_END_PRIORITY = "end"


@dataclass(frozen=True, slots=True)
class _Line:
    start: int
    end: int
    text: str


@dataclass(frozen=True, slots=True)
class _ProtectedBlock:
    kind: str
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class _Heading:
    start: int
    end: int
    level: int
    title: str
    path: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _SourceLayout:
    lines: tuple[_Line, ...]
    blocks: tuple[_ProtectedBlock, ...]
    headings: tuple[_Heading, ...]
    heading_starts: tuple[int, ...]
    paragraph_starts: tuple[int, ...]
    line_starts: tuple[int, ...]
    space_ends: tuple[int, ...]


class RecursiveTextStrategy:
    """Split on Markdown headings, paragraphs, lines, whitespace, then chars."""

    strategy_id = "recursive"
    strategy_rev = "1"
    implementation_rev = IMPLEMENTATION_REV
    display_name = "Recursive Text Splitter"
    description = (
        "Markdown-aware recursive splitter with heading paths, exact source "
        "spans, protected code/table blocks, and configurable overlap."
    )
    available = True
    unavailable_reason = None
    config_fields = {
        "chunk_size": {
            "type": "integer",
            "default": 1200,
            "minimum": 1,
            "unit": "unicode_codepoint",
        },
        "overlap": {
            "type": "integer",
            "default": 0,
            "minimum": 0,
            "constraint": "less than chunk_size",
            "unit": "unicode_codepoint",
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
            raise StrategyConfigError(
                f"Unsupported recursive config keys: {', '.join(unknown)}"
            )
        chunk_size = raw.get("chunk_size", 1200)
        overlap = raw.get("overlap", 0)
        for name, value in (("chunk_size", chunk_size), ("overlap", overlap)):
            if isinstance(value, bool) or not isinstance(value, int):
                raise StrategyConfigError(f"{name} must be an integer")
        if chunk_size < 1:
            raise StrategyConfigError("chunk_size must be at least 1")
        if overlap < 0 or overlap >= chunk_size:
            raise StrategyConfigError("overlap must be >=0 and less than chunk_size")
        return {"chunk_size": chunk_size, "overlap": overlap}

    def chunk(
        self, markdown: str, config: Mapping[str, object] | None = None
    ) -> tuple[ChunkOutput, ...]:
        if not isinstance(markdown, str):
            raise TypeError("markdown must be str")
        normalized = self.normalize_config(config)
        chunk_size = int(normalized["chunk_size"])
        overlap = int(normalized["overlap"])
        if not markdown:
            return ()

        layout = _analyze_source(markdown)
        linked = self.implementation_rev == IMPLEMENTATION_REV
        structures = None
        if self.implementation_rev != LEGACY_IMPLEMENTATION_REV:
            structures = (LinkedStructures if linked else Structures)(markdown, layout)
        output: list[ChunkOutput] = []
        start = 0
        source_length = len(markdown)
        while start < source_length:
            if linked and output:
                start = structures.resume(start, output[-1].span["end"])
                if start >= source_length:
                    break
            provisional_end = min(source_length, start + chunk_size)
            if provisional_end == source_length:
                end = source_length
                priority = _END_PRIORITY
            else:
                end, priority = _choose_cut(
                    layout, start, provisional_end, chunk_size
                )
            if structures:
                # A short overlap must not keep emitting the same prefix when
                # the next structure fits only in a fresh window.
                if output and end <= output[-1].span["end"]:
                    start = output[-1].span["end"]
                    continue
                protected = structures.cut(start, provisional_end, end)
                if protected != end:
                    end, priority = protected, _BLOCK_PRIORITY
                if output and end <= output[-1].span["end"]:
                    start = output[-1].span["end"]
                    continue
            if end <= start:
                raise RuntimeError("Recursive splitter failed to make progress")

            text = markdown[start:end]
            output.append(
                ChunkOutput(
                    text=text,
                    seq=len(output),
                    sha=sha256_bytes(text),
                    span={
                        "start": start,
                        "end": end,
                        "start_line": _line_number(layout.lines, start),
                        "end_line": _line_number(layout.lines, end - 1),
                        "unit": SPAN_UNIT,
                    },
                    metadata={
                        "metadata_schema_rev": METADATA_SCHEMA_REV,
                        "strategy_id": self.strategy_id,
                        "strategy_rev": self.strategy_rev,
                        "implementation_rev": self.implementation_rev,
                        "heading_path": list(_heading_path_at(layout, start)),
                        "block_kinds": list(_block_kinds_in_span(layout, start, end)),
                        "boundary": priority,
                        "text_mode": "source_exact",
                        "is_oversized": False,
                        **(structures.metadata(start, end, priority) if structures else {}),
                    },
                )
            )
            if end == source_length:
                break

            next_start = max(start + 1, end - overlap)
            next_start = _avoid_small_protected_block_split(
                layout, next_start, end, chunk_size
            )
            if structures:
                next_start = structures.overlap_start(next_start, end)
            start = next_start
        return tuple(output)


def _analyze_source(source: str) -> _SourceLayout:
    lines = _scan_lines(source)
    blocks = _scan_protected_blocks(source, lines)
    headings = _scan_headings(lines, blocks)

    paragraph_starts = tuple(
        sorted(
            match.end()
            for match in _PARAGRAPH_BREAK.finditer(source)
            if not _inside_block(match.end(), blocks)
        )
    )
    line_starts = tuple(line.start for line in lines[1:])
    space_ends = tuple(
        sorted(
            match.end()
            for match in _WHITESPACE.finditer(source)
            if match.end() < len(source)
        )
    )
    return _SourceLayout(
        lines=lines,
        blocks=blocks,
        headings=headings,
        heading_starts=tuple(heading.start for heading in headings),
        paragraph_starts=paragraph_starts,
        line_starts=line_starts,
        space_ends=space_ends,
    )


def _scan_lines(source: str) -> tuple[_Line, ...]:
    lines: list[_Line] = []
    start = 0
    for match in re.finditer(r".*(?:\r\n|\n|\r|$)", source):
        end = match.end()
        if end == start and match.start() == len(source):
            break
        raw = source[start:end]
        lines.append(_Line(start=start, end=end, text=raw.rstrip("\r\n")))
        start = end
        if start >= len(source):
            break
    return tuple(lines)


def _scan_protected_blocks(
    source: str, lines: tuple[_Line, ...]
) -> tuple[_ProtectedBlock, ...]:
    blocks: list[_ProtectedBlock] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        fence = _FENCE.match(line.text)
        if fence:
            marker = fence.group(1)
            close = re.compile(
                rf"^ {{0,3}}{re.escape(marker[0])}{{{len(marker)},}}\s*$"
            )
            end_index = len(lines) - 1
            for candidate in range(index + 1, len(lines)):
                if close.match(lines[candidate].text):
                    end_index = candidate
                    break
            blocks.append(_ProtectedBlock("code_block", line.start, lines[end_index].end))
            index = end_index + 1
            continue

        stripped = line.text.lstrip()
        if stripped.lower().startswith("<table"):
            end_index = len(lines) - 1
            for candidate in range(index, len(lines)):
                if "</table>" in lines[candidate].text.lower():
                    end_index = candidate
                    break
            blocks.append(_ProtectedBlock("html_table", line.start, lines[end_index].end))
            index = end_index + 1
            continue

        if (
            index + 1 < len(lines)
            and "|" in line.text
            and "|" in lines[index + 1].text
            and _TABLE_DIVIDER.match(lines[index + 1].text)
        ):
            end_index = index + 1
            while end_index + 1 < len(lines):
                candidate = lines[end_index + 1].text
                if not candidate.strip() or "|" not in candidate:
                    break
                end_index += 1
            blocks.append(_ProtectedBlock("table", line.start, lines[end_index].end))
            index = end_index + 1
            continue
        index += 1
    return tuple(blocks)


def _scan_headings(
    lines: tuple[_Line, ...], blocks: tuple[_ProtectedBlock, ...]
) -> tuple[_Heading, ...]:
    headings: list[_Heading] = []
    stack: list[tuple[int, str]] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        if any(block.start <= line.start < block.end for block in blocks):
            index += 1
            continue
        match = _ATX_HEADING.match(line.text)
        if match:
            level = len(match.group(1))
            title = match.group(2).strip()
            end = line.end
            index += 1
        elif (
            line.text.strip()
            and index + 1 < len(lines)
            and not any(
                block.start <= lines[index + 1].start < block.end
                for block in blocks
            )
            and (setext := _SETEXT_HEADING.match(lines[index + 1].text))
        ):
            level = 1 if setext.group(1).startswith("=") else 2
            title = line.text.strip()
            end = lines[index + 1].end
            index += 2
        else:
            index += 1
            continue
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        headings.append(
            _Heading(
                start=line.start,
                end=end,
                level=level,
                title=title,
                path=tuple(item[1] for item in stack),
            )
        )
    return tuple(headings)


def _choose_cut(
    layout: _SourceLayout,
    start: int,
    end: int,
    chunk_size: int,
) -> tuple[int, str]:
    crossing = next(
        (block for block in layout.blocks if block.start < end < block.end), None
    )
    if crossing is not None and crossing.start > start:
        return crossing.start, _BLOCK_PRIORITY

    heading = _latest_boundary(
        layout.heading_starts,
        start,
        end,
        layout.blocks,
        allow_huge_block_split=False,
    )
    if heading is not None:
        return heading, _HEADING_PRIORITY

    paragraph = _latest_boundary(
        layout.paragraph_starts,
        start,
        end,
        layout.blocks,
        allow_huge_block_split=False,
    )
    if paragraph is not None:
        return paragraph, _PARAGRAPH_PRIORITY

    line = _latest_boundary(
        layout.line_starts,
        start,
        end,
        layout.blocks,
        allow_huge_block_split=True,
        chunk_size=chunk_size,
    )
    if line is not None:
        return line, _LINE_PRIORITY

    space = _latest_boundary(
        layout.space_ends,
        start,
        end,
        layout.blocks,
        allow_huge_block_split=True,
        chunk_size=chunk_size,
    )
    if space is not None:
        return space, _SPACE_PRIORITY
    return end, _CHAR_PRIORITY


def _latest_boundary(
    candidates: tuple[int, ...],
    start: int,
    end: int,
    blocks: tuple[_ProtectedBlock, ...],
    *,
    allow_huge_block_split: bool,
    chunk_size: int = 0,
) -> int | None:
    index = bisect_right(candidates, end) - 1
    while index >= 0:
        candidate = candidates[index]
        if candidate <= start:
            return None
        containing = next(
            (
                block
                for block in blocks
                if block.start < candidate < block.end
            ),
            None,
        )
        if containing is None:
            return candidate
        if (
            allow_huge_block_split
            and containing.end - containing.start > chunk_size
        ):
            return candidate
        index -= 1
    return None


def _inside_block(
    position: int, blocks: tuple[_ProtectedBlock, ...]
) -> bool:
    return any(block.start < position < block.end for block in blocks)


def _avoid_small_protected_block_split(
    layout: _SourceLayout,
    proposed_start: int,
    previous_end: int,
    chunk_size: int,
) -> int:
    for block in layout.blocks:
        if block.start < proposed_start < block.end:
            if block.end - block.start <= chunk_size and block.end <= previous_end:
                return block.end
    return proposed_start


def _line_number(lines: tuple[_Line, ...], position: int) -> int:
    starts = tuple(line.start for line in lines)
    return max(1, bisect_right(starts, position))


def _heading_path_at(layout: _SourceLayout, position: int) -> tuple[str, ...]:
    index = bisect_right(layout.heading_starts, position) - 1
    if index < 0:
        return ()
    return layout.headings[index].path


def _block_kinds_in_span(
    layout: _SourceLayout, start: int, end: int
) -> tuple[str, ...]:
    kinds = [
        block.kind
        for block in layout.blocks
        if block.start < end and block.end > start
    ]
    kinds.extend(
        "heading"
        for heading in layout.headings
        if heading.start < end and heading.end > start
    )
    return tuple(dict.fromkeys(kinds))
