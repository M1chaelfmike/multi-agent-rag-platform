"""Chunk complete sections, paragraphs and sentences with standalone media."""
from bisect import bisect_right
from dataclasses import replace
import hashlib
import re
from typing import Iterator

from app.services.chunk_processor import (
    CHUNKER_VERSION, PARAGRAPH_REPAIR_CHUNKER_VERSION, Block, Chunk, ChunkConfig, _ATOMIC_KINDS,
    _TABLE_CONTINUATION, _TABLE_FOOTNOTE, _TABLE_NOTE, _TABLE_TITLE, parse_blocks,
)


_FIGURES = {'image', 'figure'}
_TABLES = {'table', 'html_table'}
_ANNOTATIONS = {'figure_title', 'image_description', 'table_title', 'table_description'}
_TABLE_NOTES = {'table_note', 'table_footnote'}
_FRAGMENT_NOTE = re.compile(r'\b(?:this (?:page|part|fragment)|rows? (?:on|in) this)\b|本页|本段|此页', re.I)
_SENTENCE_END = re.compile(r'[。！？]+[”’」』）】]*|[.!?]+["”’\')\]]*(?=\s|$)')
_ABBREVIATION = re.compile(
    r'(?:\b(?:e\.g|i\.e|et al|figs?|dr|mr|mrs|ms|prof|eqs?|refs?|vs|approx|no|vol|al)\.|\b[A-Z]\.)$',
    re.I,
)
_TERMINAL = re.compile(r'[.!?。！？…]["”’\')\]」』）】]*$')
_NON_PROSE = re.compile(r'^\s*(?:[<>|]|[-*+]\s|\d+[.)]\s|\[\d+\]\s)', re.M)
_LOWERCASE_WORD = re.compile(r"^[a-z]+(?:[-'][a-z]+)*(?=\W|$)")
_HAN_BOUNDARY = re.compile(r'[\u3400-\u4dbf\u4e00-\u9fff]')
_TRAILING_URL_SCHEME = re.compile(r'\bhttps?://$', re.I)
_HYPHENATED_END = re.compile(r'([A-Za-z]+)([-\u00ad\u2010])$')
_PROSE_WORD = re.compile(r'[A-Za-z]+(?:-[A-Za-z]+)*')
_IMAGE_DATA_WRAPPER = re.compile(
    r'(?is)^\s*<details\b[^>]*>\s*<summary>\s*(?:line|other|flowchart|text_image)\s*</summary>'
    r'(?P<body>.*?)</details\s*>\s*$',
)


def _matches_table_footnote(note: Block, table: Block) -> bool:
    match = _TABLE_FOOTNOTE.match(note.text.strip().lstrip('> '))
    if not match:
        return False
    marker = match['marker']
    if marker[0] != '*':
        return marker in table.text
    escaped = re.escape(marker)
    return bool(re.search(rf'<sup>\s*{escaped}\s*</sup>|\w\\?{escaped}(?=\s*(?:\||</t[dh]>|$))',
                          table.text, re.I | re.M))


def _media_blocks(blocks: list[Block], *, table_notes: bool = False) -> Iterator[Block]:
    """Bind only adjacent annotations from the same section to their asset."""
    table_titles: dict[tuple[tuple[str, ...], str], str] = {}
    index = 0
    while index < len(blocks):
        first = blocks[index]
        before = []
        asset_index = index
        while asset_index < len(blocks) and blocks[asset_index].kind in _ANNOTATIONS:
            before.append(blocks[asset_index])
            asset_index += 1
        asset = blocks[asset_index] if asset_index < len(blocks) else first
        if asset.kind in _FIGURES:
            roles = {'figure_title', 'image_description', 'disclosure'}
        elif asset.kind in _TABLES:
            roles = {'table_title', 'table_description'}
            if table_notes:
                roles.update(_TABLE_NOTES)
        else:
            roles = set()
        if not roles or any(item.kind not in roles or item.heading_path != asset.heading_path for item in before):
            yield replace(first, kind='paragraph') if first.kind in (_ANNOTATIONS | _TABLE_NOTES) else first
            index += 1
            continue

        parts = before + [asset]
        seen = {item.kind for item in before}
        index = asset_index + 1
        while index < len(blocks):
            item = blocks[index]
            if (item.heading_path != asset.heading_path or item.kind not in roles
                    or (item.kind in seen and item.kind not in _TABLE_NOTES)):
                break
            if item.kind == 'table_title' and index + 1 < len(blocks) and blocks[index + 1].kind in _TABLES:
                break
            if item.kind in _TABLE_NOTES and item.start_line - parts[-1].end_line > 3:
                break
            if item.kind == 'table_footnote' and not _matches_table_footnote(item, asset):
                break
            parts.append(item)
            seen.add(item.kind)
            index += 1

        captions = [item for item in parts if item.kind == 'table_title']
        continued_title = None
        if captions:
            caption = captions[0].text.strip()
            if label := _TABLE_TITLE.match(caption):
                key = (asset.heading_path, (label[1] or label[2]).casefold())
                if _TABLE_CONTINUATION.fullmatch(caption):
                    continued_title = table_titles.get(key)
                else:
                    table_titles[key] = caption

        text = []
        chart_tables = []
        if continued_title:
            text.append(continued_title)
        for item in parts:
            wrapper = _IMAGE_DATA_WRAPPER.fullmatch(item.text) if item.kind == 'disclosure' else None
            if wrapper:
                body = wrapper['body']
                if body.lstrip().startswith(('|', '<table')):
                    data = list(_media_blocks(parse_blocks(body, structured=True, table_notes=table_notes),
                                              table_notes=table_notes))
                    if len(data) == 1 and data[0].kind in _TABLES:
                        chart = data[0]
                        offset = item.start_line - 1 + item.text.count('\n', 0, wrapper.start('body'))
                        title = next((part.text for part in parts if part.kind == 'figure_title'), '')
                        chart_tables.append(replace(chart, heading_path=asset.heading_path + ((title,) if title else ()),
                                                    start_line=chart.start_line + offset, end_line=chart.end_line + offset))
                        continue
                text.append(body.strip())
            else:
                text.append(item.text)
        yield replace(asset, text='\n\n'.join(part for part in text if part),
                      start_line=parts[0].start_line, end_line=parts[-1].end_line)
        yield from chart_tables


def _with_continued_table_notes(blocks: Iterator[Block]) -> list[Block]:
    """Share whole-table notes after the final continuation, leaving page notes local."""
    result = list(blocks)
    groups: dict[tuple[tuple[str, ...], str], list[int]] = {}
    continuations: set[int] = set()
    for index, block in enumerate(result):
        if block.kind not in _TABLES:
            continue
        parts = [part.strip().lstrip('>*_ ') for part in block.text.split('\n\n')]
        label = next((match for part in parts if (match := _TABLE_TITLE.match(part))), None)
        if label:
            groups.setdefault((block.heading_path, (label[1] or label[2]).casefold()), []).append(index)
            if any(_TABLE_CONTINUATION.fullmatch(part) for part in parts):
                continuations.add(index)
    for group in groups.values():
        if len(group) < 2 or group[-1] not in continuations:
            continue
        last = result[group[-1]]
        shared = []
        for part in last.text.split('\n\n'):
            candidate = part.strip().lstrip('>*_ ')
            label = _TABLE_NOTE.match(candidate)
            if (label and not _FRAGMENT_NOTE.search(part)
                    and not _TABLE_FOOTNOTE.match(candidate[label.end():].removeprefix('**').removeprefix('__').lstrip())):
                shared.append(part)
        for index in group[:-1]:
            block = result[index]
            missing = [note for note in shared if note not in block.text.split('\n\n')]
            if missing:
                result[index] = replace(block, text='\n\n'.join((block.text, *missing)))
    return result


def source_tables(markdown: str) -> Iterator[Block]:
    """Locate standalone tables and chart data tables in the original Markdown."""
    blocks = parse_blocks(markdown, structured=True, table_notes=True)
    return (block for block in _with_continued_table_notes(_media_blocks(blocks, table_notes=True)) if block.kind in _TABLES)


def _sentence_ends(text: str) -> Iterator[int]:
    for match in _SENTENCE_END.finditer(text):
        end = match.end()
        if match[0][0] == '.' and _ABBREVIATION.search(text[max(0, end - 24):end]):
            continue
        yield end
    if text and not text[-1].isspace():
        yield len(text)


def _line_starts(block: Block) -> tuple[tuple[int, int], ...]:
    if block.source_line_starts:
        return block.source_line_starts
    offsets = (0, *(match.end() for match in re.finditer('\n', block.text)))
    return tuple((offset, block.start_line + index) for index, offset in enumerate(offsets))


def _paragraph_joiner(before: Block, after: Block) -> str | None:
    """Recognize unambiguous prose continuations across extraction blank lines."""
    if (before.kind != 'paragraph' or after.kind != 'paragraph'
            or before.heading_path != after.heading_path or after.start_line - before.end_line > 3):
        return None
    left, right = before.text, after.text
    if not left or not right or _NON_PROSE.search(left) or _NON_PROSE.search(right):
        return None
    if _TERMINAL.search(left) and not _ABBREVIATION.search(left[-24:]):
        return None
    if _LOWERCASE_WORD.match(right):
        return '' if _HYPHENATED_END.search(left) or _TRAILING_URL_SCHEME.search(left) else ' '
    if _HAN_BOUNDARY.fullmatch(right[0]) and _HAN_BOUNDARY.search(left[-8:]):
        return ''
    return None


def _repair_paragraphs(blocks: list[Block]) -> list[Block]:
    repaired: list[Block] = []
    known_words: set[str] | None = None
    for block in blocks:
        joiner = _paragraph_joiner(repaired[-1], block) if repaired else None
        if joiner is None:
            repaired.append(block)
            continue
        previous = repaired[-1]
        left = previous.text
        hyphenated = _HYPHENATED_END.search(left) if not joiner else None
        following_word = _LOWERCASE_WORD.match(block.text) if hyphenated else None
        if hyphenated and following_word:
            if known_words is None:
                known_words = {word.lower() for part in blocks if part.kind in {'paragraph', 'heading'}
                               for word in _PROSE_WORD.findall(part.text)}
            prefix, hyphen = hyphenated.groups()
            suffix = following_word[0]
            combined = (prefix + suffix).lower()
            marked = (prefix + '-' + suffix).lower()
            # Keep intentional compounds unless the document shows the unbroken spelling.
            if hyphen == '\u00ad' or (combined in known_words and marked not in known_words):
                left = left[:-1]
        offset = len(left) + len(joiner)
        repaired[-1] = replace(
            previous, text=left + joiner + block.text, end_line=block.end_line,
            source_line_starts=_line_starts(previous) + tuple((offset + pos, line) for pos, line in _line_starts(block)),
        )
    return repaired


def _split_on_sentences(block: Block, limit: int, first_limit: int) -> Iterator[Block]:
    """Split only at sentence ends, retaining any individually oversized sentence."""
    if len(block.text) <= limit:
        yield block
        return

    text = block.text
    line_starts = _line_starts(block)
    offsets = [offset for offset, _ in line_starts]

    def source_line(position: int) -> int:
        return line_starts[bisect_right(offsets, position) - 1][1]

    def span(start: int, end: int) -> Block:
        body = text[start:end].lstrip()
        start = end - len(body)
        body = body.rstrip()
        return replace(block, text=body,
                       start_line=source_line(start), end_line=source_line(start + len(body) - 1),
                       source_line_starts=())

    start = last_end = 0
    budget = first_limit
    for end in _sentence_ends(text):
        if end == last_end:
            continue
        if end - start > budget and start < last_end:
            yield span(start, last_end)
            start = last_end
            budget = limit
        last_end = end
    if start < len(text):
        yield span(start, len(text))


def chunk_sections(blocks: list[Block], config: ChunkConfig) -> list[Chunk]:
    table_notes = config.version == CHUNKER_VERSION
    if table_notes or config.version == PARAGRAPH_REPAIR_CHUNKER_VERSION:
        blocks = _repair_paragraphs(blocks)
    result: list[Chunk] = []
    headings: list[Block] = []
    current: list[Block] = []
    size = 0

    def flush() -> None:
        nonlocal size
        if not current:
            return
        text = '\n\n'.join(part.text for part in current)
        result.append(Chunk(len(result), text, current[-1].heading_path, current[0].start_line,
                            current[-1].end_line, tuple(dict.fromkeys(part.kind for part in current)),
                            len(text) > config.max_chars, hashlib.sha256(text.encode('utf-8')).hexdigest()))
        current.clear()
        size = 0

    def append(block: Block) -> None:
        nonlocal size
        if not current and headings:
            current.extend(headings)
            size = sum(len(part.text) + 2 for part in headings) - 2
            headings.clear()
        size += (2 if current else 0) + len(block.text)
        current.append(block)

    media = _media_blocks(blocks, table_notes=table_notes)
    for block in _with_continued_table_notes(media) if table_notes else media:
        if block.kind == 'heading':
            flush()
            path = block.heading_path
            headings[:] = [part for part in headings if path[:len(part.heading_path)] == part.heading_path]
            headings.append(block)
        elif block.kind in (_ATOMIC_KINDS | {'disclosure'}):
            flush()
            append(block)
            flush()
        else:
            if current and size + 2 + len(block.text) > config.max_chars:
                flush()
            title_chars = sum(len(part.text) + 2 for part in headings)
            first_budget = max(1, config.max_chars - title_chars)
            for index, part in enumerate(_split_on_sentences(block, config.max_chars, first_budget)):
                if index:
                    flush()
                append(part)
    flush()
    return result
