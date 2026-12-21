"""P5-01: deterministic, offline Markdown -> structure-aware chunks.

No network, SQL, LLM, or tokenizer dependencies. All limits are in Unicode
code points, not embedding-model tokens; do not infer token budgets from them.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import re
from typing import Literal

LEGACY_CHUNKER_VERSION = 'markdown-structure-v1.1'
INITIAL_STRUCTURED_CHUNKER_VERSION = 'markdown-structure-v1.2'
PARAGRAPH_REPAIR_CHUNKER_VERSION = 'markdown-structure-v1.3'
CHUNKER_VERSION = 'markdown-structure-v1.4'
SUPPORTED_CHUNKER_VERSIONS = (
    CHUNKER_VERSION, PARAGRAPH_REPAIR_CHUNKER_VERSION, INITIAL_STRUCTURED_CHUNKER_VERSION, LEGACY_CHUNKER_VERSION,
)
_HEADING = re.compile(r'^ {0,3}(#{1,6})[ \t]+(.+?)\s*$')
_FENCE = re.compile(r'^ {0,3}(`{3,}|~{3,})')
_TABLE_DIVIDER = re.compile(r'^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$')
_HTML_TABLE = re.compile(r'^\s*<(table|figure)\b', re.IGNORECASE)
_IMAGE = re.compile(r'!\[[^\]]*\]\([^\n]+\)|<img\b', re.IGNORECASE)
_STANDALONE_IMAGE = re.compile(r'!\[[^\]]*\]\([^\n]+\)|<img\b[^>]*>', re.IGNORECASE)
_CAPTION = re.compile(r'^\s*(?:>\s*)?(?:\*\*)?(?:(?:fig(?:ure)?|table)\s*[\dIVX]+[\s.:\-]|(?:image|figure|vlm)\s*(?:caption|description)\b|(?:图片|图像)描述[:：])', re.IGNORECASE)
_SOFT_CUT = re.compile(r'[。！？.!?;；](?:\s|$)|\s')
_ATOMIC_KINDS = frozenset({'fence', 'table', 'html_table', 'figure', 'math', 'image'})
# A small, explicit noise rule for publisher-generated first-page badges.
# Do not classify genuine headings in the body or fuzzy-match arbitrary headings.
_FRONTMATTER_BADGE = frozenset({'review', 'article', 'research article', 'original article'})
_TABLE_CONTINUATION = re.compile(r'^\s*Table\s+[0-9IVX]+\.?\s*(?:Cont\.?|Continued\.?)\s*$', re.IGNORECASE)
_FIGURE_TITLE = re.compile(r'^(?:Fig(?:ure)?\.?\s*\d+[A-Za-z]?\s*[:.：-]|图\s*\d+\s*[:.：、-]?)', re.I)
_TABLE_TITLE = re.compile(r'^(?:Tab(?:le)?\.?\s*([0-9]+|[IVX]+)\s*[:.：-]|表\s*(\d+)\s*[:.：、-]?)', re.I)
_IMAGE_DESCRIPTION = re.compile(r'^(?:image|figure|vlm)\s*(?:caption|description)\b|^(?:图片|图像)(?:解读|描述)', re.I)
_TABLE_DESCRIPTION = re.compile(r'^table\s*(?:description|interpretation)\b|^表格(?:解读|描述)', re.I)
_TABLE_NOTE = re.compile(
    r'^(?:(?:table\s+)?notes?|footnotes?|(?:data\s+)?source|abbreviations|注(?:释|解)?|表注|脚注|数据来源|来源|缩写)'
    r'(?:\*{1,2}|_{1,2})?\s*[:：]', re.I,
)
_TABLE_FOOTNOTE = re.compile(r'^\\?(?P<marker>\*{1,3}|[†‡§])\s+\S')
_DETAILS = re.compile(r'^\s*<details\b', re.I)
_END_DETAILS = re.compile(r'</details\s*>', re.I)
_NUMBERED_HEADING = re.compile(r'^(\d+(?:\.\d+)*)\.?\s+\S')


@dataclass(frozen=True)
class ChunkConfig:
    max_chars: int = 1600
    min_chars: int = 300
    version: str = CHUNKER_VERSION

    def __post_init__(self):
        if not 200 <= self.max_chars <= 20000:
            raise ValueError('max_chars must be 200..20000')
        if not 0 <= self.min_chars < self.max_chars:
            raise ValueError('min_chars must be >=0 and < max_chars')
        if self.version not in SUPPORTED_CHUNKER_VERSIONS:
            raise ValueError('Unsupported chunker version')

    def fingerprint(self) -> str:
        payload = asdict(self)
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def chunk_config_from_settings(settings: object | None = None) -> ChunkConfig:
    """Resolve default ChunkConfig from unified settings without altering fingerprint fields."""
    if settings is None:
        return ChunkConfig()
    return ChunkConfig(
        max_chars=int(getattr(settings, 'CHUNK_MAX_CHARS', 1600)),
        min_chars=int(getattr(settings, 'CHUNK_MIN_CHARS', 300)),
        version=str(getattr(settings, 'CHUNKER_VERSION', CHUNKER_VERSION)),
    )


@dataclass(frozen=True)
class Block:
    text: str
    kind: str
    start_line: int
    end_line: int
    heading_path: tuple[str, ...]
    source_line_starts: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True)
class Chunk:
    index: int
    text: str
    heading_path: tuple[str, ...]
    start_line: int
    end_line: int
    block_kinds: tuple[str, ...]
    is_oversized: bool
    content_sha256: str


def _is_markdown_table(lines: list[str], i: int) -> bool:
    return i + 1 < len(lines) and '|' in lines[i] and bool(_TABLE_DIVIDER.match(lines[i + 1]))


def _annotation_kind(line: str, table_notes: bool = False) -> str | None:
    label = line.strip().lstrip('>*_ ')
    if table_notes:
        if _TABLE_NOTE.match(label):
            return 'table_note'
        if _TABLE_FOOTNOTE.match(line.strip().lstrip('> ')):
            return 'table_footnote'
    for pattern, kind in ((_FIGURE_TITLE, 'figure_title'), (_TABLE_TITLE, 'table_title'),
                          (_IMAGE_DESCRIPTION, 'image_description'), (_TABLE_DESCRIPTION, 'table_description')):
        if pattern.match(label):
            return kind
    return None


def _is_special(lines: list[str], i: int, structured: bool = False, table_notes: bool = False) -> bool:
    if i >= len(lines):
        return False
    s = lines[i]
    return bool(_HEADING.match(s) or _FENCE.match(s) or _HTML_TABLE.match(s)
                or s.lstrip().startswith('$$') or (_STANDALONE_IMAGE.fullmatch(s.strip()) if structured else _IMAGE.search(s))
                or _is_markdown_table(lines, i)
                or (structured and (_DETAILS.match(s) or _annotation_kind(s, table_notes))))


def parse_blocks(markdown: str, *, structured: bool = False, table_notes: bool = False) -> list[Block]:
    """Read Markdown without splitting fenced code, tables, equations or images.

    A caption following a standalone image is kept with that image block.
    Headings are included in the text and heading_path is recorded separately.
    """
    lines = markdown.splitlines()
    path: list[str] = []
    heading_stack: list[tuple[int, tuple[str, ...], str]] = []
    blocks: list[Block] = []
    n = len(lines)
    i = 0
    while i < n:
        if not lines[i].strip():
            i += 1
            continue
        start = i
        line = lines[i]
        heading = _HEADING.match(line)
        if heading:
            level = len(heading.group(1))
            title = heading.group(2).strip()
            # strip a closing ATX sequence only when preceded by whitespace
            title = re.sub(r'\s+#+\s*$', '', title).strip()
            # This publisher badge is not a real section. Preserve its words,
            # but do not let it override the paper's actual title path.
            if (start < 80 and title.casefold() == 'check for updates'
                    and path and blocks):
                i += 1
                kind = 'paragraph'
                fake_frontmatter_heading = title
            else:
                if structured:
                    number = _NUMBERED_HEADING.match(title)
                    parts = tuple(number[1].split('.')) if number else ()
                    while heading_stack:
                        parent_level, parent_parts, _ = heading_stack[-1]
                        numbered_child = bool(parent_parts and len(parent_parts) < len(parts)
                                              and parts[:len(parent_parts)] == parent_parts)
                        if parent_level < level or (parent_level == level and numbered_child):
                            break
                        heading_stack.pop()
                    heading_stack.append((level, parts, title))
                    path = [entry[2] for entry in heading_stack]
                else:
                    path = path[:level - 1] + [title]
                i += 1
                kind = 'heading'
                fake_frontmatter_heading = None
        elif fence := _FENCE.match(line):
            delim = fence.group(1)
            close = re.compile(r'^ {0,3}' + re.escape(delim[0]) + '{' + str(len(delim)) + r',}\s*$')
            i += 1
            while i < n:
                matching = bool(close.match(lines[i]))
                i += 1
                if matching:
                    break
            kind = 'fence'
        elif html := _HTML_TABLE.match(line):
            tag = html.group(1).lower()
            i += 1
            while i < n and not re.search(r'</' + tag + r'\s*>', '\n'.join(lines[start:i]), re.IGNORECASE):
                i += 1
            kind = 'html_table' if tag == 'table' else 'figure'
        elif structured and _DETAILS.match(line) and (end := _disclosure_end(lines, i)) is not None:
            i = end
            kind = 'disclosure'
        elif line.lstrip().startswith('$$'):
            i += 1
            if line.strip().count('$$') < 2:
                while i < n:
                    match = '$$' in lines[i]
                    i += 1
                    if match:
                        break
            kind = 'math'
        elif _is_markdown_table(lines, i):
            i += 2
            while i < n and lines[i].strip() and '|' in lines[i]:
                i += 1
            kind = 'table'
        elif structured and _STANDALONE_IMAGE.fullmatch(line.strip()):
            i += 1
            kind = 'image'
        elif structured and (annotation := _annotation_kind(line, table_notes)):
            i += 1
            while i < n and lines[i].strip() and not _is_special(lines, i, structured, table_notes):
                i += 1
            kind = annotation
        elif not structured and _IMAGE.search(line):
            i += 1
            # Keep immediately following multi-line VLM description and caption
            # attached to the image, not as a separately searchable fragment.
            while i < n and lines[i].strip() and not _is_special(lines, i, structured):
                i += 1
            # Some finalizers put a blank line between the image and caption.
            if (i + 1 < n and not lines[i].strip()
                    and _CAPTION.match(lines[i + 1])):
                i += 2
                while i < n and lines[i].strip() and not _is_special(lines, i):
                    i += 1
            kind = 'image'
        else:
            i += 1
            while i < n and lines[i].strip() and not _is_special(lines, i, structured, table_notes):
                i += 1
            kind = 'paragraph'
        raw = '\n'.join(lines[start:i]).strip('\n')
        if heading and fake_frontmatter_heading is not None:
            # Remove only the Markdown '#' marker, not the displayed words.
            raw = fake_frontmatter_heading
        elif heading and structured and len(path) > len(heading[1]):
            raw = f"{'#' * min(6, len(path))} {heading[2]}"
        if raw.strip():
            blocks.append(Block(raw, kind, start + 1, i, tuple(path)))
    return _attach_frontmatter_and_table_captions(blocks, include_continuations=not structured)


def _disclosure_end(lines: list[str], start: int) -> int | None:
    for i in range(start, len(lines)):
        if _END_DETAILS.search(lines[i]):
            return i + 1
        if i > start and (_HEADING.match(lines[i]) or _STANDALONE_IMAGE.fullmatch(lines[i].strip())):
            break
    return None


def _attach_frontmatter_and_table_captions(blocks: list[Block], *, include_continuations: bool = True) -> list[Block]:
    """Attach small publisher labels and table continuation captions safely."""
    if (len(blocks) >= 2 and blocks[0].kind == 'paragraph'
            and blocks[0].start_line <= 5
            and blocks[0].text.strip().casefold() in _FRONTMATTER_BADGE
            and blocks[1].kind == 'heading'
            and len(blocks[1].heading_path) == 1
            and blocks[1].start_line - blocks[0].end_line <= 5):
        badge, title = blocks[:2]
        blocks = [Block(badge.text + '\n\n' + title.text, 'heading',
                        badge.start_line, title.end_line, title.heading_path), *blocks[2:]]
    if not include_continuations:
        return blocks

    output: list[Block] = []
    i = 0
    while i < len(blocks):
        caption = blocks[i]
        if (i + 1 < len(blocks) and caption.kind == 'paragraph'
                and _TABLE_CONTINUATION.fullmatch(caption.text.strip())):
            table = blocks[i + 1]
            if (table.kind in {'html_table', 'table'}
                    and caption.heading_path == table.heading_path
                    and 0 <= table.start_line - caption.end_line <= 3):
                output.append(Block(caption.text + '\n\n' + table.text,
                                    table.kind, caption.start_line, table.end_line,
                                    table.heading_path))
                i += 2
                continue
        output.append(caption)
        i += 1
    return output


def _split_paragraph(block: Block, max_chars: int, min_chars: int) -> list[Block]:
    if len(block.text) <= max_chars:
        return [block]
    results: list[Block] = []
    s = block.text
    while len(s) > max_chars:
        cut = max_chars
        options = [m.end() for m in _SOFT_CUT.finditer(s, min_chars, max_chars)]
        if options:
            cut = options[-1]
        part = s[:cut].strip()
        if part:
            results.append(Block(part, block.kind, block.start_line, block.end_line, block.heading_path))
        s = s[cut:].lstrip()
    if s.strip():
        results.append(Block(s.strip(), block.kind, block.start_line, block.end_line, block.heading_path))
    return results


def chunk_markdown(markdown: str, config: ChunkConfig | None = None) -> list[Chunk]:
    config = config or ChunkConfig()
    if not isinstance(markdown, str):
        raise TypeError('markdown must be str')
    if config.version != LEGACY_CHUNKER_VERSION:
        from app.services.structured_chunks import chunk_sections

        return chunk_sections(parse_blocks(markdown, structured=True, table_notes=config.version == CHUNKER_VERSION), config)
    return _legacy_chunks(markdown, config)


def _legacy_chunks(markdown: str, config: ChunkConfig) -> list[Chunk]:
    blocks: list[Block] = []
    for block in parse_blocks(markdown):
        if block.kind == 'paragraph':
            blocks.extend(_split_paragraph(block, config.max_chars, config.min_chars))
        else:
            blocks.append(block)
    result: list[Chunk] = []
    current: list[Block] = []
    current_chars = 0

    def flush() -> None:
        nonlocal current, current_chars
        if not current:
            return
        text = '\n\n'.join(b.text for b in current)
        result.append(Chunk(
            index=len(result), text=text, heading_path=current[0].heading_path,
            start_line=min(b.start_line for b in current),
            end_line=max(b.end_line for b in current),
            block_kinds=tuple(dict.fromkeys(b.kind for b in current)),
            is_oversized=len(text) > config.max_chars,
            content_sha256=hashlib.sha256(text.encode('utf-8')).hexdigest(),
        ))
        current = []
        current_chars = 0

    index = 0
    while index < len(blocks):
        block = blocks[index]
        # Do not strand a section title when the first paragraph alone nearly
        # fills max_chars. Shift a portion of that paragraph into the next chunk.
        if (len(current) == 1 and current[0].kind == 'heading'
                and block.kind == 'paragraph'
                and block.heading_path == current[0].heading_path):
            budget = config.max_chars - current_chars - 2
            if 100 <= budget < len(block.text):
                tail_reserve = min(config.min_chars, max(40, len(block.text) // 4))
                target = min(budget, max(100, len(block.text) - tail_reserve))
                candidates = [m.end() for m in _SOFT_CUT.finditer(block.text, 100, target)]
                cut = candidates[-1] if candidates else target
                left, right = block.text[:cut].rstrip(), block.text[cut:].lstrip()
                if left and right:
                    blocks[index:index + 1] = [
                        Block(left, block.kind, block.start_line, block.end_line, block.heading_path),
                        Block(right, block.kind, block.start_line, block.end_line, block.heading_path),
                    ]
                    block = blocks[index]
        size = len(block.text)
        is_new_section = current and (block.heading_path != current[0].heading_path or block.kind == 'heading')
        exceeds = current and (current_chars + 2 + size > config.max_chars)
        if is_new_section or exceeds:
            flush()
        if size > config.max_chars and block.kind not in _ATOMIC_KINDS:
            raise RuntimeError('Paragraph splitting failed to bound chunk size')
        if current:
            current_chars += 2 + size
        else:
            current_chars = size
        current.append(block)
        index += 1
    flush()
    return result


def preview_stats(chunks: list[Chunk]) -> dict:
    return {
        'chunk_count': len(chunks),
        'total_chunk_chars': sum(len(c.text) for c in chunks),
        'largest_chunk_chars': max((len(c.text) for c in chunks), default=0),
        'oversized_count': sum(c.is_oversized for c in chunks),
        'table_chunks': sum('table' in c.block_kinds or 'html_table' in c.block_kinds for c in chunks),
        'image_chunks': sum('image' in c.block_kinds or 'figure' in c.block_kinds for c in chunks),
    }
