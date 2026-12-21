"""Deterministic plain-text evidence from one authorized Markdown version."""
from collections import deque
from html import unescape
import json
import re

from app.services.model_registry import ModelError
from app.services.retrieval_text import ASSET, CAPTION, IMAGE, TAG

SAMPLING_ID = "document-markdown/1"
COUNTER = "utf8-bpe-upper-bound/1"
GAP = "\n[…]\n"
_ANCHOR = re.compile(
    r"(?i)^(?:#{1,6}\s*)?(?:[\d.ivx]+\s+)?(?:abstract|executive summary|(?:table of )?contents|"
    r"introduction|conclusions?|summary|key findings)\b|^(?:#{1,6}\s*)?(?:摘要|目录|引言|前言|结论|总结)"
)
_CAPTION = re.compile(r"(?i)^(?:[#>* ]+)?(?:\[图注|(?:图|表|fig(?:ure)?\.?|table)\s*[\d一二三四五])")
_HEADING = re.compile(r"^(?:#{1,6}\s|第.{1,8}[章节目]|[0-9]+(?:\.[0-9]+)+\s)")
_HASH = re.compile(r"(?i)[0-9a-f_-]{16,}(?:\.[a-z0-9]+)?")
_URL = re.compile(
    r"(?i)(?:\b[a-z][a-z0-9+.-]{0,20}://|//|/(?:api|assets|documents|images|ui-v2)/|"
    r"\bapi/v\d+/|(?<![a-z0-9.-])[a-z0-9.-]{1,253}:\d{2,5}/|\b(?:localhost|127\.0\.0\.1)(?=[:/]))[^\s)\]>]*"
)
_SECRET = re.compile(
    r"""(?ix)\bbearer\s+[\w.+/=-]+|\bsk-[\w-]{6,}|\beyJ[\w-]+\.[\w-]+\.[\w-]+"""
    r"""|(?:api[_ -]?key|(?:access[_-]?|refresh[_-]?)?token|password|secret|authorization)["']?\s*[:=]\s*"""
    r"""["']?(?:(?:bearer|basic)\s+)?[^\s"',;&}]+"""
)
_BLOB = re.compile(
    r"(?i)\bdata:[^\s)]*;base64,[^\s)]*(?:[ \t]*\r?\n[ \t]*[a-z0-9+/_-]{8,}={0,2})*"
    r"|(?<![\w/])[a-z0-9+/_-]{64,}={0,2}"
)


def estimate(value) -> int:
    """Existing BPE upper bound (one token per UTF-8 byte), never a usage metric."""
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def _cost(value: str) -> int:
    # Template variables are JSON strings inside the serialized Chat messages.
    return estimate(json.dumps(value, ensure_ascii=False))


def _plain(value: str) -> str:
    value = unescape(value)
    value = re.sub(r"(?is)<!--.*?(?:-->|\Z)|<(script|style)\b[^>]*>.*?(?:</\1>|\Z)", " ", value)
    value = re.sub(r"(?i)!\[[^\]\n]*\]\(\s*data:[^)]*(?:\)|\Z)", " ", value)
    value = IMAGE.sub(" ", value)
    value = TAG.sub(" ", re.sub(r"(?i)</tr>", "\n", value))
    value = re.sub(r"\[([^\]\n]*)\]\([^)\n]*\)", r"\1", value)
    value = ASSET.sub(" ", value)
    value = _URL.sub(" ", _BLOB.sub(" ", _SECRET.sub(" ", value)))
    return re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", " ", value)


def reliable_title(value: str | None) -> str:
    title = " ".join(_plain(value or "").split())
    if _HASH.fullmatch(title) or re.search(r"(?i)\.(?:pdf|pptx?|docx?|xlsx?|md|txt)$", title):
        return ""
    return title[:255]


def _lines(markdown):
    body = _plain(markdown)
    for raw in CAPTION.sub("[图注，待核验] ", body).splitlines():
        line = " ".join(raw.split())
        if not line or _HASH.fullmatch(line) or not any(c.isalnum() for c in line):
            continue
        if re.fullmatch(r"(?i)[# -]*(?:page\s*\d+(?:\s*of\s*\d+)?|第\s*\d+\s*页|\d+\s*/\s*\d+)[ -]*", line):
            continue
        yield line


def _spread(indices):
    """Take both ends, then bisect the remaining ranges, preserving coverage under a small budget."""
    if not indices:
        return
    yield indices[0]
    if len(indices) > 1:
        yield indices[-1]
    spans = deque([(1, len(indices) - 1)])
    while spans:
        lo, hi = spans.popleft()
        if lo < hi:
            mid = (lo + hi) // 2
            yield indices[mid]
            spans.extend(((lo, mid), (mid + 1, hi)))


def sample(markdown: str, budget: int) -> str:
    lines = list(_lines(markdown))
    text = "\n".join(lines)
    if sum(c.isalpha() for c in text.replace("[图注，待核验]", "")) < 12:
        raise ModelError("DOCUMENT_AI_TOO_SHORT")
    if len(text) <= budget and _cost(text) <= budget:
        return text
    if budget < 256:
        raise ModelError("DOCUMENT_AI_CONTEXT_TOO_SMALL")

    # Bound single-paragraph papers, OCR lines and very large tables alike.
    blocks, anchors, headings, sections, captions = [], [0], [], [], []
    width = min(240, budget // 24)
    seen = set()
    for line in lines:
        if len(line) < 160:
            if line in seen or re.fullmatch(r"[ -]*\d{1,3}[ -]*", line):
                continue
            seen.add(line)
        index = len(blocks)
        if _ANCHOR.match(line):
            anchors.extend((index, index + 1, index + 2))
        if _HEADING.match(line):
            headings.append(index)
            sections.append(index + 1)
        if _CAPTION.match(line):
            captions.append(index)
        blocks.extend(line[i:i + width] for i in range(0, len(line), width))

    selected = set()
    used = 2
    for positions, percent in ((anchors, 30), (headings, 12), (sections, 16), (captions, 12),
                                (range(len(blocks)), 100)):
        remaining = min(budget - used, budget * percent // 100)
        for i in _spread(positions):
            if remaining < 16:
                break
            if i >= len(blocks) or i in selected:
                continue
            cost = _cost(blocks[i]) + _cost(GAP)
            if cost <= remaining:
                selected.add(i)
                remaining -= cost
                used += cost
    if not selected:
        raise ModelError("DOCUMENT_AI_CONTEXT_TOO_SMALL")
    return "".join(("" if i == 0 else GAP if i - 1 not in selected else "\n") + blocks[i]
                   for i in sorted(selected))
