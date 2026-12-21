"""Pair an explicitly requested page title with one unambiguous statistics card."""

import re
import unicodedata
from collections import defaultdict

from app.services.chunking.contracts import COMPACT_REV


def _page(row):
    meta = row["metadata"]
    pages = meta.get("pages") or []
    if (meta.get("implementation_rev") == COMPACT_REV and len(pages) == 1
            and type(pages[0]) is int and pages[0] > 0):
        return row["build_id"], pages[0]


def _title(row):
    match = re.match(r"^#\s+([^\n]{2,96})(?:\n|$)", row["text"])
    return match[1].strip() if match else None


def _fold(s):
    return re.sub(r"[\W_]+", " ", unicodedata.normalize("NFKC", s).casefold()).strip()


def _mentioned(title, question):
    tokens = _fold(title)
    return bool(tokens and re.search(r"(?<![a-z0-9])" + re.escape(tokens) + r"(?![a-z0-9])",
                                     _fold(question)))


def _digits(body):
    return set(re.findall(r"\d+(?:[.,]\d+)*", body))


def _stats(row):
    # Compact label/value runs only. Do not promote paragraphs or table cells.
    body = row["text"].rsplit("</details>", 1)[-1].strip()
    return (len(body) <= 256 and not re.search(r"[|<>#.!?。]", body)
            and len(re.findall(r"[^\W\d_][ \t\n:：]+\d+", body)) >= 2)


def requests(rows, hits, question):
    pages = {}
    for row in rows:
        key = hits.get(row["chunk_id"])
        page = _page(row)
        if not key or not page:
            continue
        title = _title(row)
        if ((title and _mentioned(title, question)) or _stats(row)
                or row["metadata"].get("image_links") and row["metadata"].get("attached_spans")):
            pages[page] = dict(document_id=str(key.scope.document_id),
                               source_version_id=str(key.scope.source_version_id),
                               markdown_id=str(key.scope.markdown_id), build_id=str(key.scope.build_id),
                               page=[page[1]])
    return list(pages.values())


def _pair(rows, hits, question):
    title = rows[0]
    heading = _title(title)
    if (not heading or not _mentioned(heading, question) or len(title["text"]) > 768
            or len(rows) > 12 or rows[-1]["seq"] - title["seq"] != len(rows) - 1):
        return
    if any(r["metadata"].get("retrieval_purpose") == "navigation"
           or r["metadata"].get("deferred_vlm") or r["metadata"].get("vlm_source")
           or r["metadata"].get("generated_by") == "vlm" for r in rows):
        return
    # A subheading mentioned only as part of the full title isn't a second
    # requested subject. A standalone heading without a following list is ambiguous.
    remaining = _fold(question).replace(_fold(heading), " ")
    for row in rows[1:]:
        other = _title(row)
        if other and (_mentioned(other, remaining) or (
                row["text"].strip() == "# " + other and not other.endswith((":", "：")))):
            return
    pictures = [r for r in rows if r["metadata"].get("image_links")]
    if len(pictures) != 1 or len(pictures[0]["metadata"]["image_links"]) != 1:
        return
    image = pictures[0]
    descriptions = [s["text"] for s in image["metadata"].get("attached_spans", [])
                    if s["kind"] == "vlm"]
    if len(descriptions) != 1 or len(_digits(descriptions[0])) < 2:
        return
    raw = [r for r in rows[1:] if _stats(r)]
    if raw:
        if (len(raw) != 1 or raw[0]["seq"] != image["seq"] + 1
                or not _digits(raw[0]["text"].rsplit("</details>", 1)[-1]) <= _digits(descriptions[0])):
            return
    elif not re.search(r"\b(?:cards?|labels?|labeled|labelled|boxes)\b|标签|卡片", descriptions[0], re.I):
        return
    card = image if image["chunk_id"] in hits or not raw else raw[0]
    if title["seq"] < card["seq"] and (title["chunk_id"] in hits or card["chunk_id"] in hits):
        return title, card


def match(rows, hits, question, options):
    pages = defaultdict(list)
    for row in rows:
        page = _page(row)
        if page:
            pages[page].append(row)
    for group in pages.values():
        selected = _pair(sorted(group, key=lambda r: r["seq"]), hits, question)
        if selected:
            title, card = selected
            if ((options.before or title["chunk_id"] in hits)
                    and (options.after or card["chunk_id"] in hits)):
                yield title, card
