"""Pure, version-local rendering and one-hop evidence lookup for Native D."""
from hashlib import sha256
from html import unescape
import re

from .contracts import FIGURE_REV, BUDGET_REV, REPAIR_REV, COMPACT_REV
from .table_grid import visible

_ATTR = re.compile(r"""(?i)\s(src|alt|title)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+))""")
_MD = re.compile(r"""!\[([^\]]*)\]\(\s*(<[^>]*>|.+?)(?:\s+["'](.*?)["'])?\s*\)""")
_URL = re.compile(r"(?i)(?:https?://|data:|/api/v1/assets/)\S+")


def attributes(raw):
    if raw.startswith("!["):
        match = _MD.fullmatch(raw)
        if match:
            return {k: match.span(i) for i, k in enumerate(("alt", "src", "title"), 1) if match[i]}
        return {}
    return {m[1].lower(): next(m.span(i) for i in (2, 3, 4) if m[i] is not None) for m in _ATTR.finditer(raw)}


def describe_image(source, link):
    a, b = link["image_span"]
    raw = source[a:b]
    positions = attributes(raw)
    if "src" in positions:
        url = unescape(raw[slice(*positions.pop("src"))]).strip("<>")
        key = sha256(url.encode()).hexdigest()
        if key != link["image_id"]:
            link["asset_key"] = key
    for name, (x, y) in positions.items():
        link[name + "_span"] = [a + x, a + y]


def marker(raw, start, labels):
    parts = [f"[系统图片@{start}]"]
    for key, span in attributes(raw).items():
        if key != "src":
            value = _URL.sub("", visible(raw[slice(*span)])).strip()
            if value and value not in parts:
                parts.append(f"[{key} " + (value if len(value) <= 64 else value[:63] + "…") + "]")
    if labels:
        parts.append("[关联图号 " + ", ".join(labels) + "]")
    return " ".join(parts)


def image_edits(body, meta, offset):
    """Offsets are relative to the untouched slice, including for split URLs."""
    stop = offset + len(body)
    for link in meta.get("image_links", []):
        a, b = link["image_span"]
        if offset <= a < stop:
            raw = body[a - offset : b - offset] if b <= stop else ""
            yield a - offset, min(stop, b) - offset, marker(raw, a, link.get("remote_labels"))


def render_cell(body, meta, cell):
    a, b = cell["part"]
    base = meta["source_span"][0]
    raw = body[a - base : b - base]
    if cell["fragment"] and "image_fragment" in meta["table_context"]["grid"]["diagnostics"]:
        return cell["text"] + " [图片片段]"
    for left, right, replacement in reversed(list(image_edits(raw, meta, a))):
        raw = raw[:left] + replacement + raw[right:]
    return visible(raw)


def recover_figures(row, related=(), snapshot=None, *, limit=12):
    """Supply only delivery-authorized rows. No fetches, recursion or implicit scope widening."""
    from app.services.retrieval_text import resolve
    from .tables import recover_table

    if type(limit) is not int or not 1 <= limit <= 32:
        raise ValueError("invalid figure expansion limit")
    result = recover_table(row, snapshot)
    meta = row["metadata"]
    if meta.get("implementation_rev") not in (FIGURE_REV, BUDGET_REV, REPAIR_REV, COMPACT_REV):
        return result
    if row.get("build_id") is None:
        raise ValueError("missing figure build scope")
    edges = list(meta.get("figure_refs", []))
    local = meta.get("figure_captions", [])
    wanted = {e["target"] for e in edges if e.get("target") is not None}
    wanted.update(c["span"][0] for c in local)
    if meta.get("caption_source"):
        wanted.add(meta["caption_source"]["span"][0])
    if meta.get("vlm_source"):
        wanted.update(meta["vlm_source"].get("captions", []))
    for link in result["images"]:
        wanted.update(link.get("captions", []))
    # A component with no overall caption uses the first sub-caption as its group ID.
    groups = {c["group"] for c in local if "group" in c}
    records = [row]
    seen = {row["chunk_id"]}
    for candidate in related:
        if candidate["metadata"].get("implementation_rev") != meta["implementation_rev"] or any(
            candidate.get(k) != row.get(k)
            for k in ("build_id", "doc_id", "markdown_id", "markdown_version_id")
        ):
            raise ValueError("mixed figure evidence scope")
        if candidate["chunk_id"] in seen:
            continue
        seen.add(candidate["chunk_id"])
        records.append(candidate)
    if groups:
        for item in records:
            for cap in item["metadata"].get("figure_captions", []):
                if cap.get("group") in groups:
                    wanted.add(cap["span"][0])
    captions = []
    images = []
    mentions = []
    remaining = limit
    truncated = False
    direct = []
    reverse = []
    for item in sorted(records, key=lambda x: x["seq"]):
        info = item["metadata"]
        matches = [c for c in info.get("figure_captions", []) if c["span"][0] in wanted]
        links = [x for x in info.get("image_links", []) if wanted.intersection(x.get("captions", []))]
        refs = [e for e in info.get("figure_refs", []) if e.get("target") in wanted]
        if meta.get("vlm_source"):
            links = [x for x in info.get("image_links", []) if x["image_span"] == meta["vlm_source"]["image_span"]]
        if not (matches or links or refs):
            continue
        resolve(item, snapshot)
        a, b = info["source_span"]
        if (item["span"]["start"], item["span"]["end"]) != (a, b) or b - a != len(item["text"]):
            raise ValueError("invalid figure slice")
        direct.extend((item, edge, captions, "source_caption") for edge in matches)
        direct.extend((item, edge, images, "source_image") for edge in links)
        reverse.extend((item, edge, mentions, "source_reference") for edge in refs)
    for item, edge, out, role in direct + reverse:
        info = item["metadata"]
        a, b = info["source_span"]
        if not remaining:
            truncated = True
            break
        left, right = edge.get("span", edge.get("image_span"))
        if not a <= left < b or right <= left:
            raise ValueError("invalid figure evidence")
        data = dict(
            role=role,
            chunk_id=item["chunk_id"],
            span=[left, right],
            relation=edge,
            pages=[edge["page"]] if edge.get("page") else info.get("pages", []),
            heading_path=info.get("heading_path", []),
        )
        if role == "source_image":
            data["asset_key"] = edge.get("asset_key", edge["image_id"])
            data["attachments"] = [
                dict(kind=x["kind"], span=[x["start"], x["end"]], status="unverified")
                for x in (*info.get("attached_spans", []), *info.get("deferred_vlm", []))
                if x["image_span"] == [left, right]
            ]
        else:
            data["text"] = item["text"][left - a : min(b, right) - a]
            data["partial"] = right > b
        out.append(data)
        remaining -= 1
    result["provenance"] = dict(
        body="vlm_unverified" if meta.get("vlm_source") else "markdown",
        placeholder="system",
        attachments=[
            dict(
                kind=x["kind"],
                span=[x["start"], x["end"]],
                status="unverified",
                searchable=x["kind"] == "vlm",
            )
            for x in result["attachments"]
        ],
    )
    result["figures"] = dict(
        captions=captions,
        images=images,
        references=mentions,
        local_refs=edges,
        missing_caption_ids=sorted(wanted - {c["span"][0] for c in captions}),
        limited=truncated,
    )
    return result
