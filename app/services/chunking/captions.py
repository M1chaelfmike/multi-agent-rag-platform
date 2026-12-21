"""Opt-in Markdown enhancement. Positions are Unicode offsets in a verified artifact."""
from hashlib import sha256
from html import escape, unescape
import re

from .structures import _IMAGE, _image_id

CAPTION_REV = "vlm-caption-v5"
_SRC = re.compile(r"""(?i)\ssrc\s*=\s*(?:"([^"]+)"|'([^']+)'|([^\s>]+))""")
_ASSET = re.compile(
    r"(?:https?://[^)\s]+)?/api/v1/assets/(documents/[a-f0-9]{32}/[a-f0-9]{32}/images/"
    r"[a-f0-9]{64}\.(?:jpeg|jpg|png|webp))"
)


def digest(text):
    return sha256(text.encode()).hexdigest()


def references(source):
    """Yield occurrences, not just unique assets. Never fetch arbitrary HTML URLs."""
    from .recursive import _analyze_source

    fences = [b for b in _analyze_source(source).blocks if b.kind == "code_block"]
    for match in _IMAGE.finditer(source):
        if any(b.start <= match.start() < b.end for b in fences):
            continue
        url = match[1]
        if not url:
            attrs = _SRC.findall(match[0])
            if len(attrs) != 1:
                continue
            url = next(v for v in attrs[0] if v)
        yield match, url


def managed_refs(source):
    for _, url in references(source):
        asset = _ASSET.fullmatch(url)
        if asset:
            yield asset[1], url


def prompt_source(source):
    """Adapt HTML only in the prompt planner's scratch text."""
    parts = []
    cursor = 0
    for match, url in references(source):
        if not match[1] and _ASSET.fullmatch(url):
            parts.extend((source[cursor : match.start()], f"![]({url})"))
            cursor = match.end()
    return "".join(parts) + source[cursor:]


def enhance(source, captions):
    """Append escaped, quoted disclosures. The compute snapshot stores offsets, never captions."""
    parts = [source]
    cursor = len(source)
    manifest = dict(base_end=cursor, base_sha=digest(source), items=[])
    for image, url in references(source):
        value = captions.get(url)
        if not value or not value.strip():
            continue
        # Escape Markdown constructs in generated text, including pipes and newlines.
        value = escape(value.strip(), quote=False)
        value = re.sub(r"([\\\[\]*_|~" + chr(96) + r"])", r"\\\1", value)
        disclosure = "> **图片解读：** " + "\n> ".join(value.splitlines())
        start = cursor + 2
        cursor = start + len(disclosure)
        parts.extend(("\n\n", disclosure))
        manifest["items"].append(
            dict(
                kind="vlm",
                start=start,
                end=cursor,
                image_span=list(image.span()),
                image_id=_image_id(image),
                sha256=digest(disclosure),
            )
        )
    return "".join(parts), manifest


def unpack(markdown, manifest):
    if manifest is None:
        return markdown, {}
    cursor = manifest["base_end"]
    if type(cursor) is not int or not 0 <= cursor <= len(markdown):
        raise ValueError("invalid caption boundary")
    base = markdown[:cursor]
    if digest(base) != manifest["base_sha"]:
        raise ValueError("caption base mismatch")
    images = {m.span(): _image_id(m) for m, _ in references(base)}
    owners = {}
    for item in manifest["items"]:
        a, b = item["start"], item["end"]
        span = tuple(item["image_span"])
        if (
            type(a) is not int
            or type(b) is not int
            or a != cursor + 2
            or not a < b <= len(markdown)
            or markdown[cursor:a] != "\n\n"
            or item["kind"] != "vlm"
            or span not in images
            or images[span] != item["image_id"]
            or span[0] in owners
            or digest(markdown[a:b]) != item["sha256"]
        ):
            raise ValueError("invalid caption attachment")
        label = "> **图片解读：** "
        if not markdown.startswith(label, a, b):
            raise ValueError("invalid caption format")
        content = markdown[a + len(label) : b].replace("\n> ", "\n")
        owners[span[0]] = dict(item, text=unescape(re.sub(r"\\(.)", r"\1", content)))
        cursor = b
    if cursor != len(markdown):
        raise ValueError("incomplete caption coverage")
    return base, owners
