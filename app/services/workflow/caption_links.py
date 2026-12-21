"""Resolve only exact, already stored V2 attachment occurrences in authorized builds."""
from collections import defaultdict
from hashlib import sha256

from app.services.chunking.contracts import COMPACT_REV
from app.services.chunking.structures import _IMAGE, _image_id


def _ref(item):
    if not isinstance(item, dict) or item.get("kind") != "vlm":
        return None
    span = item.get("image_span")
    a, b = item.get("start"), item.get("end")
    if (not isinstance(span, list) or len(span) != 2
            or any(type(n) is not int for n in (*span, a, b))
            or not 0 <= span[0] < span[1] <= a < b
            or not all(isinstance(item.get(k), str) and item[k] for k in ("image_id", "sha256"))):
        return None
    return (*span, a, b, item["image_id"], item["sha256"])


def _fields(meta):
    if meta.get("implementation_rev") != COMPACT_REV:
        return ()
    if "vlm_source" in meta or meta.get("generated_by") == "vlm":
        return (meta.get("vlm_source"),)
    items = meta.get("deferred_vlm", ())
    return items if isinstance(items, (list, tuple)) else (None,)


def requests(rows, hits):
    """Return one lookup per (build, occurrence, disclosure), never per fragment."""
    wanted = defaultdict(set)
    missing = set()
    for row in rows:
        key = hits.get(row["chunk_id"])
        if key is None:
            continue
        for item in _fields(row["metadata"]):
            ref = _ref(item)
            if ref is None:
                missing.add(key)
            else:
                wanted[key.scope, ref].add(key)
    return wanted, missing


def lookup(scope, ref):
    left, right, a, b, image, digest = ref
    return dict(document_id=str(scope.document_id), source_version_id=str(scope.source_version_id),
                markdown_id=str(scope.markdown_id), build_id=str(scope.build_id),
                attachment=dict(kind="vlm", image_span=[left, right], start=a, end=b,
                                image_id=image, sha256=digest))


def _valid(ref, owner, parts):
    left, right, start, end, image_id, digest = ref
    a, b = owner["metadata"]["source_span"]
    if not a <= left < right <= b:
        return False
    match = _IMAGE.fullmatch(owner["text"][left-a:right-a])
    if not match or _image_id(match) != image_id or not any(
        link.get("image_span") == [left, right] and link.get("image_id") == image_id
        for link in owner["metadata"].get("image_links", [])
    ):
        return False
    cursor = start
    check = sha256()
    for row in parts:
        meta = row["metadata"]
        if (meta["source_span"][0] != cursor or meta.get("image_ids") != [image_id]
                or meta.get("generated_by") != "vlm"):
            return False
        cursor = meta["source_span"][1]
        check.update(row["text"].encode())
    return cursor == end and check.hexdigest() == digest


def resolve(rows, chunks, wanted, missing):
    """A complete authenticated partition is required before adding any siblings."""
    index = defaultdict(list)
    for row in rows:
        chunk = chunks[row["chunk_id"]]
        if not chunk.navigation:
            for item in _fields(row["metadata"]):
                index[chunk.key.scope, _ref(item)].append(row)
    groups = []
    for group, hits in wanted.items():
        members = index[group]
        owners = [r for r in members if "vlm_source" not in r["metadata"]]
        parts = sorted((r for r in members if "vlm_source" in r["metadata"]),
                       key=lambda r: r["metadata"]["source_span"][0])
        if (len(owners) != 1 or not hits.issubset({chunks[r["chunk_id"]].key for r in members})
                or not _valid(group[1], owners[0], parts)):
            missing.update(hits)
            continue
        groups.append((chunks[owners[0]["chunk_id"]], tuple(chunks[r["chunk_id"]] for r in parts)))
    return groups
