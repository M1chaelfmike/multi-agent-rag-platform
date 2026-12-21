"""S7.5 v1. The manifest digest must come from the pinned AV."""
from collections import Counter
from hashlib import sha256
from io import BytesIO
from math import isfinite
from numbers import Real
import re
import struct
from typing import Iterable
from uuid import UUID
from zipfile import BadZipFile, ZipFile

from app.services.dense_contract import Coverage, CoverageError, InvalidDense, Payload, Target
from app.services.embedding_contract import FORMAT, IMPLEMENTATION, REVISION, Space, canonical, manifest
from app.services.embedding_mock import pack
from app.services.embedding_real_contract import (
    ARTIFACT_SCHEMA as PROVIDER_ARTIFACT_SCHEMA,
)


def validate_payload(payload):
    if payload.spec.get("schema") == PROVIDER_ARTIFACT_SCHEMA:
        from app.services.dense_provider_verify import (
            validate_payload as validate_provider_payload,
        )
        return validate_provider_payload(payload)
    spec = payload.spec
    source, options = spec["source"], spec["options"]
    space = Space(payload.dimension, options["binding_rev"], options["shard_size"], options["metric"])
    items = source["ordered_chunk_identity"]
    count, size = payload.count, space.shard_size
    if (type(count) is not int or count <= 0 or not isinstance(items, list) or len(items) != count
            or spec["implementation"] != IMPLEMENTATION or spec["model"]["revision"] != REVISION
            or spec["schema"] != "mock-bundle/1" or spec["kind"] != "embedding"
            or spec["slot"] != "root" or options["dtype"] != "float32"
            or options["payload_format"] != FORMAT or len(payload.parts) != (count + size - 1) // size
            or spec["parents"][0][:2] != ["build", source["chunk_build_id"]]
            or len(spec["parents"]) != 1):
        raise InvalidDense("source or format")
    UUID(source["doc_id"])
    UUID(source["chunk_build_id"])
    seen = set()
    for seq, item in enumerate(items):
        key = UUID(item["chunk_id"])
        if (type(item["seq"]) is not int or item["seq"] != seq or key in seen
                or not re.fullmatch("[0-9a-f]{64}", item["sha256"])):
            raise InvalidDense("chunk identity")
        seen.add(key)
    for i, part in enumerate(payload.parts):
        if len(part) != min(count - i * size, size) * space.dimension * 4:
            raise InvalidDense("dimension")
        if any(not isfinite(x) for x, in struct.iter_unpack("<f", part)):
            raise InvalidDense("nonfinite payload")
    header = manifest(spec, payload.parts)
    if sha256(header).digest() != payload.manifest_sha:
        raise InvalidDense("manifest or shard SHA")
    return header


def unpack(spec: dict, raw: bytes, manifest_sha: bytes) -> Payload:
    try:
        with ZipFile(BytesIO(raw)) as archive:
            entries = archive.infolist()
            if (not entries or any(e.compress_type or e.flag_bits for e in entries)
                    or sum(e.file_size for e in entries) > len(raw)):
                raise InvalidDense("archive framing")
            header = archive.read(entries[0])
            if sha256(header).digest() != manifest_sha:
                raise InvalidDense("manifest SHA")
            payload = Payload(spec, manifest_sha, tuple(archive.read(e) for e in entries[1:]))
        if header != validate_payload(payload) or pack(header, payload.parts) != raw:
            raise InvalidDense("noncanonical bundle")
        return payload
    except InvalidDense:
        raise
    except (BadZipFile, LookupError, ValueError, TypeError, AttributeError, OverflowError,
            OSError, EOFError, struct.error, NotImplementedError) as exc:
        raise InvalidDense("invalid bundle") from exc


def _vector(value, width, errors):
    try:
        if len(value) != width:
            errors["dimension"] += 1
            return None
        values = tuple(value)
        if any(not isinstance(x, Real) or isinstance(x, bool) for x in values):
            raise TypeError
        if not all(map(isfinite, values)):
            errors["nonfinite"] += 1
            return None
        return struct.pack(f"<{width}f", *values)
    except (ValueError, TypeError, OverflowError, struct.error):
        errors["invalid_vector"] += 1
        return None


def verify(target: Target, rows: Iterable[dict]) -> Coverage:
    """One pass over unordered entities. Retain only two digests per valid key."""
    if target.payload.spec.get("schema") == PROVIDER_ARTIFACT_SCHEMA:
        from app.services.dense_provider_verify import verify_provider
        return verify_provider(target, rows)
    payload = target.payload
    try:
        validate_payload(payload)
    except (LookupError, ValueError, TypeError, AttributeError, OverflowError) as exc:
        raise InvalidDense("invalid target payload") from exc
    found = [None] * payload.count
    errors = Counter()
    actual = 0
    for row in rows:
        actual += 1
        if not isinstance(row, dict) or type(row.get("pk")) is not int:
            errors["invalid_pk"] += 1
            continue
        seq = row["pk"] - 1
        if not 0 <= seq < payload.count:
            errors["extra"] += 1
            continue
        if found[seq] is not None:
            errors["duplicate"] += 1
            continue
        expected = target.metadata(seq)
        meta = {k: v for k, v in row.items() if k != "vector"}
        valid = meta.keys() == expected.keys()
        for key, value in expected.items():
            if type(meta.get(key)) is not type(value) or meta[key] != value:
                errors[key] += 1
                valid = False
        if not valid:
            errors["metadata"] += 1
        raw = _vector(row.get("vector"), payload.dimension, errors)
        if raw is not None and raw != payload.vector(seq):
            errors["vector"] += 1
        found[seq] = (sha256(canonical(meta)).digest() if valid else bytes(32),
                      sha256(raw).digest() if raw is not None else bytes(32))

    em, am, ev, av = (sha256() for _ in range(4))
    for seq, pair in enumerate(found):
        em.update(sha256(canonical(target.metadata(seq))).digest())
        ev.update(sha256(payload.vector(seq)).digest())
        if pair is None:
            errors["missing"] += 1
        else:
            am.update(pair[0])
            av.update(pair[1])
    report = Coverage(payload.count, actual, em.hexdigest(), am.hexdigest(),
                      ev.hexdigest(), av.hexdigest(), dict(errors))
    if not report.ok:
        raise CoverageError(report)
    return report
