"""Full Dense read-back verification for provider-backed Embedding Artifacts."""
from collections import Counter
from hashlib import sha256
from math import isfinite
from numbers import Real
import re
import struct
from uuid import UUID

from app.services import embedding_real_contract as contract
from app.services.dense_contract import Coverage, CoverageError, InvalidDense
from app.services.embedding_contract import canonical


def validate_payload(payload):
    spec = payload.spec
    try:
        header = contract.manifest(spec, payload.parts)
        contract.validate(spec, header, payload.parts, payload.manifest_sha)
        source = spec["source"]
        count = source["total_chunk_count"]
        items = source["ordered_chunk_identity"]
        if count != payload.count or len(items) != count:
            raise ValueError
        seen = set()
        for seq, item in enumerate(items):
            chunk_id = UUID(item["chunk_id"])
            if (
                type(item["seq"]) is not int
                or item["seq"] != seq
                or chunk_id in seen
                or not re.fullmatch("[0-9a-f]{64}", item["sha256"])
            ):
                raise ValueError
            seen.add(chunk_id)
        return header
    except (LookupError, TypeError, ValueError, AttributeError, OverflowError) as exc:
        raise InvalidDense("invalid provider payload") from exc


def _vector(value, dimension):
    try:
        if (
            not isinstance(value, (list, tuple))
            or len(value) != dimension
            or any(
                not isinstance(item, Real)
                or isinstance(item, bool)
                or not isfinite(item)
                for item in value
            )
        ):
            return None
        packed = struct.pack(f"<{dimension}f", *(float(item) for item in value))
        if any(not isfinite(item) for item in struct.unpack(f"<{dimension}f", packed)):
            return None
        return packed
    except (OverflowError, TypeError, ValueError, struct.error):
        return None


def verify_provider(target, rows):
    validate_payload(target.payload)
    payload = target.payload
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
        meta = {key: value for key, value in row.items() if key != "vector"}
        valid = meta.keys() == expected.keys()
        for key, value in expected.items():
            if type(meta.get(key)) is not type(value) or meta[key] != value:
                errors[key] += 1
                valid = False
        if not valid:
            errors["metadata"] += 1
        raw = _vector(row.get("vector"), payload.dimension)
        if raw is None:
            errors["invalid_vector"] += 1
        elif raw != payload.vector(seq):
            errors["vector"] += 1
        found[seq] = (
            sha256(canonical(meta)).digest() if valid else bytes(32),
            sha256(raw).digest() if raw is not None else bytes(32),
        )

    expected_meta, actual_meta, expected_vectors, actual_vectors = (
        sha256() for _ in range(4)
    )
    for seq, pair in enumerate(found):
        expected_meta.update(sha256(canonical(target.metadata(seq))).digest())
        expected_vectors.update(sha256(payload.vector(seq)).digest())
        if pair is None:
            errors["missing"] += 1
        else:
            actual_meta.update(pair[0])
            actual_vectors.update(pair[1])
    report = Coverage(
        payload.count,
        actual,
        expected_meta.hexdigest(),
        actual_meta.hexdigest(),
        expected_vectors.hexdigest(),
        actual_vectors.hexdigest(),
        dict(errors),
    )
    if not report.ok:
        raise CoverageError(report)
    return report
