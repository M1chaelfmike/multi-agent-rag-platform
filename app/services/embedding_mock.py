"""Synthetic vectors only. No network or model credentials."""
from hashlib import sha256
from io import BytesIO
import math
import struct
from zipfile import ZipFile, ZipInfo

from app.services.embedding_contract import IMPLEMENTATION, REVISION, canonical, manifest


def vector(item, dimension):
    # BE uint32 counter from zero. Upper 24 bits of each BE word map
    # exactly onto [-1,1) in steps of 2^-23.
    seed = b"cdp/mock/counter/1\0" + canonical(item)
    data = bytearray()
    for counter in range((dimension + 7) // 8):
        block = sha256(seed + counter.to_bytes(4, "big")).digest()
        for word, in struct.iter_unpack(">I", block):
            data.extend(struct.pack("<f", (word >> 8) / 8388608 - 1))
            if len(data) == dimension * 4:
                return bytes(data)


def generate(spec):
    options = spec["options"]
    items = spec["source"]["ordered_chunk_identity"]
    size = options["shard_size"]
    for start in range(0, len(items), size):
        yield b"".join(vector(item, options["dimension"]) for item in items[start:start + size])


def pack(header, payloads):
    stream = BytesIO()
    with ZipFile(stream, "w") as archive:
        for name, data in [("manifest.json", header)] + [
            (f"{i:08d}.f32", data) for i, data in enumerate(payloads)
        ]:
            info = ZipInfo(name)
            info.create_system = 3
            info.external_attr = 0o400 << 16
            archive.writestr(info, data)
    return stream.getvalue()


def validate(spec, header, payloads, expected_sha):
    """Reconstruct exact canonical bytes from trusted inputs and replay every row."""
    source, options = spec["source"], spec["options"]
    items = source["ordered_chunk_identity"]
    dim, size = options["dimension"], options["shard_size"]
    if (not items or len(items) != source["total_chunk_count"]
            or spec["model"]["revision"] != REVISION or spec["implementation"] != IMPLEMENTATION
            or len(payloads) != (len(items) + size - 1) // size
            or sha256(header).digest() != expected_sha or header != manifest(spec, payloads)):
        raise ValueError("invalid manifest")
    stride = dim * 4
    for i, data in enumerate(payloads):
        start = i * size
        if len(data) != min(size, len(items) - start) * stride:
            raise ValueError("invalid dimension")
        if any(not math.isfinite(v) for v, in struct.iter_unpack("<f", data)):
            raise ValueError("non-finite vector")
        for offset in range(0, len(data), stride):
            seq = start + offset // stride
            if items[seq]["seq"] != seq or data[offset:offset + stride] != vector(items[seq], dim):
                raise ValueError("wrong vector or order")


def validate_bundle(spec, raw, expected_sha):
    with ZipFile(BytesIO(raw)) as archive:
        entries = archive.infolist()
        if (not entries or any(e.compress_type or e.flag_bits for e in entries)
                or sum(e.file_size for e in entries) > len(raw)):
            raise ValueError("invalid framing")
        header, *parts = [archive.read(e) for e in entries]
    validate(spec, header, parts, expected_sha)
    if pack(header, parts) != raw:
        raise ValueError("noncanonical archive")


def target_status(settings, row, binding, generation, dimension, *, confidential, outbound_allowed):
    """Offline check of a selected real target. Never issues a production identity."""
    from app.services.model_availability import evaluate_model_row
    from app.services.model_directory import require_eligible
    from app.services.model_registry import embedding_binding_snapshot

    if confidential or not outbound_allowed:
        raise PermissionError("outbound denied")
    if not row["enabled"] or row["capability"] != "embedding":
        raise ValueError("ineligible target")
    model = evaluate_model_row(settings, row, allow_hidden=False)
    require_eligible(settings, row)
    if (model.registry_id != row["id"] or model.dimension != dimension or not dimension
            or generation is None or generation != model.provider_revision
            or embedding_binding_snapshot(model) != binding):
        raise ValueError("target drift")
    # Directory metadata and transport verification alone do not attest weights.
    return dict(revision="UNKNOWN / NOT VERIFIED", execution="NOT EXECUTED", reusable=False)
