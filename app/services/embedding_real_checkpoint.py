"""Secret-free, immutable checkpoint for an S7.7 provider execution."""
from base64 import b64decode, b64encode
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import struct
import re
from uuid import uuid4

from app.services.embedding_real_contract import (
    MODEL,
    MODEL_MAX_INPUT_TOKENS,
    PROVIDER,
    REVISION,
    REVISION_STATUS,
    SUPPORTED_DIMENSIONS,
)
from app.services.siliconflow_embedding import EmbeddingBatch, EmbeddingProviderError


SCHEMA = "cdp-siliconflow-embedding-checkpoint/1"


@dataclass(frozen=True)
class Checkpoint:
    path: Path
    sha256: str
    batch: EmbeddingBatch


def _vector_bytes(vector):
    return struct.pack(f"<{len(vector)}f", *vector)


def encode(batch):
    if (
        not isinstance(batch, EmbeddingBatch)
        or batch.provider != PROVIDER
        or batch.requested_model != MODEL
        or batch.returned_model != MODEL
        or batch.revision != REVISION
        or batch.revision_status != REVISION_STATUS
        or batch.revision_verified is not False
        or batch.reusable is not False
        or batch.dimension not in SUPPORTED_DIMENSIONS
        or not isinstance(batch.input_sha256, str)
        or not re.fullmatch("[0-9a-f]{64}", batch.input_sha256)
        or not batch.vectors
        or type(batch.http_requests) is not int
        or batch.http_requests < 1
    ):
        raise ValueError("invalid checkpoint batch identity")
    raw = []
    for vector in batch.vectors:
        if len(vector) != batch.dimension:
            raise ValueError("checkpoint dimension mismatch")
        data = _vector_bytes(vector)
        if any(not math.isfinite(value) for value in struct.unpack(
            f"<{batch.dimension}f", data
        )):
            raise ValueError("non-finite checkpoint vector")
        raw.append(data)
    vectors_sha = sha256(b"".join(raw)).hexdigest()
    document = dict(
        schema=SCHEMA,
        provider=batch.provider,
        requested_model=batch.requested_model,
        returned_model=batch.returned_model,
        revision=batch.revision,
        revision_status=batch.revision_status,
        revision_verified=False,
        reusable=False,
        dimension=batch.dimension,
        input_sha256=batch.input_sha256,
        vector_count=len(raw),
        encoding="float32-le-base64",
        vectors_sha256=vectors_sha,
        vectors=[b64encode(data).decode("ascii") for data in raw],
        usage=dict(batch.usage),
        trace_id=batch.trace_id,
        http_requests=batch.http_requests,
    )
    return (
        json.dumps(
            document,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8") + b"\n"
    )


def _decode(raw):
    try:
        document = json.loads(raw)
        if (
            not isinstance(document, dict)
            or document.get("schema") != SCHEMA
            or document.get("provider") != PROVIDER
            or document.get("requested_model") != MODEL
            or document.get("returned_model") != MODEL
            or document.get("revision") != REVISION
            or document.get("revision_status") != REVISION_STATUS
            or document.get("revision_verified") is not False
            or document.get("reusable") is not False
            or document.get("encoding") != "float32-le-base64"
            or type(document.get("http_requests")) is not int
            or document["http_requests"] < 1
            or document.get("dimension") not in SUPPORTED_DIMENSIONS
            or not isinstance(document.get("input_sha256"), str)
            or not re.fullmatch("[0-9a-f]{64}", document["input_sha256"])
            or type(document.get("vector_count")) is not int
            or document["vector_count"] < 1
            or not isinstance(document.get("vectors"), list)
            or len(document["vectors"]) != document["vector_count"]
        ):
            raise ValueError
        packed = []
        for item in document["vectors"]:
            if not isinstance(item, str):
                raise ValueError
            data = b64decode(item, validate=True)
            width = document["dimension"]
            if len(data) != width * 4:
                raise ValueError
            values = struct.unpack(f"<{width}f", data)
            if any(not math.isfinite(value) for value in values):
                raise ValueError
            packed.append((data, values))
        vectors_sha = sha256(b"".join(item[0] for item in packed)).hexdigest()
        if document.get("vectors_sha256") != vectors_sha:
            raise ValueError
        usage = document.get("usage")
        if (
            not isinstance(usage, dict)
            or any(
                type(value) is not int or value < 0 for value in usage.values()
            )
        ):
            raise ValueError
        trace = document.get("trace_id")
        if trace is not None and not (
            isinstance(trace, str) and 1 <= len(trace) <= 256
        ):
            raise ValueError
        return EmbeddingBatch(
            provider=PROVIDER,
            requested_model=MODEL,
            returned_model=MODEL,
            revision=REVISION,
            revision_status=REVISION_STATUS,
            revision_verified=False,
            reusable=False,
            dimension=document["dimension"],
            input_sha256=document["input_sha256"],
            vectors=tuple(item[1] for item in packed),
            usage=usage,
            trace_id=trace,
            http_requests=document["http_requests"],
        )
    except (
        UnicodeError,
        ValueError,
        TypeError,
        KeyError,
        AssertionError,
        json.JSONDecodeError,
        struct.error,
    ) as exc:
        raise EmbeddingProviderError("invalid_checkpoint") from exc


def save(path, batch):
    """Create a new checkpoint atomically and refuse to overwrite prior evidence."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    raw = encode(batch)
    temporary = target.with_name(f".{target.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        # os.rename does not replace an existing regular file on Windows. Use an
        # exclusive reservation at the target before the atomic replacement.
        with target.open("xb"):
            pass
        os.replace(temporary, target)
    except FileExistsError as exc:
        raise FileExistsError("checkpoint already exists; reuse it") from exc
    finally:
        if temporary.exists():
            temporary.unlink()
    digest = sha256(target.read_bytes()).hexdigest()
    return Checkpoint(target, digest, batch)


def load(path):
    target = Path(path)
    try:
        raw = target.read_bytes()
    except OSError as exc:
        raise EmbeddingProviderError("checkpoint_unavailable") from exc
    return Checkpoint(target, sha256(raw).hexdigest(), _decode(raw))
