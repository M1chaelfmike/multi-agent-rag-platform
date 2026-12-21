"""S7.7 identity and immutable payload format for provider-backed embeddings.

This format is kept separate from the S7.4 synthetic format. A provider response
does not attest an immutable model revision, so these artifacts are deliberately
not eligible for strict compatibility reuse.
"""
from dataclasses import asdict, dataclass
from hashlib import sha256
from io import BytesIO
from math import isfinite
import re
import struct
from zipfile import ZipFile, ZipInfo

from app.services import retrieval_text
from app.services.embedding_contract import canonical, fingerprint


PROVIDER = "siliconflow"
MODEL = "Qwen/Qwen3-Embedding-8B"
ENDPOINT = "https://api.siliconflow.cn/v1/embeddings"
MODEL_MAX_INPUT_TOKENS = 32768
SUPPORTED_DIMENSIONS = frozenset(
    (64, 128, 256, 512, 768, 1024, 1536, 2048, 2560, 4096)
)
REVISION = "provider_managed_unpinned"
REVISION_STATUS = REVISION
REUSE_ELIGIBLE = False
IMPLEMENTATION = "siliconflow-embeddings/1"
FORMAT = "cdp-embedding-row-major-le/1"
ARTIFACT_SCHEMA = "embedding-provider-bundle/1"
MANIFEST_SCHEMA = "embedding-provider-manifest/1"


@dataclass(frozen=True)
class Space:
    dimension: int
    binding_rev: int = 0
    shard_size: int = 128
    metric: str = "cosine"

    def __post_init__(self):
        if (
            any(
                type(value) is not int
                for value in (self.dimension, self.binding_rev, self.shard_size)
            )
            or self.dimension not in SUPPORTED_DIMENSIONS
            or self.binding_rev < 0
            or self.shard_size <= 0
            or self.metric not in ("cosine", "l2", "ip")
        ):
            raise ValueError("invalid provider embedding space")


def input_size_allowed(text):
    """Use UTF-8 bytes as a tokenizer-independent upper bound on BPE tokens."""
    return (
        isinstance(text, str)
        and bool(text)
        and not any(ord(char) < 0x20 and char not in "\t\n\r" for char in text)
        and len(text.encode("utf-8")) <= MODEL_MAX_INPUT_TOKENS
    )


def computation(build, chunks, space, projection=retrieval_text.VERSION):
    if type(space) is not Space:
        raise ValueError("invalid provider embedding space")
    ordered = []
    seen = set()
    for seq, chunk in enumerate(chunks):
        raw = chunk.text.encode("utf-8")
        if (
            chunk.build_id != build.build_id
            or chunk.seq != seq
            or chunk.chunk_id in seen
            or sha256(raw).digest() != chunk.sha
            or (projection == retrieval_text.LEGACY and not input_size_allowed(chunk.text))
        ):
            raise ValueError("invalid build membership or provider input")
        seen.add(chunk.chunk_id)
        ordered.append(
            dict(seq=seq, chunk_id=str(chunk.chunk_id), sha256=chunk.sha.hex())
        )
    if not ordered or len(ordered) != build.count:
        raise ValueError("empty or incomplete S7.7 build")
    source = dict(
        doc_id=str(build.doc_id),
        chunk_build_id=str(build.build_id),
        ordered_chunk_identity=ordered,
        total_chunk_count=len(ordered),
    )
    retrieval_text.bind(source, chunks, projection)
    return dict(
        kind="embedding",
        slot="root",
        implementation=IMPLEMENTATION,
        schema=ARTIFACT_SCHEMA,
        parents=[["build", str(build.build_id), build.artifact_sha.hex()]],
        source=source,
        model=dict(
            provider=PROVIDER,
            registry_id="siliconflow/provider-managed",
            model=MODEL,
            revision=REVISION,
            revision_status=REVISION_STATUS,
            revision_verified=False,
            reusable=REUSE_ELIGIBLE,
        ),
        options=dict(
            **asdict(space),
            target_space="siliconflow-provider-managed/1",
            preprocessing="identity/utf8",
            truncation="none",
            normalization="none",
            dtype="float32",
            payload_format=FORMAT,
        ),
    )


def _check_spec(spec):
    if (
        not isinstance(spec, dict)
        or spec.get("kind") != "embedding"
        or spec.get("slot") != "root"
        or spec.get("implementation") != IMPLEMENTATION
        or spec.get("schema") != ARTIFACT_SCHEMA
    ):
        raise ValueError("invalid provider embedding specification")
    model = spec.get("model")
    if (
        not isinstance(model, dict)
        or model.get("provider") != PROVIDER
        or model.get("model") != MODEL
        or model.get("revision") != REVISION
        or model.get("revision_status") != REVISION_STATUS
        or model.get("revision_verified") is not False
        or model.get("reusable") is not REUSE_ELIGIBLE
    ):
        raise ValueError("invalid provider model identity")
    options = spec.get("options")
    try:
        space = Space(
            options["dimension"],
            options["binding_rev"],
            options["shard_size"],
            options["metric"],
        )
    except (KeyError, TypeError) as exc:
        raise ValueError("invalid provider options") from exc
    if (
        options.get("target_space") != "siliconflow-provider-managed/1"
        or options.get("preprocessing") != "identity/utf8"
        or options.get("truncation") != "none"
        or options.get("normalization") != "none"
        or options.get("dtype") != "float32"
        or options.get("payload_format") != FORMAT
    ):
        raise ValueError("invalid provider options")
    source = spec.get("source")
    parents = spec.get("parents")
    if (
        not isinstance(source, dict)
        or type(source.get("total_chunk_count")) is not int
        or source["total_chunk_count"] < 1
        or len(source.get("ordered_chunk_identity", []))
        != source["total_chunk_count"]
        or not isinstance(parents, list)
        or len(parents) != 1
        or not isinstance(parents[0], list)
        or len(parents[0]) != 3
        or parents[0][:2] != ["build", source.get("chunk_build_id")]
        or not isinstance(parents[0][2], str)
        or not re.fullmatch("[0-9a-f]{64}", parents[0][2])
    ):
        raise ValueError("invalid provider source")
    return source, options, space


def manifest(spec, payloads):
    source, options, _ = _check_spec(spec)
    count, size = source["total_chunk_count"], options["shard_size"]
    if not isinstance(payloads, (list, tuple)) or len(payloads) != (
        count + size - 1
    ) // size:
        raise ValueError("invalid provider shard count")
    fp = fingerprint(spec)
    shards = []
    for index, (start, data) in enumerate(zip(range(0, count, size), payloads)):
        stop = min(start + size, count)
        expected = (stop - start) * options["dimension"] * 4
        if not isinstance(data, bytes) or len(data) != expected:
            raise ValueError("invalid provider shard size")
        shards.append(
            dict(
                shard_index=index,
                shard_id=fingerprint(["shard/1", fp, index]),
                chunk_start_seq=start,
                chunk_end_seq=stop - 1,
                chunk_count=stop - start,
                dimension=options["dimension"],
                dtype=options["dtype"],
                payload_format=options["payload_format"],
                payload_size=len(data),
                payload_sha256=sha256(data).hexdigest(),
            )
        )
    return canonical(
        dict(
            **source,
            manifest_schema_rev=MANIFEST_SCHEMA,
            embedding_compute_fp=fp,
            vector_dimension=options["dimension"],
            shard_count=len(shards),
            ordered_shards=shards,
        )
    )


def artifact_fp(spec, manifest_sha):
    if not isinstance(manifest_sha, bytes) or len(manifest_sha) != 32:
        raise ValueError("invalid provider manifest SHA256")
    return fingerprint([fingerprint(spec), manifest_sha.hex()])


def pack(header, payloads):
    stream = BytesIO()
    with ZipFile(stream, "w") as archive:
        entries = [("manifest.json", header)] + [
            (f"{index:08d}.f32", data) for index, data in enumerate(payloads)
        ]
        for name, data in entries:
            info = ZipInfo(name)
            info.create_system = 3
            info.external_attr = 0o400 << 16
            archive.writestr(info, data)
    return stream.getvalue()


def validate(spec, header, payloads, expected_sha):
    source, options, space = _check_spec(spec)
    if (
        not isinstance(expected_sha, bytes)
        or len(expected_sha) != 32
        or sha256(header).digest() != expected_sha
        or header != manifest(spec, payloads)
    ):
        raise ValueError("invalid provider manifest")
    stride = space.dimension * 4
    for shard, data in enumerate(payloads):
        expected = min(space.shard_size, source["total_chunk_count"] - shard * space.shard_size)
        if len(data) != expected * stride:
            raise ValueError("invalid provider dimension")
        for offset in range(0, len(data), stride):
            values = struct.unpack(f"<{space.dimension}f", data[offset:offset + stride])
            if any(not isfinite(value) for value in values):
                raise ValueError("non-finite provider vector")


def unpack(spec, raw, expected_sha):
    with ZipFile(BytesIO(raw)) as archive:
        entries = archive.infolist()
        if (
            not entries
            or any(entry.compress_type or entry.flag_bits for entry in entries)
            or sum(entry.file_size for entry in entries) > len(raw)
            or entries[0].filename != "manifest.json"
            or [entry.filename for entry in entries[1:]]
            != [f"{index:08d}.f32" for index in range(len(entries) - 1)]
        ):
            raise ValueError("invalid provider archive framing")
        header, *payloads = [archive.read(entry) for entry in entries]
    validate(spec, header, payloads, expected_sha)
    return header, tuple(payloads)


def validate_bundle(spec, raw, expected_sha):
    header, payloads = unpack(spec, raw, expected_sha)
    if pack(header, payloads) != raw:
        raise ValueError("noncanonical provider archive")


def payload_parts(vectors):
    if not isinstance(vectors, (list, tuple)) or not vectors:
        raise ValueError("invalid provider vector count")
    dimension = len(vectors[0])
    if dimension not in SUPPORTED_DIMENSIONS:
        raise ValueError("invalid provider vector dimension")
    packed = []
    for vector in vectors:
        if len(vector) != dimension:
            raise ValueError("inconsistent provider vector dimension")
        values = tuple(float(value) for value in vector)
        if any(not isfinite(value) for value in values):
            raise ValueError("non-finite provider vector")
        data = struct.pack(f"<{dimension}f", *values)
        if any(not isfinite(value) for value in struct.unpack(f"<{dimension}f", data)):
            raise ValueError("non-finite float32 provider vector")
        packed.append(data)
    return tuple(
        b"".join(packed[start:start + 128]) for start in range(0, len(packed), 128)
    )
