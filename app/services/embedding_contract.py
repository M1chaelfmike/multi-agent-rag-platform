"""S7.4 local mock format. Closed JSON schema, required fields, no nulls or
float parameters. Integers use decimal JSON. Strings preserve Unicode code points.
"""
from dataclasses import asdict, dataclass
from hashlib import sha256
import json

from app.services import retrieval_text


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def fingerprint(value):
    return sha256(canonical(value)).hexdigest()


REVISION = "cdp-mock-sha256/1"
IMPLEMENTATION = "cdp-mock-counter/1"
FORMAT = "cdp-mock-row-major-le/1"


@dataclass(frozen=True)
class Space:
    dimension: int
    binding_rev: int
    shard_size: int = 128
    metric: str = "cosine"

    def __post_init__(self):
        if (any(type(x) is not int for x in (self.dimension, self.binding_rev, self.shard_size))
                or not 1 <= self.dimension <= 65536 or self.binding_rev < 0
                or self.shard_size <= 0 or self.metric not in ("cosine", "l2", "ip")):
            raise ValueError("invalid mock space")


def computation(build, chunks, space, projection=retrieval_text.VERSION):
    ordered = []
    seen = set()
    for seq, chunk in enumerate(chunks):
        if (chunk.build_id != build.build_id or chunk.seq != seq or chunk.chunk_id in seen
                or sha256(chunk.text.encode()).digest() != chunk.sha):
            raise ValueError("invalid build membership or content")
        seen.add(chunk.chunk_id)
        ordered.append(dict(seq=seq, chunk_id=str(chunk.chunk_id), sha256=chunk.sha.hex()))
    if not ordered or len(ordered) != build.count:
        raise ValueError("empty or incomplete build")
    source = dict(doc_id=str(build.doc_id), chunk_build_id=str(build.build_id),
                  ordered_chunk_identity=ordered, total_chunk_count=len(ordered))
    retrieval_text.bind(source, chunks, projection)
    return dict(kind="embedding", slot="root", implementation=IMPLEMENTATION, schema="mock-bundle/1",
                parents=[["build", str(build.build_id), build.artifact_sha.hex()]], source=source,
                model=dict(provider="cdp.local.mock", registry_id="mock:sha256:1",
                           model="counter", revision=REVISION),
                options=dict(**asdict(space), target_space="mock-only/1", preprocessing="utf8",
                             truncation="none", normalization="none", dtype="float32",
                             payload_format=FORMAT))


def manifest(spec, payloads):
    fp = fingerprint(spec)
    source, options = spec["source"], spec["options"]
    count, size = source["total_chunk_count"], options["shard_size"]
    shards = []
    for i, (start, data) in enumerate(zip(range(0, count, size), payloads, strict=True)):
        stop = min(start + size, count)
        shards.append(dict(shard_index=i, shard_id=fingerprint(["shard/1", fp, i]),
                           chunk_start_seq=start, chunk_end_seq=stop - 1, chunk_count=stop - start,
                           dimension=options["dimension"], dtype=options["dtype"],
                           payload_format=options["payload_format"], payload_size=len(data),
                           payload_sha256=sha256(data).hexdigest()))
    return canonical(dict(**source, manifest_schema_rev="mock-manifest/1", embedding_compute_fp=fp,
                          vector_dimension=options["dimension"], shard_count=len(shards),
                          ordered_shards=shards))


def artifact_fp(spec, manifest_sha):
    return fingerprint([fingerprint(spec), manifest_sha.hex()])
