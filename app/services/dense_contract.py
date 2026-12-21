"""S7.5 / 1. A scope identifies a staging collection, never a retrieval target."""
from dataclasses import dataclass, field
from functools import cached_property
from uuid import UUID

from app.services.embedding_contract import fingerprint
from app.services.processing_worker import Claim


class InvalidDense(ValueError):
    """Invalid input or a physical identity mismatch. Do not retry in place."""


class CoverageError(InvalidDense):
    def __init__(self, report):
        super().__init__("dense coverage mismatch")
        self.report = report


class SealBlocked(RuntimeError):
    """No independent proof of revocation of Milvus write authority."""


def target_identity(*, kb_id, embedding_id, generation, attempt_id, spec, manifest_sha):
    """Return the frozen Dense v1 physical identity for one staging target."""
    return dict(
        kb_id=str(kb_id),
        doc_id=spec["source"]["doc_id"],
        build_id=spec["source"]["chunk_build_id"],
        embedding_id=str(embedding_id),
        generation=generation,
        attempt_id=str(attempt_id),
        compute_fp=fingerprint(spec),
        manifest_sha=manifest_sha.hex(),
        space_fp=fingerprint([spec["model"], spec["options"]]),
    )


def target_scope(database, identity, namespace):
    """Return the collection scope for one exact staging attempt."""
    return fingerprint(["cdp-dense/1", database, identity, namespace])


@dataclass(frozen=True)
class Payload:
    spec: dict = field(repr=False)
    manifest_sha: bytes
    parts: tuple[bytes, ...] = field(repr=False)

    @property
    def count(self):
        return self.spec["source"]["total_chunk_count"]

    @property
    def dimension(self):
        return self.spec["options"]["dimension"]

    def vector(self, seq: int) -> bytes:
        shard, offset = divmod(seq, self.spec["options"]["shard_size"])
        width = 4 * self.dimension
        return self.parts[shard][offset * width:(offset + 1) * width]


@dataclass(frozen=True)
class Target:
    database: str
    kb_id: UUID
    embedding_id: UUID
    generation: int
    claim: Claim
    payload: Payload

    @cached_property
    def identity(self):
        return target_identity(
            kb_id=self.kb_id, embedding_id=self.embedding_id, generation=self.generation,
            attempt_id=self.claim.attempt, spec=self.payload.spec,
            manifest_sha=self.payload.manifest_sha,
        )

    @cached_property
    def scope(self):
        return target_scope(self.database, self.identity, self.claim.namespace)

    @property
    def collection(self):
        return "d1_" + self.scope

    def metadata(self, seq: int):
        item = self.payload.spec["source"]["ordered_chunk_identity"][seq]
        return dict(self.identity, scope=self.scope, pk=seq + 1, seq=seq,
                    chunk_id=item["chunk_id"], chunk_sha=item["sha256"])


@dataclass(frozen=True)
class Coverage:
    expected: int
    actual: int
    expected_sha: str
    actual_sha: str
    expected_vectors: str
    actual_vectors: str
    differences: dict[str, int]

    @property
    def ok(self):
        return (self.expected == self.actual > 0 and self.expected_sha == self.actual_sha
                and self.expected_vectors == self.actual_vectors and not any(self.differences.values()))


@dataclass(frozen=True)
class Verified:
    target: Target
    coverage: Coverage
    collection_id: int
    receipt: bytes
