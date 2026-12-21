"""Server-minted verification evidence for one Dense v1 staging resource."""
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import re
import struct
from uuid import UUID

from app.services.dense_contract import (
    Coverage, InvalidDense, Target, Verified, target_identity, target_scope,
)
from app.services.dense_verify import validate_payload
from app.services.embedding_contract import canonical


SCHEMA = "cdp-dense-receipt/1"
STATUS = "verified"


class InvalidReceipt(InvalidDense):
    """The verification evidence does not describe the supplied verified target."""


@dataclass(frozen=True)
class CoverageEvidence:
    expected: int
    actual: int
    expected_sha: str
    actual_sha: str
    expected_vectors: str
    actual_vectors: str
    differences: tuple[tuple[str, int], ...]

    def as_dict(self):
        return dict(
            expected=self.expected,
            actual=self.actual,
            expected_sha=self.expected_sha,
            actual_sha=self.actual_sha,
            expected_vectors=self.expected_vectors,
            actual_vectors=self.actual_vectors,
            differences=dict(self.differences),
        )


@dataclass(frozen=True)
class VerificationReceipt:
    """Receipt evidence; the observed time is excluded from the stable digest."""
    schema: str
    status: str
    database: str
    collection: str
    collection_id: int
    scope: str
    kb_id: str
    doc_id: str
    build_id: str
    embedding_id: str
    generation: int
    attempt_id: str
    compute_fp: str
    manifest_sha: str
    space_fp: str
    payload_sha256: str
    payload_size: int
    coverage: CoverageEvidence
    verification_sha256: str
    verified_at: datetime

    @property
    def identity(self):
        return dict(
            kb_id=self.kb_id,
            doc_id=self.doc_id,
            build_id=self.build_id,
            embedding_id=self.embedding_id,
            generation=self.generation,
            attempt_id=self.attempt_id,
            compute_fp=self.compute_fp,
            manifest_sha=self.manifest_sha,
            space_fp=self.space_fp,
        )

    def evidence(self):
        return dict(
            schema=self.schema,
            status=self.status,
            database=self.database,
            collection=self.collection,
            collection_id=self.collection_id,
            scope=self.scope,
            identity=self.identity,
            manifest_sha=self.manifest_sha,
            payload_sha256=self.payload_sha256,
            payload_size=self.payload_size,
            coverage=self.coverage.as_dict(),
            verification_sha256=self.verification_sha256,
        )

    @property
    def digest(self) -> bytes:
        return sha256(canonical(self.evidence())).digest()

    @property
    def hexdigest(self) -> str:
        return self.digest.hex()

    @property
    def attempt_uuid(self) -> UUID:
        return UUID(self.attempt_id)

    @property
    def object_key(self) -> str:
        """The canonical Milvus locator; scope is encoded by ``d1_<scope>``."""
        return f"cdp-dense/1/{self.database}/g{self.generation}/{self.collection}"

    @property
    def object_version(self) -> str:
        """Milvus collection IDs are not reused for a replaced collection."""
        return str(self.collection_id)

    def as_dict(self):
        return dict(
            **self.evidence(),
            digest=self.hexdigest,
            verified_at=self.verified_at.isoformat(),
        )


def verification_digest(target: Target, coverage: Coverage, collection_id: int) -> bytes:
    """Keep the existing Dense verification receipt primitive unchanged."""
    return sha256(canonical([
        "verified-dense/1", target.database, target.collection, collection_id,
        target.identity, coverage.actual, coverage.actual_sha, coverage.actual_vectors,
    ])).digest()


def payload_digest(target: Target) -> tuple[str, int]:
    """Digest ordered Float32 payload bytes and return their byte length."""
    digest = sha256()
    size = 0
    for part in target.payload.parts:
        digest.update(part)
        size += len(part)
    return digest.hexdigest(), size


def _hex32(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _server_time(value):
    if (not isinstance(value, datetime) or value.tzinfo is None
            or value.utcoffset() is None):
        raise InvalidReceipt("verification time must be timezone-aware")
    return value.astimezone(timezone.utc)


def _verified_receipt(verified: Verified, verified_at: datetime) -> VerificationReceipt:
    if not isinstance(verified, Verified):
        raise InvalidReceipt("server verification result required")
    target, coverage = verified.target, verified.coverage
    payload = target.payload

    try:
        identity = target_identity(
            kb_id=target.kb_id,
            embedding_id=target.embedding_id,
            generation=target.generation,
            attempt_id=target.claim.attempt,
            spec=payload.spec,
            manifest_sha=payload.manifest_sha,
        )
        scope = target_scope(target.database, identity, target.claim.namespace)
        header = validate_payload(payload)
    except (InvalidDense, LookupError, ValueError, TypeError, AttributeError,
            OverflowError, struct.error) as exc:
        raise InvalidReceipt("invalid verified payload") from exc

    if (dict(target.identity) != identity or target.scope != scope
            or target.collection != "d1_" + scope
            or sha256(header).digest() != payload.manifest_sha):
        raise InvalidReceipt("target identity or collection mismatch")
    if not isinstance(coverage, Coverage) or not coverage.ok:
        raise InvalidReceipt("coverage verification did not pass")
    if coverage.expected != payload.count or coverage.actual != payload.count:
        raise InvalidReceipt("coverage count mismatch")
    if not all(_hex32(value) for value in (
            coverage.expected_sha, coverage.actual_sha,
            coverage.expected_vectors, coverage.actual_vectors)):
        raise InvalidReceipt("coverage digest format")
    if (type(verified.collection_id) is not int or verified.collection_id <= 0
            or not isinstance(verified.receipt, bytes)
            or len(verified.receipt) != 32):
        raise InvalidReceipt("collection or verification digest")
    if verified.receipt != verification_digest(target, coverage, verified.collection_id):
        raise InvalidReceipt("verification digest mismatch")

    checked_time = _server_time(verified_at)
    vector_sha, vector_size = payload_digest(target)
    if vector_size <= 0:
        raise InvalidReceipt("empty dense payload")
    return VerificationReceipt(
        schema=SCHEMA,
        status=STATUS,
        database=target.database,
        collection=target.collection,
        collection_id=verified.collection_id,
        scope=target.scope,
        kb_id=identity["kb_id"],
        doc_id=identity["doc_id"],
        build_id=identity["build_id"],
        embedding_id=identity["embedding_id"],
        generation=identity["generation"],
        attempt_id=identity["attempt_id"],
        compute_fp=identity["compute_fp"],
        manifest_sha=identity["manifest_sha"],
        space_fp=identity["space_fp"],
        payload_sha256=vector_sha,
        payload_size=vector_size,
        coverage=CoverageEvidence(
            expected=coverage.expected,
            actual=coverage.actual,
            expected_sha=coverage.expected_sha,
            actual_sha=coverage.actual_sha,
            expected_vectors=coverage.expected_vectors,
            actual_vectors=coverage.actual_vectors,
            differences=tuple(sorted(coverage.differences.items())),
        ),
        verification_sha256=verified.receipt.hex(),
        verified_at=checked_time,
    )


def build_receipt(verified: Verified, *, verified_at: datetime) -> VerificationReceipt:
    """Mint deterministic evidence from a server-produced ``Verified`` value."""
    return _verified_receipt(verified, verified_at)


def validate_receipt(receipt: VerificationReceipt, verified: Verified) -> None:
    """Reject any receipt whose evidence differs from the verified target."""
    if (not isinstance(receipt, VerificationReceipt)
            or receipt.schema != SCHEMA or receipt.status != STATUS):
        raise InvalidReceipt("receipt contract mismatch")
    expected = _verified_receipt(verified, receipt.verified_at)
    if receipt.evidence() != expected.evidence():
        raise InvalidReceipt("receipt evidence mismatch")
