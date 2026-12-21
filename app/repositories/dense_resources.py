"""PostgreSQL registration for verified Milvus Dense v1 resources."""
from dataclasses import dataclass
import json
from uuid import UUID, uuid4

from sqlalchemy import select, text

from app.models.assets import StoredObject
from app.services.dense_receipt import VerificationReceipt, validate_receipt


class DenseRegistrationError(RuntimeError):
    """Base error for a refused or conflicting Dense resource registration."""


class DenseIdentityMismatch(DenseRegistrationError):
    """The verified target does not match the committed Attempt lineage."""


class DenseRegistrationConflict(DenseRegistrationError):
    """An existing Milvus object identity conflicts with this receipt."""


@dataclass(frozen=True)
class DenseAttemptContext:
    attempt_id: UUID
    namespace: str
    attempt_state: str
    publication_digest: bytes | None
    attempt_worker_id: UUID
    stage_id: UUID
    stage_step: str
    stage_state: str
    winner_id: UUID | None
    run_id: UUID
    run_doc_id: UUID
    run_generation: int
    run_state: str
    run_target: int
    run_service_id: UUID
    snapshot: dict
    embedding_id: UUID
    embedding_doc_id: UUID
    build_id: UUID
    embedding_dim: int
    embedding_manifest_sha: bytes
    model_rev: str
    chunk_count: int
    build_doc_id: UUID


@dataclass(frozen=True)
class RegisteredDenseObject:
    object_id: UUID
    generation: int
    backend: str
    object_key: str
    object_version: str
    checksum: bytes
    size: int
    state: str
    attempt_id: UUID
    rev: int

    @property
    def sealed(self):
        """StoredObject.live is the frozen Schema state for a sealed resource."""
        return self.state == "live"


def stored_object_values(receipt: VerificationReceipt) -> dict:
    """Map Receipt evidence to immutable StoredObject columns."""
    return dict(
        backend="milvus",
        object_key=receipt.object_key,
        object_version=receipt.object_version,
        checksum=receipt.digest,
        size=receipt.payload_size,
        attempt_id=receipt.attempt_uuid,
    )


def validate_attempt_context(context: DenseAttemptContext, target, verified) -> None:
    """Bind the physical target to the committed Dense Attempt and its inputs."""
    identity = target.identity
    doc_id = UUID(identity["doc_id"])
    build_id = UUID(identity["build_id"])
    snapshot = context.snapshot if isinstance(context.snapshot, dict) else {}
    authority = snapshot.get("authority") if isinstance(snapshot.get("authority"), dict) else {}

    if (context.attempt_id != target.claim.attempt
            or context.run_id != target.claim.run
            or context.stage_id != target.claim.stage
            or context.namespace != target.claim.namespace):
        raise DenseIdentityMismatch("attempt identity mismatch")
    if (context.attempt_state != "succeeded"
            or context.publication_digest != verified.receipt):
        raise DenseIdentityMismatch("attempt is not the verified winner")
    if (context.attempt_worker_id != context.run_service_id
            or context.stage_step != "embedding_index"
            or context.stage_state != "succeeded"
            or context.winner_id != context.attempt_id):
        raise DenseIdentityMismatch("attempt stage ownership mismatch")
    if (context.run_state != "succeeded" or context.run_target != 4
            or context.run_generation != target.generation
            or context.run_doc_id != doc_id):
        raise DenseIdentityMismatch("run generation or state mismatch")
    if (context.embedding_id != target.embedding_id
            or context.embedding_doc_id != doc_id
            or context.build_id != build_id
            or context.build_doc_id != doc_id
            or context.embedding_dim != target.payload.dimension
            or context.embedding_manifest_sha != target.payload.manifest_sha
            or context.model_rev != target.payload.spec["model"]["revision"]
            or context.chunk_count != target.payload.count):
        raise DenseIdentityMismatch("embedding or ChunkBuild lineage mismatch")
    if (snapshot.get("kind") != "cdp-dense/1"
            or snapshot.get("database") != target.database
            or snapshot.get("embedding_id") != str(target.embedding_id)
            or snapshot.get("manifest_sha") != target.payload.manifest_sha.hex()
            or snapshot.get("compute") != target.payload.spec
            or authority.get("kb_id") != str(target.kb_id)
            or authority.get("doc_id") != str(doc_id)):
        raise DenseIdentityMismatch("staged source snapshot mismatch")


def validate_registered_object(obj: RegisteredDenseObject,
                               receipt: VerificationReceipt) -> None:
    expected = stored_object_values(receipt)
    actual = dict(
        backend=obj.backend,
        object_key=obj.object_key,
        object_version=obj.object_version,
        checksum=obj.checksum,
        size=obj.size,
        attempt_id=obj.attempt_id,
    )
    if actual != expected:
        raise DenseRegistrationConflict("registered object conflicts with receipt")


def next_seal_state(obj: RegisteredDenseObject,
                    receipt: VerificationReceipt) -> str:
    """Return the idempotent live transition, rejecting terminal/deleting rows."""
    validate_registered_object(obj, receipt)
    if obj.state in ("staged", "live"):
        return "live"
    raise DenseRegistrationConflict("registered object cannot be sealed")


def _context_from_row(row) -> DenseAttemptContext:
    values = row._mapping if hasattr(row, "_mapping") else row
    snapshot = values["snapshot"]
    if isinstance(snapshot, str):
        snapshot = json.loads(snapshot)
    if not isinstance(snapshot, dict):
        raise DenseIdentityMismatch("source snapshot unavailable")
    return DenseAttemptContext(
        attempt_id=values["attempt_id"],
        namespace=values["namespace"],
        attempt_state=values["attempt_state"],
        publication_digest=(bytes(values["publication_digest"])
                            if values["publication_digest"] is not None else None),
        attempt_worker_id=values["attempt_worker_id"],
        stage_id=values["stage_id"],
        stage_step=values["stage_step"],
        stage_state=values["stage_state"],
        winner_id=values["winner_id"],
        run_id=values["run_id"],
        run_doc_id=values["run_doc_id"],
        run_generation=values["run_generation"],
        run_state=values["run_state"],
        run_target=values["run_target"],
        run_service_id=values["run_service_id"],
        snapshot=snapshot,
        embedding_id=values["embedding_id"],
        embedding_doc_id=values["embedding_doc_id"],
        build_id=values["build_id"],
        embedding_dim=values["embedding_dim"],
        embedding_manifest_sha=bytes(values["embedding_manifest_sha"]),
        model_rev=values["model_rev"],
        chunk_count=values["chunk_count"],
        build_doc_id=values["build_doc_id"],
    )


async def load_attempt_context(db, attempt_id: UUID, *, lock: bool = True) -> DenseAttemptContext:
    """Lock the Attempt and load its Stage, Run, Embedding and ChunkBuild links."""
    suffix = " FOR UPDATE OF a" if lock else ""
    rows = (await db.execute(text("""
        SELECT a.attempt_id,a.namespace,a.state AS attempt_state,a.publication_digest,
               a.worker_id AS attempt_worker_id,
               s.stage_id,s.step AS stage_step,s.state AS stage_state,s.winner_id,
               r.run_id,r.doc_id AS run_doc_id,r.publish_generation AS run_generation,
               r.run_state,r.target AS run_target,r.service_id AS run_service_id,r.snapshot,
               e.embedding_id,e.doc_id AS embedding_doc_id,e.build_id,e.dim AS embedding_dim,
               e.manifest_sha AS embedding_manifest_sha,e.model_rev,
               b.count AS chunk_count,b.doc_id AS build_doc_id
          FROM v5_attempts a
          JOIN v5_stages s ON s.run_id=a.run_id AND s.stage_id=a.stage_id
          JOIN v5_runs r ON r.run_id=a.run_id
          JOIN v5_stage_artifacts i ON i.stage_id=s.stage_id
               AND i.direction='input' AND i.slot='embedding/root'
          JOIN v5_embeddings e ON e.embedding_id=i.artifact_id
          JOIN v5_chunk_builds b ON b.doc_id=e.doc_id AND b.build_id=e.build_id
         WHERE a.attempt_id=:attempt
    """ + suffix), {"attempt": attempt_id})).all()
    if len(rows) != 1:
        raise DenseIdentityMismatch("dense attempt lineage unavailable")
    return _context_from_row(rows[0])


def _snapshot(obj: StoredObject) -> RegisteredDenseObject:
    return RegisteredDenseObject(
        object_id=obj.object_id,
        generation=obj.generation,
        backend=obj.backend,
        object_key=obj.object_key,
        object_version=obj.object_version,
        checksum=bytes(obj.checksum),
        size=obj.size,
        state=obj.state,
        attempt_id=obj.attempt_id,
        rev=obj.rev,
    )


async def _objects_by_attempt(db, attempt_id: UUID) -> list[RegisteredDenseObject]:
    rows = await db.scalars(select(StoredObject).where(
        StoredObject.backend == "milvus", StoredObject.attempt_id == attempt_id,
    ).order_by(StoredObject.object_id).with_for_update().execution_options(
        populate_existing=True,
    ))
    return [_snapshot(row) for row in rows]


async def _object_by_key(db, backend: str, key: str, version: str):
    row = await db.scalar(select(StoredObject).where(
        StoredObject.backend == backend,
        StoredObject.object_key == key,
        StoredObject.object_version == version,
    ).with_for_update().execution_options(populate_existing=True))
    return _snapshot(row) if row is not None else None


async def _object_by_id(db, object_id: UUID):
    row = await db.scalar(select(StoredObject).filter_by(
        object_id=object_id,
    ).execution_options(populate_existing=True))
    return _snapshot(row) if row is not None else None


async def lookup(db, attempt_id: UUID) -> RegisteredDenseObject | None:
    """Find the one Milvus resource registered for a Dense Attempt."""
    rows = (await db.scalars(select(StoredObject).where(
        StoredObject.backend == "milvus", StoredObject.attempt_id == attempt_id,
    ).order_by(StoredObject.object_id))).all()
    if len(rows) > 1:
        raise DenseRegistrationConflict("multiple Milvus objects for attempt")
    return _snapshot(rows[0]) if rows else None


def _matching_existing(obj: RegisteredDenseObject,
                       receipt: VerificationReceipt) -> RegisteredDenseObject:
    validate_registered_object(obj, receipt)
    if obj.state not in ("staged", "live"):
        raise DenseRegistrationConflict("registered object lifecycle conflict")
    return obj


async def register(db, verified, receipt: VerificationReceipt) -> RegisteredDenseObject:
    """Insert staged once; exact replay returns the same committed row."""
    validate_receipt(receipt, verified)
    context = await load_attempt_context(db, receipt.attempt_uuid)
    validate_attempt_context(context, verified.target, verified)

    by_attempt = await _objects_by_attempt(db, receipt.attempt_uuid)
    if len(by_attempt) > 1:
        raise DenseRegistrationConflict("multiple Milvus objects for attempt")
    if by_attempt:
        return _matching_existing(by_attempt[0], receipt)

    expected = stored_object_values(receipt)
    by_key = await _object_by_key(
        db, expected["backend"], expected["object_key"], expected["object_version"],
    )
    if by_key is not None:
        raise DenseRegistrationConflict("Milvus object locator already registered")

    generation = await db.scalar(text("SELECT nextval('storage_generation')"))
    object_id = uuid4()
    inserted = await db.scalar(text("""
        INSERT INTO stored_objects(object_id,generation,backend,object_key,object_version,
                                   checksum,size,state,attempt_id)
        VALUES(:object_id,:generation,:backend,:object_key,:object_version,
               :checksum,:size,'staged',:attempt_id)
        ON CONFLICT (backend,object_key,object_version) DO NOTHING
        RETURNING object_id
    """), dict(object_id=object_id, generation=generation, **expected))
    if inserted is None:
        raced = await _object_by_key(
            db, expected["backend"], expected["object_key"], expected["object_version"],
        )
        if raced is None:
            raise DenseRegistrationConflict("Milvus object registration raced")
        return _matching_existing(raced, receipt)

    saved = await _object_by_id(db, inserted)
    if saved is None:
        raise DenseRegistrationConflict("registered object unavailable")
    return saved


async def seal(db, verified, receipt: VerificationReceipt) -> RegisteredDenseObject:
    """Register staged if needed, then move the same row to sealed/live once."""
    current = await register(db, verified, receipt)
    target_state = next_seal_state(current, receipt)
    if current.state == target_state:
        return current
    updated = await db.scalar(text("""
        UPDATE stored_objects
           SET state=:state,rev=rev+1
         WHERE object_id=:object_id AND generation=:generation
           AND state='staged' AND checksum=:checksum
        RETURNING object_id
    """), dict(
        state=target_state,
        object_id=current.object_id,
        generation=current.generation,
        checksum=receipt.digest,
    ))
    if updated is None:
        raise DenseRegistrationConflict("sealing transition lost its staged row")
    saved = await _object_by_id(db, current.object_id)
    if saved is None or saved.state != target_state:
        raise DenseRegistrationConflict("sealed object unavailable")
    return saved
