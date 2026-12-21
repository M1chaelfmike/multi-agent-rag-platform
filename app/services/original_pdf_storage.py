"""P2-01 original PDF migration to the EXISTING MinIO instance.

Read-only source discovery; explicit remote upload and DB status publication.
No deletions, bucket replacements, old pipeline changes, or execution reuse.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
from typing import Protocol
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.business import SourceFile
from app.services.legacy_batch_service import scan_legacy_batches
from app.services.library_document_service import pdf_sha256

SHA_RE = re.compile(r"^[0-9a-f]{64}$")
BUCKET_RE = re.compile(r"^[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]$")
DEFAULT_ORIGINAL_BUCKET = "cdp-originals"


@dataclass(frozen=True)
class LocalOriginal:
    sha256: str
    size_bytes: int
    path: Path
    occurrences: int


@dataclass(frozen=True)
class LocalInventory:
    originals: dict[str, LocalOriginal]
    batches: int
    occurrences: int
    invalid_batches: tuple[str, ...]


def content_key(sha256: str) -> str:
    if not SHA_RE.fullmatch(sha256):
        raise ValueError("Invalid original PDF SHA256")
    return f"sources/sha256/{sha256[:2]}/{sha256}.pdf"


def validate_bucket_name(bucket: str) -> str:
    # Stronger than MinIO minimum to reject accidental URLs and traversal.
    if not BUCKET_RE.fullmatch(bucket) or ".." in bucket or ".-" in bucket or "-." in bucket:
        raise ValueError("Invalid originals bucket name")
    return bucket


def originals_bucket_for(settings=None) -> str:
    bucket = getattr(settings, "MINIO_ORIGINALS_BUCKET", None) if settings is not None else None
    return validate_bucket_name((bucket or DEFAULT_ORIGINAL_BUCKET).strip())


def inventory_from_local_tasks(root: Path) -> LocalInventory:
    """Strict P1 task scanner handles path traversal, symlinks, PDF headers.

    Every on-disk task occurrence must be scanned. If any invalid batch exists,
    the migration CLI refuses to publish a partial inventory by default.
    """
    root = root.resolve()
    scans = scan_legacy_batches(root)
    found: dict[str, LocalOriginal] = {}
    invalid: list[str] = []
    occurrences = 0
    for scanned in scans:
        if scanned.batch is None:
            invalid.append(f"{scanned.path.name}: {'; '.join(scanned.warnings)}")
            continue
        batch_id = scanned.batch.batch_id.hex
        for item in scanned.batch.uploads:
            occurrences += 1
            path = root / "data" / "uploads" / batch_id / f"{item.document_id.hex}.pdf"
            previous = found.get(item.sha256)
            if previous is None:
                found[item.sha256] = LocalOriginal(item.sha256, item.size_bytes, path, 1)
            else:
                if previous.size_bytes != item.size_bytes:
                    raise ValueError("Same SHA256 has conflicting lengths")
                found[item.sha256] = LocalOriginal(previous.sha256, previous.size_bytes, previous.path, previous.occurrences + 1)
    return LocalInventory(found, len(scans), occurrences, tuple(invalid))


class MinioLike(Protocol):
    def bucket_exists(self, bucket_name: str) -> bool: ...
    def make_bucket(self, bucket_name: str) -> None: ...
    def stat_object(self, bucket_name: str, object_name: str): ...
    def get_object(self, bucket_name: str, object_name: str): ...
    def put_object(self, bucket_name: str, object_name: str, data, length: int, content_type: str, metadata: dict): ...


def make_minio_client(settings) -> MinioLike:
    from app.db.bootstrap_runtime import bootstrap_store
    from app.schemas.dynamic_configuration import ConfigurationError
    from app.services.infrastructure_clients import active_infrastructure

    current = active_infrastructure.get()
    if current is not None:
        return current.minio()
    if bootstrap_store().managed:
        raise ConfigurationError("INFRASTRUCTURE_MINIO_CONTEXT_REQUIRED")
    """Delay import and validation until --apply. Never log credentials."""
    from minio import Minio
    key = settings.MINIO_ACCESS_KEY.get_secret_value()
    secret = settings.MINIO_SECRET_KEY.get_secret_value()
    if not settings.MINIO_ENDPOINT or not key or not secret:
        raise ValueError("MinIO endpoint or credentials not configured")
    return Minio(endpoint=settings.MINIO_ENDPOINT, access_key=key,
                 secret_key=secret, secure=settings.MINIO_SECURE)


def ensure_bucket(client: MinioLike, bucket: str, *, allow_create: bool) -> str:
    validate_bucket_name(bucket)
    if client.bucket_exists(bucket):
        return "EXISTING"
    if not allow_create:
        raise RuntimeError("Originals bucket does not exist; use --create-bucket with --apply")
    client.make_bucket(bucket)
    return "CREATED"


def is_missing_object(exc: Exception) -> bool:
    """Only a definitive S3 NoSuchKey permits a new upload.

    In particular, AccessDenied, connection failures and NoSuchBucket are NOT
    treated as missing objects, because put_object could then overwrite data.
    """
    from minio.error import S3Error
    return isinstance(exc, S3Error) and exc.code == "NoSuchKey"


def verify_remote(client: MinioLike, *, bucket: str, key: str, sha256: str, size_bytes: int) -> None:
    """Read and hash complete remote stream; ETag alone is not a checksum.

    Streaming uses bounded memory. Always release the MinIO HTTP connection.
    """
    obj = client.get_object(bucket, key)
    digest = hashlib.sha256()
    total = 0
    try:
        for chunk in obj.stream(1024 * 1024):
            digest.update(chunk)
            total += len(chunk)
    finally:
        obj.close()
        obj.release_conn()
    if total != size_bytes or digest.hexdigest() != sha256:
        raise ValueError("REMOTE_CONTENT_MISMATCH: refusing to publish original")


def upload_or_verify_original(client: MinioLike, original: LocalOriginal, *, bucket: str) -> str:
    """Never intentionally overwrite an existing MinIO object."""
    sha, n = pdf_sha256(original.path)
    if sha != original.sha256 or n != original.size_bytes:
        raise ValueError("LOCAL_CONTENT_CHANGED: refusing to upload")
    key = content_key(sha)
    try:
        client.stat_object(bucket, key)
    except Exception as exc:
        if not is_missing_object(exc):
            raise
    else:
        verify_remote(client, bucket=bucket, key=key, sha256=sha, size_bytes=n)
        return "VERIFIED_EXISTING"
    with original.path.open("rb") as stream:
        client.put_object(bucket, key, stream, n,
                          content_type="application/pdf", metadata={"sha256": sha})
    verify_remote(client, bucket=bucket, key=key, sha256=sha, size_bytes=n)
    return "UPLOADED_VERIFIED"


async def confirm_inventory_matches_database(session: AsyncSession, inventory: LocalInventory) -> list[UUID]:
    """Prevent publishing unknown / missing database rows."""
    stored = (await session.execute(select(SourceFile))).scalars().all()
    db_by_sha = {row.sha256: row for row in stored}
    if set(db_by_sha) != set(inventory.originals):
        missing = len(set(db_by_sha) - set(inventory.originals))
        unregistered = len(set(inventory.originals) - set(db_by_sha))
        raise ValueError(f"INVENTORY_DB_MISMATCH missing_local={missing} unregistered_local={unregistered}")
    for sha, row in db_by_sha.items():
        if row.size_bytes != inventory.originals[sha].size_bytes:
            raise ValueError("INVENTORY_DB_SIZE_MISMATCH")
    return [row.id for row in stored]


async def publish_original(session: AsyncSession, client: MinioLike, original: LocalOriginal, *, bucket: str) -> str:
    """One source row per DB transaction; lock ensures repeatable state updates.

    Caller must commit the transaction after successful verification. If the
    commit fails, the content addressed remote object is safe to reuse later.
    """
    validate_bucket_name(bucket)
    row = (await session.execute(
        select(SourceFile).where(SourceFile.sha256 == original.sha256).with_for_update()
    )).scalar_one_or_none()
    if row is None or row.size_bytes != original.size_bytes:
        raise ValueError("SourceFile missing or corrupted")
    key = content_key(original.sha256)
    if row.storage_status == "available" and (row.bucket != bucket or row.object_key != key):
        raise ValueError("Existing available SourceFile points to a different object; manual review required")
    if row.storage_status not in ("pending", "available", "failed"):
        raise ValueError("Unknown storage status")
    outcome = upload_or_verify_original(client, original, bucket=bucket)
    row.storage_status = "available"
    row.bucket = bucket
    row.object_key = key
    await session.flush()
    return outcome
