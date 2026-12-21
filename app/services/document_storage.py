"""Immutable PDF/Markdown source storage on the existing StoredObject contract."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import os
from uuid import UUID, uuid4

from anyio import to_thread
from minio.error import S3Error


MIME = {"pdf": "application/pdf", "md": "text/markdown"}
DOMAIN = "cdp-document-originals-v1"
_BLOCK = 64 * 1024


class InvalidDocumentUpload(ValueError):
    pass


class DocumentStorageUnavailable(RuntimeError):
    pass


def _s3_missing(error: S3Error) -> bool:
    return error.code in {"NoSuchKey", "NoSuchObject"}


@dataclass(frozen=True)
class StagedSource:
    name: str
    extension: str
    mime_type: str
    size_bytes: int
    sha256: bytes
    staged_path: Path


class DocumentBlobStore:
    """Immutable source files on the existing local or MinIO StoredObject contract.

    Database rows remain the authority for the selected backend and key. Staging
    is always a private local temporary file; ``minio`` publication uploads and
    verifies the complete immutable object before the source row is committed.
    """

    def __init__(
        self,
        root: Path,
        max_bytes: int = 64 * 1024 * 1024,
        *,
        minio_client=None,
        bucket: str = "cdp-v5-dev-assets",
        artifact_bucket: str | None = None,
        legacy_buckets: tuple[str, ...] = (),
        managed: bool = False,
    ):
        self.root = root.absolute()
        self.max_bytes = max_bytes
        self.minio = minio_client
        self.bucket = bucket
        self.artifact_bucket = (artifact_bucket or bucket).strip()
        self.legacy_buckets = tuple(b.strip() for b in legacy_buckets if b and b.strip())
        self.managed = managed
        self.backend = "minio" if (minio_client is not None or managed) else "local"

    @classmethod
    def from_settings(cls, root: Path, max_bytes: int = 64 * 1024 * 1024):
        """Use managed dynamic MinIO when bootstrapped, else env MinIO or local storage."""
        from app.core.config import get_settings
        from app.db.bootstrap_runtime import bootstrap_store
        from app.services.infrastructure_clients import active_infrastructure
        from minio import Minio

        current = active_infrastructure.get()
        if bootstrap_store().managed or (current is not None and "minio" in current.services):
            return cls(root, max_bytes, managed=True)

        settings = get_settings()
        endpoint = settings.MINIO_ENDPOINT.strip()
        access_key = settings.MINIO_ACCESS_KEY.get_secret_value()
        secret_key = settings.MINIO_SECRET_KEY.get_secret_value()
        if not endpoint or not access_key or not secret_key:
            return cls(root, max_bytes)
        originals_bucket = settings.MINIO_ORIGINALS_BUCKET.strip() or settings.MINIO_BUCKET.strip()
        if not originals_bucket:
            raise DocumentStorageUnavailable("MinIO source bucket is not configured")
        assets_bucket = settings.MINIO_BUCKET.strip()
        legacy = (assets_bucket,) if assets_bucket and assets_bucket != originals_bucket else ()
        client = Minio(
            endpoint,
            access_key=access_key,
            secret_key=secret_key,
            secure=settings.MINIO_SECURE,
        )
        return cls(
            root,
            max_bytes,
            minio_client=client,
            bucket=originals_bucket,
            artifact_bucket=settings.MINIO_ARTIFACTS_BUCKET.strip(),
            legacy_buckets=legacy,
        )

    def _require_minio(self):
        if self.minio is not None:
            return self.minio, self.bucket, self.artifact_bucket, self.legacy_buckets
        from app.schemas.dynamic_configuration import ConfigurationError
        from app.services.infrastructure_clients import active_infrastructure

        current = active_infrastructure.get()
        if current is not None and "minio" in current.services:
            cfg = current.services["minio"][0].settings
            originals = cfg.originals_bucket
            artifacts = cfg.artifacts_bucket or originals
            assets = cfg.assets_bucket
            legacy = (assets,) if assets and assets != originals else ()
            return current.minio(), originals, artifacts, legacy
        if self.managed:
            raise ConfigurationError("INFRASTRUCTURE_MINIO_CONTEXT_REQUIRED")
        raise DocumentStorageUnavailable("MinIO client is not configured")

    def _folder(self, name: str) -> Path:
        folder = self.root / name
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        if folder.resolve() != folder:
            raise DocumentStorageUnavailable("document storage escaped its root")
        return folder

    async def stage(self, filename: str, content: bytes) -> StagedSource:
        clean = Path((filename or "").replace("\\", "/")).name.strip()
        if not clean or len(clean) > 512 or "\x00" in clean:
            raise InvalidDocumentUpload("invalid filename")
        suffix = Path(clean).suffix.lower()
        if suffix not in (".pdf", ".md"):
            raise InvalidDocumentUpload("only PDF and Markdown files are supported")
        if not isinstance(content, bytes) or len(content) > self.max_bytes:
            raise InvalidDocumentUpload("document exceeds the configured limit")
        extension = suffix[1:]
        if extension == "pdf":
            if not content.startswith(b"%PDF-") or b"%%EOF" not in content[-2048:]:
                raise InvalidDocumentUpload("invalid PDF file")
        else:
            try:
                content.decode("utf-8")
            except UnicodeDecodeError:
                raise InvalidDocumentUpload("Markdown must be UTF-8") from None
            if b"\x00" in content:
                raise InvalidDocumentUpload("Markdown contains a null byte")
        digest = sha256(content).digest()
        path = self._folder("staging") / uuid4().hex
        try:
            await to_thread.run_sync(self._write_new, path, content)
        except OSError as exc:
            raise DocumentStorageUnavailable("document staging failed") from exc
        return StagedSource(clean, extension, MIME[extension], len(content), digest, path)

    @staticmethod
    def _write_new(path: Path, content: bytes) -> None:
        with path.open("xb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())

    def publish(self, staged: StagedSource, object_id: UUID, generation: int) -> str:
        key = f"s78/{object_id.hex}.{generation}"
        if self.backend == "minio":
            return self._publish_minio(staged, object_id, generation, key)
        target = self._folder("originals") / f"{object_id.hex}.{generation}"
        try:
            if target.exists():
                raise DocumentStorageUnavailable("immutable source object already exists")
            os.link(staged.staged_path, target)
            if target.read_bytes() != staged.staged_path.read_bytes():
                raise DocumentStorageUnavailable("published source failed verification")
            return key
        except OSError as exc:
            raise DocumentStorageUnavailable("document publication failed") from exc
        finally:
            self.discard_staged(staged)

    async def publish_async(
        self, staged: StagedSource, object_id: UUID, generation: int,
    ) -> str:
        return await to_thread.run_sync(self.publish, staged, object_id, generation)

    def _publish_minio(
        self,
        staged: StagedSource,
        object_id: UUID,
        generation: int,
        key: str,
    ) -> str:
        client, bucket, _, _ = self._require_minio()
        uploaded = False
        try:
            try:
                client.stat_object(bucket, key)
            except S3Error as exc:
                if not _s3_missing(exc):
                    raise
            else:
                raise DocumentStorageUnavailable("immutable source object already exists")
            with staged.staged_path.open("rb") as stream:
                client.put_object(
                    bucket,
                    key,
                    stream,
                    staged.size_bytes,
                    content_type=staged.mime_type,
                    metadata={
                        "sha256": staged.sha256.hex(),
                        "object-id": object_id.hex,
                        "generation": str(generation),
                    },
                )
            uploaded = True
            response = client.get_object(bucket, key)
            digest, total = sha256(), 0
            try:
                for chunk in response.stream(_BLOCK):
                    digest.update(chunk)
                    total += len(chunk)
                    if total > staged.size_bytes:
                        raise DocumentStorageUnavailable(
                            "published source failed verification"
                        )
            finally:
                response.close()
                response.release_conn()
            if total != staged.size_bytes or digest.digest() != staged.sha256:
                raise DocumentStorageUnavailable("published source failed verification")
            return key
        except DocumentStorageUnavailable:
            if uploaded:
                self._remove_minio_quietly(client, bucket, key)
            raise
        except (OSError, S3Error) as exc:
            if uploaded:
                self._remove_minio_quietly(client, bucket, key)
            raise DocumentStorageUnavailable("document publication failed") from exc
        finally:
            self.discard_staged(staged)

    @staticmethod
    def _remove_minio_quietly(client, bucket: str, key: str) -> None:
        try:
            client.remove_object(bucket, key)
        except Exception:
            pass

    @staticmethod
    def _read_buckets_for(
        object_key: str, originals: str, artifacts: str, legacy: tuple[str, ...],
    ) -> tuple[str, ...]:
        if object_key.startswith("s78/"):
            return (originals, *legacy)
        return (artifacts,)

    @staticmethod
    def discard_staged(staged: StagedSource) -> None:
        try:
            staged.staged_path.unlink(missing_ok=True)
        except OSError:
            pass

    def read_bytes(
        self,
        backend: str,
        object_key: str,
        *,
        expected_sha256: bytes | str | None = None,
        expected_size: int | None = None,
    ) -> bytes:
        if backend == "local":
            raw = self.path_for(backend, object_key).read_bytes()
        elif backend == "minio":
            client, originals, artifacts, legacy = self._require_minio()
            if expected_size is not None and expected_size > self.max_bytes:
                raise DocumentStorageUnavailable("source object exceeds configured limit")
            buckets = self._read_buckets_for(object_key, originals, artifacts, legacy)
            raw_bytes = None
            last_error: Exception | None = None
            for idx, bucket in enumerate(buckets):
                try:
                    response = client.get_object(bucket, object_key)
                    buf = bytearray()
                    try:
                        for chunk in response.stream(_BLOCK):
                            buf.extend(chunk)
                            if len(buf) > self.max_bytes or (
                                expected_size is not None and len(buf) > expected_size
                            ):
                                raise DocumentStorageUnavailable(
                                    "source object exceeds expected size"
                                )
                    finally:
                        response.close()
                        response.release_conn()
                    raw_bytes = buf
                    break
                except DocumentStorageUnavailable:
                    raise
                except S3Error as exc:
                    last_error = exc
                    if _s3_missing(exc) and idx + 1 < len(buckets):
                        continue
                    raise DocumentStorageUnavailable("document read failed") from exc
                except OSError as exc:
                    raise DocumentStorageUnavailable("document read failed") from exc
            if raw_bytes is None:
                raise DocumentStorageUnavailable("document read failed") from last_error
            raw = bytes(raw_bytes)
        else:
            raise DocumentStorageUnavailable(f"unsupported object backend: {backend}")
        if expected_size is not None and len(raw) != expected_size:
            raise DocumentStorageUnavailable("source object size mismatch")
        if expected_sha256 is not None:
            expected = (
                bytes.fromhex(expected_sha256)
                if isinstance(expected_sha256, str)
                else bytes(expected_sha256)
            )
            if len(expected) != 32 or sha256(raw).digest() != expected:
                raise DocumentStorageUnavailable("source object checksum mismatch")
        return raw

    async def read_bytes_async(
        self,
        backend: str,
        object_key: str,
        *,
        expected_sha256: bytes | str | None = None,
        expected_size: int | None = None,
    ) -> bytes:
        return await to_thread.run_sync(
            lambda: self.read_bytes(
                backend,
                object_key,
                expected_sha256=expected_sha256,
                expected_size=expected_size,
            )
        )

    def path_for(self, backend: str, object_key: str) -> Path:
        if backend != "local":
            raise DocumentStorageUnavailable(f"unsupported object backend: {backend}")
        if object_key.startswith("s78/"):
            name = object_key.removeprefix("s78/")
            if "/" in name or not name or name in (".", ".."):
                raise DocumentStorageUnavailable("unsafe source object key")
            path = self._folder("originals") / name
        else:
            # S7.3/S7.4 artifact bundles live under LocalOriginals/sealed.
            path = self._folder("sealed") / object_key
        if path.resolve() != path or not path.is_relative_to(self.root):
            raise DocumentStorageUnavailable("object key escaped the storage root")
        return path

    def remove(self, backend: str, object_key: str) -> None:
        if backend == "minio":
            client, originals, artifacts, legacy = self._require_minio()
            for bucket in self._read_buckets_for(object_key, originals, artifacts, legacy):
                try:
                    client.remove_object(bucket, object_key)
                except S3Error as exc:
                    if _s3_missing(exc):
                        continue
                    raise DocumentStorageUnavailable("object deletion failed") from exc
                except OSError as exc:
                    raise DocumentStorageUnavailable("object deletion failed") from exc
            return
        path = self.path_for(backend, object_key)
        try:
            path.unlink()
        except FileNotFoundError:
            return
        except OSError as exc:
            raise DocumentStorageUnavailable("object deletion failed") from exc

    def absent(self, backend: str, object_key: str) -> bool:
        if backend == "minio":
            client, originals, artifacts, legacy = self._require_minio()
            for bucket in self._read_buckets_for(object_key, originals, artifacts, legacy):
                try:
                    client.stat_object(bucket, object_key)
                except S3Error as exc:
                    if _s3_missing(exc):
                        continue
                    raise DocumentStorageUnavailable("object verification failed") from exc
                except OSError as exc:
                    raise DocumentStorageUnavailable("object verification failed") from exc
                return False
            return True
        return not self.path_for(backend, object_key).exists()
