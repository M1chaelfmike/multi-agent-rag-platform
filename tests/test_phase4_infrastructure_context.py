"""Targeted tests for Phase 4 managed infrastructure context wiring."""

from __future__ import annotations

from contextlib import asynccontextmanager
from hashlib import sha256
import io
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

from minio.error import S3Error

from app.api.infrastructure_runtime import dependencies
from app.schemas.dynamic_configuration import ConfigurationError
from app.services.dense_contract import InvalidDense
from app.services.dense_milvus import DATABASE, MilvusDense
from app.services.document_deletion import ExternalCleanupError, MilvusDocumentPurger
from app.services.document_storage import DocumentBlobStore
from app.services.document_update_worker import (
    DocumentUpdateCoordinator,
    DocumentWorkerError,
    ExistingPdfParser,
)
from app.services.infrastructure_clients import active_infrastructure, authorize


class _FakeResponse:
    def __init__(self, data: bytes):
        self._data = data
        self.closed = False

    def stream(self, size: int):
        buf = io.BytesIO(self._data)
        while chunk := buf.read(size):
            yield chunk

    def close(self):
        self.closed = True

    def release_conn(self):
        pass


class _FakeMinio:
    def __init__(self):
        self.objects: dict[tuple[str, str], bytes] = {}

    def _missing(self, bucket: str, key: str):
        return S3Error(
            response=None,
            code="NoSuchKey",
            message="missing",
            resource=f"/{bucket}/{key}",
            request_id="req",
            host_id="host",
        )

    def stat_object(self, bucket: str, key: str):
        if (bucket, key) not in self.objects:
            raise self._missing(bucket, key)
        return SimpleNamespace(size=len(self.objects[(bucket, key)]))

    def put_object(self, bucket: str, key: str, stream, length: int, **_kwargs):
        data = stream.read(length)
        self.objects[(bucket, key)] = data

    def get_object(self, bucket: str, key: str):
        if (bucket, key) not in self.objects:
            raise self._missing(bucket, key)
        return _FakeResponse(self.objects[(bucket, key)])

    def remove_object(self, bucket: str, key: str):
        self.objects.pop((bucket, key), None)


def _fake_operation(minio=None, milvus=None, milvus_db=DATABASE):
    services = {}
    if minio is not None:
        cfg = SimpleNamespace(
            settings=SimpleNamespace(
                originals_bucket="cdp-v5-dev-originals",
                artifacts_bucket="cdp-v5-dev-vectors",
                assets_bucket="cdp-v5-dev-assets",
            )
        )
        services["minio"] = (cfg, SimpleNamespace())
    if milvus is not None:
        cfg = SimpleNamespace(
            settings=SimpleNamespace(
                endpoint="http://milvus-standalone:19530",
                database=milvus_db,
                timeout_seconds=15,
            )
        )
        services["milvus"] = (cfg, SimpleNamespace())
    return SimpleNamespace(
        services=services,
        minio=lambda: minio,
        milvus=lambda: milvus,
    )


class ManagedInfrastructureContextTests(unittest.IsolatedAsyncioTestCase):
    def test_route_dependencies_require_context_only_for_storage_routes(self):
        self.assertEqual(dependencies("POST", "/api/v1/v5/documents"), ("minio",))
        self.assertEqual(dependencies("POST", "/api/v1/v5/documents/abc/replace"), ("minio",))
        self.assertEqual(
            dependencies("GET", "/api/v1/v5/documents/abc/source-versions/sv1/content"),
            ("minio",),
        )
        self.assertEqual(dependencies("POST", "/api/v1/v5/retrieval/search"), ("milvus",))
        # Metadata & task listing remain available without active MinIO/Milvus.
        self.assertEqual(dependencies("GET", "/api/v1/v5/documents"), ())
        self.assertEqual(dependencies("GET", "/api/v1/v5/documents/abc"), ())
        self.assertEqual(dependencies("GET", "/api/v1/v5/tasks/chains"), ())

    async def test_authorize_still_rejects_loopback_even_when_allowlisted(self):
        import asyncio
        import socket

        with (
            patch.dict(
                os.environ,
                {
                    "CDP_INFRASTRUCTURE_TARGETS": "mineru=127.0.0.1:18080",
                    "CDP_INFRASTRUCTURE_NETWORKS": "127.0.0.1/32",
                },
            ),
            patch.object(
                asyncio.get_running_loop(),
                "getaddrinfo",
                AsyncMock(return_value=[(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 18080))]),
            ),
        ):
            with self.assertRaisesRegex(ConfigurationError, "INFRASTRUCTURE_ADDRESS_DENIED"):
                await authorize("mineru", "http://127.0.0.1:18080")

    async def test_blob_store_managed_mode_requires_context_and_uses_originals_bucket(self):
        import tempfile

        fake_minio = _FakeMinio()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch("app.db.bootstrap_runtime.bootstrap_store", return_value=SimpleNamespace(managed=True)):
                store = DocumentBlobStore.from_settings(root)
            self.assertTrue(store.managed)
            self.assertEqual(store.backend, "minio")

            # Outside operation() must fail closed, never fall back to env/local.
            with self.assertRaisesRegex(ConfigurationError, "INFRASTRUCTURE_MINIO_CONTEXT_REQUIRED"):
                store.read_bytes("minio", "s78/missing.1")

            token = active_infrastructure.set(_fake_operation(minio=fake_minio))
            try:
                payload = b"# hello managed minio\n"
                staged = await store.stage("note.md", payload)
                oid = uuid4()
                key = await store.publish_async(staged, oid, 1)
                self.assertIn(("cdp-v5-dev-originals", key), fake_minio.objects)
                self.assertNotIn(("cdp-v5-dev-assets", key), fake_minio.objects)

                read_back = await store.read_bytes_async(
                    "minio", key, expected_sha256=sha256(payload).digest(), expected_size=len(payload),
                )
                self.assertEqual(read_back, payload)

                # Legacy s78 object stored in assets bucket remains readable with SHA256 check.
                legacy_key = f"s78/{uuid4().hex}.1"
                legacy_data = b"%PDF-1.4\nlegacy\n%%EOF\n"
                fake_minio.objects[("cdp-v5-dev-assets", legacy_key)] = legacy_data
                got = await store.read_bytes_async(
                    "minio",
                    legacy_key,
                    expected_sha256=sha256(legacy_data).digest(),
                    expected_size=len(legacy_data),
                )
                self.assertEqual(got, legacy_data)
                self.assertFalse(store.absent("minio", legacy_key))
                store.remove("minio", legacy_key)
                self.assertTrue(store.absent("minio", legacy_key))
            finally:
                active_infrastructure.reset(token)

    def test_milvus_dense_from_operation_uses_injected_client_and_validates_db(self):
        fake_client = MagicMock()
        scoped = _fake_operation(milvus=fake_client, milvus_db=DATABASE)
        adapter = MilvusDense.from_operation(scoped)
        self.assertIs(adapter._client, fake_client)
        self.assertEqual(adapter.database, DATABASE)
        adapter.close()
        fake_client.close.assert_called_once()

        bad_scoped = _fake_operation(milvus=fake_client, milvus_db="default")
        with self.assertRaises(InvalidDense):
            MilvusDense.from_operation(bad_scoped)

    async def test_existing_pdf_parser_enters_mineru_and_minio_operation(self):
        import tempfile

        entered = []
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp) / "tasks"
            udir = Path(tmp) / "uploads"
            md_path = Path(tmp) / "final.md"
            md_path.write_text("# Parsed", encoding="utf-8")
            fake_settings = SimpleNamespace(task_dir=tdir, upload_dir=udir, mineru_dir=Path(tmp) / "mineru")

            async def parse(settings, batch_id, document_id):
                archive = settings.mineru_dir / batch_id / document_id / "result.zip"
                archive.parent.mkdir(parents=True)
                archive.write_bytes(b"fixture archive")
                return {"status": "completed", "final_markdown": str(md_path)}

            @asynccontextmanager
            async def fake_op(services, **_kwargs):
                entered.append(tuple(services))
                yield fake_settings

            with (
                patch("app.services.infrastructure_configuration.operation", side_effect=fake_op),
                patch(
                    "app.services.document_pipeline_service.run_document_pipeline",
                    new=AsyncMock(side_effect=parse),
                ) as run_mock,
            ):
                out = await ExistingPdfParser().parse(b"%PDF-1.4\n%%EOF", "paper.pdf")
            self.assertEqual(out, ("# Parsed", b"fixture archive"))
            self.assertEqual(entered, [("mineru", "minio")])
            self.assertIs(run_mock.await_args.args[0], fake_settings)

    async def test_coordinator_milvus_adapter_opens_and_closes_managed_operation(self):
        fake_client = MagicMock()
        entered = []

        @asynccontextmanager
        async def fake_op(services, **_kwargs):
            entered.append(tuple(services))
            token = active_infrastructure.set(_fake_operation(milvus=fake_client, milvus_db=DATABASE))
            try:
                yield SimpleNamespace()
            finally:
                active_infrastructure.reset(token)

        coord = DocumentUpdateCoordinator(None, None, None, adapter=None)
        with (
            patch("app.db.bootstrap_runtime.bootstrap_store", return_value=SimpleNamespace(managed=True)),
            patch("app.services.infrastructure_configuration.operation", side_effect=fake_op),
        ):
            async with coord._milvus_adapter() as adapter:
                self.assertIs(adapter._client, fake_client)
        self.assertEqual(entered, [("milvus",)])
        fake_client.close.assert_called_once()

        with patch("app.db.bootstrap_runtime.bootstrap_store", return_value=SimpleNamespace(managed=False)):
            with self.assertRaises(DocumentWorkerError):
                async with coord._milvus_adapter():
                    pass

    def test_milvus_purger_requires_context_and_checks_db_in_managed_mode(self):
        purger = MilvusDocumentPurger()
        key = f"cdp-dense/1/{DATABASE}/g1/d1_{'a' * 64}"
        with patch("app.db.bootstrap_runtime.bootstrap_store", return_value=SimpleNamespace(managed=True)):
            with self.assertRaisesRegex(ExternalCleanupError, "INFRASTRUCTURE_MILVUS_CONTEXT_REQUIRED"):
                purger.purge(key, uuid4(), may_drop=False)

        wrong_db = _fake_operation(milvus=MagicMock(), milvus_db="other_db")
        token = active_infrastructure.set(wrong_db)
        try:
            with patch("app.db.bootstrap_runtime.bootstrap_store", return_value=SimpleNamespace(managed=True)):
                with self.assertRaisesRegex(ExternalCleanupError, "database mismatch"):
                    purger.purge(key, uuid4(), may_drop=False)
        finally:
            active_infrastructure.reset(token)


if __name__ == "__main__":
    unittest.main()
