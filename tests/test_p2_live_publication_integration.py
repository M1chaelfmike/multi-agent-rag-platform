"""Opt-in P2-03 tests against document_rag; use mocked MinIO, rollback DB.

Set P1_RUN_DB_INTEGRATION=1. No real MinerU or MinIO calls.
"""
import hashlib
import os
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4
import tempfile
import unittest
from unittest.mock import patch

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import DatabaseManager
from app.db.settings import DatabaseSettings
from app.models.business import SourceFile, Document, UploadBatch, BatchDocument, ProcessingRun, DocumentArtifact
from app.services.live_artifact_publication import (
    publish_completed_document, register_live_artifacts, resolve_live_document,
    stable_live_run_id, to_live_specs,
)
from app.services.legacy_artifact_storage import ArtifactSpec, CompletedInstance
from app.services.original_pdf_storage import content_key


class FakeRemote:
    def __init__(self):
        self.buckets = {'cdp-originals', 'cdp-artifacts', 'complex-document-assets'}
        self.objects = {}
        self.put_count = 0

    def bucket_exists(self, bucket): return bucket in self.buckets
    def stat_object(self, bucket, key):
        if (bucket, key) not in self.objects: raise KeyError(key)
    def put_object(self, bucket, key, data, length, content_type=None, metadata=None):
        raw = data.read()
        if len(raw) != length: raise ValueError('bad size')
        self.objects[bucket, key] = raw
        self.put_count += 1
    def get_object(self, bucket, key):
        raw = self.objects[bucket, key]
        class Response:
            def stream(self, block_size):
                for start in range(0, len(raw), block_size): yield raw[start:start+block_size]
            def close(self): pass
            def release_conn(self): pass
        return Response()


@unittest.skipUnless(os.getenv('P1_RUN_DB_INTEGRATION') == '1', 'Set P1_RUN_DB_INTEGRATION=1')
class LiveArtifactDbIntegration(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.db = DatabaseManager(DatabaseSettings())
        self.conn = None
        self.outer = None
        try:
            await self.db.probe()
            self.conn = await self.db.engine.connect()
            self.outer = await self.conn.begin()
            self.bid, self.local_id, self.docid, self.sourceid = (uuid4() for _ in range(4))
            self.sha = hashlib.sha256(uuid4().bytes).hexdigest()
            async with self.session() as session:
                session.add(SourceFile(id=self.sourceid, sha256=self.sha, size_bytes=41,
                                       storage_status='pending'))
                await session.flush()
                session.add(Document(id=self.docid, source_file_id=self.sourceid))
                await session.flush()
                session.add(UploadBatch(id=self.bid, status='local_registered', total_documents=1))
                await session.flush()
                session.add(BatchDocument(id=self.local_id, batch_id=self.bid,
                                          document_id=self.docid, original_filename='a.pdf',
                                          position=0, status='local_registered'))
                await session.commit()
        except BaseException:
            if self.outer and self.outer.is_active: await self.outer.rollback()
            if self.conn: await self.conn.close()
            await self.db.dispose()
            raise

    async def asyncTearDown(self):
        try:
            if self.outer and self.outer.is_active: await self.outer.rollback()
        finally:
            if self.conn: await self.conn.close()
            await self.db.dispose()

    def session(self):
        return AsyncSession(bind=self.conn, expire_on_commit=False,
                            join_transaction_mode='create_savepoint')

    def instance(self):
        return CompletedInstance(self.bid, self.local_id, 0, self.sha,
                                 stable_live_run_id(self.bid,self.local_id),
                                 '2.0','needs_review', (), ())

    def specs(self, sha=None):
        return (ArtifactSpec('final_markdown','outputs/final.md',None,
                             sha or hashlib.sha256(b'md').hexdigest(), 2,
                             'cdp-artifacts',f'live-instances/{self.local_id.hex}/runs/{self.instance().run_id}/file.md',
                             'text/markdown'),)

    async def test_idempotency_and_guarded_document(self):
        instance = self.instance()
        async with self.session() as session:
            doc, source, sha = await resolve_live_document(session, instance)
            self.assertEqual((doc,source,sha),(self.docid,self.sourceid,self.sha))
        async with self.session() as session:
            async with session.begin():
                self.assertEqual(1, await register_live_artifacts(session, instance=instance,
                                                                 document_id=self.docid, specs=self.specs()))
        async with self.session() as session:
            async with session.begin():
                self.assertEqual(0, await register_live_artifacts(session, instance=instance,
                                                                 document_id=self.docid, specs=self.specs()))
        async with self.session() as session:
            run = await session.get(ProcessingRun, instance.run_id)
            self.assertFalse(run.reuse_eligible)
            self.assertEqual('completed',run.status)
            row = (await session.execute(select(DocumentArtifact).where(
                DocumentArtifact.processing_run_id==instance.run_id))).scalar_one()
            self.assertEqual('available',row.status)

    async def test_conflict_rolls_back_artifact_transaction(self):
        instance = self.instance()
        async with self.session() as session:
            async with session.begin():
                await register_live_artifacts(session, instance=instance,
                                              document_id=self.docid, specs=self.specs())
        with self.assertRaisesRegex(ValueError, 'LIVE_ARTIFACT_CONFLICT'):
            async with self.session() as session:
                async with session.begin():
                    await register_live_artifacts(session, instance=instance,
                                                  document_id=self.docid,
                                                  specs=self.specs(hashlib.sha256(b'altered').hexdigest()))


    async def test_complete_publication_with_mock_minio_and_repeat(self):
        # Full P2 publication path: local artifacts -> fake MinIO -> real DB.
        # Entire DB transaction remains inside the rolled-back outer transaction.
        from tests.test_p2_artifact_storage import fixture
        from app.services.legacy_artifact_storage import scan_completed_artifacts
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            batch_hex, upload_hex = fixture(root)
            pdf = root / 'data' / 'uploads' / batch_hex / (upload_hex + '.pdf')
            raw = pdf.read_bytes()
            sha = hashlib.sha256(raw).hexdigest()
            from uuid import UUID
            upload_id, batch_id = UUID(hex=upload_hex), UUID(hex=batch_hex)
            source_id, document_id = uuid4(), uuid4()
            async with self.session() as session:
                session.add(SourceFile(id=source_id, sha256=sha, size_bytes=len(raw),
                                       storage_status='pending'))
                await session.flush()
                session.add(Document(id=document_id, source_file_id=source_id))
                await session.flush()
                session.add(UploadBatch(id=batch_id, status='local_registered', total_documents=1))
                await session.flush()
                session.add(BatchDocument(id=upload_id, batch_id=batch_id, document_id=document_id,
                                          original_filename='example.pdf', position=0,
                                          status='local_registered'))
                await session.commit()
            remote = FakeRemote()
            key = f'documents/{batch_hex}/{upload_hex}/images/a.jpg'
            remote.objects[('complex-document-assets',key)] = b'foo'
            settings = SimpleNamespace(upload_dir=root/'data'/'uploads',
                                       MINIO_BUCKET='complex-document-assets')
            class ManagerProxy:
                async def probe(inner): return {'database':'document_rag','role':'cdp_app'}
                def session_factory(inner): return self.session()
            proxy=ManagerProxy()
            with patch('app.services.legacy_artifact_storage.is_missing_object',
                       side_effect=lambda exc: isinstance(exc, KeyError)), \
                 patch('app.services.original_pdf_storage.is_missing_object',
                       side_effect=lambda exc: isinstance(exc, KeyError)):
                first = await publish_completed_document(
                    settings=settings, batch_id=batch_hex, document_id=upload_hex,
                    root=root, manager=proxy, client=remote)
                self.assertFalse(first['reuse_eligible'])
                self.assertGreater(first['remote_uploaded'],0)
                before = remote.put_count
                second = await publish_completed_document(
                    settings=settings, batch_id=batch_hex, document_id=upload_hex,
                    root=root, manager=proxy, client=remote)
            self.assertEqual(second['db_rows_added'],0)
            self.assertEqual(remote.put_count, before)
            async with self.session() as session:
                source = await session.get(SourceFile, source_id)
                self.assertEqual(source.storage_status, 'available')
                self.assertEqual(source.object_key, content_key(sha))
                live_run = await session.get(ProcessingRun, stable_live_run_id(batch_id,upload_id))
                self.assertFalse(live_run.reuse_eligible)
                rows = (await session.execute(select(DocumentArtifact).where(
                    DocumentArtifact.processing_run_id == live_run.id))).scalars().all()
                self.assertEqual(len(rows), first['local_files']+first['referenced_images']+1)
                self.assertTrue(all(r.status=='available' for r in rows))


if __name__=='__main__': unittest.main()
