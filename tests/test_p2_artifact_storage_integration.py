"""Opt-in PostgreSQL tests: all writes under a rolled-back outer transaction.

No real MinIO access; full blob upload verification is covered by offline FakeRemote.
"""
import hashlib
import os
import unittest
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import DatabaseManager
from app.db.settings import DatabaseSettings
from app.models.business import SourceFile, Document, UploadBatch, BatchDocument, DocumentArtifact, ProcessingRun
from app.services.legacy_artifact_storage import (
    ArtifactSpec, CompletedInstance, register_verified_artifacts, resolve_canonical_document,
    stable_run_id,
)


@unittest.skipUnless(os.getenv('P1_RUN_DB_INTEGRATION') == '1','Set P1_RUN_DB_INTEGRATION=1')
class ArtifactDbTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.manager = DatabaseManager(DatabaseSettings())
        self.conn = None
        self.outer = None
        try:
            await self.manager.probe()
            self.conn = await self.manager.engine.connect()
            self.outer = await self.conn.begin()
            self.bid = uuid4()
            self.oldid = uuid4()
            self.docid = uuid4()
            self.sha = hashlib.sha256(uuid4().bytes).hexdigest()
            self.runid = stable_run_id(self.bid,self.oldid)
            async with self.session() as s:
                s.add(SourceFile(id=self.docid,sha256=self.sha,size_bytes=123,storage_status='available',
                                 bucket='cdp-originals',object_key='sources/test.pdf'))
                await s.flush()
                self.canonical_id=uuid4()
                s.add(Document(id=self.canonical_id,source_file_id=self.docid))
                await s.flush()
                s.add(UploadBatch(id=self.bid,total_documents=1,status='legacy_registered'))
                await s.flush()
                s.add(BatchDocument(id=uuid4(),batch_id=self.bid,document_id=self.canonical_id,
                                    position=0,original_filename='sample.pdf',status='legacy_registered'))
                await s.commit()
        except BaseException:
            if self.outer is not None and self.outer.is_active: await self.outer.rollback()
            if self.conn is not None: await self.conn.close()
            await self.manager.dispose()
            raise

    async def asyncTearDown(self):
        try:
            if self.outer is not None and self.outer.is_active: await self.outer.rollback()
        finally:
            if self.conn is not None: await self.conn.close()
            await self.manager.dispose()

    def session(self):
        return AsyncSession(bind=self.conn,expire_on_commit=False,join_transaction_mode='create_savepoint')

    def instance(self):
        return CompletedInstance(self.bid,self.oldid,0,self.sha,self.runid,'2.0','needs_review',(),())

    def spec(self, sha=None):
        return ArtifactSpec('final_markdown','outputs/final.md',None,sha or hashlib.sha256(b'ok').hexdigest(),
                            2,'cdp-artifacts',f'tests/{self.runid}/final.md','text/markdown')

    async def test_idempotent_rows_and_no_reuse(self):
        inst=self.instance()
        async with self.session() as s:
            self.assertEqual(self.canonical_id,await resolve_canonical_document(s,inst))
        async with self.session() as s:
            async with s.begin():
                self.assertEqual(1,await register_verified_artifacts(s,instance=inst,document_id=self.canonical_id,
                                                                      all_specs=(self.spec(),)))
        async with self.session() as s:
            async with s.begin():
                self.assertEqual(0,await register_verified_artifacts(s,instance=inst,document_id=self.canonical_id,
                                                                      all_specs=(self.spec(),)))
        async with self.session() as s:
            run=await s.get(ProcessingRun,self.runid)
            self.assertFalse(run.reuse_eligible)
            rows=(await s.execute(select(DocumentArtifact).where(DocumentArtifact.processing_run_id==self.runid))).scalars().all()
            self.assertEqual(1,len(rows))

    async def test_conflicting_remote_artifact_metadata_fails_closed(self):
        inst=self.instance()
        async with self.session() as s:
            async with s.begin():
                await register_verified_artifacts(s,instance=inst,document_id=self.canonical_id,all_specs=(self.spec(),))
        with self.assertRaisesRegex(ValueError,'ARTIFACT_REGISTRATION_CONFLICT'):
            async with self.session() as s:
                async with s.begin():
                    await register_verified_artifacts(s,instance=inst,document_id=self.canonical_id,
                                                      all_specs=(self.spec(hashlib.sha256(b'evil').hexdigest()),))

if __name__=='__main__':unittest.main()
