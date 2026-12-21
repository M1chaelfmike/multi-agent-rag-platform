"""Opt-in SQL-only integration; never touches MinIO or MinerU.

P1_RUN_DB_INTEGRATION=1 is required. All writes take place inside an outer
transaction that is rolled back, even if tests raise.
"""
import os
from datetime import datetime, timezone
import unittest
from uuid import uuid4

from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import DatabaseManager
from app.db.settings import DatabaseSettings
from app.models.business import SourceFile, Document, ProcessingRun, DocumentArtifact
from app.services.processing_fingerprint import ProcessingFingerprint
from app.services.processing_reuse_service import (
    REQUIRED_REUSE_ARTIFACT_TYPES, decide_processing_reuse, reserve_processing_run,
)


async def seed_source_and_document(session, source: SourceFile, doc: Document) -> None:
    """Persist FK parent before child; ORM has no relationship to order inserts."""
    session.add(source)
    await session.flush()  # source_files must exist before documents references it
    session.add(doc)
    await session.flush()


@unittest.skipUnless(os.getenv('P1_RUN_DB_INTEGRATION') == '1',
                     'Set P1_RUN_DB_INTEGRATION=1')
class ProcessingReuseIntegration(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.manager = None
        self.conn = None
        self.outer = None
        try:
            self.manager = DatabaseManager(DatabaseSettings())
            await self.manager.probe()
            self.conn = await self.manager.engine.connect()
            self.outer = await self.conn.begin()
            self.source = SourceFile(
                id=uuid4(), sha256=uuid4().hex * 2, size_bytes=512,
                mime_type='application/pdf', storage_status='pending',
            )
            self.doc = Document(
                id=uuid4(), source_file_id=self.source.id, authors=[],
                document_type='paper', metadata_json={},
            )
            self.fp = ProcessingFingerprint('a' * 64, True, (), {'schema_version': 'test'})
            async with self.session() as session:
                await seed_source_and_document(session, self.source, self.doc)
                await session.commit()  # release SAVEPOINT; outer txn still uncommitted
        except BaseException:
            # unittest does not run asyncTearDown when asyncSetUp fails.
            # Explicitly return connection to the pool even in that case.
            await self._cleanup_database()
            raise

    async def _cleanup_database(self):
        try:
            if self.outer is not None and self.outer.is_active:
                await self.outer.rollback()
        finally:
            try:
                if self.conn is not None:
                    await self.conn.close()
            finally:
                if self.manager is not None:
                    await self.manager.dispose()

    async def asyncTearDown(self):
        await self._cleanup_database()

    def session(self):
        return AsyncSession(bind=self.conn,expire_on_commit=False,
                            join_transaction_mode='create_savepoint')

    async def test_fail_closed_and_artifact_validation(self):
        async with self.session() as s:
            x=await decide_processing_reuse(s,document_id=self.doc.id,fingerprint=self.fp)
            self.assertEqual('NEEDS_PROCESSING',x.status)
            run=ProcessingRun(id=uuid4(), document_id=self.doc.id,
                processing_fingerprint=self.fp.value,pipeline_version='v1',
                status='completed', quality_status='needs_review', reuse_eligible=True,
                finished_at=datetime.now(timezone.utc))
            s.add(run)
            await s.commit()
        async with self.session() as s:
            x=await decide_processing_reuse(s,document_id=self.doc.id,fingerprint=self.fp)
            self.assertEqual('AWAITING_STORAGE',x.status)

            source=await s.get(SourceFile,self.source.id)
            source.storage_status='available'
            source.bucket='p1-test-only'
            source.object_key='p1-test-only.pdf'
            await s.commit()
        async with self.session() as s:
            x=await decide_processing_reuse(s,document_id=self.doc.id,fingerprint=self.fp)
            self.assertEqual('AWAITING_ARTIFACTS',x.status)
            for kind in REQUIRED_REUSE_ARTIFACT_TYPES:
                s.add(DocumentArtifact(
                    id=uuid4(), document_id=self.doc.id, processing_run_id=run.id,
                    artifact_type=kind,bucket='p1-test-only',object_key=f'test/{kind}/{uuid4()}',
                    sha256='b'*64,size_bytes=123, content_type='application/octet-stream',
                    status='available', verified_at=datetime.now(timezone.utc),
                ))
            await s.commit()
        async with self.session() as s:
            x=await decide_processing_reuse(s,document_id=self.doc.id,fingerprint=self.fp)
            self.assertEqual('REVIEW_REQUIRED',x.status)
            x=await decide_processing_reuse(s,document_id=self.doc.id,
                                            fingerprint=self.fp,allow_needs_review=True)
            self.assertEqual('REUSABLE',x.status)
            self.assertEqual(run.id,x.run_id)

    async def test_active_run_is_unique(self):
        async with self.session() as s:
            first,created1=await reserve_processing_run(
                s,document_id=self.doc.id,fingerprint=self.fp,pipeline_version='v1')
            self.assertTrue(created1)
            await s.commit()
        async with self.session() as s:
            second,created2=await reserve_processing_run(
                s,document_id=self.doc.id,fingerprint=self.fp,pipeline_version='v1')
            self.assertFalse(created2)
            self.assertEqual(first,second)
            x=await decide_processing_reuse(s,document_id=self.doc.id,fingerprint=self.fp)
            self.assertEqual('ALREADY_ACTIVE',x.status)

if __name__=='__main__':
    unittest.main()
