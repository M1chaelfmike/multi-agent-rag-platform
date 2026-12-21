"""Opt-in PostgreSQL test: rolled back at end; real unique constraints exercised."""
import os
import unittest
from uuid import uuid4

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from app.db.session import DatabaseManager
from app.db.settings import DatabaseSettings
from app.models.business import BatchDocument, Document, SourceFile, UploadBatch
from app.services.legacy_batch_service import LegacyBatch, LegacyUpload, import_legacy_batch
import hashlib


@unittest.skipUnless(os.getenv('P1_RUN_DB_INTEGRATION') == '1', 'Set P1_RUN_DB_INTEGRATION=1')
class LegacyBatchIntegration(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.manager = DatabaseManager(DatabaseSettings())
        await self.manager.probe()
        self.conn = await self.manager.engine.connect()
        self.outer = await self.conn.begin()

    async def asyncTearDown(self):
        try:
            if self.outer.is_active:
                await self.outer.rollback()
        finally:
            await self.conn.close()
            await self.manager.dispose()

    async def import_one(self, batch):
        async with AsyncSession(bind=self.conn, expire_on_commit=False,
                                autoflush=False, join_transaction_mode='create_savepoint') as s:
            return await import_legacy_batch(s, batch)

    async def test_duplicate_uploads_idempotent_and_batch_provenance(self):
        h = hashlib.sha256(b'%PDF-1.5\nLegacy test').hexdigest()
        b1, b2, d1, d2 = uuid4(), uuid4(), uuid4(), uuid4()
        first = LegacyBatch(b1, (LegacyUpload(d1, 'original.pdf', 0, h, 20),))
        second = LegacyBatch(b2, (LegacyUpload(d2, 'reuploaded.pdf', 0, h, 20),))
        self.assertEqual({'batches':1, 'source_files':1, 'documents':1, 'upload_occurrences':1},
                         await self.import_one(first))
        self.assertEqual({'batches':0, 'source_files':0, 'documents':0, 'upload_occurrences':0},
                         await self.import_one(first))
        self.assertEqual({'batches':1, 'source_files':0, 'documents':0, 'upload_occurrences':1},
                         await self.import_one(second))
        async with AsyncSession(bind=self.conn, join_transaction_mode='create_savepoint') as s:
            self.assertEqual(2, (await s.scalar(select(func.count()).select_from(BatchDocument)
                      .where(BatchDocument.batch_id.in_([b1,b2])))))
            rows = (await s.execute(select(BatchDocument).where(BatchDocument.batch_id.in_([b1,b2])))).scalars().all()
            self.assertEqual(1, len({row.document_id for row in rows}))
            sources = (await s.execute(select(SourceFile).where(SourceFile.sha256 == h))).scalars().all()
            self.assertEqual(1,len(sources))
            self.assertEqual('pending', sources[0].storage_status)
            self.assertEqual('legacy_registered', (await s.get(UploadBatch,b1)).status)

    async def test_conflicting_position_fails_without_changes(self):
        h=hashlib.sha256(b'%PDF-1.5\nA').hexdigest()
        batch=uuid4()
        original=LegacyBatch(batch,(LegacyUpload(uuid4(),'a.pdf',0,h,11),))
        await self.import_one(original)
        contradictory=LegacyBatch(batch,(LegacyUpload(uuid4(),'b.pdf',0,h,11),))
        with self.assertRaises(ValueError):
            await self.import_one(contradictory)
