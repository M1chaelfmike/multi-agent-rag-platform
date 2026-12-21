"""Opt-in P1-05b PostgreSQL tests with always-rolled-back outer transaction.

Run with P1_RUN_DB_INTEGRATION=1. No MinerU/MinIO calls are made.
"""
import hashlib
import os
import unittest
from uuid import uuid4

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import DatabaseManager
from app.db.settings import DatabaseSettings
from app.models.business import BatchDocument, Document, SourceFile, UploadBatch
from app.services.legacy_batch_service import LegacyBatch, LegacyUpload
from app.services.live_upload_registration import register_live_batch


@unittest.skipUnless(os.environ.get('P1_RUN_DB_INTEGRATION') == '1',
                     'Set P1_RUN_DB_INTEGRATION=1')
class LiveUploadDBIntegration(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.manager = DatabaseManager(DatabaseSettings())
        await self.manager.probe()
        self.connection = await self.manager.engine.connect()
        self.transaction = await self.connection.begin()

    async def asyncTearDown(self):
        try:
            if self.transaction.is_active:
                await self.transaction.rollback()
        finally:
            await self.connection.close()
            await self.manager.dispose()

    async def do_register(self, batch):
        async with AsyncSession(bind=self.connection, expire_on_commit=False,
                                join_transaction_mode='create_savepoint') as session:
            return await register_live_batch(session,batch)

    async def test_dedup_idempotent_new_uploads(self):
        payload=b'%PDF-1.4\nP1-05b unique test '+uuid4().bytes
        h=hashlib.sha256(payload).hexdigest()
        a,b=uuid4(),uuid4()
        d1,d2=uuid4(),uuid4()
        first=LegacyBatch(a,(LegacyUpload(d1,'paper.pdf',0,h,len(payload)),))
        second=LegacyBatch(b,(LegacyUpload(d2,'paper.pdf',0,h,len(payload)),))
        self.assertEqual({'batches':1,'source_files':1,'documents':1,'upload_occurrences':1},
                         await self.do_register(first))
        self.assertEqual({'batches':0,'source_files':0,'documents':0,'upload_occurrences':0},
                         await self.do_register(first))
        self.assertEqual({'batches':1,'source_files':0,'documents':0,'upload_occurrences':1},
                         await self.do_register(second))
        async with AsyncSession(bind=self.connection, join_transaction_mode='create_savepoint') as s:
            occurrence=(await s.execute(select(BatchDocument).where(BatchDocument.batch_id.in_([a,b])))).scalars().all()
            self.assertEqual(2,len(occurrence))
            self.assertEqual(1,len({x.document_id for x in occurrence}))
            self.assertEqual('local_registered',(await s.get(UploadBatch,a)).status)
            self.assertEqual('pending',(await s.execute(select(SourceFile).where(SourceFile.sha256==h))).scalar_one().storage_status)

    async def test_conflict_does_not_insert_partial_rows(self):
        payload=b'%PDF-1.7\nP1-05b conflicting test '+uuid4().bytes
        h=hashlib.sha256(payload).hexdigest()
        batch_id=uuid4()
        first=LegacyBatch(batch_id,(LegacyUpload(uuid4(),'a.pdf',0,h,len(payload)),))
        await self.do_register(first)
        second=LegacyBatch(batch_id,(LegacyUpload(uuid4(),'b.pdf',0,h,len(payload)),))
        with self.assertRaises(ValueError):
            await self.do_register(second)
        async with AsyncSession(bind=self.connection,join_transaction_mode='create_savepoint') as s:
            self.assertEqual(1,(await s.scalar(select(func.count()).select_from(BatchDocument)
                                              .where(BatchDocument.batch_id==batch_id))))
