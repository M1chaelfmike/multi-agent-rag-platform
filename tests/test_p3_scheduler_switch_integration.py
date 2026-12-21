"""P3-02c opt-in PostgreSQL integration; isolated outer rollback, no GPU/MinIO."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import os
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from fastapi import HTTPException
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from app.db.settings import DatabaseSettings
from app.models.business import BatchDocument, Document, DocumentArtifact, ProcessingRun, SourceFile, UploadBatch
from app.services.live_artifact_publication import UNPINNED_PREFIX, stable_live_run_id
from app.services.p3_durable_queue import PIPELINE_VERSION, enqueue_registered_live_batch
from app.services import p3_execution_switch as switch


@unittest.skipUnless(os.getenv('P3_RUN_DB_INTEGRATION') == '1', 'Set P3_RUN_DB_INTEGRATION=1')
class P3SwitchDB(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.engine = create_async_engine(DatabaseSettings().build_url(), pool_pre_ping=True)
        self.addAsyncCleanup(self.engine.dispose)
        self.conn = await self.engine.connect()
        self.addAsyncCleanup(self.conn.close)
        self.outer = await self.conn.begin()
        self.addAsyncCleanup(self._rollback_outer)
        self.s = AsyncSession(bind=self.conn, join_transaction_mode='create_savepoint', expire_on_commit=False)
        self.addAsyncCleanup(self.s.close)
        self.bid, self.doc_id, self.source_id, self.local1, self.local2 = (uuid4() for _ in range(5))
        self.s.add(SourceFile(id=self.source_id, sha256=uuid4().hex+uuid4().hex,
                              size_bytes=42, storage_status='pending'))
        await self.s.flush()
        self.s.add(Document(id=self.doc_id, source_file_id=self.source_id))
        await self.s.flush()
        self.s.add(UploadBatch(id=self.bid, status='local_registered', total_documents=2))
        await self.s.flush()
        self.s.add_all([
            BatchDocument(id=self.local1, batch_id=self.bid, document_id=self.doc_id,
                          original_filename='one.pdf', position=0, status='local_registered'),
            BatchDocument(id=self.local2, batch_id=self.bid, document_id=self.doc_id,
                          original_filename='two.pdf', position=1, status='local_registered')])
        await self.s.flush()
        self.rid1 = stable_live_run_id(self.bid, self.local1)
        self.rid2 = stable_live_run_id(self.bid, self.local2)
        await self.s.commit()

    async def _rollback_outer(self):
        if self.outer.is_active:
            await self.outer.rollback()

    async def test_p3_batch_state_tracks_two_upload_occurrences(self):
        summary = await enqueue_registered_live_batch(self.s, batch_id=self.bid)
        self.assertEqual(summary.created, 2)
        await self.s.commit()
        data = await switch._read_p3_batch(self.s, self.bid)
        self.assertEqual(data['status'],'queued')
        self.assertEqual([x['document_id'] for x in data['documents']], [self.local1.hex,self.local2.hex])
        one = await self.s.get(ProcessingRun,self.rid1)
        two = await self.s.get(ProcessingRun,self.rid2)
        one.status='running'
        await self.s.flush()
        self.assertEqual((await switch._read_p3_batch(self.s,self.bid))['status'],'running')
        one.status='completed';one.quality_status='needs_review'
        two.status='failed'
        await self.s.flush()
        data=await switch._read_p3_batch(self.s,self.bid)
        self.assertEqual((data['status'],data['completed_documents'],data['failed_documents'],
                          data['needs_review_documents']),('partial_failed',1,1,1))
        batch=await self.s.get(UploadBatch,self.bid)
        await self.s.refresh(batch)
        self.assertEqual(batch.status, 'local_registered')  # P2 resolver still works.

    async def test_legacy_completed_only_never_adopted(self):
        self.s.add(ProcessingRun(id=self.rid1,document_id=self.doc_id,
                                 pipeline_version='live-processor-0.1', status='completed',
                                 processing_fingerprint=UNPINNED_PREFIX+self.local1.hex,
                                 reuse_eligible=False))
        await self.s.flush()
        self.assertIsNone(await switch._read_p3_batch(self.s,self.bid))

    async def test_result_gate_requires_verified_artifact(self):
        await enqueue_registered_live_batch(self.s,batch_id=self.bid)
        run=await self.s.get(ProcessingRun,self.rid1)
        run.status='completed'
        await self.s.flush()
        class Proxy:
            def __init__(self,conn): self.conn=conn
            def session_factory(self):
                return AsyncSession(bind=self.conn,join_transaction_mode='create_savepoint',expire_on_commit=False)
        doc_state={'status':'completed','run_id':str(self.rid1)}
        with patch.object(switch,'get_durable_document_status',new_callable=AsyncMock,return_value=doc_state), \
             patch.object(switch,'get_database_manager',return_value=Proxy(self.conn)):
            with self.assertRaises(HTTPException) as err:
                await switch.require_durable_result_ready(self.bid.hex,self.local1.hex)
            self.assertEqual(err.exception.status_code,409)
            self.s.add(DocumentArtifact(id=uuid4(),document_id=self.doc_id,
                processing_run_id=self.rid1, artifact_type='final_markdown',
                bucket='cdp-artifacts',object_key=f'tests/{self.rid1}/final.md',
                sha256=hashlib.sha256(b'test').hexdigest(),size_bytes=4,
                status='available',verified_at=datetime.now(timezone.utc)))
            await self.s.flush()
            await switch.require_durable_result_ready(self.bid.hex,self.local1.hex)

if __name__ == '__main__': unittest.main()
