"""Opt-in PostgreSQL tests. Outer connection transaction always rolled back."""
from __future__ import annotations
import os
import unittest
from uuid import uuid4, UUID
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from app.db.settings import DatabaseSettings
from app.models.business import BatchDocument, Document, ProcessingRun, SourceFile, UploadBatch
from app.services.p3_durable_queue import enqueue_registered_live_batch, PIPELINE_VERSION
from app.services.processing_job_lease import claim_next_run
from app.services.live_artifact_publication import stable_live_run_id, UNPINNED_PREFIX


@unittest.skipUnless(os.getenv('P3_RUN_DB_INTEGRATION') == '1', 'Set P3_RUN_DB_INTEGRATION=1')
class P3QueueDB(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.engine = create_async_engine(DatabaseSettings().build_url(), pool_pre_ping=True)
        self.addAsyncCleanup(self.engine.dispose)
        self.conn = await self.engine.connect()
        self.addAsyncCleanup(self.conn.close)
        self.outer = await self.conn.begin()
        self.addAsyncCleanup(self._rollback_outer)
        self.s = AsyncSession(bind=self.conn, join_transaction_mode='create_savepoint', expire_on_commit=False)
        self.addAsyncCleanup(self.s.close)
        self.source = SourceFile(id=uuid4(), sha256=uuid4().hex+uuid4().hex, size_bytes=100)
        self.s.add(self.source)
        await self.s.flush()
        self.doc = Document(id=uuid4(), source_file_id=self.source.id)
        self.s.add(self.doc)
        await self.s.flush()
        self.batch = UploadBatch(id=uuid4(), status='local_registered', total_documents=2)
        self.s.add(self.batch)
        await self.s.flush()
        self.occ1 = BatchDocument(id=uuid4(), batch_id=self.batch.id, document_id=self.doc.id, original_filename='a.pdf', position=0, status='local_registered')
        self.occ2 = BatchDocument(id=uuid4(), batch_id=self.batch.id, document_id=self.doc.id, original_filename='same.pdf', position=1, status='local_registered')
        self.s.add_all([self.occ1, self.occ2])
        await self.s.commit()

    async def _rollback_outer(self):
        if self.outer.is_active:
            await self.outer.rollback()

    async def test_distinct_runs_for_duplicate_pdf_and_idempotent(self):
        out = await enqueue_registered_live_batch(self.s, batch_id=self.batch.id)
        await self.s.commit()
        self.assertEqual((out.created, out.already_queued_or_running, out.already_completed), (2,0,0))
        self.assertEqual(len(set(out.run_ids)), 2)
        expected = {stable_live_run_id(self.batch.id, self.occ1.id), stable_live_run_id(self.batch.id, self.occ2.id)}
        self.assertEqual(set(out.run_ids), expected)
        for i, occ in zip(out.run_ids, (self.occ1, self.occ2)):
            row = await self.s.get(ProcessingRun, i)
            self.assertEqual(row.processing_fingerprint, UNPINNED_PREFIX+occ.id.hex)
            self.assertFalse(row.reuse_eligible)
            self.assertEqual(row.pipeline_version, PIPELINE_VERSION)
        again = await enqueue_registered_live_batch(self.s, batch_id=self.batch.id)
        self.assertEqual((again.created, again.already_queued_or_running), (0,2))
        await self.s.commit()
        claimed_a = await claim_next_run(self.s, worker_id='p3-02a-test')
        self.assertIsNotNone(claimed_a)
        await self.s.commit()
        claimed_b = await claim_next_run(self.s, worker_id='p3-02a-test')
        self.assertIsNotNone(claimed_b)
        self.assertNotEqual(claimed_a.run_id, claimed_b.run_id)

    async def test_legacy_status_never_queued(self):
        self.batch.status = 'legacy_registered'
        await self.s.flush()
        with self.assertRaisesRegex(ValueError, 'LIVE_REGISTERED'):
            await enqueue_registered_live_batch(self.s, batch_id=self.batch.id)
        await self.s.rollback()

    async def test_bad_positions_fail_no_new_runs(self):
        # Cache scalar identifiers *before* rollback: SQLAlchemy may expire ORM
        # attributes when the savepoint is rolled back. Reading expired fields
        # outside an awaited async load raises MissingGreenlet.
        expected_run_ids = (
            stable_live_run_id(self.batch.id, self.occ1.id),
            stable_live_run_id(self.batch.id, self.occ2.id),
        )
        self.occ2.position = 6
        await self.s.flush()
        with self.assertRaisesRegex(ValueError, 'INVALID_UPLOAD_POSITIONS'):
            await enqueue_registered_live_batch(self.s, batch_id=self.batch.id)
        await self.s.rollback()
        # No run for either upload occurrence may survive the rejected batch.
        for run_id in expected_run_ids:
            self.assertIsNone(await self.s.get(ProcessingRun, run_id))

    async def test_completed_p2_run_never_requeued(self):
        rid = stable_live_run_id(self.batch.id, self.occ1.id)
        self.s.add(ProcessingRun(id=rid, document_id=self.doc.id,
            processing_fingerprint=UNPINNED_PREFIX+self.occ1.id.hex,
            pipeline_version='live-processor-0.1', status='completed', quality_status='needs_review', reuse_eligible=False))
        await self.s.commit()
        out = await enqueue_registered_live_batch(self.s, batch_id=self.batch.id)
        self.assertEqual((out.created, out.already_completed), (1,1))
        await self.s.commit()


if __name__ == '__main__': unittest.main()
