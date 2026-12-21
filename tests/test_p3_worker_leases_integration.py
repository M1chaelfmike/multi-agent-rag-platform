"""P3-01 real PostgreSQL tests, intentionally opt-in. No MinerU / MinIO.

Every test has an enclosing DB transaction rolled back on cleanup.
"""
from __future__ import annotations
from datetime import datetime, timezone, timedelta
import os
import unittest
from uuid import uuid4

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from app.db.settings import DatabaseSettings
from app.models.business import Document, SourceFile, ProcessingRun
from app.services.processing_job_lease import (
    claim_next_run, heartbeat_run, finish_run, fail_run, recover_expired_runs,
)


@unittest.skipUnless(os.getenv('P3_RUN_DB_INTEGRATION') == '1', 'Set P3_RUN_DB_INTEGRATION=1')
class LeaseDBIntegration(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.engine = create_async_engine(DatabaseSettings().build_url(), pool_pre_ping=True)
        self.addAsyncCleanup(self.engine.dispose)
        self.conn = await self.engine.connect()
        self.addAsyncCleanup(self.conn.close)
        self.outer = await self.conn.begin()
        self.addAsyncCleanup(self._rollback_outer)
        self.s = AsyncSession(bind=self.conn, join_transaction_mode='create_savepoint', expire_on_commit=False)
        self.addAsyncCleanup(self.s.close)
        # Explicit flush order: no mapped ORM relationship between these classes.
        source = SourceFile(id=uuid4(), sha256=uuid4().hex + uuid4().hex, size_bytes=6)
        self.s.add(source)
        await self.s.flush()
        doc = Document(id=uuid4(), source_file_id=source.id)
        self.s.add(doc)
        await self.s.flush()
        self.run = ProcessingRun(id=uuid4(), document_id=doc.id,
                                 processing_fingerprint=uuid4().hex+uuid4().hex,
                                 pipeline_version='test-p3-01', status='queued',
                                 reuse_eligible=False)
        self.s.add(self.run)
        await self.s.commit()

    async def _rollback_outer(self):
        if self.outer.is_active:
            await self.outer.rollback()

    async def test_claim_heartbeat_and_finish_requires_published(self):
        claim = await claim_next_run(self.s, worker_id='p3-test-worker', lease_seconds=90)
        self.assertIsNotNone(claim)
        await self.s.commit()
        self.assertEqual(claim.attempt_count, 1)
        self.assertFalse(await heartbeat_run(self.s, run_id=claim.run_id, worker_id='p3-test-worker', lease_token=uuid4()))
        self.assertTrue(await heartbeat_run(self.s, run_id=claim.run_id, worker_id='p3-test-worker', lease_token=claim.lease_token))
        await self.s.commit()
        with self.assertRaises(ValueError):
            await finish_run(self.s, run_id=claim.run_id, worker_id='p3-test-worker',
                             lease_token=claim.lease_token, publication_verified=False, quality_status='passed')
        self.assertTrue(await finish_run(self.s, run_id=claim.run_id, worker_id='p3-test-worker',
                                         lease_token=claim.lease_token, publication_verified=True, quality_status='needs_review'))
        await self.s.commit()
        await self.s.refresh(self.run)
        self.assertEqual(self.run.status, 'completed')
        self.assertFalse(self.run.reuse_eligible)
        self.assertIsNone(await claim_next_run(self.s, worker_id='p3-test-worker'))

    async def test_expiry_reclaims_run_and_fences_old_token(self):
        a = await claim_next_run(self.s, worker_id='old-worker')
        await self.s.commit()
        await self.s.execute(update(ProcessingRun).where(ProcessingRun.id==a.run_id).values(
            lease_expires_at=datetime.now(timezone.utc)-timedelta(seconds=10)))
        await self.s.commit()
        self.assertEqual(await recover_expired_runs(self.s, retry_delay_seconds=0), (1,0))
        await self.s.commit()
        self.assertFalse(await heartbeat_run(self.s, run_id=a.run_id, worker_id='old-worker', lease_token=a.lease_token))
        b = await claim_next_run(self.s, worker_id='new-worker')
        self.assertIsNotNone(b)
        self.assertEqual(b.run_id, a.run_id)
        self.assertEqual(b.attempt_count, 2)
        self.assertNotEqual(b.lease_token, a.lease_token)

    async def test_max_retry_marks_failed(self):
        a = await claim_next_run(self.s, worker_id='worker')
        await self.s.commit()
        await self.s.execute(update(ProcessingRun).where(ProcessingRun.id==a.run_id).values(
            attempt_count=3, lease_expires_at=datetime.now(timezone.utc)-timedelta(seconds=10)))
        await self.s.commit()
        self.assertEqual(await recover_expired_runs(self.s, retry_delay_seconds=0), (0,1))
        await self.s.commit()
        await self.s.refresh(self.run)
        self.assertEqual(self.run.status, 'failed')
        self.assertIsNone(await claim_next_run(self.s, worker_id='worker'))

    async def test_explicit_failure_retries(self):
        a = await claim_next_run(self.s, worker_id='worker')
        await self.s.commit()
        self.assertEqual(await fail_run(self.s, run_id=a.run_id, worker_id='worker',
                                        lease_token=a.lease_token, error_message='temporary', retry_delay_seconds=0), 'QUEUED')
        await self.s.commit()
        b = await claim_next_run(self.s, worker_id='worker')
        self.assertEqual(b.attempt_count, 2)


if __name__ == '__main__': unittest.main()
