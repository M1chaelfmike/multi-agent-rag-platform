"""Real PostgreSQL tests for P3-02b; opt-in, outer transaction always rolls back.

Does not invoke MinerU, real MinIO or the in-process legacy scheduler.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import tempfile
from unittest.mock import patch
from datetime import datetime, timedelta, timezone
import hashlib
import os
import unittest
from uuid import UUID, uuid4

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from app.db.settings import DatabaseSettings
from app.models.business import (
    SourceFile, Document, UploadBatch, BatchDocument, ProcessingRun, DocumentArtifact,
)
from app.services.p3_durable_queue import PIPELINE_VERSION
from app.services.live_artifact_publication import UNPINNED_PREFIX, stable_live_run_id
from app.services.processing_job_lease import ClaimedRun
from app.services.p3_fenced_publication import (
    LeaseLost, finalize_claimed_artifacts, resolve_claim_occurrence, publish_claimed_document,
)
from app.services.p3_worker_runtime import claim_next_live_run, recover_expired_live_runs
from app.services.legacy_artifact_storage import ArtifactSpec


@unittest.skipUnless(os.getenv('P3_RUN_DB_INTEGRATION') == '1', 'Set P3_RUN_DB_INTEGRATION=1')
class P3FencedDB(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.engine = create_async_engine(DatabaseSettings().build_url(), pool_pre_ping=True)
        self.addAsyncCleanup(self.engine.dispose)
        self.conn = await self.engine.connect()
        self.addAsyncCleanup(self.conn.close)
        self.outer = await self.conn.begin()
        self.addAsyncCleanup(self._rollback_outer)
        self.s = AsyncSession(bind=self.conn, join_transaction_mode='create_savepoint',
                              expire_on_commit=False)
        self.addAsyncCleanup(self.s.close)
        self.bid, self.local_id, self.source_id, self.doc_id = (uuid4() for _ in range(4))
        self.run_id = stable_live_run_id(self.bid, self.local_id)
        self.s.add(SourceFile(id=self.source_id, sha256=uuid4().hex + uuid4().hex,
                              size_bytes=42, storage_status='pending'))
        await self.s.flush()
        self.s.add(Document(id=self.doc_id, source_file_id=self.source_id))
        await self.s.flush()
        self.s.add(UploadBatch(id=self.bid, status='local_registered', total_documents=1))
        await self.s.flush()
        self.s.add(BatchDocument(id=self.local_id, batch_id=self.bid, document_id=self.doc_id,
                                 original_filename='test.pdf', position=0, status='local_registered'))
        await self.s.flush()
        self.s.add(ProcessingRun(id=self.run_id, document_id=self.doc_id, status='queued',
                                 processing_fingerprint=UNPINNED_PREFIX + self.local_id.hex,
                                 pipeline_version=PIPELINE_VERSION, reuse_eligible=False,
                                 attempt_count=0, max_attempts=3))
        await self.s.commit()

    async def _rollback_outer(self):
        if self.outer.is_active: await self.outer.rollback()

    def specs(self):
        prefix = f'p3-test/{self.run_id.hex}'
        types = ('result_zip', 'result_manifest', 'minio_manifest',
                 'caption_manifest', 'content_list_v2', 'middle_json',
                 'final_markdown', 'quality_report', 'artifact_manifest')
        return tuple(
            ArtifactSpec(kind, f'generated/{kind}', None,
                         hashlib.sha256(kind.encode()).hexdigest(), len(kind),
                         'cdp-artifacts', f'{prefix}/{kind}', 'application/octet-stream')
            for kind in types
        )

    async def claim(self):
        claim = await claim_next_live_run(self.s, worker_id='p3-test-1')
        await self.s.commit()
        self.assertIsNotNone(claim)
        return claim

    async def test_claim_resolves_correct_upload_occurrence(self):
        claim = await self.claim()
        self.assertEqual((self.bid, self.local_id), await resolve_claim_occurrence(self.s, claim))
        self.assertEqual(claim.run_id, self.run_id)
        self.assertEqual(claim.attempt_count, 1)

    async def test_fenced_finalize_commits_artifacts_and_status(self):
        claim = await self.claim()
        added = await finalize_claimed_artifacts(self.s, claim=claim,
                                                  quality_status='needs_review',
                                                  specs=self.specs())
        self.assertEqual(added, 9)
        await self.s.commit()
        run = await self.s.get(ProcessingRun, claim.run_id)
        await self.s.refresh(run)
        self.assertEqual(run.status, 'completed')
        self.assertIsNone(run.lease_token)
        self.assertFalse(run.reuse_eligible)
        rows = (await self.s.execute(select(DocumentArtifact).where(
            DocumentArtifact.processing_run_id == claim.run_id))).scalars().all()
        self.assertEqual(len(rows), 9)
        with self.assertRaises(LeaseLost):
            await finalize_claimed_artifacts(self.s, claim=claim,
                                             quality_status='needs_review', specs=self.specs())
        await self.s.rollback()

    async def test_wrong_token_never_writes_artifacts(self):
        claim = await self.claim()
        wrong = replace(claim, lease_token=uuid4())
        with self.assertRaises(LeaseLost):
            await finalize_claimed_artifacts(self.s, claim=wrong,
                                             quality_status='passed', specs=self.specs())
        await self.s.rollback()
        rows = (await self.s.execute(select(DocumentArtifact).where(
            DocumentArtifact.processing_run_id == claim.run_id))).scalars().all()
        self.assertEqual(rows, [])
        self.assertEqual(9, await finalize_claimed_artifacts(
            self.s, claim=claim, quality_status='passed', specs=self.specs()))
        await self.s.commit()

    async def test_expired_owner_recovered_and_new_owner(self):
        old = await self.claim()
        await self.s.execute(update(ProcessingRun).where(ProcessingRun.id == self.run_id)
                             .values(lease_expires_at=datetime.now(timezone.utc)-timedelta(seconds=5)))
        await self.s.commit()
        with self.assertRaises(LeaseLost):
            await finalize_claimed_artifacts(self.s, claim=old,
                                             quality_status='passed', specs=self.specs())
        await self.s.rollback()
        self.assertEqual((1,0), await recover_expired_live_runs(self.s, retry_seconds=0))
        await self.s.commit()
        new = await claim_next_live_run(self.s, worker_id='p3-test-2')
        self.assertEqual(new.run_id, old.run_id)
        self.assertNotEqual(new.lease_token, old.lease_token)
        self.assertEqual(new.attempt_count, 2)
        await self.s.commit()
        with self.assertRaises(LeaseLost):
            await finalize_claimed_artifacts(self.s, claim=old,
                                             quality_status='passed', specs=self.specs())
        await self.s.rollback()
        self.assertEqual(9, await finalize_claimed_artifacts(self.s, claim=new,
                                                               quality_status='passed', specs=self.specs()))
        await self.s.commit()

    async def test_claim_does_not_touch_other_pipeline_version(self):
        other_id = uuid4()
        self.s.add(ProcessingRun(id=other_id, document_id=self.doc_id,
                                 status='queued', pipeline_version='unrelated-worker',
                                 processing_fingerprint=uuid4().hex+uuid4().hex,
                                 reuse_eligible=False))
        await self.s.commit()
        await self.claim()
        self.assertIsNone(await claim_next_live_run(self.s, worker_id='p3-test-3'))
        other = await self.s.get(ProcessingRun, other_id)
        self.assertEqual(other.status, 'queued')


    async def test_full_publication_mock_minio_real_postgres(self):
        """P2 completed local fixture -> mocked MinIO -> P3 fenced DB commit."""
        from tests.test_p2_artifact_storage import fixture
        from tests.test_p2_live_publication_integration import FakeRemote
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            bidhex, uphex = fixture(root)
            pdf = root / 'data' / 'uploads' / bidhex / (uphex + '.pdf')
            raw = pdf.read_bytes()
            new_source, new_doc, new_bid, new_local = uuid4(), uuid4(), UUID(hex=bidhex), UUID(hex=uphex)
            new_run_id = stable_live_run_id(new_bid, new_local)
            # Keep initial fixture from being claimed first by the live worker.
            await self.s.execute(update(ProcessingRun).where(ProcessingRun.id == self.run_id).values(status='completed'))
            self.s.add(SourceFile(id=new_source, sha256=hashlib.sha256(raw).hexdigest(),
                                  size_bytes=len(raw), storage_status='pending'))
            await self.s.flush()
            self.s.add(Document(id=new_doc, source_file_id=new_source))
            await self.s.flush()
            self.s.add(UploadBatch(id=new_bid, status='local_registered', total_documents=1))
            await self.s.flush()
            self.s.add(BatchDocument(id=new_local, batch_id=new_bid, document_id=new_doc,
                                     original_filename='example.pdf', position=0,
                                     status='local_registered'))
            await self.s.flush()
            self.s.add(ProcessingRun(id=new_run_id, document_id=new_doc, status='queued',
                                     processing_fingerprint=UNPINNED_PREFIX + new_local.hex,
                                     pipeline_version=PIPELINE_VERSION,
                                     reuse_eligible=False, attempt_count=0, max_attempts=3))
            await self.s.commit()
            claim = await claim_next_live_run(self.s, worker_id='p3-mock-minio')
            self.assertEqual(claim.run_id, new_run_id)
            await self.s.commit()
            remote = FakeRemote()
            image_key = f'documents/{bidhex}/{uphex}/images/a.jpg'
            remote.objects[('complex-document-assets', image_key)] = b'foo'
            settings = SimpleNamespace(upload_dir=root/'data'/'uploads',
                                       MINIO_BUCKET='complex-document-assets')
            class Proxy:
                async def probe(inner): return {'database': 'document_rag', 'role': 'cdp_app'}
                def session_factory(inner):
                    return AsyncSession(bind=self.conn, expire_on_commit=False,
                                        join_transaction_mode='create_savepoint')
            with patch('app.services.legacy_artifact_storage.is_missing_object',
                       side_effect=lambda exc: isinstance(exc, KeyError)), \
                 patch('app.services.original_pdf_storage.is_missing_object',
                       side_effect=lambda exc: isinstance(exc, KeyError)):
                result = await publish_claimed_document(claim=claim, settings=settings,
                                                         root=root, manager=Proxy(), client=remote)
            self.assertFalse(result['reuse_eligible'])
            self.assertGreater(result['remote_uploaded'], 0)
            run = await self.s.get(ProcessingRun, new_run_id)
            await self.s.refresh(run)
            self.assertEqual(run.status, 'completed')
            self.assertFalse(run.reuse_eligible)
            rows = (await self.s.execute(select(DocumentArtifact).where(
                DocumentArtifact.processing_run_id == new_run_id))).scalars().all()
            self.assertGreaterEqual(len(rows), 9)
            self.assertTrue(all(row.status == 'available' for row in rows))

if __name__ == '__main__': unittest.main()
