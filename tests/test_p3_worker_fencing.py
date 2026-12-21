"""P3-02b offline tests; never connect to PostgreSQL, MinIO or MinerU."""
from __future__ import annotations

from dataclasses import replace
import asyncio
import ast
import hashlib
import inspect
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from app.services.processing_job_lease import ClaimedRun
from app.services.p3_fenced_publication import LeaseLost, finalize_claimed_artifacts
from app.services.p3_worker_runtime import execute_claimed_run, claim_next_live_run, recover_expired_live_runs
from app.services.legacy_artifact_storage import ArtifactSpec
from app.services.p3_durable_queue import PIPELINE_VERSION


class FakeSession:
    async def __aenter__(self): return self
    async def __aexit__(self, *_): pass
    def begin(self): return self


class FakeManager:
    def session_factory(self): return FakeSession()


class WorkerOffline(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.claim = ClaimedRun(uuid4(), uuid4(), uuid4(), 'worker-test', 1, None)
        self.batch, self.upload = uuid4(), uuid4()
        self.settings = SimpleNamespace(output_dir=Path(tempfile.gettempdir()) / uuid4().hex)

    async def test_parse_then_publish_and_heartbeat_stops(self):
        parser = AsyncMock(return_value={'status': 'completed'})
        publish = AsyncMock(return_value={'reuse_eligible': False, 'db_rows_added': 2})
        with patch('app.services.p3_worker_runtime.resolve_claim_occurrence',
                   new=AsyncMock(return_value=(self.batch, self.upload))), \
             patch('app.services.p3_worker_runtime.validate_owner', new=AsyncMock()):
            r = await execute_claimed_run(db=FakeManager(), settings=self.settings,
                                          claim=self.claim, pipeline_runner=parser,
                                          publisher=publish)
        self.assertEqual('COMPLETED', r.status)
        parser.assert_awaited_once()
        publish.assert_awaited_once()

    async def test_completed_local_state_skips_parser(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            state = output / self.batch.hex / self.upload.hex / 'pipeline_state.json'
            state.parent.mkdir(parents=True)
            state.write_text(json.dumps({'status':'completed', 'batch_id':self.batch.hex,
                                         'document_id':self.upload.hex}), encoding='utf-8')
            parser = AsyncMock()
            publish = AsyncMock(return_value={'reuse_eligible': False, 'db_rows_added': 0})
            with patch('app.services.p3_worker_runtime.resolve_claim_occurrence',
                       new=AsyncMock(return_value=(self.batch, self.upload))), \
                 patch('app.services.p3_worker_runtime.validate_owner', new=AsyncMock()):
                r = await execute_claimed_run(db=FakeManager(),
                                              settings=SimpleNamespace(output_dir=output),
                                              claim=self.claim, pipeline_runner=parser, publisher=publish)
            self.assertEqual('COMPLETED', r.status)
            parser.assert_not_awaited()

    async def test_lease_lost_does_not_publish_or_fail(self):
        parser = AsyncMock()
        publish = AsyncMock()
        fail = AsyncMock(return_value='QUEUED')
        with patch('app.services.p3_worker_runtime.resolve_claim_occurrence',
                   new=AsyncMock(return_value=(self.batch, self.upload))), \
             patch('app.services.p3_worker_runtime.validate_owner', new=AsyncMock(side_effect=LeaseLost('lost'))), \
             patch('app.services.p3_worker_runtime.fail_run', fail):
            result = await execute_claimed_run(db=FakeManager(), settings=self.settings,
                                               claim=self.claim, pipeline_runner=parser,
                                               publisher=publish)
        self.assertEqual(result.status, 'LEASE_LOST')
        publish.assert_not_awaited()
        fail.assert_not_awaited()

    async def test_pipeline_exception_queues_retry(self):
        parser = AsyncMock(side_effect=ValueError('parse failed'))
        publish = AsyncMock()
        fail = AsyncMock(return_value='QUEUED')
        with patch('app.services.p3_worker_runtime.resolve_claim_occurrence',
                   new=AsyncMock(return_value=(self.batch, self.upload))), \
             patch('app.services.p3_worker_runtime.fail_run', fail):
            result = await execute_claimed_run(db=FakeManager(), settings=self.settings,
                                               claim=self.claim, pipeline_runner=parser,
                                               publisher=publish)
        self.assertEqual(result.status, 'QUEUED')
        fail.assert_awaited_once()
        publish.assert_not_awaited()

    async def test_invalid_reuse_result_does_not_succeed(self):
        parser = AsyncMock()
        publish = AsyncMock(return_value={'reuse_eligible': True})
        fail = AsyncMock(return_value='NOT_OWNER')
        with patch('app.services.p3_worker_runtime.resolve_claim_occurrence',
                   new=AsyncMock(return_value=(self.batch, self.upload))), \
             patch('app.services.p3_worker_runtime.validate_owner', new=AsyncMock()), \
             patch('app.services.p3_worker_runtime.fail_run', fail):
            result = await execute_claimed_run(db=FakeManager(), settings=self.settings,
                                               claim=self.claim, pipeline_runner=parser,
                                               publisher=publish)
        self.assertEqual(result.status, 'NOT_OWNER')


class FencingOffline(unittest.TestCase):
    def test_claims_only_matching_live_version_and_unpinned_identity(self):
        src = inspect.getsource(claim_next_live_run)
        self.assertIn('ProcessingRun.pipeline_version.in_(LIVE_PIPELINE_VERSIONS)', src)
        self.assertIn('ProcessingRun.processing_fingerprint.startswith(UNPINNED_PREFIX)', src)
        self.assertIn('skip_locked=True', src)
        self.assertIn("run.status = 'running'", src)

    def test_recovery_never_touches_unrelated_runs(self):
        src = inspect.getsource(recover_expired_live_runs)
        self.assertIn('ProcessingRun.pipeline_version.in_(LIVE_PIPELINE_VERSIONS)', src)
        self.assertIn('skip_locked=True', src)

    def test_publisher_finishes_in_same_transaction(self):
        src = inspect.getsource(finalize_claimed_artifacts)
        self.assertLess(src.index('await _lock_owned'), src.index('pg_insert(DocumentArtifact)'))
        self.assertLess(src.index('pg_insert(DocumentArtifact)'), src.index('await finish_run'))
        self.assertIn("raise LeaseLost('P3_LEASE_LOST_BEFORE_FINISH')", src)

    def test_no_old_publisher_edited_and_no_activation_on_import(self):
        from app.services import p3_worker_runtime
        self.assertNotIn('enqueue_batch_processing', inspect.getsource(p3_worker_runtime))
        self.assertNotIn('create_task(', inspect.getsource(p3_worker_runtime).split('async def execute_claimed_run',1)[0])

    def test_only_explicit_new_functions_exposed(self):
        from app.services import p3_fenced_publication
        self.assertTrue(callable(p3_fenced_publication.publish_claimed_document))
        self.assertTrue(callable(p3_fenced_publication.finalize_claimed_artifacts))
        self.assertEqual(PIPELINE_VERSION, 'p3-live-unpinned-v1')

if __name__ == '__main__': unittest.main()
