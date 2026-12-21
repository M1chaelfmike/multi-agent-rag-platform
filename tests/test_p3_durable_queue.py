"""No live database required for these P3-02a checks."""
import ast
import unittest
from uuid import UUID

from app.services import p3_durable_queue as q
from app.services.live_artifact_publication import stable_live_run_id, UNPINNED_PREFIX


class P3DurableQueueOffline(unittest.TestCase):
    def test_unique_runs_for_same_pdf_two_upload_occurrences(self):
        b = UUID('22222222222222222222222222222222')
        a = UUID('33333333333333333333333333333333')
        c = UUID('44444444444444444444444444444444')
        self.assertNotEqual(stable_live_run_id(b, a), stable_live_run_id(b, c))
        self.assertEqual(stable_live_run_id(b, a), stable_live_run_id(b, a))
        self.assertNotEqual(UNPINNED_PREFIX + a.hex, UNPINNED_PREFIX + c.hex)

    def test_fingerprint_never_claims_provenance_or_reuse(self):
        self.assertIn('unpinned', UNPINNED_PREFIX)
        self.assertLessEqual(len(UNPINNED_PREFIX + 'a' * 32), 64)
        self.assertIn('unpinned', q.PIPELINE_VERSION)

    def test_existing_run_statuses_are_guarded(self):
        self.assertEqual(q._ALLOWED_EXISTING, {'queued', 'running', 'completed'})

    def test_queue_never_calls_old_gpu_scheduler(self):
        tree = ast.parse(__import__('inspect').getsource(q))
        refs = {n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
        self.assertNotIn('enqueue_batch_processing', refs)
        self.assertNotIn('run_document_pipeline', refs)
        self.assertNotIn('publish_completed_document', refs)

    def test_read_only_inspector_has_no_db_writes(self):
        from pathlib import Path
        text = (Path(__file__).resolve().parents[1] / 'scripts/p3_inspect_durable_queue.py').read_text()
        self.assertNotIn('session.commit(', text)
        self.assertNotIn('session.execute(update(', text)
        self.assertIn('P3_WORKER_ACTIVATED=false', text)


if __name__ == '__main__': unittest.main()
