"""P3-01 offline tests: do not contact real Postgres."""
from __future__ import annotations
import ast
from pathlib import Path
import sys
import unittest
from sqlalchemy import inspect

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.models.business import ProcessingRun
from app.services.processing_job_lease import _validate, ClaimedRun



class LeaseOffline(unittest.TestCase):
    def test_model_columns_and_indices(self):
        table = ProcessingRun.__table__
        for k in ('worker_id', 'lease_token', 'heartbeat_at', 'lease_expires_at', 'next_retry_at', 'attempt_count','max_attempts'):
            self.assertIn(k, table.c)
        self.assertTrue({'ix_processing_runs_claim_ready', 'ix_processing_runs_lease_expiry'}.issubset({x.name for x in table.indexes}))

    def test_worker_id_and_ttl_guard(self):
        for v in ('', ' ', 'w'*129):
            with self.assertRaises(ValueError): _validate(v, 90)
        for ttl in (0, 9, 3601, True, 20.2):
            with self.assertRaises(ValueError): _validate('worker', ttl)
        _validate('worker-1', 90)

    def test_migration_is_additive_no_truncate(self):
        source = (ROOT / 'alembic/versions/20261124_0002_processing_leases.py').read_text(encoding='utf-8')
        self.assertIn("down_revision = '20261124_0001'", source)
        self.assertIn('op.add_column', source)
        self.assertIn('op.create_index', source)
        self.assertNotIn('drop_table', source)
        self.assertNotIn('DELETE FROM', source)
        ast.parse(source)


if __name__ == '__main__': unittest.main()
