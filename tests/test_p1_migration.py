"""Structural migration tests via an in-memory Alembic Operations context."""
import importlib.util
import io
import re
import unittest
from pathlib import Path

from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy.dialects.postgresql import dialect

REVISION = Path(__file__).resolve().parents[1] / 'alembic' / 'versions' / '20261124_0001_business_schema.py'


class MigrationTests(unittest.TestCase):
    def test_upgrade_sql_contains_only_dedicated_tables(self):
        spec = importlib.util.spec_from_file_location('p1_initial_rev', REVISION)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        output = io.StringIO()
        from app.models import Base
        ctx = MigrationContext.configure(
            url='postgresql://cdp_app@localhost/document_rag',
            opts={'as_sql': True, 'output_buffer': output, 'target_metadata': Base.metadata}
        )
        op = Operations(ctx)
        original = module.op
        try:
            module.op = op
            module.upgrade()
        finally:
            module.op = original
        sql = output.getvalue()
        self.assertEqual(sql.count('CREATE TABLE'), 9)
        self.assertIn('CREATE UNIQUE INDEX uq_processing_runs_active_doc_fp', sql)
        self.assertNotIn('DROP TABLE', sql)
        self.assertNotIn('dashboard_app_db', sql)
        from app.models import Base
        expected_checks = {
            c.name for t in Base.metadata.tables.values()
            for c in t.constraints if c.__class__.__name__ == 'CheckConstraint'
        }
        emitted_checks = set(re.findall(r'CONSTRAINT (ck_[a-z0-9_]+) CHECK', sql))
        # P1-02 migration must be compared against P1-02's checks, not
        # additive checks introduced by P3-01 revision 0002.
        initial_expected_checks = expected_checks - {
            'ck_processing_runs_attempt_count_nonnegative',
            'ck_processing_runs_max_attempts_positive',
            'ck_processing_runs_attempt_bounds',
        }
        self.assertEqual(initial_expected_checks, emitted_checks)

    def test_downgrade_guard(self):
        spec = importlib.util.spec_from_file_location('p1_rev_guard', REVISION)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with self.assertRaisesRegex(RuntimeError, 'Destructive downgrade disabled'):
            module.downgrade()


if __name__ == '__main__':
    unittest.main()
