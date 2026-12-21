"""No DB access. Verify explicit additive migration emits exactly two tables."""
import importlib.util
import io
from pathlib import Path
import unittest

from alembic.migration import MigrationContext
from alembic.operations import Operations

MIGRATION = Path(__file__).resolve().parents[1] / 'alembic' / 'versions' / '20261124_0003_document_chunks.py'


class MigrationTests(unittest.TestCase):
    def test_upgrade_additive_and_fenced(self):
        spec = importlib.util.spec_from_file_location('p5_chunk_migration', MIGRATION)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertEqual(module.down_revision, '20261124_0002')
        buf = io.StringIO()
        ctx = MigrationContext.configure(
            url='postgresql://cdp_app@localhost/document_rag',
            opts={'as_sql': True, 'output_buffer': buf}
        )
        old = module.op
        try:
            module.op = Operations(ctx)
            module.upgrade()
        finally:
            module.op = old
        sql = buf.getvalue()
        self.assertEqual(sql.count('CREATE TABLE'), 2)
        self.assertIn('CREATE TABLE chunk_builds', sql)
        self.assertIn('CREATE TABLE document_chunks', sql)
        self.assertIn('UNIQUE (processing_run_id, chunker_version, config_sha256)', sql)
        self.assertNotIn('DROP TABLE', sql)
        self.assertNotIn('UPDATE processing_runs', sql)

    def test_downgrade_disabled(self):
        spec = importlib.util.spec_from_file_location('p5_chunk_migration_guard', MIGRATION)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with self.assertRaisesRegex(RuntimeError, 'destructive downgrade'):
            module.downgrade()


if __name__ == '__main__':
    unittest.main()
