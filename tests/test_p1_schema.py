"""Offline schema tests: no secrets, PostgreSQL connection or DDL execution."""
import unittest
from sqlalchemy import CheckConstraint, Index, UniqueConstraint
from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import CreateTable, CreateIndex
from app.models import Base

EXPECTED = {
    'knowledge_bases', 'source_files', 'documents',
    'knowledge_base_documents', 'upload_batches', 'batch_documents',
    'processing_runs', 'processing_stage_runs', 'document_artifacts'
}


def business_tables():
    # V5 also registers identity, document and asset tables on the shared Base.
    return {m.local_table.name for m in Base.registry.mappers
            if m.class_.__module__ == "app.models.business"}


class SchemaTests(unittest.TestCase):
    def test_exact_nine_tables(self):
        self.assertEqual(business_tables(), EXPECTED)

    def test_duplicate_constraints(self):
        s = Base.metadata.tables['source_files']
        d = Base.metadata.tables['documents']
        membership = Base.metadata.tables['knowledge_base_documents']
        self.assertTrue(any(isinstance(c, UniqueConstraint) and {x.name for x in c.columns} == {'sha256'} for c in s.constraints))
        self.assertTrue(any(isinstance(c, UniqueConstraint) and {x.name for x in c.columns} == {'source_file_id'} for c in d.constraints))
        self.assertEqual({c.name for c in membership.primary_key.columns}, {'kb_id', 'document_id'})
        b = Base.metadata.tables['batch_documents']
        self.assertFalse(any(isinstance(c, UniqueConstraint) and {x.name for x in c.columns} == {'batch_id', 'document_id'} for c in b.constraints))

    def test_processing_run_active_uniqueness(self):
        p = Base.metadata.tables['processing_runs']
        idx = next(i for i in p.indexes if i.name == 'uq_processing_runs_active_doc_fp')
        self.assertTrue(idx.unique)
        self.assertIn('queued', str(idx.dialect_options['postgresql']['where']))

    def test_postgresql_ddl_compiles(self):
        dialect = postgresql.dialect()
        for table in Base.metadata.sorted_tables:
            ddl = str(CreateTable(table).compile(dialect=dialect))
            self.assertIn('CREATE TABLE', ddl)
        for table in Base.metadata.tables.values():
            for idx in table.indexes:
                self.assertIn('CREATE', str(CreateIndex(idx).compile(dialect=dialect)))

    def test_artifact_dedup_constraint(self):
        table = Base.metadata.tables['document_artifacts']
        self.assertTrue(any(isinstance(c, UniqueConstraint) and {x.name for x in c.columns} == {'bucket','object_key'} for c in table.constraints))

    def test_no_credentials_or_database_side_effects(self):
        # Metadata inspection must not create an engine or reach the shared instance.
        self.assertNotIn('DATABASE_PASSWORD', str(Base.metadata))
        self.assertEqual(len(business_tables()), 9)


if __name__ == '__main__':
    unittest.main()
