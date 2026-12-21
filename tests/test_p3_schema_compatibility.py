from unittest import TestCase

from app.services.p3_schema_compatibility import LEASE_COLUMNS, revision_has_leases, validate_columns


class SchemaCompatibilityTests(TestCase):
    def test_additive_descendants_keep_worker_compatible(self):
        self.assertTrue(revision_has_leases("20261124_0002"))
        self.assertTrue(revision_has_leases("20261124_0003"))
        self.assertTrue(revision_has_leases("20261124_0004"))
        self.assertFalse(revision_has_leases("20261124_0001"))
        self.assertFalse(revision_has_leases("unknown-revision"))

    def test_lease_column_contract_rejects_drops_and_type_changes(self):
        rows = [{"column_name": name, "data_type": kind, "is_nullable": nullable}
                for name, (kind, nullable) in LEASE_COLUMNS.items()]
        validate_columns(rows)
        with self.assertRaisesRegex(RuntimeError, "worker_id"):
            validate_columns(rows[1:])
        rows[1] = {**rows[1], "data_type": "text"}
        with self.assertRaisesRegex(RuntimeError, "lease_token"):
            validate_columns(rows)
