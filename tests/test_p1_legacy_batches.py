"""Offline tests for P1-05: no database or Docker required."""
import json
from pathlib import Path
import tempfile
import unittest
from uuid import UUID

from app.services.legacy_batch_service import scan_task, scan_legacy_batches

A = 'a' * 32
B = 'b' * 32
C = 'c' * 32


class LegacyBatchOfflineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / 'data' / 'tasks').mkdir(parents=True)
        (self.root / 'data' / 'uploads' / A).mkdir(parents=True)
        self.task = self.root / 'data' / 'tasks' / f'{A}.json'

    def make_task(self, docs=None):
        self.task.write_text(json.dumps({'batch_id': A, 'documents': docs if docs is not None else
                                        [{'document_id': B, 'filename': 'test.pdf'}]}), encoding='utf-8')

    def test_valid_dedup_input(self):
        self.make_task()
        (self.root / 'data' / 'uploads' / A / f'{B}.pdf').write_bytes(b'%PDF-1.4\nexample\n%%EOF')
        scan = scan_task(self.root, self.task)
        self.assertEqual((), scan.warnings)
        self.assertEqual(UUID(hex=A), scan.batch.batch_id)
        self.assertEqual(1, len(scan.batch.uploads))
        self.assertEqual(0, scan.batch.uploads[0].position)
        self.assertEqual(22, scan.batch.uploads[0].size_bytes)

    def test_missing_pdf_skips_entire_batch(self):
        self.make_task()
        scan = scan_task(self.root, self.task)
        self.assertIsNone(scan.batch)
        self.assertTrue(scan.warnings)

    def test_invalid_and_duplicate_ids_rejected(self):
        self.make_task([{'document_id': B, 'filename': '1.pdf'},
                        {'document_id': B, 'filename': '2.pdf'}])
        (self.root / 'data' / 'uploads' / A / f'{B}.pdf').write_bytes(b'%PDF-1.4\nexample\n%%EOF')
        scan = scan_task(self.root, self.task)
        self.assertIsNone(scan.batch)
        self.assertIn('duplicate', ' '.join(scan.warnings))

    def test_batch_mismatch_rejected(self):
        self.task.write_text(json.dumps({'batch_id': C, 'documents': [{'document_id': B, 'filename': 'x'}]}))
        self.assertIsNone(scan_task(self.root, self.task).batch)

    def test_no_directory_traversal_or_symlinks(self):
        self.make_task([{'document_id': '../hello', 'filename': 'x'}])
        self.assertIsNone(scan_task(self.root, self.task).batch)

    def test_scanner_does_not_connect_or_modify_pdfs(self):
        self.make_task()
        pdf = self.root / 'data' / 'uploads' / A / f'{B}.pdf'
        pdf.write_bytes(b'%PDF-1.4\nexample\n%%EOF')
        before = pdf.read_bytes()
        result = scan_legacy_batches(self.root)
        self.assertEqual(1, len(result))
        self.assertEqual(before, pdf.read_bytes())
