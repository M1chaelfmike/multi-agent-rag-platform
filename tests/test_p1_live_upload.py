"""Offline P1-05b tests: no PostgreSQL/MinerU required."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from pathlib import Path
import tempfile
import unittest
from uuid import uuid4

from sqlalchemy.dialects import postgresql
from sqlalchemy.dialects.postgresql import insert as pg_insert

from app.models.business import Document
from app.schemas.document import BatchRecord, DocumentRecord
from app.services.live_upload_registration import scan_saved_upload



class LiveUploadOfflineTests(unittest.TestCase):
    def test_postgres_jsonb_column_is_used(self):
        sql = str(pg_insert(Document.__table__).values(
            id=uuid4(), source_file_id=uuid4(), authors=[],
            metadata={'first_seen_upload': {'batch_id': 'a' * 32}},
        ).compile(dialect=postgresql.dialect()))
        self.assertIn('metadata', sql)
        self.assertIn('INSERT INTO documents', sql)

    def test_saved_pdf_sha_and_repeat_occurrences(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            from types import SimpleNamespace
            settings = SimpleNamespace(upload_dir=root/'data'/'uploads', task_dir=root/'data'/'tasks')
            bid=uuid4().hex
            d1,d2=uuid4().hex,uuid4().hex
            data=b'%PDF-1.7\nsame document\n%%EOF'
            folder=settings.upload_dir/bid
            folder.mkdir(parents=True)
            settings.task_dir.mkdir(parents=True)
            items = [DocumentRecord(document_id=d1, filename='a.pdf', size_bytes=len(data),
                                    stored_path=f'uploads/{bid}/{d1}.pdf'),
                     DocumentRecord(document_id=d2, filename='a-renamed.pdf', size_bytes=len(data),
                                    stored_path=f'uploads/{bid}/{d2}.pdf')]
            batch = BatchRecord(batch_id=bid, created_at=datetime.now(timezone.utc),
                                total_documents=2, documents=items)
            (settings.task_dir/f'{bid}.json').write_text(batch.model_dump_json(),encoding='utf-8')
            for did in (d1,d2):
                (folder/f'{did}.pdf').write_bytes(data)
            scanned=scan_saved_upload(batch,settings)
            self.assertEqual(2,len(scanned.uploads))
            self.assertEqual(1,len({x.sha256 for x in scanned.uploads}))
            self.assertEqual(hashlib.sha256(data).hexdigest(),scanned.uploads[0].sha256)
            self.assertEqual([0,1],[x.position for x in scanned.uploads])

    def test_saved_manifest_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            from types import SimpleNamespace
            root=Path(tmp)
            settings=SimpleNamespace(upload_dir=root/'data'/'uploads',task_dir=root/'data'/'tasks')
            bid=uuid4().hex
            settings.task_dir.mkdir(parents=True)
            (settings.upload_dir/bid).mkdir(parents=True)
            d1=uuid4().hex
            item=DocumentRecord(document_id=d1,filename='real.pdf',size_bytes=9,stored_path=f'uploads/{bid}/{d1}.pdf')
            batch=BatchRecord(batch_id=bid,created_at=datetime.now(timezone.utc),total_documents=1,documents=[item])
            (settings.task_dir/f'{bid}.json').write_text(batch.model_dump_json().replace('real.pdf','other.pdf'),encoding='utf-8')
            (settings.upload_dir/bid/f'{d1}.pdf').write_bytes(b'%PDF-1.4\n')
            with self.assertRaisesRegex(ValueError,'mismatch'):
                scan_saved_upload(batch,settings)
