"""P1-04 offline guards and API response behavior; never opens PostgreSQL."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, patch
from uuid import UUID, uuid4

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError

from app.api.library_documents import kb_router, router
from app.db.session import get_db_session
from app.schemas.library_document import DocumentPatch
from app.services.library_document_service import pdf_sha256
from scripts.p1_register_existing_pdf import resolve_original


class LibraryOfflineTests(unittest.TestCase):
    def test_pdf_hash_and_nonpdf(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdf = Path(tmp) / 'sample.pdf'
            pdf.write_bytes(b'%PDF-1.7\ntrailer')
            sha, count = pdf_sha256(pdf)
            self.assertEqual(count, 16)
            self.assertEqual(len(sha), 64)
            pdf.write_bytes(b'not a pdf')
            with self.assertRaises(ValueError):
                pdf_sha256(pdf)

    def test_pdf_resolver_requires_strict_identifiers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            batch, doc = 'a'*32, 'b'*32
            parent = root/'data'/'uploads'/batch
            parent.mkdir(parents=True)
            pdf = parent/f'{doc}.pdf'
            pdf.write_bytes(b'%PDF-1.7\n')
            self.assertEqual(resolve_original(root,batch,doc), pdf)
            with self.assertRaises(ValueError):
                resolve_original(root,'../bad',doc)
            with self.assertRaises(ValueError):
                resolve_original(root,batch,'B'*32)

    def test_postgres_upsert_preserves_jsonb_metadata_column(self):
        # Document.metadata is a SQL column; ORM class metadata is reserved.
        from sqlalchemy.dialects.postgresql import insert as pg_insert
        from sqlalchemy.dialects import postgresql
        from app.models.business import Document
        stmt = pg_insert(Document.__table__).values(
            id=uuid4(), source_file_id=uuid4(),
            metadata={'legacy_origin': {'batch_id': 'a'*32}},
            authors=[],
        ).on_conflict_do_nothing(index_elements=['source_file_id'])
        sql = str(stmt.compile(dialect=postgresql.dialect()))
        self.assertIn('metadata', sql)
        self.assertIn('ON CONFLICT', sql)

    def test_document_patch_validation(self):
        with self.assertRaises(ValidationError):
            DocumentPatch()
        with self.assertRaises(ValidationError):
            DocumentPatch(authors=None)
        with self.assertRaises(ValidationError):
            DocumentPatch(page_count=0)
        self.assertEqual(DocumentPatch(title=None).model_dump(exclude_unset=True), {'title':None})

    def test_router_routes_and_verbs(self):
        registered = {(route.path, method) for r in (router,kb_router) for route in r.routes for method in route.methods}
        expected = {
            ('/documents', 'GET'),('/documents/{document_id}', 'GET'),
            ('/documents/{document_id}', 'PATCH'),
            ('/knowledge-bases/{kb_id}/documents','GET'),
            ('/knowledge-bases/{kb_id}/documents/{document_id}','PUT'),
            ('/knowledge-bases/{kb_id}/documents/{document_id}','DELETE'),
        }
        self.assertTrue(expected <= registered)


class LibraryApiOfflineTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.app = FastAPI()
        self.app.include_router(router, prefix='/api/v1')
        self.app.include_router(kb_router, prefix='/api/v1')
        async def override():
            yield object()
        self.app.dependency_overrides[get_db_session] = override
        self.client = AsyncClient(transport=ASGITransport(app=self.app), base_url='http://test')

    async def asyncTearDown(self):
        await self.client.aclose()

    async def test_missing_document(self):
        with patch('app.api.library_documents.service.get_document', new_callable=AsyncMock, return_value=None):
            r = await self.client.get(f'/api/v1/documents/{uuid4()}')
        self.assertEqual(r.status_code, 404)

    async def test_invalid_uuid_rejected(self):
        r = await self.client.patch('/api/v1/documents/bad-id', json={'title':'X'})
        self.assertEqual(r.status_code, 422)

    async def test_link_rejects_missing_kb(self):
        with patch('app.api.library_documents.service.attach_document', new_callable=AsyncMock) as attach:
            # Session stub has async get method
            self.app.dependency_overrides[get_db_session] = lambda: StubSession()
            r = await self.client.put(f'/api/v1/knowledge-bases/{uuid4()}/documents/{uuid4()}')
        self.assertEqual(r.status_code, 404)
        attach.assert_not_awaited()


class StubSession:
    async def get(self,*_):
        return None
