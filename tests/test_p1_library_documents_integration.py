"""Explicit opt-in PostgreSQL integration test, outer transaction always rolled back.

P1_RUN_DB_INTEGRATION=1 python -m unittest discover -s tests -p test_p1_library_documents_integration.py -v
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
import unittest

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.library_documents import kb_router, router
from app.db.session import DatabaseManager, get_db_session
from app.db.settings import DatabaseSettings
from app.models.business import KnowledgeBase
from app.services.library_document_service import pdf_sha256, register_existing_pdf


@unittest.skipUnless(os.getenv('P1_RUN_DB_INTEGRATION') == '1', 'Opt in with P1_RUN_DB_INTEGRATION=1')
class LibraryDbIntegration(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.manager = DatabaseManager(DatabaseSettings())
        await self.manager.probe()
        self.conn = await self.manager.engine.connect()
        self.outer = await self.conn.begin()
        app = FastAPI()
        app.include_router(router, prefix='/api/v1')
        app.include_router(kb_router, prefix='/api/v1')

        async def override_session():
            async with AsyncSession(
                bind=self.conn, expire_on_commit=False,
                autoflush=False, join_transaction_mode='create_savepoint',
            ) as session:
                yield session

        app.dependency_overrides[get_db_session] = override_session
        self.http = AsyncClient(transport=ASGITransport(app=app), base_url='http://test')

    async def asyncTearDown(self):
        try:
            await self.http.aclose()
        finally:
            try:
                if self.outer.is_active:
                    await self.outer.rollback()
            finally:
                await self.conn.close()
                await self.manager.dispose()

    async def test_dedup_metadata_and_membership_cycle(self):
        async with AsyncSession(
            bind=self.conn, expire_on_commit=False,
            join_transaction_mode='create_savepoint',
        ) as session:
            kb1 = KnowledgeBase(name='P1-04 integration KB A', settings_json={}, status='active')
            kb2 = KnowledgeBase(name='P1-04 integration KB B', settings_json={}, status='active')
            session.add_all([kb1,kb2])
            await session.commit()
            k1,k2 = kb1.id,kb2.id

        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp)/'one.pdf'
            a.write_bytes(b'%PDF-1.5\nP1-04 test bytes\n%%EOF')
            sha, size = pdf_sha256(a)
            async with AsyncSession(bind=self.conn, expire_on_commit=False, join_transaction_mode='create_savepoint') as session:
                doc1, source1, created1, linked1 = await register_existing_pdf(
                    session, sha256=sha, size_bytes=size,
                    legacy_batch_id='a'*32, legacy_document_id='b'*32, kb_id=k1,
                )
            self.assertTrue(source1)
            self.assertTrue(created1)
            self.assertTrue(linked1)
            self.assertEqual('pending',doc1.storage_status)
            async with AsyncSession(bind=self.conn, expire_on_commit=False, join_transaction_mode='create_savepoint') as session:
                doc2, source2, created2, linked2 = await register_existing_pdf(
                    session, sha256=sha, size_bytes=size,
                    legacy_batch_id='c'*32, legacy_document_id='d'*32, kb_id=k1,
                )
            self.assertEqual(doc1.id, doc2.id)
            self.assertFalse(source2)
            self.assertFalse(created2)
            self.assertFalse(linked2)

        root = '/api/v1'
        page = await self.http.get(f'{root}/knowledge-bases/{k1}/documents')
        self.assertEqual(200,page.status_code,page.text)
        self.assertEqual(1,page.json()['total'])
        self.assertEqual(sha,page.json()['items'][0]['sha256'])
        result = await self.http.patch(f'{root}/documents/{doc1.id}',json={'title':'PPG Paper','page_count':12})
        self.assertEqual(200,result.status_code,result.text)
        self.assertEqual('PPG Paper', result.json()['title'])
        self.assertEqual(12,result.json()['page_count'])
        linked = await self.http.put(f'{root}/knowledge-bases/{k2}/documents/{doc1.id}')
        self.assertEqual(201,linked.status_code,linked.text)
        self.assertTrue(linked.json()['created'])
        again = await self.http.put(f'{root}/knowledge-bases/{k2}/documents/{doc1.id}')
        self.assertEqual(200,again.status_code,again.text)
        self.assertFalse(again.json()['created'])
        unlinked = await self.http.delete(f'{root}/knowledge-bases/{k1}/documents/{doc1.id}')
        self.assertEqual(204,unlinked.status_code,unlinked.text)
        remain = await self.http.get(f'{root}/knowledge-bases/{k2}/documents')
        self.assertEqual(1,remain.json()['total'])
        cleared = await self.http.get(f'{root}/knowledge-bases/{k1}/documents')
        self.assertEqual(0,cleared.json()['total'])
        invalid = await self.http.patch(f'{root}/documents/{doc1.id}',json={'page_count':0})
        self.assertEqual(422,invalid.status_code)
        # Test modifications disappear when self.outer is rolled back.
