"""Optional real PostgreSQL API integration test, strictly transactional.

Usage (PowerShell):
  $env:P1_RUN_DB_INTEGRATION='1'
  python -m unittest discover -s tests -p 'test_p1_knowledge_bases_integration.py' -v
  Remove-Item Env:P1_RUN_DB_INTEGRATION

Only tests document_rag via cdp_app, after explicit database identity probe.
All writes remain inside an outer transaction which is rolled back on cleanup.
"""
from __future__ import annotations

import os
import unittest
from uuid import UUID, uuid4

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.knowledge_bases import router
from app.db.session import DatabaseManager, get_db_session
from app.db.settings import DatabaseSettings
from app.models.business import Document, DocumentArtifact, KnowledgeBaseDocument, ProcessingRun, SourceFile


@unittest.skipUnless(os.getenv('P1_RUN_DB_INTEGRATION') == '1', 'Run explicitly with P1_RUN_DB_INTEGRATION=1')
class KnowledgeBaseDbIntegration(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.manager = DatabaseManager(DatabaseSettings())
        await self.manager.probe()
        self.conn = await self.manager.engine.connect()
        self.outer = await self.conn.begin()
        app = FastAPI()
        app.include_router(router, prefix='/api/v1')

        async def override_session():
            async with self.session() as session:
                yield session

        app.dependency_overrides[get_db_session] = override_session
        self.http = AsyncClient(transport=ASGITransport(app=app), base_url='http://test')

    def session(self):
        # Endpoint commits only release their SAVEPOINT.
        return AsyncSession(bind=self.conn, expire_on_commit=False, join_transaction_mode='create_savepoint', autoflush=False)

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

    async def test_complete_api_cycle_and_filter(self):
        prefix = '/api/v1/knowledge-bases'
        a = await self.http.post(prefix, json={'name': '  P1 Demo A  ', 'settings': {'chunk_size': 512}})
        self.assertEqual(201, a.status_code, a.text)
        self.assertEqual('P1 Demo A', a.json()['name'])
        aid = a.json()['id']
        b = await self.http.post(prefix, json={'name': 'P1 Demo B'})
        self.assertEqual(201, b.status_code, b.text)
        bid = b.json()['id']

        detail = await self.http.get(f'{prefix}/{aid}')
        self.assertEqual(200, detail.status_code, detail.text)
        self.assertEqual({'chunk_size': 512}, detail.json()['settings'])

        changed = await self.http.patch(f'{prefix}/{aid}', json={'status': 'archived', 'description': 'done'})
        self.assertEqual(200, changed.status_code, changed.text)
        self.assertEqual('archived', changed.json()['status'])
        self.assertEqual('done', changed.json()['description'])

        active = await self.http.get(prefix, params={'status': 'active'})
        self.assertEqual(200, active.status_code, active.text)
        self.assertIn(bid, [x['id'] for x in active.json()['items']])
        self.assertNotIn(aid, [x['id'] for x in active.json()['items']])

        removed = await self.http.delete(f'{prefix}/{aid}')
        self.assertEqual(204, removed.status_code, removed.text)
        self.assertEqual(404, (await self.http.get(f'{prefix}/{aid}')).status_code)
        removed2 = await self.http.delete(f'{prefix}/{bid}')
        self.assertEqual(204, removed2.status_code, removed2.text)
        # Everything is rolled back by asyncTearDown (including both creates).

    async def test_delete_indexed_library_preserves_shared_document(self):
        has_jobs = await self.conn.scalar(text("SELECT to_regclass('public.vector_index_jobs') IS NOT NULL"))
        if not has_jobs:
            self.skipTest("Requires the V5 indexing schema")
        prefix = "/api/v1/knowledge-bases"
        indexed = UUID((await self.http.post(prefix, json={"name": "Indexed fixture"})).json()["id"])
        shared = UUID((await self.http.post(prefix, json={"name": "Shared fixture"})).json()["id"])
        source, doc, run, artifact, build, index, job = (uuid4() for _ in range(7))
        values = dict(kb=indexed, source=source, doc=doc, run=run, artifact=artifact, build=build,
                      index=index, job=job, digest=source.hex * 2)
        async with self.session() as session:
            session.add(SourceFile(id=source, sha256=values["digest"], size_bytes=8))
            await session.flush()
            session.add(Document(id=doc, source_file_id=source))
            await session.flush()
            session.add_all([
                KnowledgeBaseDocument(kb_id=indexed, document_id=doc),
                KnowledgeBaseDocument(kb_id=shared, document_id=doc),
                ProcessingRun(id=run, document_id=doc, processing_fingerprint="fixture",
                              pipeline_version="test", status="completed"),
            ])
            await session.flush()
            session.add(DocumentArtifact(id=artifact, document_id=doc, processing_run_id=run,
                                         artifact_type="final_markdown", bucket="fixture",
                                         object_key=artifact.hex, sha256=values["digest"], size_bytes=8))
            await session.commit()
        await self.conn.execute(text("""
            INSERT INTO chunk_builds (id, document_id, processing_run_id, source_artifact_id,
                markdown_sha256, chunker_version, config_sha256, config_json, status, chunk_count)
            VALUES (:build, :doc, :run, :artifact, :digest, 'fixture', :digest, '{}', 'completed', 1)
        """), values)
        await self.conn.execute(text("""
            INSERT INTO knowledge_base_vector_indexes (id, knowledge_base_id, source_file_id,
                document_id, chunk_build_id, collection_name, embedding_model, embedding_dim, chunk_count, status)
            VALUES (:index, :kb, :source, :doc, :build, 'fixture', 'test', 1, 1, 'ready')
        """), values)
        await self.conn.execute(text("""
            INSERT INTO vector_index_model_configs (index_id, vector_scope_id, config)
            VALUES (:index, :instance, '{}')
        """), {**values, "instance": uuid4()})
        await self.conn.execute(text("""
            INSERT INTO vector_index_jobs (id, kb_id, source_file_id, run_id, config, status, phase)
            VALUES (:job, :kb, :source, :run, '{}', 'queued', 'queued')
        """), values)
        route = f"{prefix}/{indexed}"
        busy = await self.http.delete(route)
        self.assertEqual(409, busy.status_code, busy.text)
        self.assertEqual("KNOWLEDGE_BASE_INDEXING", busy.json()["detail"])
        await self.conn.execute(text("UPDATE vector_index_jobs SET status='failed' WHERE id=:job"), values)
        deleted = await self.http.delete(route)
        self.assertEqual(204, deleted.status_code, deleted.text)
        self.assertEqual(404, (await self.http.get(route)).status_code)
        async with self.session() as session:
            self.assertIsNotNone(await session.get(Document, doc))
            self.assertIsNotNone(await session.get(ProcessingRun, run))
            self.assertIsNotNone(await session.get(KnowledgeBaseDocument, (shared, doc)))
            self.assertIsNone(await session.get(KnowledgeBaseDocument, (indexed, doc)))
        self.assertIsNone(await self.conn.scalar(text(
            "SELECT id FROM knowledge_base_vector_indexes WHERE id=:index"), values))
        self.assertEqual(build, await self.conn.scalar(text("SELECT id FROM chunk_builds WHERE id=:build"), values))
