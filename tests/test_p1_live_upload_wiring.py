"""Opt-in HTTP contract tests for the historical upload route.

No actual disk writes, PostgreSQL, or MinerU. All external actions are mocked.
Set P1_LIVE_WIRED=1 to run.
"""
from datetime import datetime, timezone
import os
import unittest
from unittest.mock import patch
from uuid import uuid4

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient


@unittest.skipUnless(os.getenv('P1_LIVE_WIRED') == '1',
                     'Run after wiring with P1_LIVE_WIRED=1')
class LiveWiringHTTPTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        import app.api.documents as module
        from app.schemas.document import BatchRecord, DocumentRecord
        self.module = module
        bid, did = uuid4().hex, uuid4().hex
        self.batch = BatchRecord(
            batch_id=bid, created_at=datetime.now(timezone.utc), total_documents=1,
            documents=[DocumentRecord(document_id=did, filename='test.pdf',
                                      size_bytes=18, stored_path=f'uploads/{bid}/{did}.pdf')],
        )
        app = FastAPI()
        app.include_router(module.router, prefix='/api/v1')
        self.http = AsyncClient(transport=ASGITransport(app=app), base_url='http://test')

    async def asyncTearDown(self):
        await self.http.aclose()

    async def test_success_registers_before_enqueue(self):
        events=[]
        async def save(*args, **kw):
            events.append('saved')
            return self.batch
        async def register(*args, **kw):
            events.append('registered')
            return {'batches':1}
        async def enqueue(*args, **kw):
            events.append('enqueued')
        with patch.object(self.module,'run_in_threadpool',side_effect=save), \
             patch.object(self.module,'register_saved_upload_batch',side_effect=register,create=False), \
             patch.object(self.module,'schedule_uploaded_batch',side_effect=enqueue):
            response=await self.http.post('/api/v1/documents/upload',
                        files={'files':('test.pdf', b'%PDF-1.4\nsomething', 'application/pdf')})
        self.assertEqual(201,response.status_code,response.text)
        self.assertEqual(['saved','registered','enqueued'],events)

    async def test_database_failure_does_not_enqueue(self):
        events=[]
        async def save(*args, **kw):
            events.append('saved')
            return self.batch
        async def register(*args, **kw):
            events.append('db_failed')
            raise RuntimeError('simulated DB outage')
        async def enqueue(*args, **kw):
            events.append('enqueued')
        with patch.object(self.module,'run_in_threadpool',side_effect=save), \
             patch.object(self.module,'register_saved_upload_batch',side_effect=register,create=False), \
             patch.object(self.module,'schedule_uploaded_batch',side_effect=enqueue):
            response=await self.http.post('/api/v1/documents/upload',
                        files={'files':('test.pdf', b'%PDF-1.4\nsomething', 'application/pdf')})
        self.assertEqual(503,response.status_code,response.text)
        self.assertEqual(['saved','db_failed'],events)
        self.assertEqual(self.batch.batch_id,response.json()['detail']['batch_id'])
