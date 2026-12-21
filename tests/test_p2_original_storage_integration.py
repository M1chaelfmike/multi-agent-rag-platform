"""Opt-in P2-01 SQL test; MinIO is mocked, PostgreSQL writes rolled back.

P1_RUN_DB_INTEGRATION=1 is required. Never writes MinIO objects or changes
persistent rows. Uses a unique synthetic PDF in a temporary directory.
"""
import hashlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import DatabaseManager
from app.db.settings import DatabaseSettings
from app.models.business import SourceFile
from app.services.original_pdf_storage import (
    LocalOriginal, confirm_inventory_matches_database, LocalInventory,
    content_key, publish_original,
)


class MemoryMinio:
    def __init__(self, data):
        self.data=data
        self.objects={}
    def stat_object(self,bucket,key):
        if (bucket,key) not in self.objects:
            raise KeyError(key)
    def put_object(self,bucket,key,stream,length,content_type,metadata):
        obj=stream.read()
        if len(obj)!=length: raise ValueError('wrong content')
        self.objects[(bucket,key)]=obj
    def get_object(self,bucket,key):
        data=self.objects[(bucket,key)]
        class Reply:
            def stream(self,chunk_size): yield data
            def close(self): pass
            def release_conn(self): pass
        return Reply()


@unittest.skipUnless(os.getenv('P1_RUN_DB_INTEGRATION')=='1','Set P1_RUN_DB_INTEGRATION=1')
class P2OriginalDBIntegration(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.manager=DatabaseManager(DatabaseSettings())
        self.conn=None
        self.outer=None
        try:
            await self.manager.probe()
            self.conn=await self.manager.engine.connect()
            self.outer=await self.conn.begin()
        except BaseException:
            if self.conn is not None: await self.conn.close()
            await self.manager.dispose()
            raise

    async def asyncTearDown(self):
        try:
            if self.outer and self.outer.is_active: await self.outer.rollback()
        finally:
            if self.conn is not None: await self.conn.close()
            await self.manager.dispose()

    def session(self):
        return AsyncSession(bind=self.conn,expire_on_commit=False,join_transaction_mode='create_savepoint')

    async def test_verified_remote_publishes_source_status(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'test.pdf'
            data=b'%PDF-1.4\nP2 original test '+uuid4().bytes
            p.write_bytes(data)
            sha=hashlib.sha256(data).hexdigest()
            original=LocalOriginal(sha,len(data),p,1)
            async with self.session() as session:
                session.add(SourceFile(id=uuid4(),sha256=sha,size_bytes=len(data),mime_type='application/pdf',storage_status='pending'))
                await session.commit()
            fake=MemoryMinio(data)
            with patch('app.services.original_pdf_storage.is_missing_object',side_effect=lambda exc: isinstance(exc,KeyError)):
                async with self.session() as session:
                    async with session.begin():
                        outcome=await publish_original(session,fake,original,bucket='cdp-originals')
            self.assertEqual('UPLOADED_VERIFIED',outcome)
            async with self.session() as session:
                row=(await session.execute(select(SourceFile).where(SourceFile.sha256==sha))).scalar_one()
                self.assertEqual(('available','cdp-originals',content_key(sha)),(row.storage_status,row.bucket,row.object_key))
            # Rollback outer transaction on tearDown; no synthetic source remains.

    async def test_wrong_remote_content_does_not_publish(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'test.pdf'; data=b'%PDF-1.4\nP2 bad remote '+uuid4().bytes
            p.write_bytes(data); sha=hashlib.sha256(data).hexdigest()
            original=LocalOriginal(sha,len(data),p,1)
            async with self.session() as s:
                s.add(SourceFile(id=uuid4(),sha256=sha,size_bytes=len(data),storage_status='pending'))
                await s.commit()
            fake=MemoryMinio(data)
            fake.objects[('cdp-originals',content_key(sha))]=b'corruption'
            with self.assertRaisesRegex(ValueError,'REMOTE_CONTENT_MISMATCH'):
                async with self.session() as session:
                    async with session.begin():
                        await publish_original(session,fake,original,bucket='cdp-originals')
            async with self.session() as s:
                row=(await s.execute(select(SourceFile).where(SourceFile.sha256==sha))).scalar_one()
                self.assertEqual('pending',row.storage_status)


if __name__=='__main__': unittest.main()
