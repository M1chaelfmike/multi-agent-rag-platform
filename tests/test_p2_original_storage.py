"""P2-01 local/no-network tests. No real MinIO or PostgreSQL required."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from uuid import uuid4

from app.services.original_pdf_storage import (
    LocalOriginal, content_key, ensure_bucket, inventory_from_local_tasks,
    upload_or_verify_original, validate_bucket_name, verify_remote,
)


class FakeResponse:
    def __init__(self, data: bytes):
        self.data=data
        self.closed=False
        self.released=False
    def stream(self, chunk_size):
        yield from (self.data[i:i+chunk_size] for i in range(0,len(self.data),chunk_size))
    def close(self): self.closed=True
    def release_conn(self): self.released=True


class MissingKey(Exception):
    pass


class FakeMinio:
    def __init__(self):
        self.buckets=set()
        self.objects={}
        self.puts=0
        self.last_response=None
    def bucket_exists(self, bucket): return bucket in self.buckets
    def make_bucket(self, bucket): self.buckets.add(bucket)
    def stat_object(self,bucket,key):
        if (bucket,key) not in self.objects: raise MissingKey()
        return object()
    def put_object(self,bucket,key,stream,length,content_type,metadata):
        if (bucket,key) in self.objects: raise AssertionError('Unexpected overwrite')
        data=stream.read()
        if len(data)!=length or content_type!='application/pdf':
            raise AssertionError('Incorrect upload')
        self.objects[(bucket,key)]=data
        self.puts+=1
    def get_object(self,bucket,key):
        self.last_response=FakeResponse(self.objects[(bucket,key)])
        return self.last_response


class OriginalPdfOfflineTests(unittest.TestCase):
    def test_key_is_deterministic_and_invalid_is_rejected(self):
        sha='a'*64
        self.assertEqual(f'sources/sha256/aa/{sha}.pdf',content_key(sha))
        for val in ('../../x','ABC', 'a'*63):
            with self.assertRaises(ValueError): content_key(val)

    def test_bucket_create_only_with_consent(self):
        client=FakeMinio()
        with self.assertRaises(RuntimeError): ensure_bucket(client,'cdp-originals',allow_create=False)
        self.assertEqual('CREATED',ensure_bucket(client,'cdp-originals',allow_create=True))
        self.assertEqual('EXISTING',ensure_bucket(client,'cdp-originals',allow_create=False))
        with self.assertRaises(ValueError): validate_bucket_name('../bad')

    def test_repeated_original_is_uploaded_once_and_verified(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'sample.pdf'
            data=b'%PDF-1.4\n'+b'a'*300
            p.write_bytes(data)
            sha=hashlib.sha256(data).hexdigest()
            original=LocalOriginal(sha,len(data),p,3)
            client=FakeMinio(); client.buckets.add('cdp-originals')
            with patch('app.services.original_pdf_storage.is_missing_object',side_effect=lambda exc: isinstance(exc,MissingKey)):
                self.assertEqual('UPLOADED_VERIFIED',upload_or_verify_original(client,original,bucket='cdp-originals'))
                self.assertEqual('VERIFIED_EXISTING',upload_or_verify_original(client,original,bucket='cdp-originals'))
            self.assertEqual(1,client.puts)
            self.assertTrue(client.last_response.closed)
            self.assertTrue(client.last_response.released)

    def test_existing_wrong_object_refused_no_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'sample.pdf'; data=b'%PDF-1.4\n'+b'b'*42
            p.write_bytes(data); sha=hashlib.sha256(data).hexdigest()
            client=FakeMinio(); client.objects[('cdp-originals',content_key(sha))]=b'BAD'
            with self.assertRaisesRegex(ValueError,'REMOTE_CONTENT_MISMATCH'):
                upload_or_verify_original(client,LocalOriginal(sha,len(data),p,1),bucket='cdp-originals')
            self.assertEqual(0,client.puts)
            self.assertTrue(client.last_response.released)

    def test_local_changed_is_rejected_before_remote_write(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'sample.pdf'; p.write_bytes(b'%PDF-X')
            original=LocalOriginal('a'*64,5,p,1)
            client=FakeMinio()
            with self.assertRaisesRegex(ValueError,'LOCAL_CONTENT_CHANGED'):
                upload_or_verify_original(client,original,bucket='cdp-originals')
            self.assertEqual(0,client.puts)

    def test_local_inventory_three_occurrences_one_sha(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); (root/'data'/'tasks').mkdir(parents=True)
            batch=uuid4().hex
            folder=root/'data'/'uploads'/batch; folder.mkdir(parents=True)
            data=b'%PDF-1.4\nfoo'; sha=hashlib.sha256(data).hexdigest()
            docs=[]
            for i in range(3):
                doc=uuid4().hex
                (folder/f'{doc}.pdf').write_bytes(data)
                docs.append({'document_id':doc,'filename':f'paper{i}.pdf'})
            (root/'data'/'tasks'/f'{batch}.json').write_text(json.dumps({'batch_id':batch,'documents':docs}),encoding='utf-8')
            inv=inventory_from_local_tasks(root)
            self.assertEqual((1,3,1),(inv.batches,inv.occurrences,len(inv.originals)))
            self.assertEqual(sha,next(iter(inv.originals)))
            self.assertEqual(3,inv.originals[sha].occurrences)

    def test_verify_remote_mismatch_closes_response(self):
        client=FakeMinio(); client.objects[('bkt','key')]=b'content'
        with self.assertRaisesRegex(ValueError,'REMOTE_CONTENT_MISMATCH'):
            verify_remote(client,bucket='bkt',key='key',sha256='a'*64,size_bytes=7)
        self.assertTrue(client.last_response.closed)
        self.assertTrue(client.last_response.released)


if __name__=='__main__': unittest.main()
