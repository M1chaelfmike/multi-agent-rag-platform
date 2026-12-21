"""P2-02 offline tests: zero PostgreSQL/MinIO side effects."""
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from uuid import uuid4

from app.services.legacy_artifact_storage import (
    ArtifactSpec, artifact_key, file_hash, manifest_artifact, scan_completed_artifacts,
    stable_run_id, upload_or_verify_file, upload_or_verify_bytes,
)


class FakeRemote:
    def __init__(self):
        self.objects = {}
        self.put_count = 0
    def stat_object(self, bucket, key):
        if (bucket, key) not in self.objects:
            raise KeyError(key)
    def put_object(self, bucket, key, data, length, content_type, metadata):
        raw = data.read()
        if len(raw) != length:
            raise ValueError('length mismatch')
        self.objects[bucket, key] = raw
        self.put_count += 1
    def get_object(self, bucket, key):
        raw = self.objects[bucket, key]
        class Response:
            def stream(self, size):
                yield raw
            def close(self): pass
            def release_conn(self): pass
        return Response()


def write_json(p, data):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')


def fixture(root, *, broken=False, completed=True):
    batch_id = uuid4().hex
    doc_id = uuid4().hex
    original = b'%PDF-1.4\nArtifact test'+uuid4().bytes
    sha = hashlib.sha256(original).hexdigest()
    pdf = root / 'data' / 'uploads' / batch_id / (doc_id+'.pdf')
    pdf.parent.mkdir(parents=True)
    pdf.write_bytes(original)
    write_json(root/'data'/'tasks'/(batch_id+'.json'), {
        'batch_id': batch_id, 'documents': [{'document_id': doc_id, 'filename':'example.pdf',
                                             'size_bytes':len(original)}]})
    m = root/'data'/'mineru'/batch_id/doc_id
    o = root/'data'/'outputs'/batch_id/doc_id
    write_json(o/'pipeline_state.json', {'status': 'completed' if completed else 'failed'})
    write_json(o/'quality_report.json', {'quality_status':'needs_review'})
    (o/'final.md').write_text('Some result ![](images/a.jpg)',encoding='utf-8')
    (m/'result.zip').parent.mkdir(parents=True,exist_ok=True)
    (m/'result.zip').write_bytes(b'zip test')
    write_json(m/'result_manifest.json', {'batch_id':batch_id,'document_id':doc_id,
                    'processor_version':'2.0','markdown_image_references':['images/a.jpg']})
    write_json(m/'caption_manifest.json', {'batch_id':batch_id,'document_id':doc_id,
                    'status':'completed','images':[{'image_ref':'images/a.jpg','caption':'a'}]})
    write_json(m/'minio_manifest.json', {'batch_id':batch_id,'document_id':doc_id,
                    'bucket':'complex-document-assets','image_count':1,
                    'images':[{'source':'images/a.jpg','object_key':f'documents/{batch_id}/{doc_id}/images/a.jpg',
                               'sha256':hashlib.sha256(b'foo').hexdigest(),'size_bytes':3}]})
    write_json(m/'extracted'/'x'/'vlm'/'foo_content_list_v2.json', {'foo':1})
    write_json(m/'extracted'/'x'/'vlm'/'foo_middle.json', {'foo':2})
    (m/'extracted'/'x'/'vlm'/'image.jpg').write_bytes(b'img')
    if broken:
        (m/'result.zip').unlink()
    return batch_id,doc_id


class ArtifactOffline(unittest.TestCase):
    def test_scan_completed_and_classify(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            batch,doc=fixture(root)
            inventory=scan_completed_artifacts(root)
            self.assertEqual((1, 0, 0), (len(inventory.instances), inventory.skipped, len(inventory.errors)))
            item=inventory.instances[0]
            self.assertEqual(1, len(item.legacy_images))
            self.assertIn('content_list_v2', {x.kind for x in item.files})
            self.assertIn('middle_json', {x.kind for x in item.files})
            spec, payload=manifest_artifact(item,uuid4(),'cdp-artifacts')
            self.assertEqual('artifact_manifest',spec.kind)
            self.assertEqual(spec.sha256,hashlib.sha256(payload).hexdigest())
            self.assertFalse(json.loads(payload)['reuse_eligible'])

    def test_missing_required_artifact_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);fixture(root,broken=True)
            inventory=scan_completed_artifacts(root)
            self.assertEqual(0,len(inventory.instances))
            self.assertEqual(1,len(inventory.errors))

    def test_noncompleted_skipped_not_migrated(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);fixture(root,completed=False)
            inventory=scan_completed_artifacts(root)
            self.assertEqual((0,1,0),(len(inventory.instances),inventory.skipped,len(inventory.errors)))

    def test_files_hash_and_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'foo.md';p.write_text('中文',encoding='utf-8')
            h,n=file_hash(p)
            self.assertEqual(n,len('中文'.encode('utf-8')))
            self.assertEqual(h,hashlib.sha256('中文'.encode('utf-8')).hexdigest())
            one,two=uuid4(),uuid4()
            self.assertEqual(artifact_key(one,two,'mineru','a/b.txt'),artifact_key(one,two,'mineru','a/b.txt'))
            self.assertNotEqual(artifact_key(one,two,'mineru','a/b.txt'),artifact_key(one,two,'mineru','a/c.txt'))
            with self.assertRaises(ValueError): artifact_key(one,two,'mineru','../../sneaky')
            self.assertEqual(stable_run_id(one,two),stable_run_id(one,two))

    def test_upload_verification_and_idempotency(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'final.md';p.write_bytes(b'valid markdown')
            sha,n=file_hash(p)
            spec=ArtifactSpec('final_markdown','outputs/final.md',p,sha,n,
                              'cdp-artifacts','test/key','text/markdown')
            client=FakeRemote()
            with patch('app.services.legacy_artifact_storage.is_missing_object',side_effect=lambda exc:isinstance(exc,KeyError)):
                self.assertEqual('UPLOADED_VERIFIED',upload_or_verify_file(client,spec))
                self.assertEqual('VERIFIED_EXISTING',upload_or_verify_file(client,spec))
                self.assertEqual(1,client.put_count)
                client.objects[spec.bucket,spec.key]=b'wrong bytes'
                with self.assertRaisesRegex(ValueError,'REMOTE_CONTENT_MISMATCH'):
                    upload_or_verify_file(client,spec)
                self.assertEqual(1,client.put_count)

    def test_local_changed_refused_without_upload(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'final.md';p.write_bytes(b'correct')
            sha,n=file_hash(p)
            spec=ArtifactSpec('final_markdown','outputs/final.md',p,sha,n,'cdp-artifacts','test/key','text/markdown')
            p.write_bytes(b'changed')
            client=FakeRemote()
            with self.assertRaisesRegex(ValueError,'LOCAL_ARTIFACT_CHANGED'):
                upload_or_verify_file(client,spec)
            self.assertEqual(0,client.put_count)

    def test_manifest_upload_is_immutable(self):
        data=b'{"version":1}'
        spec=ArtifactSpec('artifact_manifest','generated/artifact_manifest.json',None,
                          hashlib.sha256(data).hexdigest(),len(data),'cdp-artifacts','manifest.json','application/json')
        client=FakeRemote()
        with patch('app.services.legacy_artifact_storage.is_missing_object',side_effect=lambda exc:isinstance(exc,KeyError)):
            self.assertEqual('UPLOADED_VERIFIED',upload_or_verify_bytes(client,spec,data))
            self.assertEqual('VERIFIED_EXISTING',upload_or_verify_bytes(client,spec,data))
            self.assertEqual(1,client.put_count)

    def test_invalid_legacy_mapping_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);batch,doc=fixture(root)
            m=root/'data'/'mineru'/batch/doc/'minio_manifest.json'
            data=json.loads(m.read_text(encoding='utf-8'))
            data['images'][0]['object_key']='hijacked/key'
            write_json(m,data)
            got=scan_completed_artifacts(root)
            self.assertEqual(1,len(got.errors))

if __name__=='__main__': unittest.main()
