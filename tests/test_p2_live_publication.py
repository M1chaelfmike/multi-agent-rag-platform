"""P2-03 offline checks; no Postgres, MinIO, MinerU or PDF processing."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from uuid import uuid4

from app.services.legacy_artifact_storage import ArtifactSpec, CompletedInstance
from app.services.live_artifact_publication import (
    SCHEMA_VERSION, find_completed_instance, live_key, make_live_manifest,
    stable_live_run_id, to_live_specs,
)


class LivePublicationOffline(unittest.TestCase):
    def fixture(self):
        b, u = uuid4(), uuid4()
        run = stable_live_run_id(b, u)
        local = ArtifactSpec('final_markdown', 'outputs/final.md', None,
                             hashlib.sha256(b'x').hexdigest(), 1,
                             'cdp-artifacts', 'legacy/foo', 'text/markdown')
        img = ArtifactSpec('legacy_referenced_image', 'legacy_minio/images/a.jpg', None,
                           hashlib.sha256(b'pic').hexdigest(), 3,
                           'complex-document-assets', f'documents/{b.hex}/{u.hex}/images/a.jpg', 'image/jpeg')
        return CompletedInstance(b, u, 0, hashlib.sha256(b'pdf').hexdigest(),
                                 uuid4(), '2.0', 'needs_review', (local,), (img,))

    def test_stable_live_run_namespace(self):
        inst = self.fixture()
        self.assertEqual(stable_live_run_id(inst.batch_id, inst.legacy_document_id),
                         stable_live_run_id(inst.batch_id, inst.legacy_document_id))
        self.assertNotEqual(inst.run_id, stable_live_run_id(inst.batch_id, inst.legacy_document_id))
        self.assertTrue(live_key(inst.legacy_document_id, uuid4(), 'mineru/result.zip').startswith('live-instances/'))
        with self.assertRaises(ValueError):
            live_key(inst.legacy_document_id, uuid4(), 'wrong/name')

    def test_live_specs_rekey_only_local_files(self):
        inst = self.fixture()
        updated, all_specs = to_live_specs(inst)
        self.assertEqual(2, len(all_specs))
        self.assertTrue(all_specs[0].key.startswith('live-instances/'))
        self.assertEqual(inst.legacy_images[0].key, all_specs[1].key)
        self.assertEqual(updated.run_id, stable_live_run_id(inst.batch_id, inst.legacy_document_id))

    def test_deterministic_sealed_manifest_never_reusable(self):
        inst = self.fixture()
        updated, specs = to_live_specs(inst)
        doc = uuid4()
        spec, raw = make_live_manifest(updated, doc, specs)
        again, same = make_live_manifest(updated, doc, specs)
        self.assertEqual((spec, raw), (again, same))
        self.assertEqual(spec.sha256, hashlib.sha256(raw).hexdigest())
        payload = json.loads(raw)
        self.assertEqual(SCHEMA_VERSION, payload['schema_version'])
        self.assertFalse(payload['reuse_eligible'])
        self.assertEqual(2, len(payload['artifacts']))
        self.assertNotIn('artifact_manifest', [x['artifact_type'] for x in payload['artifacts']])
        with self.assertRaisesRegex(ValueError, 'Duplicate object keys'):
            make_live_manifest(updated, doc, (specs[0], specs[0]))

    def test_completed_scanner_refuses_invalid_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                find_completed_instance(Path(tmp), '../bad', 'a'*32)

    def test_no_auth_or_secret_in_manifest(self):
        inst = self.fixture()
        updated, specs = to_live_specs(inst)
        payload = make_live_manifest(updated, uuid4(), specs)[1]
        for sensitive in (b'PASSWORD', b'VLM_API_KEY', b'MINIO_SECRET_KEY'):
            self.assertNotIn(sensitive, payload)


if __name__ == '__main__':
    unittest.main()
