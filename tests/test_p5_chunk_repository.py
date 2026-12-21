import hashlib
import unittest
from types import SimpleNamespace
from uuid import uuid4
from app.services.chunk_repository import _read_minio_artifact_verified
from app.models.business import Base as LegacyBase
from app.models.chunks import ChunkBase, ChunkBuild, DocumentChunk


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload
        self.closed = False
        self.released = False

    def stream(self, n):
        for i in range(0, len(self.payload), 3):
            yield self.payload[i:i + 3]

    def close(self):
        self.closed = True

    def release_conn(self):
        self.released = True


class FakeClient:
    def __init__(self, payload):
        self.response = FakeResponse(payload)

    def get_object(self, bucket, object_key):
        assert bucket == 'cdp-artifacts'
        return self.response


class RepositoryOfflineTests(unittest.TestCase):
    def test_p1_metadata_unmodified(self):
        from tests.test_p1_schema import business_tables, EXPECTED
        self.assertEqual(business_tables(), EXPECTED)
        self.assertTrue(set(ChunkBase.metadata.tables).isdisjoint(LegacyBase.metadata.tables))
        self.assertEqual(set(ChunkBase.metadata.tables), {"chunk_builds", "document_chunks"})

    def test_verified_final_markdown(self):
        payload = '# 标题\n\nText.'.encode()
        artifact = SimpleNamespace(bucket='cdp-artifacts', object_key='foo',
                                   size_bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())
        client = FakeClient(payload)
        self.assertEqual(_read_minio_artifact_verified(client, artifact), '# 标题\n\nText.')
        self.assertTrue(client.response.closed and client.response.released)

    def test_sha_mismatch_is_fail_closed(self):
        payload = b'# hello'
        artifact = SimpleNamespace(bucket='cdp-artifacts', object_key='foo',
                                   size_bytes=len(payload), sha256='0' * 64)
        client = FakeClient(payload)
        with self.assertRaisesRegex(ValueError, 'SHA256'):
            _read_minio_artifact_verified(client, artifact)
        self.assertTrue(client.response.closed and client.response.released)

    def test_size_mismatch_is_fail_closed(self):
        payload = b'# hello'
        artifact = SimpleNamespace(bucket='cdp-artifacts', object_key='foo',
                                   size_bytes=len(payload)-1, sha256=hashlib.sha256(payload).hexdigest())
        client = FakeClient(payload)
        with self.assertRaisesRegex(ValueError, 'SIZE_MISMATCH'):
            _read_minio_artifact_verified(client, artifact)
        self.assertTrue(client.response.closed and client.response.released)


if __name__ == '__main__':
    unittest.main()
