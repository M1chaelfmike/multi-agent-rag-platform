import hashlib
import json
import math
import os
import unittest
from unittest.mock import patch

from app.services.p5_index_preflight import (
    probe_embedding, safe_endpoint_label, summarize_readiness,
    validate_embedding_result, validate_service_uri, verify_chunk_records,
)


class P5IndexPreflightTests(unittest.TestCase):
    def test_endpoint_paths_local_and_secure_remote(self):
        self.assertEqual(validate_service_uri('http://127.0.0.1:19292/v1', allow_api_path=True),
                         'http://127.0.0.1:19292/v1')
        self.assertEqual(validate_service_uri('https://api.siliconflow.cn/v1', allow_api_path=True),
                         'https://api.siliconflow.cn/v1')
        with self.assertRaises(ValueError):
            validate_service_uri('http://192.168.1.2:19292/v1', allow_api_path=True)

    def test_refuse_uri_credentials_and_query(self):
        with self.assertRaises(ValueError):
            validate_service_uri('http://user:password@127.0.0.1:19530')
        with self.assertRaises(ValueError):
            validate_service_uri('http://127.0.0.1:19530/?token=secret')
        self.assertEqual(safe_endpoint_label('http://user:password@127.0.0.1:19530/?token=x'),
                         'http://127.0.0.1:19530')

    def test_allow_only_configured_docker_http_hosts(self):
        trusted = {'CDP_P5_TRUSTED_HTTP_HOSTS': 'rag-llama-swap, MILVUS-STANDALONE'}
        with patch.dict(os.environ, trusted):
            embedding = 'http://rag-llama-swap:8080/v1'
            milvus = 'http://milvus-standalone:19530'
            self.assertEqual(validate_service_uri(embedding, allow_api_path=True), embedding)
            self.assertEqual(validate_service_uri(milvus), milvus)
            with self.assertRaisesRegex(ValueError, 'P5_PLAINTEXT_NON_LOOPBACK_URI_REFUSED'):
                validate_service_uri('http://milvus-standalone.example:19530')

    def test_validate_vector_and_expected_dim(self):
        self.assertEqual(validate_embedding_result({'data': [{'embedding': [0.1, 1.2, -3.0]}]}, 3)['dimension'], 3)
        with self.assertRaisesRegex(ValueError, 'DIMENSION_MISMATCH'):
            validate_embedding_result({'data': [{'embedding': [0.1, 1.2]}]}, 3)

    def test_reject_bad_embedding_payloads(self):
        for item in (None, [], {}, {'data': []}, {'data': [{'embedding': [math.nan]}]},
                     {'data': [{'embedding': ['0.1']}]},
                     {'data': [{'embedding': [True]}]},
                     {'data': [{'embedding': []}]}):
            with self.subTest(item=item), self.assertRaises(ValueError):
                validate_embedding_result(item)

    def test_embedding_mocktransport_only_one_request(self):
        import httpx
        seen = []

        def mock(request):
            seen.append(request)
            self.assertEqual(str(request.url), 'http://127.0.0.1:19292/v1/embeddings')
            self.assertEqual(request.headers['authorization'], 'Bearer local-key')
            self.assertEqual(json.loads(request.content)['model'], 'qwen3-embedding-0.6b')
            return httpx.Response(200, json={'data': [{'embedding': [0.1, 0.2, 0.3]}]})

        output = probe_embedding('http://127.0.0.1:19292/v1', 'qwen3-embedding-0.6b',
                                 'local-key', 5.0, transport=httpx.MockTransport(mock))
        self.assertEqual(output['dimension'], 3)
        self.assertEqual(len(seen), 1)
        self.assertNotIn('local-key', str(output))

    def test_embedding_http_failure_does_not_echo_secrets(self):
        import httpx
        def mock(request):
            return httpx.Response(401, text='Authorization Bearer sensitive-secret')
        out = probe_embedding('http://127.0.0.1:19292/v1', 'x',
                              'sensitive-secret', 5.0, transport=httpx.MockTransport(mock))
        self.assertEqual(out['status_code'], 401)
        self.assertNotIn('sensitive-secret', str(out))

    @staticmethod
    def item(index, content, kinds=None):
        return dict(chunk_index=index, chunk_text=content, char_count=len(content),
                    content_sha256=hashlib.sha256(content.encode()).hexdigest(),
                    source_start_line=1 + index, source_end_line=1 + index,
                    block_kinds=kinds or ['paragraph'], is_oversized=False)

    def test_validate_chunks(self):
        rows = [self.item(0, 'Intro'), self.item(1, '<table>row</table>', ['html_table'])]
        result = verify_chunk_records(rows, 2)
        self.assertEqual(result['chunk_count'], 2)
        self.assertEqual(result['table_chunks'], 1)

    def test_chunk_gap_or_tamper_fails_closed(self):
        with self.assertRaisesRegex(ValueError, 'INDEX_GAP'):
            verify_chunk_records([self.item(1, 'abc')], 1)
        bad = self.item(0, 'abc')
        bad['content_sha256'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'SHA_MISMATCH'):
            verify_chunk_records([bad], 1)
        with self.assertRaisesRegex(ValueError, 'COUNT_MISMATCH'):
            verify_chunk_records([self.item(0, 'ok')], 2)

    def test_ready_needs_kb_and_model_probe(self):
        pg = {'ok': True, 'selected_build': {'ok': True}, 'active_kb_links': 0}
        milvus = {'ok': True}
        embedding = {'ok': True}
        self.assertFalse(summarize_readiness(pg, milvus, embedding, probe_requested=True)
                         ['P5_02A_INDEX_PREREQUISITES_OK'])
        pg['active_kb_links'] = 1
        self.assertTrue(summarize_readiness(pg, milvus, embedding, probe_requested=True)
                        ['P5_02A_INDEX_PREREQUISITES_OK'])
        self.assertFalse(summarize_readiness(pg, milvus, embedding, probe_requested=False)
                         ['P5_02A_INDEX_PREREQUISITES_OK'])


if __name__ == '__main__':
    unittest.main()
