from __future__ import annotations

import hashlib
import unittest
import uuid
from unittest.mock import patch
import httpx
from app.services import p5_vector_index as vi


class VectorIndexTests(unittest.TestCase):
    def test_id_and_collection_deterministic(self):
        kb = uuid.uuid4()
        src = uuid.uuid4()
        a = vi.stable_index_id(kb, src)
        self.assertEqual(a, vi.stable_index_id(kb, src))
        self.assertNotEqual(a, vi.stable_index_id(kb, uuid.uuid4()))
        self.assertEqual(vi.stable_vector_id(a, 0), vi.stable_vector_id(a, 0))
        self.assertNotEqual(vi.stable_vector_id(a, 0), vi.stable_vector_id(a, 1))
        self.assertTrue(vi.collection_for('qwen3-embedding-0.6b', 1024).startswith('cdp_vectors_d1024_'))
        self.assertNotEqual(vi.collection_for('another-model', 1024), vi.collection_for('qwen3-embedding-0.6b', 1024))

    def test_invalid_index_parameters(self):
        for model, dim in [('', 1024), ('x', 0), ('x', 65537)]:
            with self.subTest(model=model, dim=dim), self.assertRaises(ValueError):
                vi.collection_for(model, dim)
        with self.assertRaises(ValueError):
            vi.stable_vector_id(uuid.uuid4(), -1)

    def test_ordered_openai_response_even_if_reordered(self):
        result = vi.validate_embedding_batch({'data': [
            {'index': 1, 'embedding': [2, 3]}, {'index': 0, 'embedding': [1, 4]},
        ]}, 2, 2)
        self.assertEqual(result, [[1.0,4.0],[2.0,3.0]])

    def test_invalid_embedding_fails_closed(self):
        invalid = [
            {'data': [{'index': 0, 'embedding': [float('nan')]}]},
            {'data': [{'index': 0, 'embedding': [True]}]},
            {'data': [{'index': 0, 'embedding': [1]}]},
            {'data': [{'index': 0, 'embedding': [1, 2]}, {'index': 0, 'embedding': [1, 2]}]},
            {'data': [{'embedding': [1, 2]}]},
            {'data': []},
        ]
        for payload in invalid:
            with self.subTest(payload=str(payload)), self.assertRaises(ValueError):
                vi.validate_embedding_batch(payload, 1, 2)

    def test_mock_embedding_one_batch(self):
        def mock(request):
            self.assertEqual(request.url.path, '/v1/embeddings')
            self.assertEqual(request.headers['authorization'], 'Bearer test')
            return httpx.Response(200, json={'data': [{'index': 0,'embedding':[1,2]},
                                                        {'index': 1,'embedding':[3,4]}]})
        output = vi.embed_texts(['Hello','World'], base_url='http://127.0.0.1:19292/v1',
                                model='test-model',token='test',dimension=2,timeout=1,
                                transport=httpx.MockTransport(mock))
        self.assertEqual(output, [[1.0,2.0],[3.0,4.0]])

    def test_nonretry_http_failure(self):
        with self.assertRaisesRegex(ValueError, 'P5_EMBEDDING_NON_RETRIABLE_HTTP_ERROR'):
            vi.embed_texts(['abc'], base_url='http://127.0.0.1:19292/v1',
                           model='test',token='',dimension=2,timeout=1,retries=0,
                           transport=httpx.MockTransport(lambda r: httpx.Response(400, text='private error')))

    def test_retry_then_success(self):
        attempts = []
        def mock(request):
            attempts.append(1)
            return (httpx.Response(503) if len(attempts) == 1 else
                    httpx.Response(200, json={'data':[{'index':0,'embedding':[1,2]}]}))
        with patch('app.services.p5_vector_index.time.sleep'):
            vi.embed_texts(['abc'], base_url='http://127.0.0.1:19292/v1',
                           model='test',token='',dimension=2,timeout=1,retries=1,
                           transport=httpx.MockTransport(mock))
        self.assertEqual(len(attempts), 2)

    def test_verifies_milvus_membership_and_hash(self):
        build = uuid.uuid4()
        index = uuid.uuid4()
        chunk_id = uuid.uuid4()
        content = 'Some text'
        record = dict(chunk_id=chunk_id,chunk_index=0,
                      content_sha256=hashlib.sha256(content.encode()).hexdigest())
        plan = {'index_id':str(index), 'collection_name':'x', '_chunks':[record]}
        row = {'vector_id':vi.stable_vector_id(index,0),'chunk_id':str(chunk_id),
               'chunk_index':0,'content_sha256':record['content_sha256']}
        class MockMilvus:
            def __init__(self, rows): self.rows = rows
            def query(self, **kw): return self.rows
        self.assertEqual(vi.verify_milvus_rows(MockMilvus([row]),plan)['verified_vectors'],1)
        with self.assertRaisesRegex(ValueError,'MISMATCH'):
            vi.verify_milvus_rows(MockMilvus([dict(row,chunk_index=1)]),plan)
        with self.assertRaisesRegex(ValueError,'MISMATCH'):
            vi.verify_milvus_rows(MockMilvus([row,row]),plan)

    def test_unique_constraint_ddl_and_revision(self):
        import importlib.util
        from pathlib import Path
        source = Path(__file__).resolve().parents[1] / 'alembic/versions/20261124_0004_kb_vector_indexes.py'
        data = source.read_text(encoding='utf-8')
        self.assertIn("revision = '20261124_0004'", data)
        self.assertIn("down_revision = '20261124_0003'", data)
        self.assertIn("'knowledge_base_id', 'source_file_id'", data)
        self.assertIn("'uq_kb_vector_index_pdf'", data)
        self.assertIn('destructive downgrade disabled', data)

    def test_readonly_plan_uses_membership_and_sha(self):
        from pathlib import Path
        data = (Path(__file__).resolve().parents[1] / 'app/services/p5_vector_index.py').read_text()
        self.assertIn('JOIN knowledge_base_documents kbd', data)
        self.assertIn('verify_chunk_records', data)
        self.assertIn("'ALREADY_INDEXED'", data)
        self.assertIn('pg_try_advisory_lock', data)
        self.assertIn('ON CONFLICT (knowledge_base_id, source_file_id)', data)


if __name__ == '__main__':
    unittest.main()


class PublicationRetryTests(unittest.TestCase):
    def test_partial_milvus_failure_retry_uses_same_ids(self):
        """The same PDF/KB index can be safely republished after a partial failure."""
        rows = []
        for i in range(3):
            content = f'Paragraph {i} arbitrary content'
            if i == 0:
                content += '\n> **图片解读（AI 生成，待核验）：** 观测曲线。'
            if i == 2:
                content += '\n> **图片解读：** 参考曲线。\n原始文档保留讨论：AI 生成，待核验。'
            rows.append({'chunk_id': uuid.uuid4(), 'chunk_index': i,
                         'chunk_text': content, 'content_sha256': hashlib.sha256(content.encode()).hexdigest()})
        plan = {
            '_chunks': rows, 'index_id': str(uuid.uuid4()),
            'collection_name': 'cdp_test', 'embedding_dim': 2,
            'kb_id': str(uuid.uuid4()), 'source_file_id': str(uuid.uuid4()),
            'document_id': str(uuid.uuid4()),
        }

        class InMemoryMilvus:
            def __init__(self):
                self.records = {}
                self.calls = 0
                self.fail_on_second = True
            def upsert(self, *, collection_name, data):
                self.calls += 1
                if self.fail_on_second and self.calls == 2:
                    raise RuntimeError('mock failure after first successful batch')
                self.records.update({r['vector_id']: dict(r) for r in data})
                return {'upsert_count': len(data)}
            def flush(self, **kw): pass
            def query(self, **kw):
                return [{k: v for k, v in r.items() if k != 'embedding'}
                        for r in self.records.values()]
            def close(self): pass

        fake = InMemoryMilvus()
        with patch('app.services.p5_vector_index.get_milvus', return_value=fake), \
             patch('app.services.p5_vector_index.ensure_collection'), \
             patch('app.services.p5_vector_index.embed_texts', side_effect=lambda texts, **kwargs: [[0.1, 0.2]] * len(texts)) as embed:
            with self.assertRaises(RuntimeError):
                vi.publish_vectors(plan, milvus_uri='http://127.0.0.1:19530', milvus_token='',
                                   embedding_base_url='http://127.0.0.1:19292/v1',
                                   embedding_model='fake', embedding_api_key='', batch_size=2)
            self.assertEqual(len(fake.records), 2)
            fake.fail_on_second = False
            result = vi.publish_vectors(plan, milvus_uri='http://127.0.0.1:19530', milvus_token='',
                                        embedding_base_url='http://127.0.0.1:19292/v1',
                                        embedding_model='fake', embedding_api_key='', batch_size=2)
        self.assertEqual(result['verified_unique'], 3)
        self.assertEqual(len(fake.records), 3)
        self.assertEqual(len(set(fake.records)), 3)
        self.assertEqual(embed.call_args_list[-2].args[0][0], 'Paragraph 0 arbitrary content\n观测曲线。')
        self.assertEqual(embed.call_args.args[0], ['Paragraph 2 arbitrary content\n参考曲线。\n原始文档保留讨论：AI 生成，待核验。'])
