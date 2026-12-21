from __future__ import annotations
import asyncio
from hashlib import sha256
import unittest
from uuid import uuid4, UUID
from unittest.mock import patch

from app.services import p5_vector_search as search
from app.services.p5_vector_index import collection_for, stable_index_id, stable_vector_id


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.kb = uuid4()
        self.src = uuid4()
        self.doc = uuid4()
        self.idx = stable_index_id(self.kb, self.src)
        self.chunk = uuid4()
        self.text = 'Arrhythmia ECG monitoring accuracy is described in the research review.'
        self.hash = sha256(self.text.encode('utf-8')).hexdigest()
        self.indexes = [dict(index_id=self.idx, source_file_id=self.src, document_id=self.doc,
                             collection_name=collection_for('qwen3-embedding-0.6b', 1024),
                             embedding_model='qwen3-embedding-0.6b', embedding_dim=1024)]

    def _hit(self, **overrides):
        entity = {
            'vector_id': stable_vector_id(self.idx, 7), 'kb_id': str(self.kb),
            'index_id': str(self.idx), 'source_file_id': str(self.src),
            'document_id': str(self.doc), 'chunk_id': str(self.chunk),
            'chunk_index': 7, 'content_sha256': self.hash,
        }
        entity.update(overrides)
        return {'id': entity['vector_id'], 'distance': 0.92, 'entity': entity}

    def _search(self, results):
        class Client:
            def search(client_self, **kwargs):
                self.assertEqual(kwargs['collection_name'], self.indexes[0]['collection_name'])
                self.assertEqual(kwargs['data'], [[0.1, 0.2]])
                self.assertIn(str(self.kb), kwargs['filter'])
                self.assertIn(str(self.idx), kwargs['filter'])
                self.assertEqual(kwargs['search_params']['metric_type'], 'COSINE')
                self.assertEqual(kwargs['consistency_level'], 'Strong')
                self.assertEqual(kwargs['limit'], 5)
                self.assertNotIn('embedding', kwargs['output_fields'])
                return [results]
        return search.search_milvus(Client(), kb_id=self.kb, indexes=self.indexes,
                                    collection=self.indexes[0]['collection_name'],
                                    vector=[0.1,0.2], top_k=5)

    def test_validated_filter_never_contains_query(self):
        expression = search.build_filter(self.kb, [self.idx])
        self.assertIn('index_id in [', expression)
        self.assertNotIn('Arrhythmia', expression)
        self.assertRaises(ValueError, search.build_filter, self.kb, [])
        self.assertRaises(ValueError, search.build_filter, self.kb, ['x" || true'])

    def test_query_top_k_limits(self):
        for q, k in [('', 1), (' ', 1), ('x', 0), ('x', 21), ('x' * 8001, 1), ('valid', True)]:
            with self.subTest(q=q[:5], k=k), self.assertRaises(ValueError):
                search.validate_query(q, k)
        self.assertEqual(search.validate_query('  ECG? ', 5), 'ECG?')

    def test_correct_hit(self):
        hits = self._search([self._hit()])
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]['chunk_index'], 7)
        self.assertEqual(hits[0]['score'], .92)

    def test_empty_milvus_hits(self):
        self.assertEqual(self._search([]), [])

    def test_scope_fail_closed_wrong_kb(self):
        with self.assertRaisesRegex(ValueError, 'SCOPE_OR_METADATA'):
            self._search([self._hit(kb_id=str(uuid4()))])

    def test_scope_fail_closed_wrong_doc(self):
        with self.assertRaisesRegex(ValueError, 'SCOPE_OR_METADATA'):
            self._search([self._hit(document_id=str(uuid4()))])

    def test_scope_fail_closed_wrong_index(self):
        with self.assertRaisesRegex(ValueError, 'SCOPE_OR_METADATA'):
            self._search([self._hit(index_id=str(uuid4()))])

    def test_scope_fail_closed_wrong_source(self):
        with self.assertRaisesRegex(ValueError, 'SCOPE_OR_METADATA'):
            self._search([self._hit(source_file_id=str(uuid4()))])

    def test_scope_fail_closed_wrong_vector_id(self):
        with self.assertRaisesRegex(ValueError, 'SCOPE_OR_METADATA'):
            self._search([self._hit(vector_id=str(uuid4()))])

    def test_duplicate_hits_fail_closed(self):
        with self.assertRaisesRegex(ValueError, 'DUPLICATE'):
            self._search([self._hit(), self._hit()])

    def test_nan_score_fail_closed(self):
        hit = self._hit(); hit['distance'] = float('nan')
        with self.assertRaisesRegex(ValueError, 'SCOPE_OR_METADATA'):
            self._search([hit])

    def test_missing_entity_fail_closed(self):
        with self.assertRaisesRegex(ValueError, 'MILVUS_HIT_INVALID'):
            self._search([{'id': str(self.idx), 'distance': 0.5}])

    def test_completely_different_kb_cannot_enter_filter(self):
        other_id = stable_index_id(uuid4(), self.src)
        expression = search.build_filter(self.kb, [self.idx])
        self.assertNotIn(str(other_id), expression)

    def test_search_sql_requires_active_link_and_ready_state(self):
        from pathlib import Path
        source = (Path(__file__).resolve().parents[1] / 'app/services/p5_vector_search.py').read_text()
        for needle in ["x.status='ready'", 'JOIN knowledge_base_documents kbd',
                       "kb.status='active'", 'source_file_id=x.source_file_id',
                       'sha256(row[\'chunk_text\'].encode']:
            self.assertIn(needle, source)
        self.assertNotIn('client.insert(', source)
        self.assertNotIn('client.upsert(', source)
        self.assertNotIn('client.delete(', source)


class AsyncSearchTests(unittest.IsolatedAsyncioTestCase):
    class FakeResult:
        def __init__(self, values): self.values = values
        def scalar_one(self): return self.values
        def scalar_one_or_none(self): return self.values
        def mappings(self): return self
        def all(self): return self.values

    class FakeDB:
        def __init__(self, outputs):
            self.outputs = iter(outputs)
            self.engine = self
            self.statements = []
        async def probe(self): return {'ok': True}
        def connect(self): return self
        async def __aenter__(self): return self
        async def __aexit__(self, *args): return None
        async def execute(self, stmt, params=None):
            self.statements.append((str(stmt), params))
            return AsyncSearchTests.FakeResult(next(self.outputs))

    async def test_no_ready_index_has_no_embedding_or_milvus_calls(self):
        kb = uuid4()
        db = self.FakeDB(['20261124_0004', 'active', []])
        with patch('app.services.p5_vector_search.embed_texts') as embed, \
             patch('app.services.p5_vector_search.get_milvus') as get:
            report = await search.retrieve(db, kb_id=kb, query='ECG?', top_k=5,
                embedding_base_url='http://127.0.0.1:19292/v1', embedding_api_key='',
                milvus_uri='http://127.0.0.1:19530', milvus_token='')
        self.assertEqual(report['result'], 'NO_READY_INDEXES')
        embed.assert_not_called(); get.assert_not_called()

    async def test_inactive_kb_fails_before_model(self):
        db = self.FakeDB(['20261124_0004', 'disabled'])
        with self.assertRaisesRegex(ValueError, 'KB_NOT_ACTIVE'):
            await search.retrieve(db, kb_id=uuid4(), query='ECG?', top_k=5,
                embedding_base_url='x', embedding_api_key='', milvus_uri='x', milvus_token='')

    async def test_mixed_models_refused_before_embedding(self):
        kb = uuid4(); doc_a = uuid4(); doc_b = uuid4(); a = uuid4(); b = uuid4()
        rows = [
            dict(index_id=stable_index_id(kb, a), document_id=doc_a, source_file_id=a,
                 chunk_build_id=uuid4(), collection_name=collection_for('m1', 2),
                 embedding_model='m1', embedding_dim=2, chunk_count=1, pdf_sha256='1'*64),
            dict(index_id=stable_index_id(kb, b), document_id=doc_b, source_file_id=b,
                 chunk_build_id=uuid4(), collection_name=collection_for('m2', 2),
                 embedding_model='m2', embedding_dim=2, chunk_count=1, pdf_sha256='2'*64),
        ]
        db = self.FakeDB(['20261124_0004', 'active', rows])
        with self.assertRaisesRegex(ValueError, 'MIXED_MODELS'):
            await search.load_scope(db, kb)

    async def test_pg_source_rehydration_and_hash(self):
        kb=uuid4(); source=uuid4(); doc=uuid4(); idx=stable_index_id(kb, source)
        chunk=uuid4(); build=uuid4()
        caption = 'ECG arrhythmia and deep learning'
        content = f'> **Image description:** {caption}\n> **图片解读（AI 生成，待核验）：** 观测曲线。'
        digest=sha256(content.encode()).hexdigest()
        rows=[dict(chunk_id=chunk,chunk_index=4,chunk_text=content,content_sha256=digest,
                   heading_path=['Algorithms'],block_kinds=['paragraph'],char_count=len(content),
                   source_start_line=45,source_end_line=49,is_oversized=False,
                   index_id=idx,source_file_id=source,document_id=doc,chunk_build_id=build,
                   pdf_sha256='a'*64)]
        db=self.FakeDB([rows])
        hit=dict(vector_id=stable_vector_id(idx,4),index_id=str(idx),chunk_id=str(chunk),
                 chunk_index=4,content_sha256=digest,score=.88)
        result=await search.load_chunk_texts(db,kb,[hit])
        self.assertEqual(result[0]['text'], caption + '\n观测曲线。')
        self.assertEqual(result[0]['source_start_line'],45)
        self.assertEqual(result[0]['heading_path'],['Algorithms'])
        db2=self.FakeDB([[dict(rows[0], chunk_text='ECG tampered')]])
        with self.assertRaisesRegex(ValueError,'INTEGRITY'):
            await search.load_chunk_texts(db2,kb,[hit])

    async def test_hydration_removed_membership_fails_closed(self):
        db=self.FakeDB([[]]); hit={'chunk_id':str(uuid4())}
        with self.assertRaisesRegex(ValueError,'NOT_VISIBLE'):
            await search.load_chunk_texts(db,uuid4(),[hit])


if __name__ == '__main__':
    unittest.main()

class EndToEndMockTests(unittest.IsolatedAsyncioTestCase):
    async def test_live_shape_embedding_search_rehydrate_no_writes(self):
        from unittest.mock import patch
        kb=uuid4(); source=uuid4(); doc=uuid4(); build=uuid4(); chunk=uuid4()
        idx=stable_index_id(kb,source)
        text_value='The ECG monitoring paper discusses wearable devices and artificial intelligence.'
        digest=sha256(text_value.encode()).hexdigest()
        collection=collection_for('qwen3-embedding-0.6b', 2)
        index_row={'index_id':idx,'source_file_id':source,'document_id':doc,
                   'chunk_build_id':build,'collection_name':collection,
                   'embedding_model':'qwen3-embedding-0.6b','embedding_dim':2,
                   'chunk_count':1,'pdf_sha256':'1'*64}
        chunk_row={'chunk_id':chunk,'chunk_index':0,'chunk_text':text_value,
                   'content_sha256':digest,'char_count':len(text_value),
                   'heading_path':['Wearable Devices'],'block_kinds':['paragraph'],
                   'source_start_line':33,'source_end_line':35,'is_oversized':False,
                   'index_id':idx,'source_file_id':source,'document_id':doc,
                   'chunk_build_id':build,'pdf_sha256':'1'*64}
        db=AsyncSearchTests.FakeDB(['20261124_0004','active',[index_row],[chunk_row]])

        class MockMilvus:
            calls=0
            closed=False
            def search(self, **kw):
                self.calls += 1
                self_filter = kw['filter']
                if str(kb) not in self_filter or str(idx) not in self_filter:
                    raise AssertionError('Unscoped Milvus query')
                return [[{'id':stable_vector_id(idx,0),'distance':.81,
                          'entity': {'kb_id':str(kb),'index_id':str(idx),
                                     'vector_id':stable_vector_id(idx,0),
                                     'document_id':str(doc),'source_file_id':str(source),
                                     'chunk_id':str(chunk),'chunk_index':0,
                                     'content_sha256':digest}}]]
            def close(self): self.closed=True
        milvus=MockMilvus()
        with patch('app.services.p5_vector_search.embed_texts', return_value=[[0.1,0.2]]) as embed, \
             patch('app.services.p5_vector_search.get_milvus', return_value=milvus):
            response=await search.retrieve(db,kb_id=kb,query='wearable ECG?',top_k=5,
                embedding_base_url='http://127.0.0.1:19292/v1',embedding_api_key='',
                milvus_uri='http://127.0.0.1:19530',milvus_token='')
        self.assertEqual(response['result'],'SEARCHED')
        self.assertEqual(response['ready_index_count'],1)
        self.assertEqual(response['matches'][0]['text'],text_value)
        self.assertEqual(response['matches'][0]['heading_path'],['Wearable Devices'])
        self.assertEqual(response['matches'][0]['source_start_line'],33)
        self.assertEqual(milvus.calls,1)
        self.assertTrue(milvus.closed)
        self.assertFalse(response['write_actions_performed'])
        embed.assert_called_once()
        self.assertTrue(all('SELECT' in sql for sql, _ in db.statements))
