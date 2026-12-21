"""Regressions from actual PyMilvus output: search hit has vector_id, no id."""
import unittest
from uuid import uuid4
from hashlib import sha256
from app.services.p5_vector_search import search_milvus
from app.services.p5_vector_index import stable_index_id, stable_vector_id, collection_for

class LiveHitPrimaryKeyTests(unittest.TestCase):
    def setUp(self):
        self.kb=uuid4(); self.source=uuid4(); self.doc=uuid4(); self.idx=stable_index_id(self.kb,self.source)
        self.chunk=uuid4(); self.vid=stable_vector_id(self.idx, 3)
        self.scope=[{'index_id':self.idx,'source_file_id':self.source,'document_id':self.doc}]
        self.hit={'vector_id': self.vid, 'distance':0.88, 'entity':{
            'vector_id':self.vid, 'kb_id':str(self.kb),'index_id':str(self.idx),
            'source_file_id':str(self.source),'document_id':str(self.doc),
            'chunk_id':str(self.chunk),'chunk_index':3,
            'content_sha256':sha256(b'ECG').hexdigest()}}

    def search(self, hit):
        class FakeClient:
            def search(self, **kwargs):
                return [[hit]]
        return search_milvus(FakeClient(), kb_id=self.kb,indexes=self.scope,
                             collection=collection_for('qwen3-embedding-0.6b',1024),
                             vector=[0.2]*1024, top_k=5)

    def test_real_milvus_vector_id_without_id(self):
        hits=self.search(self.hit)
        self.assertEqual(len(hits),1)
        self.assertEqual(hits[0]['vector_id'],self.vid)
        self.assertEqual(hits[0]['chunk_id'],str(self.chunk))

    def test_legacy_generic_id_only(self):
        self.hit['id']=self.hit.pop('vector_id')
        self.assertEqual(len(self.search(self.hit)),1)

    def test_both_ids_equal(self):
        self.hit['id']=self.vid
        self.assertEqual(len(self.search(self.hit)),1)

    def test_conflicting_top_level_ids_rejected(self):
        self.hit['id']=str(uuid4())
        with self.assertRaisesRegex(ValueError,'P5_SEARCH_HIT_SCOPE_OR_METADATA_MISMATCH'):
            self.search(self.hit)

    def test_mismatched_entity_id_rejected(self):
        self.hit['entity']['vector_id']=str(uuid4())
        with self.assertRaisesRegex(ValueError,'P5_SEARCH_HIT_SCOPE_OR_METADATA_MISMATCH'):
            self.search(self.hit)

    def test_missing_both_id_fields_rejected(self):
        self.hit.pop('vector_id')
        with self.assertRaisesRegex(ValueError,'P5_SEARCH_HIT_SCOPE_OR_METADATA_MISMATCH'):
            self.search(self.hit)

    def test_wrong_knowledge_base_rejected(self):
        self.hit['entity']['kb_id']=str(uuid4())
        with self.assertRaisesRegex(ValueError,'P5_SEARCH_HIT_SCOPE_OR_METADATA_MISMATCH'):
            self.search(self.hit)

if __name__=='__main__': unittest.main()
