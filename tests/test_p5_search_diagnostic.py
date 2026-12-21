import unittest
from uuid import uuid4
from scripts.p5_diagnose_search import diagnose_hit
from app.services.p5_vector_index import stable_index_id, stable_vector_id

class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.kb=uuid4();self.source=uuid4();self.doc=uuid4();self.idx=stable_index_id(self.kb,self.source)
        self.row={'index_id':self.idx,'source_file_id':self.source,'document_id':self.doc}
        self.hit={'id':stable_vector_id(self.idx,2),'distance':0.88,'entity':{
            'vector_id':stable_vector_id(self.idx,2),'kb_id':str(self.kb),'index_id':str(self.idx),
            'source_file_id':str(self.source),'document_id':str(self.doc),'chunk_id':str(uuid4()),
            'chunk_index':2,'content_sha256':'a'*64}}
    def test_good(self):
        self.assertEqual(diagnose_hit(self.hit,self.row,self.kb)['failing_checks'],[])
    def test_invalid_id(self):
        self.hit['id']='bad'
        failures=diagnose_hit(self.hit,self.row,self.kb)['failing_checks']
        self.assertIn('hit_id_is_uuid',failures)
        self.assertIn('hit_id_matches_entity_vector_id',failures)
    def test_wrong_source(self):
        self.hit['entity']['source_file_id']=str(uuid4())
        self.assertEqual(diagnose_hit(self.hit,self.row,self.kb)['failing_checks'],['source_file_id_matches'])
    def test_missing_metadata(self):
        self.hit['entity'].pop('content_sha256')
        self.assertIn('content_sha256_has_64_chars',diagnose_hit(self.hit,self.row,self.kb)['failing_checks'])

if __name__=='__main__': unittest.main()
