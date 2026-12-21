"""Mock-only P4 tests: never call a real model or MinIO."""
from __future__ import annotations
import asyncio
import base64
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import httpx
from app.services.vlm_caption_parallel import caption_markdown_images_parallel


class _Secret:
    def get_secret_value(self): return 'test-token'


class ParallelTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.batch = 'a' * 32
        self.doc = 'b' * 32
        self.settings = SimpleNamespace(
            mineru_dir=Path(self.tmp.name) / 'data' / 'mineru', VLM_MODEL='Qwen/Qwen3.8-27B',
            VLM_API_BASE_URL='https://example.invalid/v1', VLM_API_KEY=_Secret(),
            VLM_TIMEOUT_SECONDS=180, VLM_MAX_CONCURRENCY=3, VLM_MAX_RETRIES=1,
        )
        self.root = self.settings.mineru_dir / self.batch / self.doc
        img_dir = self.root / 'extracted' / 'images'
        img_dir.mkdir(parents=True)
        self.refs = [f'images/{i}.jpg' for i in range(6)]
        for i in range(6):
            (img_dir / f'{i}.jpg').write_bytes(f'img{i}'.encode())
        (self.root / 'extracted' / 'document.md').write_text('# test', encoding='utf-8')
        self._resource()
        b4 = ModuleType('app.services.vlm_caption_service')
        b4.B4_PROMPT_VERSION = 'B4-evidence-grounded-caption-v1'
        b4.B4_MAX_TOKENS = 1024
        b4.B4_RANDOM_SEED = 42
        b4._validate_hex_id = lambda s: None if len(s)==32 else (_ for _ in ()).throw(ValueError('id'))
        # Simulates the user's newer B4: prompt is composed inline, not
        # exposed as _build_prompt/_get_figure_context helpers.
        def _serial(settings, batch_id, document_id, transport=None):
            rr = settings.mineru_dir / batch_id / document_id
            manifest = json.loads((rr / 'result_manifest.json').read_text(encoding='utf-8'))
            refs = list(dict.fromkeys(manifest['markdown_image_references']))
            out = []
            with httpx.Client(base_url=settings.VLM_API_BASE_URL + '/',
                              transport=transport) as client:
                for ref in refs:
                    path = rr / 'extracted' / ref
                    payload = {'model': settings.VLM_MODEL, 'stream': False,
                               'enable_thinking': False, 'temperature': 0.0,
                               'messages': [{'role': 'user', 'content': [
                                   {'type': 'text', 'text': 'inline B4 prompt context:' + ref},
                                   {'type': 'image_url', 'image_url': {'url':
                                      'data:image/jpeg;base64,' + base64.b64encode(path.read_bytes()).decode()}}
                               ]}]}
                    response = client.post('chat/completions', json=payload)
                    response.raise_for_status()
                    item = {'image_ref': ref, 'caption': response.json()['choices'][0]['message']['content'],
                            'model': settings.VLM_MODEL, 'image_name': path.name,
                            'context_chars': 8, 'finish_reason': 'stop'}
                    out.append(item)
            result = {'batch_id': batch_id, 'document_id': document_id,
                      'status': 'completed', 'experiment': 'B4',
                      'prompt_version': b4.B4_PROMPT_VERSION,
                      'model': settings.VLM_MODEL, 'context_type': 'caption',
                      'request_parameters': {'temperature': 0.0},
                      'markdown_image_occurrences': len(manifest['markdown_image_references']),
                      'unique_image_references': len(refs), 'captioned_images': len(out),
                      'images': out}
            (rr / 'caption_manifest.json').write_text(json.dumps(result), encoding='utf-8')
            return result
        b4._p4_serial_caption_markdown_images = _serial
        b4.is_current_b4_caption_manifest = lambda manifest_path, batch_id, document_id, image_refs, model, prompt_version: (
            (lambda o: o['batch_id']==batch_id and o['document_id']==document_id
             and o['prompt_version']==prompt_version and o['model']==model
             and o['status']=='completed' and o['captioned_images']==len(dict.fromkeys(image_refs))
             and [i['image_ref'] for i in o['images']]==list(dict.fromkeys(image_refs)))(
                json.loads(manifest_path.read_text(encoding='utf-8'))))
        self.patch = patch.dict(sys.modules, {'app.services.vlm_caption_service': b4})
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def _resource(self):
        (self.root/'result_manifest.json').write_text(json.dumps({
            'batch_id':self.batch, 'document_id':self.doc,
            'markdown':'document.md', 'markdown_image_references':self.refs,
        }), encoding='utf-8')

    def _img(self, request):
        payload=json.loads(request.content)
        return base64.b64decode(payload['messages'][0]['content'][1]['image_url']['url'].split(',')[1]).decode()

    def _response(self, caption):
        return httpx.Response(200,json={'choices':[{'finish_reason':'stop','message':{'content':caption}}],
                                        'usage':{'prompt_tokens':20,'completion_tokens':5}})

    def test_three_way_concurrency_order_and_cache(self):
        state={'active':0,'peak':0,'count':0}
        async def handler(req):
            state['active']+=1
            state['peak']=max(state['peak'],state['active'])
            state['count']+=1
            await asyncio.sleep(.02 if self._img(req).endswith('0') else .05)
            state['active']-=1
            return self._response('caption '+self._img(req))
        with patch.dict('os.environ',{'VLM_MAX_CONCURRENCY':'3'}):
            out=caption_markdown_images_parallel(self.settings,self.batch,self.doc,httpx.MockTransport(handler))
        self.assertEqual(state['peak'],3)
        self.assertEqual(out['captioned_images'],6)
        self.assertEqual([e['image_ref'] for e in out['images']],self.refs)
        self.assertEqual(out['images'][0]['caption'],'caption img0')
        self.assertEqual(len(list((self.settings.mineru_dir.parent/'vlm_checkpoints'/self.batch/self.doc/'images').glob('*.json'))),6)
        out2=caption_markdown_images_parallel(self.settings,self.batch,self.doc,httpx.MockTransport(handler))
        self.assertEqual(state['count'],6)
        self.assertEqual(out2['images'],out['images'])
        self.assertEqual(json.loads((self.settings.mineru_dir.parent/'vlm_checkpoints'/self.batch/self.doc/'progress.json').read_text())['cached_images'],6)

    def test_partial_failure_preserves_success_checkpoints(self):
        state={'bad':True,'calls':{}}
        async def handler(req):
            img=self._img(req)
            state['calls'][img]=state['calls'].get(img,0)+1
            if img=='img2' and state['bad']:
                return httpx.Response(400,json={'error':'bad request'})
            return self._response('ok '+img)
        with self.assertRaisesRegex(RuntimeError,'VLM_B4_PARTIAL_FAILURE'):
            caption_markdown_images_parallel(self.settings,self.batch,self.doc,httpx.MockTransport(handler))
        self.assertEqual(len(list((self.settings.mineru_dir.parent/'vlm_checkpoints'/self.batch/self.doc/'images').glob('*.json'))),5)
        self.assertFalse((self.root/'caption_manifest.json').exists())
        state['bad']=False
        out=caption_markdown_images_parallel(self.settings,self.batch,self.doc,httpx.MockTransport(handler))
        self.assertEqual(out['captioned_images'],6)
        self.assertEqual(state['calls']['img2'],2)
        self.assertTrue(all(state['calls'][f'img{i}']==1 for i in (0,1,3,4,5)))

    def test_retry_429_and_no_retry_400(self):
        self.refs=['images/0.jpg']
        self._resource()
        state={'count':0}
        async def handler(req):
            state['count']+=1
            if state['count']==1:
                return httpx.Response(429,json={'error':'limit'})
            return self._response('good')
        with patch('app.services.vlm_caption_parallel.random.uniform',return_value=0),patch('app.services.vlm_caption_parallel.asyncio.sleep',return_value=None):
            out=caption_markdown_images_parallel(self.settings,self.batch,self.doc,httpx.MockTransport(handler))
        self.assertEqual(state['count'],2)
        self.assertEqual(out['images'][0]['caption'],'good')

    def test_changed_model_or_context_invalidates_cache(self):
        self.refs=['images/0.jpg']
        self._resource()
        state={'count':0}
        async def handler(req):
            state['count']+=1
            return self._response('ok')
        caption_markdown_images_parallel(self.settings,self.batch,self.doc,httpx.MockTransport(handler))
        self.settings.VLM_MODEL='Qwen/Qwen3-VL-8B-Instruct'
        caption_markdown_images_parallel(self.settings,self.batch,self.doc,httpx.MockTransport(handler))
        self.assertEqual(state['count'],2)

if __name__=='__main__': unittest.main()
