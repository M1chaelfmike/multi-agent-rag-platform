import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase

import httpx

from app.core.config import Settings
from app.services.chunk_processor import chunk_markdown
from app.services.markdown_finalizer import without_caption_label
from app.services.table_caption_service import describe_markdown_tables


class TableCaptionTests(IsolatedAsyncioTestCase):
    async def test_tables_are_described_with_source_context_and_reuse_their_cache(self):
        source_text = (
            '# Results\n\nThe chart shows the measured signal at each time.\n\n'
            '![](chart.png)\n\n<details>\n<summary>line</summary>\n\n'
            '| Time | Value |\n| --- | --- |\n| 1 | 2 |\n\n</details>\n\n'
            'Figure 1. Waveform values.\n\n# 采样数值\n\n本节列出了各时间点的采样结果。\n\n'
            '表 2：测量值。\n\n<table><tr><th>采样值</th></tr><tr><td>20</td></tr></table>\n'
        )
        calls = []

        def handler(request):
            prompt = json.loads(request.content)['messages'][0]['content']
            calls.append(prompt)
            content = 'At time 1, the value is 2.' if 'English' in prompt else '采样值为 20。'
            return httpx.Response(200, json={'choices': [{'finish_reason': 'stop', 'message': {'content': content}}]})

        settings = Settings(VLM_API_BASE_URL='https://example.invalid/v1', VLM_API_KEY='test-only')
        transport = httpx.MockTransport(handler)
        with TemporaryDirectory() as directory:
            source, output = Path(directory) / 'source.md', Path(directory) / 'output.md'
            source.write_text(source_text, encoding='utf-8')
            await describe_markdown_tables(settings, source, output, transport)
            first = output.read_text(encoding='utf-8')
            await describe_markdown_tables(settings, source, output, transport)
            self.assertEqual(first, output.read_text(encoding='utf-8'))
        self.assertEqual(len(calls), 2)
        tables = [chunk for chunk in chunk_markdown(first) if set(chunk.block_kinds) & {'table', 'html_table'}]
        self.assertEqual(len(tables), 2)
        self.assertIn('At time 1, the value is 2.', tables[0].text)
        self.assertIn('采样值为 20。', tables[1].text)
        self.assertNotIn('Table description:', without_caption_label(tables[0].text))
        self.assertNotIn('表格解读：', without_caption_label(tables[1].text))
