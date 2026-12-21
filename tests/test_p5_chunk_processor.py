import hashlib
import unittest
from app.services.chunk_processor import (
    ChunkConfig, parse_blocks, chunk_markdown, preview_stats,
)


class ChunkProcessorTests(unittest.TestCase):
    def test_heading_path_section_isolation(self):
        text = '# Intro\n\nAlpha.\n\n## Details\n\nBeta.\n\n# Results\n\nGamma.'
        chunks = chunk_markdown(text, ChunkConfig(max_chars=200, min_chars=50))
        self.assertEqual(len(chunks), 3)
        self.assertEqual(chunks[0].heading_path, ('Intro',))
        self.assertEqual(chunks[1].heading_path, ('Intro', 'Details'))
        self.assertEqual(chunks[2].heading_path, ('Results',))
        self.assertIn('## Details', chunks[1].text)

    def test_table_not_split_and_citation_lines(self):
        text = '# Report\n\n| A | B |\n| --- | --- |\n| 95.17% | 92.31% |\n\nEnd.'
        blocks = parse_blocks(text)
        table = [x for x in blocks if x.kind == 'table']
        self.assertEqual(len(table), 1)
        self.assertEqual(table[0].start_line, 3)
        self.assertEqual(table[0].end_line, 5)
        self.assertIn('95.17%', table[0].text)

    def test_fenced_code_never_split_on_fake_headings(self):
        text = '# Code\n\n```python\n# Not a Markdown heading\nx = 1\n```\n\nDone.'
        blocks = parse_blocks(text)
        self.assertEqual([b.kind for b in blocks], ['heading', 'fence', 'paragraph'])
        self.assertIn('# Not a Markdown heading', blocks[1].text)

    def test_image_caption_kept_together(self):
        text = '# Figures\n\n![plot](a.png)\nFigure 1. Heart rate values\n\nAfter.'
        blocks = parse_blocks(text)
        image = [b for b in blocks if b.kind == 'image']
        self.assertEqual(len(image), 1)
        self.assertIn('Figure 1.', image[0].text)

    def test_vlm_caption_after_blank_attached(self):
        text = '# Figures\n\n![img](x.png)\n\n**Image caption**: The plot shows a peak.\nAdditional explanation.\n\nEnd.'
        blocks = parse_blocks(text)
        images = [b for b in blocks if b.kind == 'image']
        self.assertEqual(len(images), 1)
        self.assertIn('Additional explanation.', images[0].text)

    def test_long_paragraph_is_split_and_bounded(self):
        text = '# Long\n\n' + ('Sentence with content. ' * 150)
        chunks = chunk_markdown(text, ChunkConfig(max_chars=220, min_chars=75))
        self.assertGreater(len(chunks), 2)
        self.assertTrue(all(len(c.text) <= 220 for c in chunks))
        self.assertTrue(all(c.heading_path == ('Long',) for c in chunks))

    def test_atomic_table_oversized_reported(self):
        text = '# T\n\n| A | B |\n| --- | --- |\n' + '\n'.join('| ' + str(i) + ' | ' + ('x' * 30) + ' |' for i in range(20))
        chunks = chunk_markdown(text, ChunkConfig(max_chars=200, min_chars=25))
        self.assertTrue(any(c.is_oversized for c in chunks))
        self.assertEqual(preview_stats(chunks)['oversized_count'], 1)
        self.assertIn('| 19 |', '\n'.join(c.text for c in chunks))

    def test_same_source_same_chunks_and_hash(self):
        text = '# Title\n\nParagraph.\n\n![x](url)\nFigure 2. Label'
        config = ChunkConfig()
        a, b = chunk_markdown(text, config), chunk_markdown(text, config)
        self.assertEqual(a, b)
        self.assertEqual(a[0].content_sha256, hashlib.sha256(a[0].text.encode()).hexdigest())
        self.assertEqual(config.fingerprint(), ChunkConfig().fingerprint())
        self.assertNotEqual(config.fingerprint(), ChunkConfig(max_chars=1800).fingerprint())

    def test_empty_markdown(self):
        self.assertEqual(chunk_markdown('  \n\n'), [])

    def test_validation(self):
        with self.assertRaises(ValueError):
            ChunkConfig(max_chars=100)
        with self.assertRaises(ValueError):
            ChunkConfig(max_chars=200, min_chars=300)

    def test_html_table_atomic(self):
        text = '# T\n\n<table>\n<tr><td>A</td></tr>\n</table>\n\nFin.'
        blocks = parse_blocks(text)
        self.assertEqual([x.kind for x in blocks], ['heading', 'html_table', 'paragraph'])


if __name__ == '__main__':
    unittest.main()
