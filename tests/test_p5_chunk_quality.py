"""P5-01 structure and non-destructive quality regressions."""
import unittest
from app.services.chunk_processor import (
    CHUNKER_VERSION, INITIAL_STRUCTURED_CHUNKER_VERSION, LEGACY_CHUNKER_VERSION, PARAGRAPH_REPAIR_CHUNKER_VERSION,
    ChunkConfig, chunk_markdown, parse_blocks,
)


class ChunkQualityTests(unittest.TestCase):
    def test_version_changes_existing_chunk_build_identity(self):
        self.assertEqual(CHUNKER_VERSION, 'markdown-structure-v1.4')
        self.assertEqual(ChunkConfig(version=LEGACY_CHUNKER_VERSION).fingerprint(),
                         'fc7af7b670834b7fc6d1ff3b8d237e4fc0774aaac92351d57a5429982753c19c')
        self.assertNotEqual(ChunkConfig().fingerprint(), ChunkConfig(version=LEGACY_CHUNKER_VERSION).fingerprint())
        self.assertEqual(ChunkConfig(version=INITIAL_STRUCTURED_CHUNKER_VERSION).fingerprint(),
                         'b74ecefd51a5c7c61547f5e8d4608e9748c09eacfb9b919215106edd8f528889')
        self.assertNotEqual(ChunkConfig().fingerprint(), ChunkConfig(version=PARAGRAPH_REPAIR_CHUNKER_VERSION).fingerprint())

    def test_front_page_badge_joins_actual_title_without_deletion(self):
        source = 'Review\n\n# A Wearable ECG Review\n\nIntroduction text.'
        blocks = parse_blocks(source)
        self.assertEqual(blocks[0].kind, 'heading')
        self.assertEqual(blocks[0].start_line, 1)
        self.assertIn('Review', blocks[0].text)
        self.assertIn('# A Wearable ECG Review', blocks[0].text)
        self.assertEqual(blocks[0].heading_path, ('A Wearable ECG Review',))
        chunks = chunk_markdown(source)
        self.assertTrue(all(c.text.strip() != 'Review' for c in chunks))

    def test_check_for_updates_does_not_replace_title_path(self):
        source = ('Review\n\n# A Wearable ECG Review\n\n'
                  '# check for updates\n\nCitation: Doe et al.\n\n'
                  'Abstract: This paper studies ECG.\n\n'
                  '# 1. Introduction\n\nMethods and observations.')
        chunks = chunk_markdown(source, ChunkConfig(max_chars=450, min_chars=80))
        self.assertNotIn(('check for updates',), [c.heading_path for c in chunks])
        self.assertIn('check for updates', '\n'.join(c.text for c in chunks))
        self.assertTrue(all('check for updates' not in c.heading_path for c in chunks))
        self.assertTrue(any('A Wearable ECG Review' in c.heading_path
                            and 'Abstract:' in c.text for c in chunks))
        self.assertTrue(any(c.heading_path == ('1. Introduction',) for c in chunks))

    def test_literal_body_heading_remains_when_not_frontmatter(self):
        source = '# A\n\n' + ('Paragraph.\n\n' * 100) + '# check for updates\n\nDetails.'
        blocks = parse_blocks(source)
        self.assertTrue(any(b.kind == 'heading' and b.heading_path == ('check for updates',)
                            for b in blocks))

    def test_table_cont_caption_attaches_to_html_table(self):
        source = ('# 2. Algorithms\n\nTable 1. Cont.\n\n'
                  '<table><tr><td>95.17%</td></tr></table>\n\nAfter table.')
        blocks = parse_blocks(source)
        table = [b for b in blocks if b.kind == 'html_table'][0]
        self.assertEqual(table.start_line, 3)
        self.assertEqual(table.end_line, 5)
        self.assertIn('Table 1. Cont.\n\n<table>', table.text)
        chunks = chunk_markdown(source, ChunkConfig(max_chars=200, min_chars=30))
        self.assertTrue(any('html_table' in c.block_kinds and 'Table 1. Cont.' in c.text
                            for c in chunks))
        self.assertFalse(any(c.text.strip() == 'Table 1. Cont.' for c in chunks))

    def test_unrelated_text_does_not_attach_to_table(self):
        blocks = parse_blocks('Some other statement.\n\n<table>\n<tr><td>x</td></tr>\n</table>')
        self.assertEqual([b.kind for b in blocks], ['paragraph','html_table'])

    def test_near_full_paragraph_does_not_strand_heading(self):
        paragraph = 'Long description about the measured ECG signal and algorithms. ' * 30
        chunks = chunk_markdown('# 2.3. Algorithms\n\n' + paragraph,
                                ChunkConfig(max_chars=400, min_chars=100))
        self.assertTrue(chunks[0].text.startswith('# 2.3. Algorithms\n\nLong description'))
        self.assertTrue(all(len(c.text) <= 400 for c in chunks))
        self.assertTrue(all(c.text.strip() != '# 2.3. Algorithms' for c in chunks))
        self.assertTrue(all(c.heading_path == ('2.3. Algorithms',) for c in chunks))

    def test_atomic_oversized_html_table_remains_intact(self):
        source = '# Data\n\nTable 1. Cont.\n\n<table>\n' + ('<tr><td>x</td></tr>\n'*25) + '</table>'
        chunks = chunk_markdown(source, ChunkConfig(max_chars=200, min_chars=50))
        tables = [c for c in chunks if 'html_table' in c.block_kinds]
        self.assertEqual(len(tables), 1)
        self.assertTrue(tables[0].is_oversized)
        self.assertIn('Table 1. Cont.', tables[0].text)
        self.assertEqual(tables[0].text.count('<tr>'), 25)

    def test_recursive_numbered_headings_fold_into_subsection_text(self):
        source = '# 2. System\n\n# 2.1. Diseases\n\n# 2.1.1. Arrhythmia\n\nFirst full paragraph.\n\n# 2.2. Devices\n\nSecond paragraph.'
        child, sibling = chunk_markdown(source)
        self.assertEqual(child.heading_path, ('2. System', '2.1. Diseases', '2.1.1. Arrhythmia'))
        self.assertIn('# 2. System', child.text)
        self.assertIn('### 2.1.1. Arrhythmia', child.text)
        self.assertIn('First full paragraph.', child.text)
        self.assertEqual(sibling.heading_path, ('2. System', '2.2. Devices'))

    def test_long_paragraph_splits_on_full_sentences_and_does_not_overlap(self):
        sentences = ['First sentence has a decimal such as 2.5 and abbreviations e.g. sample values. ',
                     'The second sentence ' + 'includes additional detail ' * 4 + 'at the end. ',
                     'The third sentence stays complete, too.']
        next_paragraph = 'A much shorter paragraph remains complete even when there is little room in the preceding chunk.'
        source = ''.join(sentences) + '\n\n' + next_paragraph
        chunks = chunk_markdown(source, ChunkConfig(max_chars=200, min_chars=25))
        self.assertEqual(chunks[0].text, sentences[0].strip())
        self.assertEqual(chunks[1].text, (sentences[1] + sentences[2]).strip())
        self.assertEqual(chunks[2].text, next_paragraph)
        single_sentence = 'A single sentence with ' + 'more words ' * 30 + 'at the end.'
        only, = chunk_markdown(single_sentence, ChunkConfig(max_chars=200, min_chars=25))
        self.assertEqual(only.text, single_sentence)
        self.assertTrue(only.is_oversized)

    def test_figures_and_tables_include_their_annotations_without_unrelated_prose(self):
        source = ('# Report\n\nIntroduction.\n\n'
                  '![](chart.png)\n\n> **图片解读（AI 生成，待核验）：** 波形解读。\n\n'
                  '<details>\n<summary>line</summary>\n\n| Time | Value |\n| --- | --- |\n| 1 | 2 |\n\n'
                  '> **Table description:** Values by time.\n\n</details>\n\n'
                  'Figure 1. Waveform summary.\n\nMore paper text.\n\n'
                  'Table 1. Signal readings.\n\n<table><tr><td>A</td></tr></table>\n\n'
                  '> **表格解读：** 表格内容。\n\nTable 1. Cont.\n\n<table><tr><td>B</td></tr></table>')
        _, image, chart_table, _, table, continuation = chunk_markdown(source)
        self.assertEqual(image.block_kinds, ('image',))
        self.assertIn('Figure 1. Waveform summary.', image.text)
        self.assertIn('波形解读。', image.text)
        self.assertNotIn('More paper text.', image.text)
        self.assertNotIn('| Time |', image.text)
        self.assertEqual(chart_table.heading_path, ('Report', 'Figure 1. Waveform summary.'))
        self.assertIn('Values by time.', chart_table.text)
        self.assertIn('Table 1. Signal readings.', table.text)
        self.assertIn('表格内容。', table.text)
        self.assertIn('Table 1. Signal readings.', continuation.text)
        self.assertIn('<td>B</td>', continuation.text)

    def test_wrap_from_pdf_page_is_rejoined_before_packing(self):
        source = ('# Wearables\n\n' + 'A complete lead sentence. ' * 5 + '\n\n'
                  'The latest recorder was tested with a registration-\n\n'
                  'only, single-center trial for monitoring.\n\n'
                  'The estimated prevalence was\n\n'
                  'reported by the researchers.\n\n'
                  'ordinary paragraph after a full stop.')
        chunks = chunk_markdown(source, ChunkConfig(max_chars=200, min_chars=25))
        result = '\n\n'.join(chunk.text for chunk in chunks)
        complete = [chunk for chunk in chunks if 'registration-only, single-center trial for monitoring.' in chunk.text]
        self.assertEqual(len(complete), 1)
        self.assertLessEqual(complete[0].start_line, 5)
        self.assertGreaterEqual(complete[0].end_line, 7)
        self.assertIn('The estimated prevalence was reported by the researchers.', result)
        self.assertIn('researchers.\n\nordinary paragraph', result)

    def test_sentence_split_preserves_line_mapping_after_page_rejoin(self):
        left = 'One extended sentence ' + 'explaining the procedure ' * 9 + 'ends in a registration-'
        right = 'only trial. This is a second, separate sentence.'
        first, second = chunk_markdown(left + '\n\n' + right, ChunkConfig(max_chars=200, min_chars=25))
        self.assertEqual((first.start_line, first.end_line), (1, 3))
        self.assertTrue(first.text.endswith('registration-only trial.'))
        self.assertEqual((second.start_line, second.end_line), (3, 3))
        self.assertEqual(second.text, 'This is a second, separate sentence.')

    def test_page_rejoin_keeps_compounds_and_recovers_verified_words_and_urls(self):
        source = ('This diagnostic procedure matched the registration-only study.\n\n'
                  'The code is https://\n\nexample.com/table.\n\n'
                  'The diag-\n\nnostic result was compared with a registration-\n\nonly trial.')
        all_text = '\n\n'.join(chunk.text for chunk in chunk_markdown(source))
        self.assertIn('https://example.com/table.', all_text)
        self.assertIn('The diagnostic result was compared with a registration-only trial.', all_text)

    def test_table_notes_stay_with_the_table_and_marked_footnotes_match_cells(self):
        source = ('# Results\n\nTable 1. Readings.\n\n| Value | Time |\n| --- | --- |\n| 12* | 5 |\n\n'
                  '**Note:** All times are in seconds.\n\n'
                  '* Calibrated against the reference.\n\n'
                  '> **Table description:** The reading is 12.\n\n'
                  'The paper now discusses an unrelated study.')
        table, discussion = chunk_markdown(source)
        self.assertIn('All times are in seconds.', table.text)
        self.assertIn('Calibrated against the reference.', table.text)
        self.assertIn('The reading is 12.', table.text)
        self.assertEqual(table.end_line, 13)
        self.assertEqual(discussion.text, 'The paper now discusses an unrelated study.')
        unmarked, rest = chunk_markdown(source.replace('12*', '12'))
        self.assertNotIn('Calibrated against the reference.', unmarked.text)
        self.assertIn('Calibrated against the reference.', rest.text)

    def test_continued_table_shares_general_notes_but_keeps_local_notes_on_their_page(self):
        source = ('Table 1. Measurements.\n\n<table><tr><td>Page A</td></tr></table>\n\n'
                  'Table 1. Cont.\n\n<table><tr><td>Page B†</td></tr></table>\n\n'
                  'Notes: All values are in millivolts.\n\n'
                  'Note: On this page, values were rounded.\n\n'
                  '† A value rounded on the second page.\n\n'
                  'The measurements were compared in the discussion.')
        first, second, discussion = chunk_markdown(source)
        self.assertIn('Notes: All values are in millivolts.', first.text)
        self.assertIn('Notes: All values are in millivolts.', second.text)
        self.assertNotIn('values were rounded', first.text)
        self.assertNotIn('† A value', first.text)
        self.assertIn('† A value', second.text)
        self.assertEqual(first.end_line, 3)
        self.assertEqual(discussion.text, 'The measurements were compared in the discussion.')


if __name__ == '__main__':
    unittest.main()
