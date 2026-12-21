import { act, type ReactNode } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import type { NodeDetail, Evidence as RecordEvidence } from '../../../src/api/workflows';
import { evidenceView } from '../../../src/features/workflow/adapter';
import { NodeBusiness } from '../../../src/features/workflow/NodeBusiness';
import { EvidenceDrawer } from '../../../src/features/workflow/RunDetails';
import { WorkflowGraph } from '../../../src/features/workflow/WorkflowGraph';
import { AnswerMarkdown } from '../../../src/features/workflow/AnswerMarkdown';
import { elapsed, type RunView } from '../../../src/features/workflow/view';
import { settings } from './fixtures';

Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
let root: Root;
beforeEach(() => { root = createRoot(document.body.appendChild(document.createElement('div'))); });
afterEach(() => {
  act(() => root.unmount());
  document.body.replaceChildren();
});
const render = (child: ReactNode) => act(() => root.render(child));
const text = () => document.body.textContent;
const sample = (ranges = true, names?: Pick<RecordEvidence, 'document_name' | 'display_title'>) => evidenceView({
  ...names,
  run_id: 'r', ref: 1, evidence_id: 'e', document_id: 'doc', markdown_id: 'm', build_id: 'b',
  source_version_id: 's', index_version_id: 'idx', chunk_id: 'hit', seq: 1, kb_ids: ['kb'],
  chunks: [{ chunk_id: 'hit', text: '📖混合A', seq: 1, pages: null, heading_path: null },
    { chunk_id: 'n', text: '第二页', seq: 2, pages: [2], heading_path: null }],
  provenance: { ranks: [], hit_chunks: ['hit'], merged_chunks: ['n'], fusion_rank: null, fusion_score: null,
    rerank_rank: null, rerank_score: null, truncated: true,
    chunk_ranges: ranges ? [{ chunk_id: 'hit', start: 1, end: 3 }] : [] },
} satisfies RecordEvidence);
const run: RunView = { id: 'r', scheme: 'A', question: '原始问题', started: '', status: 'completed',
  evidence: [sample()], steps: {}, links: [] };
function show(node_key: NodeDetail['node_key'], outputs: NodeDetail['outputs']) {
  const detail = { node_key, outputs, round_no: 1, calls: [] } as unknown as NodeDetail;
  render(<NodeBusiness step={{ detail, status: 'completed' }} run={run} onEvidence={vi.fn()} />);
}
it('uses only the referenced version title, falls back to the original and preserves citation offsets', () => {
  const historical = sample(true, { document_name: 'research.pdf', display_title: '历史版本标题' });
  render(<EvidenceDrawer evidence={historical} onClose={vi.fn()} />);
  expect(text()).toContain('历史版本标题');
  expect(text()).toContain('research.pdf');
  expect(text()).toContain('证据详情 [1]');
  expect(historical.excerpt).toBe('混合');
  const legacy = sample(true, { document_name: 'research.pdf' });
  render(<EvidenceDrawer evidence={legacy} onClose={vi.fn()} />);
  expect(text()).not.toContain('历史版本标题');
  expect(text()?.split('research.pdf')).toHaveLength(2);
  expect(legacy.trace).toEqual(historical.trace);
});
it('shows Unicode ranges and highlights exact original code points without guessing missing pages', () => {
  render(<EvidenceDrawer evidence={sample()} onClose={vi.fn()} />);
  expect(text()).toContain('[1, 3)');
  expect(text()).toContain('页码未提供');
  expect(text()).not.toContain('📖');
  act(() => [...document.querySelectorAll('button')].find(button => button.textContent === '定位原文')!.click());
  expect(document.querySelector('mark')?.textContent).toBe('混合');
  expect(text()).toContain('📖混合A');
});
it('does not present the full source as an included span for legacy runs', () => {
  render(<EvidenceDrawer evidence={sample(false)} onClose={vi.fn()} />);
  expect(text()).toContain('历史记录未提供纳入范围');
  expect(text()).not.toContain('📖混合A');
});
it('keeps estimated context costs separate and accepts legacy output', () => {
  show('context', { tokens: 30, budget: 40, counter_mode: 'estimate', core_body_cost: 25, hits_full: 3, neighbors_partial: 1 });
  expect(document.querySelector('[role=progressbar]')?.getAttribute('aria-valuenow')).toBe('75');
  expect(text()).toContain('估算值');
  expect(text()).toContain('25');
  show('context', { hits: 2, passages: 1 });
  expect(document.querySelector('[role=progressbar]')).toBeNull();
  expect(text()).not.toContain('NaN');
});
it('distinguishes metadata matches, body hits and final citations in the retrieval detail', () => {
  const outputs = { comparison: true, matches: [
    { document_id: 'doc', filename: 'a.pdf', fields: ['keywords'], hit: true, selected: true },
    { document_id: 'other', filename: 'b.pdf', fields: ['description'], hit: false, selected: false },
  ] };
  const detail = { node_key: 'retrieval', outputs, round_no: 1, calls: [] } as unknown as NodeDetail;
  render(<NodeBusiness step={{ detail, status: 'completed' }} run={{ ...run, finalRefs: [1] }} onEvidence={vi.fn()} />);
  const rows = document.querySelectorAll('tbody tr');
  expect(rows[0].textContent).toBe('a.pdf关键词是是[1]');
  expect(rows[1].textContent).toBe('b.pdf描述否否未引用');
  expect(document.querySelector('[role=alert]')?.textContent).toContain('b.pdf');
  expect(document.querySelector('[role=alert]')?.textContent).not.toContain('a.pdf');
});
it('uses returned ranks and the exact matched chunk for page attribution', () => {
  show('rerank', { applied: true, top_n: 1, candidates: [{ chunk_id: 'hit', before: 7, after: 1, score: 0.91 },
    { chunk_id: 'unknown', before: 1, after: 2, score: null }] });
  const rows = document.querySelectorAll('tbody tr');
  expect(rows[0].textContent).toContain('↑ 6');
  expect(rows[0].textContent).toContain('页码未提供');
  expect(rows[1].textContent).toContain('↓ 1');
  expect(rows[1].textContent).toContain('否');
});
it('shows structured diagnostics, verification findings and actual subsequent attempts', () => {
  show('rewrite', { output_diagnostic: { code: 'JSON_INVALID' }, queries: [{ id: 'q1', text: '原问' }] });
  expect(text()).toContain('JSON_INVALID');
  show('verification', { verification: { basic: 'passed', semantic: 'failed', issues: [{ code: 'numeric', detail: '核对数量' }] } });
  expect(text()).toContain('核对数量');
  expect(text()).toContain('未交付');
});
it('supports adjacent citations in long Markdown and does not bind missing references', () => {
  const onEvidence = vi.fn();
  render(<AnswerMarkdown text={'[1][1][2]\n\n~~~\n' + 'long'.repeat(500) + '\n~~~'}
    evidence={run.evidence} onEvidence={onEvidence} />);
  const buttons = document.querySelectorAll('button');
  expect(buttons).toHaveLength(2);
  act(() => buttons[1].click());
  expect(onEvidence).toHaveBeenCalledWith('e');
});
it('indicates the latest generation round and formats long durations', () => {
  render(<WorkflowGraph run={{ ...run, steps: { generation: [{ number: 2, status: 'completed',
    duration: elapsed(90410), model: '模型'.repeat(200) }] } }} settings={settings} onOpen={vi.fn()} />);
  expect(text()).toContain('第 2 轮');
  expect(text()).toContain('1 分 30 秒');
});
