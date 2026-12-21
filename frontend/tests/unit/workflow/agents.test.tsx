import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import {
  workflows, type AgentMeta, type AgentOutput, type AgentRole, type AgentTask, type Json, type NodeDetail,
  type RunDetail, type WorkflowEvent,
} from '../../../src/api/workflows';
import { WorkflowWorkbench, type RunView, type WorkbenchProps } from '../../../src/features/workflow';
import { applyEvent, buildRun, withNodeDetail } from '../../../src/features/workflow/adapter';
import { agentLayers } from '../../../src/features/workflow/agentGraph';
import { follow } from '../../../src/features/workflow/events';
import { catalog, preview, rag, settings } from './fixtures';

Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
let root: Root;
beforeEach(() => { root = createRoot(document.body.appendChild(document.createElement('div'))); });
afterEach(() => {
  act(() => root.unmount());
  document.body.replaceChildren();
  vi.unstubAllGlobals();
});
const config = { ...settings, mode: 'agents' as const };
const draft = { id: 'agents', version: 3, name: '多智能体分析', settings: config };
const usage = { input_tokens: 40, output_tokens: 10, total_tokens: 50, cached_input_tokens: null, reasoning_tokens: null,
  retry_count: 0, attempts: 1, logical_calls: 1, missing_usage: 0 };
const row: RunDetail = {
  run_id: 'run', created_at: '2026-12-20T00:00:00Z', actor_id: 'actor', scheme_id: null,
  last_seq: 4, status: 'running', source: null, started_at: null, finished_at: null, cancel_requested_at: null,
  details_available: true, error_code: null, pruned_through: 0, result: null, usage, question: '比较两个实验的训练样本数',
  snapshot: { config, graph_version: 's8.2', scheme_name: null, row_version: null, bindings: {}, prompt_ids: catalog.prompt_ids,
    retrieval_revision: 1, allowed_modes: ['hybrid'], embedding_profiles: [] },
};
function task(id: string, report: string, parent = 'o1'): AgentTask {
  return { task_id: id, role: 'research', depends_on: [parent], documents: [report], refs: [], goal: '核对' + report };
}
const t1 = task('r1', '实验甲');
const t2 = task('r2', '实验乙');
const t3 = task('r3', '实验乙', 'o2');
function detail(role: AgentRole, number: number, meta: Partial<AgentMeta>, report: Partial<AgentOutput>): NodeDetail {
  const agent: AgentMeta = { task_id: role[0] + number, parent_id: null, plan_version: number,
    depends_on: [], documents: [], refs: [], goal: '制定计划', ...meta };
  return {
    execution_id: 'exec-' + agent.task_id, node_key: role, round_no: number, status: 'completed', reason: null,
    started_at: '', finished_at: '', elapsed_ms: 175, agent, inputs: { ...agent }, usage,
    outputs: JSON.parse(JSON.stringify({ summary: '', refs: [], gaps: [], tools: [], ...report })) as Json, calls: [],
  };
}
const o1 = detail('orchestrator', 1, {}, { action: 'DELEGATE', plan: ['分头核查', '比较'], tasks: [t1, t2] });
const r1 = detail('research', 1, { ...t1, parent_id: 'o1' }, { summary: '甲有 8000 条', refs: [1],
  tools: [{ name: 'SEARCH', input: { query: '训练集' }, output: { hit: '<img src="/internal">' } }] });
const r2 = detail('research', 2, { ...t2, parent_id: 'o1', plan_version: 1 }, { gaps: ['缺少乙的样本数'] });
const o2 = detail('orchestrator', 2, { depends_on: ['r1', 'r2'] }, { action: 'DELEGATE', plan: ['补查'],
  reason: '乙缺少样本数', tasks: [t3] });
function start(node: NodeDetail, seq: number): WorkflowEvent {
  return { run_id: 'run', kind: 'node.started', execution_id: node.execution_id, payload: { agent: node.agent },
    node_key: node.node_key, round_no: node.round_no, created_at: '', seq };
}
function render(run?: RunView, props: Partial<WorkbenchProps> = {}) {
  act(() => root.render(<WorkflowWorkbench {...preview} running={false} draft={draft} run={run} {...props} />));
}
function get(selector: string) {
  const item = document.querySelector<HTMLElement>(selector);
  if (!item) throw Error('Missing ' + selector);
  return item;
}
function click(text: string) {
  const button = [...document.querySelectorAll('button')].find(el => el.textContent?.includes(text));
  if (!button) throw Error('Missing ' + text);
  act(() => button.click());
}

it('switches mode without mutating the scheme or showing a previous fixed run', () => {
  const onChange = vi.fn();
  const onMode = vi.fn();
  render(rag, { draft: preview.draft, onChange, onMode });
  click('多智能体分析');
  expect(onMode).toHaveBeenCalledWith('agents');
  expect(onChange).not.toHaveBeenCalled();
  expect(settings.mode).toBeUndefined();
  render(rag, { onChange });
  expect(document.body.textContent).not.toContain(rag.answer);
  expect(document.querySelector('[data-testid^="agent-node-"]')).toBeNull();
  click('Agent 设置');
  const box = get('[role=dialog]');
  expect(box.textContent).toContain('主控 · Orchestrator');
  expect(box.textContent).not.toContain('重写模式');
  expect(box.textContent).not.toContain('允许无证据回退');
  const roles = [...box.querySelectorAll('[role=combobox]')].find(e => e.textContent?.includes('Orchestrator'))!;
  act(() => roles.dispatchEvent(new MouseEvent('mousedown', { bubbles: true })));
  expect([...document.querySelectorAll('[role=option]')].map(e => e.textContent)).toEqual([
    'A01 · 主控 · Orchestrator', 'A02 · 研究 · Research', 'A03 · 分析 · Analysis',
  ]);
  act(() => document.querySelectorAll<HTMLElement>('[role=option]')[1].click());
  expect(box.textContent).toContain('指定文档内检索');
  const field = box.querySelector('textarea')!;
  act(() => {
    Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value')!.set!.call(field, '核查 {{query}}');
    field.dispatchEvent(new Event('input', { bubbles: true }));
  });
  click('应用设置');
  const applied = onChange.mock.calls.at(-1)![0].settings;
  expect(applied.mode).toBe('agents');
  expect(applied.nodes.intent).toEqual(settings.nodes.intent);
  expect(applied.nodes.research.prompt).toBe('核查 {{query}}');
  expect(config.nodes.research).toBeUndefined();
});

it('preserves planned order on a reverse finish and retains an uncalled task after cancellation', () => {
  let live = buildRun(row, [o1]);
  expect(agentLayers(live)[1].map(n => n.status)).toEqual(['pending', 'pending']);
  live = applyEvent(applyEvent(live, start(r2, 5)), start(r1, 6));
  expect(agentLayers(live)[1].map(n => n.status)).toEqual(['running', 'running']);
  const secondDone = withNodeDetail(live, r2);
  expect(agentLayers(secondDone)[1].map(n => n.status)).toEqual(['running', 'completed']);
  const finished = withNodeDetail(withNodeDetail(secondDone, r1), o2);
  const replay = buildRun({ ...row, status: 'cancelled' }, [r2, o2, o1, r1]);
  expect(agentLayers(replay)).toEqual(agentLayers({ ...finished, status: 'cancelled' }));
  render(replay);
  expect(get('[data-testid=agent-plan]').textContent).toContain('调整原因 · 乙缺少样本数');
  expect(document.querySelectorAll('g[data-from=o1]')).toHaveLength(2);
  expect(document.querySelectorAll('g[data-to=o2]')).toHaveLength(2);
  expect(get('[data-testid=agent-node-r3]').dataset.status).toBe('cancelled');
  act(() => get('[data-testid=agent-node-r3]').click());
  expect(get('[role=dialog]').textContent).toContain('未执行此任务');
  expect(get('[role=dialog]').textContent).not.toContain('次调用');
});

it('keeps the selected instance open across updates, exposes only its tools and opens authorized evidence', () => {
  const running = applyEvent(applyEvent(buildRun(row, [o1]), start(r1, 5)), start(r2, 6));
  render(running);
  act(() => get('[data-testid=agent-node-r1]').click());
  expect(get('[role=dialog]').textContent).toContain('运行中');
  render({ ...withNodeDetail(withNodeDetail(running, r2), r1), evidence: rag.evidence });
  const box = get('[role=dialog]');
  expect(box.textContent).toContain('甲有 8000 条');
  expect(box.textContent).not.toContain('缺少乙的样本数');
  expect(box.textContent).toContain('输入 40 Token');
  expect(box.textContent).not.toContain('训练集');
  click('SEARCH');
  expect(box.textContent).toContain('训练集');
  expect(box.querySelector('img')).toBeNull();
  click('[1] 实验报告');
  expect(document.body.textContent).toContain('证据详情 [1]');
});

it('replays an agent answer in fixed mode and does not fabricate fixed workflow edges', () => {
  const onRun = vi.fn();
  const view = buildRun({ ...row, source: 'RAG', status: 'completed', result: {
    kind: 'answer', answer: '实验甲有 8000 条。[1]', answer_status: 'partial', refs: [1],
  } }, [o1, r1]);
  expect(view.links).toEqual([]);
  render({ ...view, evidence: rag.evidence }, { draft: preview.draft, history: [view], historyId: 'run', onRun });
  expect(get('[data-testid=agent-graph]').textContent).toContain('Research');
  expect(document.body.textContent).toContain('部分回答');
  act(() => get('button[aria-label="查看证据 [1]"]').click());
  expect(document.body.textContent).toContain('证据详情 [1]');
  expect(onRun).not.toHaveBeenCalled();
});

it('waits for authorized delivery before rendering the final answer in either view', () => {
  const last = detail('orchestrator', 1, {}, { action: 'FINISH', summary: '尚未核验的草稿' });
  const finishing = { ...buildRun(row, [last]), status: 'completed' as const, finalizing: true };
  render(finishing);
  expect(document.body.textContent).toContain('正在载入执行记录和证据');
  expect(document.body.textContent).not.toContain('尚未核验的草稿');
  act(() => get('[data-testid=agent-node-o1]').click());
  expect(get('[role=dialog]').textContent).toContain('回答尚未交付');
  expect(get('[role=dialog]').textContent).not.toContain('尚未核验的草稿');
  render(buildRun({ ...row, status: 'completed', source: 'LLM', result: { kind: 'answer', answer: '**已核验**' } }, [last]));
  expect(get('[role=dialog] strong').textContent).toBe('已核验');
  expect(document.body.textContent).not.toContain('尚未核验的草稿');
});

it.each([
  ['EXTERNAL_BUDGET_EXHAUSTED', '外部调用总额度已用尽'],
  ['AGENT_BUDGET_EXHAUSTED', '单次执行预算已用尽'],
  ['WORKFLOW_EXECUTION_FAILED', '工作流执行中断'],
  ['CHAT_JSON_OUTPUT_INVALID', '模型输出无法解析为 JSON'],
  ['WORKFLOW_INVALID_OUTPUT', '模型输出不符合结构要求'],
  ['INVALID_SPECIALIST_DECISION', '专业角色输出不符合结构要求'],
])('explains %s in the result and in the failed node without calling it missing evidence', (code, note) => {
  const failed: NodeDetail = { ...r2, status: 'failed', reason: code,
    outputs: { summary: '任务未完成', refs: [], tools: [], gaps: [code] } };
  render(buildRun({ ...row, status: 'failed', error_code: code }, [o1, r1, failed]));
  expect(get('[role=alert]').textContent).toContain(note + ' · ' + code);
  expect(document.body.textContent).not.toContain('证据不足');
  act(() => get('[data-testid=agent-node-r2]').click());
  const dialog = get('[role=dialog]');
  expect(dialog.textContent).toContain(note + ' · ' + code);
  expect(dialog.textContent).not.toContain('证据缺口');
  expect(dialog.querySelectorAll('[role=alert]')).toHaveLength(1);
});

it('keeps the successful answer and the cause of a sibling interruption together', () => {
  const failed: NodeDetail = { ...r2, status: 'failed', reason: 'INVALID_SPECIALIST_DECISION' };
  render(buildRun({ ...row, status: 'completed', source: 'RAG', result: {
    kind: 'answer', answer: '实验甲有 8000 条。[1]', answer_status: 'partial', refs: [1],
  } }, [o1, failed, r1]));
  expect(document.body.textContent).toContain('专业角色输出不符合结构要求');
  expect(document.body.textContent).toContain('实验甲有 8000 条');
  expect(document.body.textContent).toContain('部分回答');
});

it('distinguishes a dispatch stop from a genuine evidence gap on an insufficient result', () => {
  const reason = '已达到本次执行上限，停止派发。';
  const stopped = detail('orchestrator', 2, { depends_on: ['r1', 'r2'] }, { action: 'FINISH', reason, gaps: [reason] });
  const run: RunDetail = { ...row, status: 'completed', source: 'INSUFFICIENT_EVIDENCE' };
  render(buildRun(run, [o1, r1, r2, stopped]));
  expect(get('[role=alert]').textContent).toContain(reason);
  expect(document.body.textContent).not.toContain('证据不足');
  render(buildRun(run, [o1, r1, r2, detail('orchestrator', 2, {}, { action: 'FINISH' })]));
  expect(get('[role=alert]').textContent).toBe('证据不足');
});

it('retains a failed sibling and never presents an unissued assignment as executed', () => {
  const failed: NodeDetail = { ...r2, status: 'failed', reason: 'PROVIDER_TIMEOUT' };
  const limited = detail('orchestrator', 2, { depends_on: ['r1', 'r2'] }, {
    action: 'DELEGATE', summary: '达到上限', gaps: ['未派发'], tasks: [],
  });
  const view = buildRun({ ...row, status: 'completed' }, [o1, r1, failed, limited]);
  render(view);
  expect(get('[data-testid=agent-node-r1]').dataset.status).toBe('completed');
  expect(get('[data-testid=agent-node-r2]').dataset.status).toBe('failed');
  expect(get('[data-testid=agent-node-o2]').textContent).toContain('未派发任务');
  expect(document.querySelectorAll('[data-testid^="agent-node-"]')).toHaveLength(4);
  act(() => get('[data-testid=agent-node-r2]').click());
  expect(get('[role=dialog]').textContent).toContain('PROVIDER_TIMEOUT');
});

it('keeps completed branches terminal if a restored cursor predates a detail response', () => {
  const view = buildRun(row, [o1, r2, r1]);
  const oldStart = applyEvent(view, start(r1, row.last_seq + 1));
  expect(agentLayers(oldStart)[1].map(n => n.status)).toEqual(['completed', 'completed']);
});

it('restores the issued task graph after a cursor gap without resubmitting', async () => {
  const stream = (event: Partial<WorkflowEvent>) => new Response('data: ' + JSON.stringify(event) + '\n\n',
    { headers: { 'content-type': 'text/event-stream' } });
  const fetcher = vi.fn().mockResolvedValueOnce(stream(start(r1, 5)))
    .mockResolvedValueOnce(Response.json(row)).mockResolvedValueOnce(Response.json([o1])).mockResolvedValueOnce(Response.json(o1))
    .mockResolvedValueOnce(stream({ run_id: 'run', kind: 'run.cancelled', payload: {}, seq: 5 }))
    .mockResolvedValueOnce(Response.json({ ...row, status: 'cancelled', last_seq: 5 }))
    .mockResolvedValueOnce(Response.json([o1])).mockResolvedValueOnce(Response.json(o1));
  vi.stubGlobal('fetch', fetcher);
  const views: RunView[] = [];
  await follow(buildRun(row, []), new AbortController().signal, view => views.push(view), vi.fn());
  expect(fetcher.mock.calls[4][0]).toBe(workflows.eventsUrl('run', 4));
  expect(fetcher.mock.calls.every(([url]) => url.includes('/runs/run'))).toBe(true);
  expect(agentLayers(views.at(-1))[1].map(item => item.status)).toEqual(['cancelled', 'cancelled']);
});

it('reports live regeneration and retains actual attempts and safe failure details on replay', () => {
  const live = applyEvent(buildRun(row, []), start(o1, 1));
  render(applyEvent(live, { ...start(o1, 2), kind: 'node.retry', payload: { retry: 1 } }));
  expect(document.body.textContent).toContain('正在重试 · 第 1 次');
  const attempts = { ...usage, retry_count: 1, attempts: 2 };
  const failed: NodeDetail = { ...o1, status: 'failed', reason: 'WORKFLOW_INVALID_OUTPUT', usage: attempts,
    outputs: { rejected_outputs: [{ attempt: 2, code: 'OUTPUT_FIELD_MISSING', path: 'answer' }] } };
  render(buildRun({ ...row, status: 'failed', error_code: failed.reason, usage: attempts }, [failed]));
  expect(get('[role=alert]').textContent).toContain('主控 · Orchestrator · o1');
  expect(get('[role=alert]').textContent).toContain('缺少必填字段');
  expect(document.body.textContent).toContain('实际请求 2 次，重试 1 次');
  expect(document.body.textContent).toContain('结构化输出诊断');
  expect(document.body.textContent).not.toContain('正在重试');
});
