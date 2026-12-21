import { afterEach, expect, it, vi } from 'vitest';
import { workflows, type WorkflowEvent } from '../../../src/api/workflows';
import { applyEvent, buildRun, readRun } from '../../../src/features/workflow/adapter';
import { emptySlot, issuesFrom, officialDraft, resolved, trial } from '../../../src/features/workflow/config';
import { follow } from '../../../src/features/workflow/events';
import type { RunView } from '../../../src/features/workflow/view';
import { catalog, settings } from './fixtures';

afterEach(() => vi.unstubAllGlobals());
const queued: RunView = { id: 'run', status: 'queued', started: '', scheme: '', question: '问', steps: {}, links: [], evidence: [] };
const base = { run_id: 'run', status: 'running', created_at: '2026-12-19T01:02:03Z', last_seq: 5, details_available: true,
  usage: { input_tokens: 0, output_tokens: 12, logical_calls: 1 }, question: '问', source: null, result: null };
it('omits a provider closing tag from visible six-node answers without rewriting history', () => {
  const row = { ...base, status: 'completed', source: 'RAG', snapshot: { graph_version: 's8.1-f' },
    result: { kind: 'answer', answer_status: 'answer', answer: '原文 [1]</answer>', verification: 'passed' } };
  expect(buildRun(row as unknown as Parameters<typeof buildRun>[0], []).answer).toBe('原文 [1]');
  expect(row.result.answer).toBe('原文 [1]</answer>');
});
function event(seq: number, kind: WorkflowEvent['kind'], text?: string, round = 1): WorkflowEvent {
  return { run_id: 'run', seq, kind, created_at: '', node_key: 'generation', round_no: round, execution_id: 'node', payload: { text } };
}
function stream(...events: WorkflowEvent[]) {
  const data = ': keep-alive\r\n\r\n' + events.map(e => 'id: ' + e.seq + '\nevent: ' + e.kind + '\ndata: ' + JSON.stringify(e) + '\n\n').join('');
  const bytes = new TextEncoder().encode(data);
  return new Response(new ReadableStream({ start(controller) {
    for (let i = 0; i < bytes.length; i += 7) controller.enqueue(bytes.slice(i, i + 7));
    controller.close();
  } }), { headers: { 'content-type': 'text/event-stream' } });
}
it('inherits each correction and system field independently, never the parent business prompt', () => {
  for (const [child, parent] of [['correction', 'generation'], ['system', 'direct']] as const) {
    const config = { ...settings, nodes: {
      [parent]: { ...emptySlot, model_id: 'b', prompt: '父模板', temperature: 0.4, max_tokens: 234, streaming: true },
      [child]: { ...emptySlot, temperature: 0, streaming: false },
    } };
    expect(resolved(config, catalog, child)).toEqual({
      model_id: 'b', temperature: 0, streaming: false, max_tokens: 234, prompt: catalog.prompts[child],
      model: catalog.models[1], capabilities: undefined, omitTemp: undefined,
      thinking: 'provider_default', reasoning_effort: 'provider_default',
    });
  }
});
it('resolves Thinking and effort per field against the selected model and keeps prompt overrides local', () => {
  const caps = { adapter: 'deepseek_chat', can_enable: true, can_disable: true, temperature_conflict: true,
    thinking_on_by_default: true, reasoning_efforts: ['high' as const], max_output_tokens: null, timeout_seconds: 90,
    features: { reasoning: 'verified', streaming: 'verified', json_object: 'verified' } };
  const directory = { ...catalog, default_chat_model_id: 'a', models: [{ ...catalog.models[0], generation_capabilities: caps }] };
  const legacy = { ...settings, chat_model_id: null };
  expect(resolved(legacy, directory, 'correction').thinking).toBe('disabled');
  expect(resolved(legacy, directory, 'system').thinking).toBe('provider_default');
  for (const [child, parent] of [['correction', 'generation'], ['system', 'direct']] as const) {
    const config = { ...legacy, thinking: 'enabled' as const, nodes: {
      [parent]: { ...emptySlot, reasoning_effort: 'high' as const, prompt: 'parent' },
      [child]: { ...emptySlot, prompt: 'child' },
    } };
    expect(resolved(config, directory, child)).toMatchObject({ thinking: 'enabled', reasoning_effort: 'high',
      model_id: 'a', prompt: 'child', omitTemp: true, temperature: undefined });
    expect(resolved({ ...config, nodes: { ...config.nodes, [child]: { ...emptySlot, thinking: 'disabled',
      reasoning_effort: 'provider_default' } } }, directory, child)).toMatchObject({
      thinking: 'disabled', reasoning_effort: 'provider_default', prompt: catalog.prompts[child] });
  }
});
it('sends only versioned configuration for unsaved trials and locates server validation fields', () => {
  expect(trial({ name: 'x', settings })).toEqual({ overrides: settings });
  expect(trial({ id: 's', version: 2, name: 'x', settings })).toEqual({ scheme_id: 's', expected_row_version: 2, overrides: settings });
  expect(issuesFrom([{ loc: ['body', 'overrides', 'nodes', 'system', 'prompt'], type: 'invalid' }])[0].field).toBe('nodes.system.prompt');
});
it('isolates correction rounds and separates model retries from business rounds', () => {
  let run = applyEvent(queued, event(1, 'run.started'));
  run = applyEvent(run, event(2, 'node.delta', '旧'));
  run = applyEvent(run, event(3, 'node.retry'));
  expect(run.steps.generation).toHaveLength(1);
  run = applyEvent(run, event(4, 'node.started', undefined, 2));
  expect(run.draft).toBeUndefined();
  run = applyEvent(run, event(5, 'node.delta', '修正', 2));
  expect(run.draft).toBe('修正');
  expect(run.links).toContainEqual({ from: 'verification', to: 'generation', status: 'retry' });
  expect(run.steps.generation?.map(r => r.output)).toEqual(['旧', '修正']);
});
it('resumes a split UTF-8 stream once, ignoring duplicates and other runs', async () => {
  const fetcher = vi.fn()
    .mockResolvedValueOnce(stream(event(1, 'run.started'), event(2, 'node.delta', '甲')))
    .mockResolvedValueOnce(stream(event(2, 'node.delta', '甲'), { ...event(3, 'node.delta', '错'), run_id: 'other' },
      event(3, 'node.delta', '乙'), event(4, 'run.completed')))
    .mockResolvedValueOnce(Response.json({ ...base, status: 'completed', source: 'RAG', result: { kind: 'answer', answer: '正式' } }))
    .mockResolvedValueOnce(Response.json([]));
  vi.stubGlobal('fetch', fetcher);
  const views: RunView[] = [];
  await follow(queued, new AbortController().signal, view => views.push(view), vi.fn());
  expect(fetcher.mock.calls[1][0]).toBe(workflows.eventsUrl('run', 2));
  expect(views.filter(view => view.draft).map(view => view.draft)).toEqual(['甲', '甲乙', '甲乙']);
  expect(views.at(-1)?.answer).toBe('正式');
  expect(fetcher).toHaveBeenCalledTimes(4);
});
it.each([409, 410])('reconciles HTTP %i before resuming at last_seq without enqueue', async status => {
  const fetcher = vi.fn().mockResolvedValueOnce(new Response(null, { status }))
    .mockResolvedValueOnce(Response.json(base)).mockResolvedValueOnce(Response.json([{ execution_id: 'e' }]))
    .mockResolvedValueOnce(Response.json({ execution_id: 'e', node_key: 'intent', status: 'completed',
      round_no: 1, calls: [], usage: base.usage, outputs: '意图' }))
    .mockResolvedValueOnce(stream(event(6, 'run.cancelled')))
    .mockResolvedValueOnce(Response.json({ ...base, status: 'cancelled' })).mockResolvedValueOnce(Response.json([]));
  vi.stubGlobal('fetch', fetcher);
  const views: RunView[] = [];
  await follow(queued, new AbortController().signal, run => views.push(run), vi.fn());
  expect(views[0].steps.intent?.[0].output).toBe('意图');
  expect(fetcher.mock.calls[4][0]).toBe(workflows.eventsUrl('run', 5));
  expect(views.at(-1)?.status).toBe('cancelled');
  expect(fetcher.mock.calls.every(([url]) => url.includes('/runs/run'))).toBe(true);
});
it('reads authorized same-build evidence with Unicode offsets', async () => {
  const fetcher = vi.fn()
    .mockResolvedValueOnce(Response.json({ ...base, status: 'completed', source: 'RAG', result: { kind: 'answer', answer: '答[1]', refs: [1] } }))
    .mockResolvedValueOnce(Response.json([]))
    .mockResolvedValueOnce(Response.json({ run_id: 'run', ref: 1, chunk_id: 'c', evidence_id: 'e',
      chunks: [{ chunk_id: 'c', seq: 1, text: '📄原文' }], provenance: { chunk_ranges: [{ chunk_id: 'c', start: 1, end: 3 }], hit_chunks: [], ranks: [] } }));
  vi.stubGlobal('fetch', fetcher);
  const { run } = await readRun('run', new AbortController().signal);
  expect(run.evidence[0].excerpt).toBe('原文');
  expect(run.evidence[0].chunks?.[0].hit).toBe(true);
});
it('stops on expired history or revoked access', async () => {
  const fetcher = vi.fn().mockResolvedValueOnce(Response.json({ ...base, details_available: false }))
    .mockResolvedValueOnce(new Response(null, { status: 403 }));
  vi.stubGlobal('fetch', fetcher);
  await expect(readRun('run', new AbortController().signal)).rejects.toMatchObject({ status: 410 });
  await expect(follow(queued, new AbortController().signal, vi.fn(), vi.fn())).rejects.toMatchObject({ status: 403 });
  expect(fetcher).toHaveBeenCalledTimes(2);
});

it('keeps copy and delete versioned for historical API clients and surfaces managed refusal', async () => {
  const fetcher = vi.fn(async () => new Response(JSON.stringify({ detail: { code: 'SCHEME_FIXED' } }), {
    status: 409, headers: { 'Content-Type': 'application/json' },
  }));
  vi.stubGlobal('fetch', fetcher);
  await expect(workflows.copy('s', '副本', 2)).rejects.toMatchObject({ status: 409 });
  await expect(workflows.remove('s', 2)).rejects.toMatchObject({ status: 409 });
  expect(fetcher).toHaveBeenNthCalledWith(1, '/api/v1/workflows/schemes/s/copy', expect.objectContaining({
    method: 'POST', body: JSON.stringify({ name: '副本', row_version: 2 }),
  }));
  expect(fetcher).toHaveBeenNthCalledWith(2, '/api/v1/workflows/schemes/s?row_version=2',
    expect.objectContaining({ method: 'DELETE' }));
  expect(fetcher).toHaveBeenCalledTimes(2);
});

it('resolves each managed slot and role from the official defaults, including direct and system', () => {
  const defaults = { ...settings, strategy: 'strict_rag' as const, thinking: 'disabled' as const,
    reasoning_effort: 'inherit' as const, allow_fallback: false, nodes: {} };
  for (const mode of ['workflow', 'agents'] as const) {
    const draft = officialDraft(mode, [], defaults);
    expect(draft).toEqual({ name: mode === 'workflow' ? '知识问答' : '多智能体分析', settings: { ...defaults, mode } });
    for (const key of ['intent', 'rewrite', 'evaluation', 'generation', 'verification', 'correction',
      'direct', 'system', 'orchestrator', 'research', 'analysis'] as const) {
      expect(resolved(draft.settings, catalog, key)).toMatchObject({
        model_id: 'a', thinking: 'disabled', reasoning_effort: 'provider_default',
      });
    }
  }
});
