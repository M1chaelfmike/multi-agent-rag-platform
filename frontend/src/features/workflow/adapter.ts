import {
  includedText, workflows, type AgentMeta, type AgentOutput, type AgentRole, type Evidence as RecordEvidence, type NodeDetail, type NodeKey, type RunDetail,
  type RunSummary as Summary, type Usage, type WorkflowEvent,
} from '../../api/workflows';
import { ApiError } from '../../api/client';
import { elapsed, isAgentRole } from './view';
import type { Evidence, NodeId, Round, RunSummary, RunView, Status } from './view';

export const active = (state?: Status) => state === 'queued' || state === 'running' || state === 'cancelling';
const pretty = (value: unknown) => value == null ? undefined : typeof value === 'string' ? value : JSON.stringify(value, null, 2);
const object = (value: unknown): Record<string, unknown> =>
  value && typeof value === 'object' && !Array.isArray(value) ? value as Record<string, unknown> : {};
const str = (value: unknown) => typeof value === 'string' ? value : undefined;
// Early six-node drafts can contain an optional closing status tag from the model.
const body = (text?: string) => text?.replace(/<\/?(?:answer|partial|insufficient)>/g, '');
const stats = (usage: Usage) => ({
  attempts: usage.attempts, retries: usage.retry_count ?? undefined,
  calls: usage.logical_calls, missing: usage.missing_usage, inputTokens: usage.input_tokens ?? undefined, outputTokens: usage.output_tokens ?? undefined,
});

export function summary(row: Summary, scheme?: string): RunSummary {
  return { id: row.run_id, graphVersion: row.graph_version ?? undefined, scheme: scheme ?? row.scheme_id ?? '未保存试验', question: row.details_available ? [row.source ?? row.error_code, row.run_id.slice(0, 8)].filter(Boolean).join(' · ') : '详情已过期',
    started: new Date(row.created_at).toLocaleString(), status: row.status };
}

function link(run: RunView, from: NodeId, to: NodeId, status: Status) {
  run.links = [...run.links.filter(edge => edge.from !== from || edge.to !== to), { from, to, status }];
}

// Transitions are derived from observed executions. Skipped branches never light up.
function record(run: RunView, key: Exclude<NodeKey, AgentRole>, round: Round) {
  const list = [...(run.steps[key] ?? [])];
  const index = list.findIndex(row => row.number === round.number);
  if (index < 0) list.push(round);
  else list[index] = round;
  run.steps[key] = list.sort((a, b) => (a.number ?? 1) - (b.number ?? 1));
  if (round.status === 'skipped') return;
  const selected = run.steps.system?.some(item => item.status === 'completed');
  const parents: Partial<Record<NodeKey, NodeId>> = {
    route: 'intent', rewrite: selected ? 'system' : 'route', retrieval: 'rewrite', rerank: 'retrieval', context: 'rerank',
    evaluation: 'context', verification: 'generation', system: 'route', clarify: selected ? 'system' : 'route', unsupported: 'route',
    insufficient: 'evaluation', generation: (round.number ?? 1) > 1 ? 'verification' : 'evaluation',
    direct: run.steps.verification?.some(s => s.status !== 'skipped') ? 'verification'
      : run.steps.evaluation?.some(s => s.status !== 'skipped') ? 'evaluation' : 'route',
  };
  const from = parents[key];
  if (from) link(run, from, key, round.status);
}

// A decision may schedule several instances of the same role. Their journal execution IDs
// are stable across replay, independent of round numbering and completion order.
function agentRecord(run: RunView, role: AgentRole, step: Round, info?: AgentMeta | null) {
  const execution = step.execution;
  const list = [...run.agentSteps ?? []];
  const index = list.findIndex(row => row.execution === execution);
  const previous = list[index];
  const meta = info ?? previous?.meta;
  if (!execution || !meta) return;
  // On reconnect the separately fetched node may already be ahead of the run cursor.
  if (previous && previous.status !== 'running' && step.status === 'running') return;
  const report = step.detail?.outputs;
  const item = { ...previous, ...step, role, execution, meta,
    report: report && typeof report === 'object' && !Array.isArray(report)
      ? report as unknown as AgentOutput : previous?.report };
  if (index < 0) list.push(item);
  else list[index] = item;
  run.agentSteps = list;
}

export function applyEvent(previous: RunView, event: WorkflowEvent): RunView {
  const { kind, payload, node_key: key, round_no: number } = event;
  if (event.run_id !== previous.id) return previous;
  const run = { ...previous, steps: { ...previous.steps } };
  const state = kind.split('.')[1];
  if (kind.startsWith('run.')) {
    run.status = state === 'started' ? 'running' : state === 'cancel_requested' ? 'cancelling' : state as Status;
    run.source = payload.source ?? run.source;
    run.error = payload.error_code ?? run.error;
  } else if (key && number) {
    const old = isAgentRole(key) ? run.agentSteps?.find(item => item.execution === event.execution_id)
      : run.steps[key]?.find(item => item.number === number);
    const moving = ['started', 'progress', 'delta', 'retry'].includes(state);
    const status: Status = moving ? (number > 1 && key === 'generation' ? 'retry' : 'running') : state as Status;
    const output = kind === 'node.delta' ? (old?.output ?? '') + (payload.text ?? '') : old?.output;
    const step = { ...old, execution: event.execution_id ?? undefined, number, status, output,
      progress: payload.percent != null ? payload.percent + '%' : payload.retry != null ? '正在重试 · 第 ' + payload.retry + ' 次' : undefined,
      error: payload.error_code ?? payload.reason ?? undefined };
    if (isAgentRole(key)) agentRecord(run, key, step, payload.agent);
    else record(run, key, step);
    if (['generation', 'direct', 'system'].includes(key) && (state === 'started' || state === 'delta')) run.draft = output;
  }
  return run;
}

function addDetail(run: RunView, item: NodeDetail, snapshot: RunDetail['snapshot'], showDraft: boolean) {
  const key = item.node_key;
  if (isAgentRole(key)) {
    agentRecord(run, key, {
      detail: item, number: item.round_no, execution: item.execution_id, status: item.status,
      duration: item.elapsed_ms == null ? undefined : elapsed(item.elapsed_ms), ...stats(item.usage),
      model: item.calls.find(call => call.purpose === 'chat')?.model_name ?? (item.calls.length ? snapshot?.bindings[key]?.model : undefined),
      progress: item.status === 'running' ? run.agentSteps?.find(s => s.execution === item.execution_id)?.progress : undefined,
      error: item.reason ?? undefined,
    }, item.agent);
    return;
  }
  const slot = key === 'generation' && item.round_no > 1 ? 'correction' : key;
  const binding = snapshot?.bindings[slot as keyof NonNullable<typeof snapshot>['bindings']];
  const config = snapshot?.config;
  const output = object(item.outputs);
  if (key === 'generation' && snapshot?.graph_version === 's8.1-f' && typeof output.draft === 'string') {
    item = { ...item, outputs: { ...output, draft: body(output.draft) } as NodeDetail['outputs'] };
  }
  if (key === 'generation' && (showDraft || active(run.status))) run.draft = str(object(item.outputs).draft);
  const findings = object(output.verification).issues ?? output.issues;
  const issues = Array.isArray(findings) ? findings.map(i => str(object(i).detail) ?? pretty(i) ?? '') : undefined;
  record(run, key, {
    detail: item, evaluationMode: config?.evaluation,
    number: item.round_no, execution: item.execution_id, status: item.status,
    input: pretty(item.inputs), output: pretty(item.outputs), safeJson: pretty(item),
    model: item.calls.at(-1)?.model_name ?? (item.calls.length ? binding?.model : undefined),
    duration: item.elapsed_ms == null ? undefined : elapsed(item.elapsed_ms), ...stats(item.usage),
    issues, error: item.reason ?? undefined, configuration: pretty(snapshot?.requested_generation
      ? { requested_generation: snapshot.requested_generation, config, binding } : config),
    prompt: config?.nodes[slot as keyof typeof config.nodes]?.prompt ?? undefined,
  });
}

export function withNodeDetail(previous: RunView, item: NodeDetail) {
  const run = { ...previous, steps: { ...previous.steps } };
  addDetail(run, item, run.snapshot ?? null, false);
  return run;
}

export function buildRun(row: RunDetail, details: NodeDetail[]): RunView {
  const result = object(row.result);
  const text = str(result.answer) ?? str(row.result);
  const answer = row.snapshot?.graph_version === 's8.1-f' && result.answer_status ? body(text) : text;
  const verification = str(result.verification);
  const verdicts: Record<string, string> = {
    passed: '语义校验通过', failed: '校验未通过', not_applicable: '证据校验 N/A', not_run: '语义校验未执行',
  };
  const run: RunView = {
    ...summary(row, row.snapshot?.scheme_name ?? undefined), ...stats(row.usage), steps: {}, links: [], evidence: [],
    graphVersion: row.snapshot?.graph_version ?? row.graph_version ?? undefined, snapshot: row.snapshot ?? undefined, answerStatus: str(result.answer_status),
    question: row.question ?? '', source: row.source ?? undefined, error: row.error_code ?? undefined,
    finalRefs: row.status === 'completed' && Array.isArray(result.refs)
      ? result.refs.filter((ref): ref is number => typeof ref === 'number') : undefined,
    duration: row.started_at && row.finished_at ? elapsed(Date.parse(row.finished_at) - Date.parse(row.started_at)) : undefined,
    answer: row.status === 'completed' && row.source && result.kind === 'answer' && verification !== 'failed' ? answer : undefined,
    verification: verification && (verdicts[verification] ?? verification),
  };
  if (!run.answer && result.kind !== 'verification_failed') run.notice = answer ?? pretty(row.result);
  for (const item of details) {
    addDetail(run, item, row.snapshot, result.draft_available === true);
  }
  if (run.graphVersion === 's8.2') return run;
  if (run.answer) {
    run.steps.final = [{ status: 'completed', output: run.answer }];
    const parent = row.source === 'SYSTEM' ? 'system' : row.source === 'RAG' ? 'verification' : 'direct';
    link(run, parent, 'final', 'completed');
  } else if (result.kind === 'verification_failed') {
    run.steps.rejected = [{ status: 'failed' }];
    link(run, 'verification', 'rejected', 'failed');
  }
  return run;
}

export function evidenceView(item: RecordEvidence): Evidence {
  const p = item.provenance;
  const chunks = item.chunks.map(chunk => ({
    id: chunk.chunk_id, text: chunk.text, hit: chunk.chunk_id === item.chunk_id || p.hit_chunks.includes(chunk.chunk_id),
    label: 'Chunk ' + chunk.seq, pages: chunk.pages ?? [], notes: chunk.notes,
    ranges: p.chunk_ranges?.filter(r => r.chunk_id === chunk.chunk_id)
      .map(r => ({ start: r.start, end: r.end, passageStart: r.passage_start })),
  }));
  const ranges = p.chunk_ranges ?? [];
  const excerpt = ranges.map(range => {
    const chunk = chunks.find(c => c.id === range.chunk_id);
    if (!chunk) throw Error('证据范围不可用');
    return includedText(chunk.text, range);
  }).join('\n');
  const anchor = item.chunks.find(c => c.chunk_id === item.chunk_id);
  return { id: item.evidence_id, citation: item.ref, documentId: item.document_id,
    document: item.display_title?.trim() || item.document_name || '文档 ' + item.document_id,
    originalName: item.document_name,
    kbNames: item.kb_names,
    kbIds: item.kb_ids, truncated: p.truncated,
    location: anchor?.heading_path?.join(' / '), excerpt, chunks,
    trace: ['文档 ' + item.document_id, '源版本 ' + item.source_version_id, 'Markdown ' + item.markdown_id, 'Build ' + item.build_id,
      'Chunk ' + item.chunk_id, 'Index ' + item.index_version_id, p.truncated ? '已截断' : ''].filter(Boolean).join('\n') };
}

function references(row: RunDetail, details: NodeDetail[]) {
  const refs = new Set<number>();
  for (const output of [row.result, ...details.map(item => item.outputs)]) {
    const list = object(output).refs;
    if (Array.isArray(list)) for (const ref of list) if (typeof ref === 'number') refs.add(ref);
  }
  return [...refs].filter(ref => Number.isInteger(ref) && ref > 0 && ref <= 2147483647);
}

export async function readRun(id: string, signal: AbortSignal) {
  const row = await workflows.detail(id);
  signal.throwIfAborted();
  if (!row.details_available) throw new ApiError(410, 'DETAILS_EXPIRED');
  const executions = await workflows.nodes(id);
  const details: NodeDetail[] = [];
  for (let offset = 0; offset < executions.length; offset += 4) {
    signal.throwIfAborted();
    details.push(...await Promise.all(executions.slice(offset, offset + 4).map(execution =>
      workflows.node(id, execution.execution_id))));
  }
  const run = buildRun(row, details);
  await readEvidence(run, references(row, details), signal);
  return { run, cursor: row.last_seq };
}

export async function readEvidence(run: RunView, refs: number[], signal: AbortSignal) {
  const id = run.id;
  for (const ref of refs) {
    if (!Number.isInteger(ref) || ref < 1 || ref > 2147483647) continue;
    if (run.evidence.some(e => e.citation === ref) || run.unavailableRefs?.includes(ref)) continue;
    signal.throwIfAborted();
    try {
      const item = await workflows.evidence(id, ref);
      if (item.run_id !== id || item.ref !== ref) continue;
      run.evidence.push(evidenceView(item));
    } catch (error) {
      const code = error instanceof ApiError && object(error.detail).code;
      if (error instanceof ApiError && error.status === 404 && code === 'EVIDENCE_NOT_FOUND') {
        (run.unavailableRefs ??= []).push(ref);
      } else if (error instanceof RangeError) {
        throw Error('证据原文范围无效，无法定位。');
      } else throw error;
    }
  }
}
