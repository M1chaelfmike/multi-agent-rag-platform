import { act } from 'react';
import { chunking } from '../../src/api/chunking';
import { createRoot, type Root } from 'react-dom/client';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  groupTaskStages,
  taskCenterApi,
  type ProcessingChainSummary,
  type TaskRunSummary, type RunAttempt, type TaskEvent, type TaskArtifact,
} from '../../src/api/taskCenter';
import type { AuthSession } from '../../src/api/users';
import { Tasks } from '../../src/features/processing/Tasks';
import { AuthProvider } from '../../src/hooks/useAuth';

Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });

const superAdmin: AuthSession = {
  principal_id: 'sa-1',
  employee_id: 'SA000001',
  name: '项目负责人',
  role: 'SUPER_ADMIN',
  can_view_confidential: true,
};

const normalUser: AuthSession = {
  principal_id: 'u-1',
  employee_id: 'U000001',
  name: '普通用户',
  role: 'USER',
  can_view_confidential: false,
};

const sampleRun: TaskRunSummary = {
  run_id: '11111111-1111-1111-1111-111111111111',
  run_number: 2,
  run_label: 'R2',
  run_kind: 'continue',
  parent_run_id: '00000000-0000-0000-0000-000000000001',
  parent_run_number: 1,
  is_latest: true,
  start_stage: 'EMBEDDING',
  target_stage: 'PUBLISHED',
  current_stage: 'PUBLISHED',
  state: 'succeeded',
  cancellation_requested: false,
  force_rebuild: false,
  attempt_count: 3,
  initiator: { actor_type: 'user', actor_name: '张三', actor_employee_id: 'A00001' },
  executor_type: 'worker',
  executor_label: '系统 Worker',
  created_at: '2026-12-17T08:00:00Z',
  started_at: '2026-12-17T08:00:01Z',
  finished_at: '2026-12-17T08:00:10Z',
  duration_ms: 9000,
  last_error: null,
  stages: [
    { stage: 'UPLOAD', state: 'pre_completed', is_pre_stage: true, attempt_count: 0, reused: false, reused_from_job_id: null, reused_from_run_number: null, artifact_count: 1, started_at: null, finished_at: null, duration_ms: 0, error_code: null, error_message: null },
    { stage: 'MARKDOWN', state: 'reused', is_pre_stage: false, attempt_count: 1, reused: true, reused_from_job_id: '00000000-0000-0000-0000-000000000001', reused_from_run_number: 1, artifact_count: 1, started_at: null, finished_at: null, duration_ms: 5, error_code: null, error_message: null },
    { stage: 'VLM_CAPTION', state: 'reused', is_pre_stage: false, attempt_count: 1, reused: true, reused_from_job_id: '00000000-0000-0000-0000-000000000001', reused_from_run_number: 1, artifact_count: 1, started_at: null, finished_at: null, duration_ms: 5, error_code: null, error_message: null },
    { stage: 'CHUNK', state: 'reused', is_pre_stage: false, attempt_count: 1, reused: true, reused_from_job_id: '00000000-0000-0000-0000-000000000001', reused_from_run_number: 1, artifact_count: 1, started_at: null, finished_at: null, duration_ms: 5, error_code: null, error_message: null },
    { stage: 'EMBEDDING', state: 'succeeded', is_pre_stage: false, attempt_count: 1, reused: false, reused_from_job_id: null, reused_from_run_number: null, artifact_count: 1, started_at: null, finished_at: null, duration_ms: 2000, error_code: null, error_message: null },
    { stage: 'MILVUS', state: 'succeeded', is_pre_stage: false, attempt_count: 1, reused: false, reused_from_job_id: null, reused_from_run_number: null, artifact_count: 1, started_at: null, finished_at: null, duration_ms: 1000, error_code: null, error_message: null },
    { stage: 'PUBLISHED', state: 'succeeded', is_pre_stage: false, attempt_count: 1, reused: false, reused_from_job_id: null, reused_from_run_number: null, artifact_count: 1, started_at: null, finished_at: null, duration_ms: 500, error_code: null, error_message: null },
  ],
};

const failedRun: TaskRunSummary = {
  ...sampleRun,
  run_id: '22222222-2222-2222-2222-222222222222',
  run_number: 1,
  run_label: 'R1',
  run_kind: 'start',
  parent_run_id: null,
  parent_run_number: null,
  state: 'failed',
  current_stage: 'EMBEDDING',
  last_error: 'EMBEDDING_STAGE_UNAVAILABLE',
};

const sampleChains: ProcessingChainSummary[] = [
  {
    chain_key: 'doc1:sv1',
    document_id: 'aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa',
    document_code: 'DOC-AAAAAAAA',
    document_name: 'report.pdf',
    extension: 'pdf',
    confidential: false,
    source_version_id: 'bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb',
    source_revision: 1,
    source_version_label: 'V1',
    upload_target_stage: 'CHUNK',
    target_stage: 'PUBLISHED',
    current_stage: 'PUBLISHED',
    status: 'succeeded',
    run_count: 2,
    latest_run: sampleRun,
    latest_initiator: sampleRun.initiator,
    updated_at: '2026-12-17T08:00:10Z',
    uploaded_at: '2026-12-17T07:00:00Z',
    can_start: false,
    can_continue: false,
    can_retry: false,
    can_cancel: false,
    can_reprocess: true,
    can_publish: true,
    context_kb_id: null,
  },
  {
    chain_key: 'doc2:sv2',
    document_id: 'cccccccc-cccc-cccc-cccc-cccccccccccc',
    document_code: 'DOC-CCCCCCCC',
    document_name: 'notes.md',
    extension: 'md',
    confidential: true,
    source_version_id: 'dddddddd-dddd-dddd-dddd-dddddddddddd',
    source_revision: 1,
    source_version_label: 'V1',
    upload_target_stage: 'PUBLISHED',
    target_stage: 'PUBLISHED',
    current_stage: 'EMBEDDING',
    status: 'failed',
    run_count: 1,
    latest_run: failedRun,
    latest_initiator: failedRun.initiator,
    updated_at: '2026-12-17T07:30:00Z',
    uploaded_at: '2026-12-17T07:00:00Z',
    can_start: false,
    can_continue: false,
    can_retry: true,
    can_cancel: false,
    can_reprocess: true,
    can_publish: true,
    context_kb_id: null,
  },
];

let root: Root | null = null;
let host: HTMLDivElement | null = null;

async function waitFor(fn: () => boolean, timeout = 3000) {
  const start = Date.now();
  while (Date.now() - start < timeout) {
    if (fn()) return;
    await act(async () => {
      await new Promise((r) => setTimeout(r, 20));
    });
  }
  throw new Error('waitFor timed out');
}

function renderTasks(session: AuthSession = superAdmin, initial = '/tasks') {
  host = document.createElement('div');
  document.body.appendChild(host);
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  root = createRoot(host);
  act(() => {
    root!.render(
      <QueryClientProvider client={qc}>
        <AuthProvider user={session}>
          <MemoryRouter initialEntries={[initial]}>
            <Routes>
              <Route path="/tasks" element={<Tasks />} />
              <Route path="/" element={<div data-testid="home-redirect">HOME</div>} />
            </Routes>
          </MemoryRouter>
        </AuthProvider>
      </QueryClientProvider>,
    );
  });
  return host;
}

describe('Phase 4 V5 Task Center', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    vi.spyOn(chunking, 'candidates').mockResolvedValue([{
      strategy_id: 'cdp_native', strategy_rev: '1+s7.9f1.2', display_name: 'CDP Native V2', is_default: true,
      config_fields: { target_tokens: { minimum: 120, maximum: 1536, default: 768 } },
    }]);
    vi.spyOn(taskCenterApi, 'listChains').mockResolvedValue({
      items: sampleChains,
      total: 2,
      stats: { pending_start: 1, queued: 0, running: 0, failed: 1, succeeded: 1 },
      maximum_open_stage: 'PUBLISHED',
    });
    vi.spyOn(taskCenterApi, 'chainDetail').mockResolvedValue({
      chain: sampleChains[0],
      runs: [sampleRun],
      maximum_open_stage: 'PUBLISHED',
    });
    vi.spyOn(taskCenterApi, 'runDetail').mockResolvedValue({
      run: sampleRun,
      document_id: sampleChains[0].document_id,
      document_code: sampleChains[0].document_code,
      document_name: sampleChains[0].document_name,
      extension: 'pdf',
      confidential: false,
      source_version_id: sampleChains[0].source_version_id,
      source_revision: 1,
      source_version_label: 'V1',
      upload_target_stage: 'CHUNK',
      context_kb_id: null,
      can_continue: false,
      can_retry: false,
      can_cancel: false,
      can_reprocess: true,
      can_publish: true,
      maximum_open_stage: 'PUBLISHED',
    });
    vi.spyOn(taskCenterApi, 'runEvents').mockResolvedValue([]);
    vi.spyOn(taskCenterApi, 'runAttempts').mockResolvedValue([]);
    vi.spyOn(taskCenterApi, 'runArtifacts').mockResolvedValue([
      {
        artifact_type: 'markdown',
        artifact_id: 'eeeeeeee-eeee-eeee-eeee-eeeeeeeeeeee',
        label: 'MD-EEEEEEEE',
        stage: 'MARKDOWN',
        state: 'reused',
        reused: true,
        reused_from_run_number: 1,
        created_at: '2026-12-17T08:00:02Z',
        metadata: { kind: 'mineru' },
      },
    ]);
    vi.spyOn(taskCenterApi, 'retryRun').mockResolvedValue({ run: failedRun, action: 'retry' });
  });

  afterEach(() => {
    if (root) {
      act(() => root!.unmount());
      root = null;
    }
    if (host) {
      host.remove();
      host = null;
    }
  });

  it('redirects USER away from Task Center', async () => {
    const el = renderTasks(normalUser);
    await waitFor(() => Boolean(el.querySelector('[data-testid="home-redirect"]')));
    expect(el.textContent).toContain('HOME');
  });

  it('renders 5 stat cards, chains without raw UUIDs, and expands the grouped run bar', async () => {
    const el = renderTasks(superAdmin);
    await waitFor(() => (el.textContent ?? '').includes('report.pdf'));
    expect(el.textContent).not.toContain('DOC-AAAAAAAA');
    expect(Array.from(el.querySelectorAll('thead th'), e => e.textContent)).toEqual([
      '文档', '处理次数', '处理阶段', '状态', '发起人', '更新时间', '操作',
    ]);
    expect(el.querySelector('[data-testid="chain-runs-list"]')).toBeNull();
    expect(el.textContent).not.toContain('aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa');
    expect(el.querySelector('[data-testid="stat-card-pending_start"]')?.textContent).toContain('1');
    expect(el.querySelector('[data-testid="stat-card-failed"]')?.textContent).toContain('1');
    expect(el.querySelector('[data-testid="stat-card-succeeded"]')?.textContent).toContain('1');

    const expandBtn = el.querySelector<HTMLButtonElement>('button[aria-label="展开处理记录"]');
    expect(expandBtn).toBeTruthy();
    act(() => expandBtn!.click());

    await waitFor(() => Boolean(el.querySelector('[data-testid="chain-runs-list"]')));
    expect(el.textContent).toContain('继承自第1次处理');
    expect(el.querySelector('[data-testid="stage-seg-UPLOAD"]')?.getAttribute('data-state')).toBe('pre_completed');
    expect(el.querySelector('[data-testid="stage-seg-MARKDOWN"]')?.getAttribute('data-state')).toBe('reused');
    expect(el.querySelector('[data-testid="stage-seg-VECTOR_INDEX"]')?.getAttribute('data-state')).toBe('succeeded');
    expect(el.querySelector('[data-testid="stage-seg-EMBEDDING"]')).toBeNull();
    expect(el.querySelector('[data-testid="stage-seg-MILVUS"]')).toBeNull();
    expect(el.querySelector('[data-testid="stage-seg-PUBLISHED"]')).toBeNull();
  });

  it('groups embedding and milvus into one vector-index timeline stage', () => {
    const grouped = groupTaskStages(sampleRun.stages);
    expect(grouped.map((stage) => stage.stage)).toEqual([
      'UPLOAD',
      'MARKDOWN',
      'VLM_CAPTION',
      'CHUNK',
      'VECTOR_INDEX',
    ]);
    const vector = grouped.find((stage) => stage.stage === 'VECTOR_INDEX');
    expect(vector?.state).toBe('succeeded');
    expect(vector?.substages?.map((stage) => stage.stage)).toEqual([
      'EMBEDDING',
      'MILVUS',
      'PUBLISHED',
    ]);
  });

  it('keeps the AI run separate from the published chain and never offers reprocessing or retry for it', async () => {
    const run: TaskRunSummary = {
      ...sampleRun, run_id: 'ai-run', run_kind: 'document_ai', parent_run_number: null, parent_run_id: null,
      start_stage: 'DOCUMENT_AI', current_stage: 'DOCUMENT_AI', target_stage: 'DOCUMENT_AI', state: 'failed',
      stages: [{ ...sampleRun.stages[4], stage: 'DOCUMENT_AI', state: 'failed' }],
    };
    const chain = { ...sampleChains[0], latest_ai_run: run };
    vi.mocked(taskCenterApi.listChains).mockResolvedValue({
      items: [chain], total: 1, stats: { pending_start: 0, queued: 0, running: 0, failed: 0, succeeded: 1 },
      maximum_open_stage: 'PUBLISHED',
    });
    vi.mocked(taskCenterApi.chainDetail).mockResolvedValue({ chain, runs: [run, sampleRun], maximum_open_stage: 'PUBLISHED' });
    vi.mocked(taskCenterApi.runDetail).mockResolvedValue({
      ...await taskCenterApi.runDetail('base'), run, can_continue: true, can_reprocess: true, can_retry: true,
    });
    const el = renderTasks();
    await waitFor(() => el.textContent?.includes('AI 信息 · 失败') === true);
    expect(el.querySelector('[data-testid="stat-card-succeeded"]')?.textContent).toContain('1');
    act(() => el.querySelector<HTMLButtonElement>('[aria-label="展开处理记录"]')!.click());
    await waitFor(() => !!el.querySelector('[data-testid="stage-seg-DOCUMENT_AI"]'));
    const expanded = el.querySelector('[data-testid="chain-runs-list"]')!;
    expect(expanded.firstElementChild?.textContent).toContain('文档 AI 信息');
    expect(expanded.firstElementChild?.textContent).not.toContain('重新处理');
    expect(expanded.lastElementChild?.textContent).toContain('重新处理');
    act(() => [...el.querySelectorAll('button')].find(b => b.textContent?.includes('AI 信息 · 失败'))!.click());
    await waitFor(() => document.querySelector('[role="dialog"]')?.textContent?.includes('文档 AI 信息') === true);
    const drawer = document.querySelector('[role="dialog"]')!;
    expect(drawer.textContent).not.toMatch(/重试|重新处理|继续处理/);
    expect(taskCenterApi.runDetail).toHaveBeenLastCalledWith('ai-run', expect.anything());
  });

  it('uses elapsed time for overlapping vector stages and does not invent missing times', () => {
    const stages = sampleRun.stages.slice(-3);
    expect(groupTaskStages(stages)[0].duration_ms).toBeNull();
    expect(groupTaskStages(stages.map(stage => ({ ...stage, duration_ms: 2000,
      started_at: '2026-12-18T10:00:01Z', finished_at: '2026-12-18T10:00:03Z',
    })))[0].duration_ms).toBe(2000);
  });

  it('continues to vector indexing and automatically completes publication', async () => {
    const continuedRun: TaskRunSummary = {
      ...sampleRun,
      run_id: '99999999-9999-9999-9999-999999999999',
      target_stage: 'CHUNK',
      current_stage: 'CHUNK',
    };
    const continuedChain: ProcessingChainSummary = {
      ...sampleChains[0],
      can_continue: true,
      latest_run: continuedRun,
    };
    vi.mocked(taskCenterApi.listChains).mockResolvedValue({
      items: [continuedChain],
      total: 1,
      stats: { pending_start: 0, queued: 0, running: 0, failed: 0, succeeded: 1 },
      maximum_open_stage: 'PUBLISHED',
    });
    const continueRun = vi.spyOn(taskCenterApi, 'continueRun').mockResolvedValue({
      run: continuedRun,
      action: 'continue',
    });

    const el = renderTasks(superAdmin);
    await waitFor(() => (el.textContent ?? '').includes('report.pdf'));
    const continueButton = Array.from(el.querySelectorAll<HTMLButtonElement>('button')).find(
      (button) => button.textContent?.trim() === '继续处理',
    );
    expect(continueButton).toBeTruthy();
    act(() => continueButton!.click());

    await waitFor(() => (document.body.textContent ?? '').includes('确认继续处理'));
    const stageButtons = Array.from(
      document.body.querySelectorAll<HTMLButtonElement>('[data-testid="target-stage-slider"] button[data-stage]'),
    );
    expect(stageButtons.some((button) => button.dataset.stage === 'EMBEDDING')).toBe(false);
    expect(stageButtons.some((button) => button.dataset.stage === 'DOCUMENT_AI')).toBe(false);
    const vectorButton = stageButtons.find((button) => button.dataset.stage === 'PUBLISHED');
    expect(vectorButton?.textContent).toContain('向量索引');
    act(() => vectorButton!.click());

    const confirmButton = Array.from(document.body.querySelectorAll<HTMLButtonElement>('button')).find(
      (button) => button.textContent?.trim() === '确认执行',
    );
    expect(confirmButton).toBeTruthy();
    await waitFor(() => !confirmButton!.disabled && document.body.textContent!.includes('CDP Native V2'));
    act(() => confirmButton!.click());

    await waitFor(() => continueRun.mock.calls.length === 1);
    expect(continueRun).toHaveBeenCalledWith(continuedRun.run_id, { target_stage: 'PUBLISHED' });
  });

  it('opens retry confirmation dialog with explicit in-place Attempt message and calls API', async () => {
    const el = renderTasks(superAdmin);
    await waitFor(() => (el.textContent ?? '').includes('notes.md'));
    const retryBtn = Array.from(el.querySelectorAll<HTMLButtonElement>('button')).find(
      (b) => b.textContent?.trim() === '重试',
    );
    expect(retryBtn).toBeTruthy();
    act(() => retryBtn!.click());

    await waitFor(() => (document.body.textContent ?? '').includes('保留本次处理，仅重新执行失败阶段'));
    const confirmBtn = Array.from(document.body.querySelectorAll<HTMLButtonElement>('button')).find(
      (b) => b.textContent?.trim() === '确认执行',
    );
    expect(confirmBtn).toBeTruthy();
    act(() => confirmBtn!.click());

    await waitFor(() => vi.mocked(taskCenterApi.retryRun).mock.calls.length === 1);
    expect(taskCenterApi.retryRun).toHaveBeenCalledWith(failedRun.run_id);
  });

  it('toggles server status filters and respects account display rules', async () => {
    vi.mocked(taskCenterApi.listChains).mockResolvedValue({
      items: sampleChains.map((c, i) => ({ ...c, latest_initiator: {
        actor_type: i ? 'user' : 'deleted', actor_name: i ? '？？' : '旧姓名', actor_employee_id: null,
      } })), total: 2, maximum_open_stage: 'PUBLISHED',
      stats: { pending_start: 0, queued: 0, running: 0, failed: 1, succeeded: 1 },
    });
    const el = renderTasks(superAdmin, '/tasks?page=2');
    await waitFor(() => !!el.textContent?.includes('账号已删除'));
    expect(el.textContent).toContain('姓名不可用');
    expect(el.textContent).not.toContain('旧姓名');
    const card = el.querySelector<HTMLButtonElement>('[data-testid="stat-card-failed"]')!;
    act(() => card.click());
    await waitFor(() => card.getAttribute('aria-pressed') === 'true');
    expect(taskCenterApi.listChains).toHaveBeenLastCalledWith(expect.objectContaining({ status: 'failed', offset: 0 }), expect.anything());
    act(() => card.click());
    await waitFor(() => card.getAttribute('aria-pressed') === 'false');
    expect(taskCenterApi.listChains).toHaveBeenLastCalledWith(expect.objectContaining({ status: undefined }), expect.anything());
  });

  it('uses real historical run numbers and confirms reprocessing against the selected run', async () => {
    const old: TaskRunSummary = { ...sampleRun, run_id: 'old', run_number: 7,
      parent_run_number: null, is_latest: false, target_stage: 'CHUNK' };
    vi.mocked(taskCenterApi.chainDetail).mockResolvedValue({ chain: sampleChains[0],
      runs: [{ ...sampleRun, run_number: 8, parent_run_number: 7 }, old], maximum_open_stage: 'PUBLISHED' });
    const reprocess = vi.spyOn(taskCenterApi, 'reprocessRun').mockResolvedValue({ run: sampleRun, action: 'reprocess' });
    const el = renderTasks(superAdmin);
    await waitFor(() => !!el.querySelector('[aria-label="展开处理记录"]'));
    act(() => el.querySelector<HTMLButtonElement>('[aria-label="展开处理记录"]')!.click());
    await waitFor(() => !!el.textContent?.includes('第8次处理'));
    expect(el.textContent).toContain('继承自第7次处理');
    expect(el.textContent).not.toContain('次尝试');
    const buttons = Array.from(el.querySelectorAll('button')).filter(b => b.textContent === '重新处理');
    act(() => buttons[1].click());
    await waitFor(() => !!document.body.textContent?.includes('确认执行'));
    expect(reprocess).not.toHaveBeenCalled();
    await waitFor(() => document.body.textContent!.includes('CDP Native V2'));
    act(() => Array.from(document.querySelectorAll('button')).find(b => b.textContent === '确认执行')!.click());
    await waitFor(() => !!reprocess.mock.calls.length);
    expect(reprocess).toHaveBeenCalledWith('old', { start_stage: 'MARKDOWN', target_stage: 'CHUNK' });
  });

  it('does not infer retries from attempt totals when events fail to load', async () => {
    vi.mocked(taskCenterApi.runEvents).mockRejectedValue(new Error('offline'));
    renderTasks(superAdmin, '/tasks?run=' + sampleRun.run_id);
    await waitFor(() => !!document.querySelector('[role="tab"]'));
    act(() => document.querySelectorAll<HTMLElement>('[role="tab"]')[1].click());
    await waitFor(() => !!document.body.textContent?.includes('offline'));
    expect(document.body.textContent).not.toMatch(/共重试|暂无阶段执行记录/);
  });

  it('keeps retry errors with their own execution and copies only safe text', async () => {
    const { run_id, initiator, created_at } = sampleRun;
    const { document_id, source_version_id } = sampleChains[0];
    const attempt: RunAttempt = {
      run_id, attempt_id: 'a1', attempt_number: 1, stage: 'EMBEDDING', state: 'failed',
      reused: false, reused_from_job_id: null, artifact_ids: [], started_at: created_at,
      finished_at: null, duration_ms: 7, executor_label: '系统 Worker',
      error_code: 'ReadTimeout', error_message: 'secret SQL',
    };
    const event: TaskEvent = {
      run_id, document_id, source_version_id, event_id: 'e1', stage: 'EMBEDDING',
      event_type: 'stage.failed', initiator, attempt_number: 1, run_number: 2, state: 'failed',
      executor_type: 'worker', executor_label: '系统 Worker', created_at, duration_ms: 7,
      error_code: 'ReadTimeout', error_message: 'read timed out', detail: {},
    };
    vi.mocked(taskCenterApi.runAttempts).mockResolvedValue([
      attempt, { ...attempt, attempt_id: 'a2', attempt_number: 2, state: 'succeeded', error_code: null, error_message: null },
      { ...attempt, attempt_id: 'a3', run_id: 'old', attempt_number: 9 },
    ]);
    vi.mocked(taskCenterApi.runEvents).mockResolvedValue([
      event, { ...event, event_id: 'wrong', source_version_id: 'old', error_code: 'WrongVersion' },
      { ...event, event_id: 'retry', event_type: 'run.retried', stage: null, attempt_number: null, error_code: null, error_message: null },
    ]);
    const writeText = vi.fn().mockResolvedValue(undefined);
    const original = Object.getOwnPropertyDescriptor(navigator, 'clipboard');
    Object.defineProperty(navigator, 'clipboard', { configurable: true, value: { writeText } });
    try {
      renderTasks(superAdmin, '/tasks?run=' + run_id);
      await waitFor(() => !!document.querySelector('[role="tab"]'));
      act(() => document.querySelectorAll<HTMLElement>('[role="tab"]')[1].click());
      await waitFor(() => !!document.body.textContent?.includes('首次执行'));
      const table = document.querySelector('table[aria-label="向量计算"]')!;
      expect(table.querySelector('tbody')?.textContent).toContain('第2次执行');
      expect(table.querySelector('tbody')?.textContent).not.toContain('ReadTimeout');
      expect(table.querySelectorAll('tbody')[1].textContent).toContain('read timed out');
      expect(document.body.textContent).toContain('共重试1次');
      expect(document.body.textContent).not.toMatch(/secret SQL|WrongVersion|第9次执行|系统 Worker/);
      await act(async () => table.querySelector<HTMLButtonElement>('details button')!.click());
      expect(writeText).toHaveBeenCalledWith(table.querySelector('details summary + div')!.textContent);
      expect(writeText.mock.calls[0][0]).toContain('原始错误信息已隐藏');
    } finally {
      if (original) Object.defineProperty(navigator, 'clipboard', original);
      else Reflect.deleteProperty(navigator, 'clipboard');
    }
  });

  it('joins historical products by identity across reversed strategy and model orders', async () => {
    const detail = await taskCenterApi.runDetail(sampleRun.run_id);
    const details = {
      CHUNK: { builds: { 长段: 'b1', 短段: 'b2' } },
      EMBEDDING: { pairs: [{ embedding_id: 'e2', build_id: 'b2' }, { embedding_id: 'e1', build_id: 'b1' }] },
      MILVUS: { resources: [{ object_id: 'o1', embedding_id: 'e1', build_id: 'b1' }] },
    };
    vi.mocked(taskCenterApi.runDetail).mockResolvedValue({ ...detail, run: { ...sampleRun,
      stages: sampleRun.stages.map(s => ({ ...s, detail: details[s.stage as keyof typeof details] })),
    } });
    function product(artifact_type: TaskArtifact['artifact_type'], artifact_id: string, model?: string): TaskArtifact {
      return { artifact_id, artifact_type, stage: 'EMBEDDING', state: 'ready', reused: false,
        created_at: null, reused_from_run_number: null, label: 'hidden-id', metadata: { model, revision: 'private' } };
    }
    vi.mocked(taskCenterApi.runArtifacts).mockResolvedValue([product('embedding', 'e1', '模型甲'),
      product('embedding', 'e2', '模型乙'), product('milvus_resource', 'o1'), product('index_version', 'v')]);
    renderTasks(superAdmin, '/tasks?run=' + sampleRun.run_id);
    await waitFor(() => !!document.querySelector('[role="tab"]'));
    act(() => document.querySelectorAll<HTMLElement>('[role="tab"]')[2].click());
    await waitFor(() => !!document.body.textContent?.includes('模型甲'));
    expect(document.body.textContent).toContain('模型甲长段');
    expect(document.body.textContent).toContain('模型乙短段');
    expect(document.body.textContent).toContain('长段模型甲');
    expect(document.body.textContent).not.toMatch(/已发布|hidden-id|private/);
    expect(taskCenterApi.runArtifacts).toHaveBeenCalledTimes(1);
  });

  it('opens right-side Task Detail Drawer and switches to artifacts tab', async () => {
    const el = renderTasks(superAdmin);
    await waitFor(() => (el.textContent ?? '').includes('report.pdf'));
    const detailBtn = Array.from(el.querySelectorAll<HTMLButtonElement>('button')).find(
      (b) => b.textContent?.trim() === '详情',
    );
    expect(detailBtn).toBeTruthy();
    act(() => detailBtn!.click());

    await waitFor(() => (document.body.textContent ?? '').includes('任务详情 · 第2次处理'));
    expect(document.body.textContent).not.toContain('系统 Worker');
    expect(document.body.textContent).toContain('前置上传');
    expect(document.querySelector('.MuiDrawer-paper a')?.getAttribute('href')).toBe('/documents/' + sampleChains[0].document_id);
    const artTab = Array.from(document.body.querySelectorAll<HTMLElement>('[role="tab"]')).find(
      (t) => t.textContent?.trim() === '处理产物',
    );
    expect(artTab).toBeTruthy();
    act(() => artTab!.click());
    await waitFor(() => (document.body.textContent ?? '').includes('MinerU'));
    expect(document.body.textContent).not.toContain('MD-EEEEEEEE');
  });
});
