import { act, type ReactNode } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  v5RetrievalApi,
  type DocumentFreshness,
  type DocumentRetrievalOptions,
  type EmbeddingOption,
  type RetrievalConsoleOptions,
} from '../../src/api/v5Retrieval';
import { taskCenterApi, type TaskRunSummary } from '../../src/api/taskCenter';
import { DocumentEmbeddingFreshness } from '../../src/features/retrieval/DocumentEmbeddingFreshness';
import { DocumentRetrievalPanel } from '../../src/features/retrieval/DocumentRetrievalPanel';
import { RetrievalConsole } from '../../src/features/retrieval/RetrievalConsole';
import { buildEmbeddingQuery, embeddingCatalogQuery, retrievalConsoleQuery } from '../../src/features/retrieval/documentEmbeddingChoices';
import { TaskDetailDrawer } from '../../src/features/processing/TaskDetailDrawer';

Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });

const BUILD_A = '11111111-1111-1111-1111-111111111111';
const BUILD_B = '22222222-2222-2222-2222-222222222222';
const EMBEDDING_A = '33333333-3333-3333-3333-333333333333';
const EMBEDDING_B = '44444444-4444-4444-4444-444444444444';
const DOCUMENT_ID = '55555555-5555-5555-5555-555555555555';
const KB_PUBLIC = '66666666-6666-6666-6666-666666666666';
const KB_PRIVATE = '77777777-7777-7777-7777-777777777777';
const PROFILE_KEY = 'a'.repeat(64);

const profile = {
  profile_key: PROFILE_KEY,
  identity: 'mock:sha256:1',
  provider: 'cdp.local.mock',
  provider_display_name: '离线 Mock',
  model: 'counter',
  display_name: '离线 Mock · counter',
  revision: 'cdp-mock-sha256/1',
  revision_status: 'cdp-mock-sha256/1',
  dimension: 8,
  metric: 'cosine' as const,
  binding_revision: 0,
  target_space: 'mock-only/1',
  contract_version: 'cdp-vector-space/mock-v1',
  is_default: true,
};

const embeddingOption: EmbeddingOption = {
  embedding_id: EMBEDDING_A,
  build_id: BUILD_A,
  profile_key: PROFILE_KEY,
  label: '离线 Mock · counter · 8 维 · cdp-mock-sha256/1',
  provider: 'cdp.local.mock',
  provider_display_name: '离线 Mock',
  model: 'counter',
  revision: 'cdp-mock-sha256/1',
  revision_status: 'cdp-mock-sha256/1',
  dimension: 8,
  metric: 'cosine',
  created_at: '2026-12-17T08:00:00Z',
  embedding_state: 'verified',
  resource_state: 'current',
  index_state: 'current',
  index_version_id: '88888888-8888-8888-8888-888888888888',
  index_label: 'Index V1',
  index_dimension: 8,
  searchable: true,
  is_default_profile: true,
};

const freshness: DocumentFreshness = {
  document_id: DOCUMENT_ID,
  status: 'CURRENT',
  default_profile: profile,
  default_profile_error: null,
  effective_build_count: 2,
  covered_build_count: 2,
  missing_embedding_count: 0,
  milvus_not_ready_count: 0,
  required_kb_count: 2,
  last_updated_at: '2026-12-17T08:00:00Z',
  latest_refresh_run_number: null,
  latest_refresh_state: null,
  latest_refresh_error: null,
  active_refresh_run_number: null,
  builds: [],
};

const documentOptions: DocumentRetrievalOptions = {
  document_id: DOCUMENT_ID,
  document_name: 'report.md',
  current_source_version_id: '99999999-9999-9999-9999-999999999999',
  builds: [
    {
      build_id: BUILD_A,
      build_code: 'CB-AAAAAA',
      label: 'Recursive · CB-AAAAAA · 1',
      strategy_id: 'recursive',
      strategy_display_name: 'Recursive',
      strategy_revision: '1',
      chunk_count: 4,
      verification_state: 'verified',
      created_at: '2026-12-17T08:00:00Z',
      is_effective: true,
      embedding_count: 1,
    },
    {
      build_id: BUILD_B,
      build_code: 'CB-BBBBBB',
      label: 'Native · CB-BBBBBB · 1',
      strategy_id: 'cdp_native',
      strategy_display_name: 'Native',
      strategy_revision: '1',
      chunk_count: 3,
      verification_state: 'verified',
      created_at: '2026-12-17T08:00:00Z',
      is_effective: true,
      embedding_count: 1,
    },
  ],
  default_profile: profile,
  default_profile_error: null,
  freshness,
  reranker: null,
};

const consoleOptions: RetrievalConsoleOptions = {
  knowledge_bases: [
    {
      id: KB_PUBLIC,
      name: 'PUBLIC',
      visibility: 'public',
      confidential: false,
      scope: 'Ordinary',
    },
    {
      id: KB_PRIVATE,
      name: 'PRIVATE',
      visibility: 'private',
      confidential: false,
      scope: 'Ordinary',
    },
  ],
  embedding_profiles: [profile],
  default_profile_key: PROFILE_KEY,
  default_profile_error: null,
  chunkers: [
    {
      strategy_id: 'cdp_native',
      display_name: 'CDP Native V2',
      strategy_revision: '1+s7.9f1.2',
    },
  ],
  reranker: null,
};

const refreshRun: TaskRunSummary = {
  run_id: 'aaaaaaaa-1111-1111-1111-111111111111',
  run_number: 4,
  run_label: 'R4',
  run_kind: 'continue',
  parent_run_id: 'bbbbbbbb-1111-1111-1111-111111111111',
  parent_run_number: 3,
  is_latest: true,
  start_stage: 'EMBEDDING',
  target_stage: 'PUBLISHED',
  current_stage: 'EMBEDDING',
  state: 'queued',
  cancellation_requested: false,
  force_rebuild: false,
  attempt_count: 0,
  initiator: { actor_type: 'user', actor_name: '管理员', actor_employee_id: 'A00001' },
  executor_type: 'worker',
  executor_label: '系统 Worker',
  created_at: '2026-12-17T08:00:00Z',
  started_at: null,
  finished_at: null,
  duration_ms: null,
  last_error: null,
  stages: [
    {
      stage: 'MARKDOWN', state: 'skipped', is_pre_stage: false,
      attempt_count: 0, reused: false, reused_from_job_id: null,
      reused_from_run_number: null, artifact_count: 0,
      started_at: null, finished_at: null, duration_ms: null,
      error_code: null, error_message: null,
    },
    {
      stage: 'VLM_CAPTION', state: 'skipped', is_pre_stage: false,
      attempt_count: 0, reused: false, reused_from_job_id: null,
      reused_from_run_number: null, artifact_count: 0,
      started_at: null, finished_at: null, duration_ms: null,
      error_code: null, error_message: null,
    },
    {
      stage: 'CHUNK', state: 'skipped', is_pre_stage: false,
      attempt_count: 0, reused: false, reused_from_job_id: null,
      reused_from_run_number: null, artifact_count: 0,
      started_at: null, finished_at: null, duration_ms: null,
      error_code: null, error_message: null,
    },
    {
      stage: 'EMBEDDING', state: 'queued', is_pre_stage: false,
      attempt_count: 0, reused: false, reused_from_job_id: null,
      reused_from_run_number: null, artifact_count: 0,
      started_at: null, finished_at: null, duration_ms: null,
      error_code: null, error_message: null,
    },
    {
      stage: 'MILVUS', state: 'pending', is_pre_stage: false,
      attempt_count: 0, reused: false, reused_from_job_id: null,
      reused_from_run_number: null, artifact_count: 0,
      started_at: null, finished_at: null, duration_ms: null,
      error_code: null, error_message: null,
    },
    {
      stage: 'PUBLISHED', state: 'pending', is_pre_stage: false,
      attempt_count: 0, reused: false, reused_from_job_id: null,
      reused_from_run_number: null, artifact_count: 0,
      started_at: null, finished_at: null, duration_ms: null,
      error_code: null, error_message: null,
    },
  ],
  refresh: {
    target_profile: profile,
    target_profile_key: PROFILE_KEY,
    total_builds: 3,
    completed_builds: 1,
    pending_builds: 2,
    reused_builds: 1,
    builds: [
      {
        build_id: BUILD_A,
        build_code: 'CB-AAAAAA',
        label: 'Recursive · CB-AAAAAA',
        strategy_id: 'recursive',
        strategy_revision: '1',
        chunk_count: 4,
        state: 'ready',
        embedding_id: EMBEDDING_A,
        stored_object_id: null,
        message: null,
      },
    ],
    default_changed: false,
    current_default_matches: true,
    message: null,
    parent_run_number: 3,
    updated_at: '2026-12-17T08:00:00Z',
  },
};

const roots: Root[] = [];
const hosts: HTMLDivElement[] = [];

afterEach(() => {
  for (const root of roots.splice(0)) act(() => root.unmount());
  for (const host of hosts.splice(0)) host.remove();
  document.body.replaceChildren();
  vi.restoreAllMocks();
});

beforeEach(() => {
  vi.spyOn(v5RetrievalApi, 'consoleOptions').mockResolvedValue(consoleOptions);
});

async function waitFor(predicate: () => boolean, rounds = 140) {
  for (let i = 0; i < rounds; i += 1) {
    if (predicate()) return;
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 15));
    });
  }
  throw new Error('Timed out waiting for condition');
}

function render(node: ReactNode) {
  const host = document.createElement('div');
  document.body.appendChild(host);
  hosts.push(host);
  const root = createRoot(host);
  roots.push(root);
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false }, mutations: { retry: false } },
  });
  act(() => {
    root.render(
      <QueryClientProvider client={client}>
        <MemoryRouter>{node}</MemoryRouter>
      </QueryClientProvider>,
    );
  });
  return host;
}

function nativeSet(element: HTMLInputElement | HTMLTextAreaElement, value: string) {
  const prototype = element instanceof HTMLTextAreaElement
    ? HTMLTextAreaElement.prototype
    : HTMLInputElement.prototype;
  const setter = Object.getOwnPropertyDescriptor(prototype, 'value')?.set;
  setter?.call(element, value);
  element.dispatchEvent(new Event('input', { bubbles: true }));
  element.dispatchEvent(new Event('change', { bubbles: true }));
}

async function openSelectByLabel(host: HTMLElement, labelText: string) {
  const label = Array.from(host.querySelectorAll('label')).find(
    (item) => item.textContent?.includes(labelText),
  );
  const control = label?.closest<HTMLElement>('.MuiFormControl-root')
    ?? label?.parentElement;
  const trigger = control?.querySelector<HTMLElement>('[role="combobox"]');
  expect(trigger).toBeTruthy();
  await act(async () => {
    trigger!.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, button: 0 }));
    await new Promise((resolve) => setTimeout(resolve, 20));
  });
}

async function chooseOption(text: string) {
  const option = Array.from(document.querySelectorAll<HTMLElement>('[role="option"]'))
    .find((item) => item.textContent?.includes(text));
  expect(option).toBeTruthy();
  await act(async () => {
    option!.click();
    await new Promise((resolve) => setTimeout(resolve, 25));
  });
}

describe('Phase 5.9 retrieval', () => {
  const defaults = { default_mode: 'lexical' as const, modes: ['hybrid' as const, 'lexical' as const],
    dense_top_k: 12, lexical_top_k: 14, fusion_top_k: 17, top_n: 5, rrf_k: 20, rerank: true, min_rerank_score: 0.2 };

  it('offers opt-in document diversity only for hybrid console searches', async () => {
    vi.spyOn(v5RetrievalApi, 'consoleOptions').mockResolvedValue({
      ...consoleOptions, modes: defaults.modes, defaults,
    });
    const host = render(<RetrievalConsole />);
    await waitFor(() => Boolean(host.textContent?.includes('Lexical · 关键词')));
    expect(host.textContent).not.toContain('多文档对比');
    await openSelectByLabel(host, '检索模式');
    await chooseOption('Hybrid');
    const toggle = Array.from(host.querySelectorAll('label')).find(l => l.textContent?.includes('多文档对比'))!
      .querySelector('input')!;
    expect(toggle.checked).toBe(false);
    await act(async () => toggle.click());
    expect(toggle.checked).toBe(true);
    await act(async () => Array.from(host.querySelectorAll('button')).find(b => b.textContent === '重置')!.click());
    expect(host.textContent).not.toContain('多文档对比');
  });

  it('honours the allowed modes, independent limits, source ranks and degraded execution', async () => {
    vi.spyOn(v5RetrievalApi, 'documentOptions').mockResolvedValue({
      ...documentOptions, modes: defaults.modes, defaults,
      reranker: { available: true, display_name: 'reranker', model: 'mock/ranker', reason: null },
    });
    vi.spyOn(v5RetrievalApi, 'buildEmbeddings').mockResolvedValue({
      build_id: BUILD_A, build: null, items: [embeddingOption], unavailable_count: 0,
    });
    const search = vi.spyOn(v5RetrievalApi, 'searchDocument').mockResolvedValue({
      document_id: DOCUMENT_ID, document_code: 'D', document_name: '报告', build_id: BUILD_A,
      embedding_profile: profile, top_k: 14, top_n: 5, unique_candidate_count: 1,
      actual_mode: 'lexical', degraded_reason: 'dense_timeout', insufficient_evidence: true,
      diagnostics: { timings_ms: { total: 89 }, before_limit: 3, after_limit: 1, duplicates: 2 },
      items: [{ document_id: DOCUMENT_ID, document_name: '报告', document_code: 'D', seq: 7, text: '原文证据',
        chunk_id: 'chunk', rank: 1, score: 3, vector_score: null, rerank_score: null,
        lexical_rank: 3, lexical_score: 2.5, pages: [8], heading_path: ['标题', '背景'],
        build_id: BUILD_A, build_label: 'A', build_strategy_id: 'recursive', build_strategy_revision: '1',
        embedding_id: EMBEDDING_A, embedding_label: 'E', embedding_profile_key: PROFILE_KEY,
        embedding_provider: 'mock', embedding_model: 'counter', embedding_dimension: 64,
        index_version_id: 'index', index_label: 'I', index_state: 'current', source_kbs: [] }],
      reranked: false, reranker_status: 'not_requested', reranker_error: null, reranker_model: null,
    });
    const host = render(<DocumentRetrievalPanel documentId={DOCUMENT_ID} />);
    await waitFor(() => Boolean(host.textContent?.includes('Lexical · 关键词')));
    const submit = Array.from(host.querySelectorAll('button')).find(b => b.textContent?.includes('执行检索'))!;
    await act(async () => nativeSet(host.querySelector('textarea')!, 'DPR'));
    await act(async () => host.querySelector<HTMLInputElement>('input[type=checkbox]')!.click());
    await waitFor(() => !submit.disabled);
    await act(async () => submit.click());
    await waitFor(() => Boolean(host.textContent?.includes('原文证据')));
    expect(search).toHaveBeenCalledWith(DOCUMENT_ID, expect.objectContaining({ mode: 'lexical', top_k: 14, rerank: false }));
    expect(host.textContent).toContain('第 8 页 · 标题 › 背景');
    expect(host.textContent).toContain('Lexical #3 · BM25 2.5');
    expect(host.textContent).toContain('证据不足');
    expect(host.textContent).toContain('89.0 ms');
    await openSelectByLabel(host, '检索模式');
    expect(document.querySelector('[role=listbox]')?.textContent).not.toContain('Dense');
    await chooseOption('Hybrid');
    expect(host.textContent).not.toContain('原文证据');
    const numbers = host.querySelectorAll<HTMLInputElement>('input[type=number]');
    expect([...numbers].map(el => el.value)).toEqual(['12', '14', '17', '20', '5']);
    await act(async () => nativeSet(numbers[3], '0'));
    expect(submit.disabled).toBe(true);
    await act(async () => nativeSet(numbers[3], '60'));
    await act(async () => submit.click());
    await waitFor(() => Boolean(host.textContent?.includes('dense_timeout')));
    expect(search).toHaveBeenLastCalledWith(DOCUMENT_ID, expect.objectContaining({
      mode: 'hybrid', dense_top_k: 12, lexical_top_k: 14, top_k: 17, fusion_top_k: 17, rrf_k: 60, top_n: 5, rerank: false,
    }));
  });
});

describe('Phase 5 Retrieval frontend', () => {
  it('reuses fresh console options across views while keeping build resources scoped to the KB', async () => {
    const client = new QueryClient({ defaultOptions: { queries: { staleTime: 10000 } } });
    await client.prefetchQuery(embeddingCatalogQuery());
    expect(await client.fetchQuery(retrievalConsoleQuery())).toEqual(consoleOptions);
    expect(v5RetrievalApi.consoleOptions).toHaveBeenCalledTimes(1);
    const builds = vi.spyOn(v5RetrievalApi, 'buildEmbeddings').mockResolvedValue({
      build_id: BUILD_A, build: null, items: [], unavailable_count: 0,
    });
    for (const kb of [KB_PUBLIC, KB_PUBLIC, KB_PRIVATE]) {
      await client.fetchQuery(buildEmbeddingQuery(DOCUMENT_ID, BUILD_A, kb));
    }
    expect(builds.mock.calls.map(call => call[2])).toEqual([KB_PUBLIC, KB_PRIVATE]);
    client.clear();
  });

  it('renders single-document retrieval without KB controls or raw UUIDs and enforces query/TopN validation', async () => {
    vi.spyOn(v5RetrievalApi, 'freshness').mockResolvedValue(freshness);
    vi.spyOn(v5RetrievalApi, 'documentOptions').mockResolvedValue(documentOptions);
    vi.spyOn(v5RetrievalApi, 'buildEmbeddings').mockResolvedValue({
      build_id: BUILD_A,
      build: { label: documentOptions.builds[0].label },
      items: [embeddingOption],
      unavailable_count: 0,
    });
    const searchSpy = vi.spyOn(v5RetrievalApi, 'searchDocument').mockResolvedValue({
      document_id: DOCUMENT_ID,
      document_code: 'DOC-12345678',
      document_name: 'report.md',
      build_id: BUILD_A,
      embedding_profile: profile,
      top_k: 10,
      top_n: 5,
      unique_candidate_count: 4,
      items: [{
        rank: 1,
        score: 0.91,
        vector_score: 0.91,
        rerank_score: null,
        document_id: DOCUMENT_ID,
        document_code: 'DOC-12345678',
        document_name: 'report.md',
        chunk_id: 'cccccccc-cccc-cccc-cccc-cccccccccccc',
        seq: 0,
        text: '完整 Chunk 内容用于展示。',
        build_id: BUILD_A,
        build_label: 'Recursive · CB-AAAAAA · 1',
        build_strategy_id: 'recursive',
        build_strategy_revision: '1',
        embedding_id: EMBEDDING_A,
        embedding_label: embeddingOption.label,
        embedding_profile_key: PROFILE_KEY,
        embedding_provider: '离线 Mock',
        embedding_model: 'counter',
        embedding_dimension: 8,
        index_version_id: embeddingOption.index_version_id,
        index_label: 'Index V1',
        index_state: 'current',
        source_kbs: [],
      }],
      reranked: false,
      reranker_status: 'not_requested',
      reranker_model: null,
      reranker_error: null,
    });

    const host = render(
      <DocumentRetrievalPanel
        documentId={DOCUMENT_ID}
        kbId={KB_PUBLIC}
      />,
    );
    await waitFor(() => host.textContent?.includes('Recursive') === true);
    expect(host.textContent).not.toContain('CB-');
    expect(host.textContent).not.toContain('知识库范围');
    expect(host.textContent).not.toContain(BUILD_A);
    expect(host.textContent).not.toContain(EMBEDDING_A);

    const submit = Array.from(host.querySelectorAll('button')).find(
      (item) => item.textContent?.includes('执行检索'),
    ) as HTMLButtonElement;
    expect(submit.disabled).toBe(true);

    const queryRoot = host.querySelector('[data-testid="document-retrieval-query"]');
    const textarea = (queryRoot?.matches('textarea') ? queryRoot : queryRoot?.querySelector('textarea')) as HTMLTextAreaElement;
    await act(async () => {
      nativeSet(textarea, '查找 ECG 内容');
    });
    await openSelectByLabel(host, 'Embedding');
    await chooseOption('counter');

    const numberInputs = Array.from(host.querySelectorAll<HTMLInputElement>('input[type="number"]'));
    await act(async () => {
      nativeSet(numberInputs[1], '11');
    });
    expect(submit.disabled).toBe(true);
    expect(host.textContent).toContain('TopN 不得大于 TopK');

    await act(async () => {
      nativeSet(numberInputs[1], '5');
    });
    expect(submit.disabled).toBe(false);
    await act(async () => {
      submit.click();
      await new Promise((resolve) => setTimeout(resolve, 30));
    });
    await waitFor(() => searchSpy.mock.calls.length === 1);
    expect(searchSpy).toHaveBeenCalledWith(
      DOCUMENT_ID,
      expect.objectContaining({
        kb_id: KB_PUBLIC,
        build_id: BUILD_A,
        embedding_id: EMBEDDING_A,
        query: '查找 ECG 内容',
        top_k: 10,
        top_n: 5,
        rerank: false,
      }),
    );
    await waitFor(() => host.textContent?.includes('完整 Chunk 内容用于展示。') === true);
    const list = host.querySelector('[data-testid="document-retrieval-result-list"]')!;
    expect(list.textContent).toContain('Chunk #0');
    expect(list.textContent).toContain('向量 0.9100');
    expect(list.textContent).not.toMatch(/report.md|Index|counter|重排|展开完整内容/);
    expect(host.textContent).toContain('未重排');
    await act(async () => nativeSet(textarea, '另一条查询'));
    await waitFor(() => !host.contains(list));
  });

  it('runs the global console with selected KBs, cross-document profile and coverage', async () => {
    const coverageSpy = vi.spyOn(v5RetrievalApi, 'consoleCoverage').mockResolvedValue({
      profile,
      chunker_id: 'cdp_native',
      coverage: {
        selected_kb_count: 1,
        authorized_document_count: 2,
        with_embedding_document_count: 2,
        missing_embedding_document_count: 0,
        milvus_not_ready_document_count: 0,
        searchable_document_count: 2,
        no_chunk_build_document_count: 0,
      },
    });
    const searchSpy = vi.spyOn(v5RetrievalApi, 'consoleSearch').mockResolvedValue({
      profile,
      chunker_id: 'cdp_native',
      coverage: {
        selected_kb_count: 1,
        authorized_document_count: 2,
        with_embedding_document_count: 2,
        missing_embedding_document_count: 0,
        milvus_not_ready_document_count: 0,
        searchable_document_count: 2,
        no_chunk_build_document_count: 0,
      },
      top_k: 10,
      top_n: 5,
      unique_candidate_count: 2,
      items: [{
        rank: 1,
        score: 0.88,
        vector_score: 0.88,
        rerank_score: null,
        document_id: DOCUMENT_ID,
        document_code: 'DOC-12345678',
        document_name: 'report.md',
        chunk_id: 'dddddddd-dddd-dddd-dddd-dddddddddddd',
        seq: 0,
        text: '全局检索命中的 Chunk。',
        display_title: '版本对应报告',
        build_id: BUILD_A,
        build_label: 'Recursive · CB-AAAAAA · 1',
        build_strategy_id: 'recursive',
        build_strategy_revision: '1',
        embedding_id: EMBEDDING_A,
        embedding_label: embeddingOption.label,
        embedding_profile_key: PROFILE_KEY,
        embedding_provider: '离线 Mock',
        embedding_model: 'counter',
        embedding_dimension: 8,
        index_version_id: embeddingOption.index_version_id,
        index_label: 'Index V1',
        index_state: 'current',
        source_kbs: ['PUBLIC'],
      }],
      reranked: false,
      reranker_status: 'not_requested',
      reranker_model: null,
      reranker_error: null,
      message: null,
    });

    const host = render(<RetrievalConsole />);
    await waitFor(() => host.textContent?.includes('检索实验台') === true);
    expect(host.textContent).not.toContain('Embedding Profile');
    expect(host.textContent).not.toContain('检索覆盖情况');
    expect(host.textContent).toContain('选择知识库并输入查询内容');

    await waitFor(() => {
      const label = Array.from(host.querySelectorAll('label')).find(
        (item) => item.textContent?.includes('知识库'),
      );
      const trigger = label
        ?.closest<HTMLElement>('.MuiFormControl-root')
        ?.querySelector<HTMLElement>('[role="combobox"]');
      return Boolean(
        trigger
        && !trigger.hasAttribute('disabled')
        && trigger.getAttribute('aria-disabled') !== 'true'
        && !trigger.classList.contains('Mui-disabled'),
      );
    });
    await openSelectByLabel(host, '知识库');
    await chooseOption('PUBLIC');
    await waitFor(() => coverageSpy.mock.calls.length === 1);
    expect(coverageSpy).toHaveBeenCalledWith(
      expect.objectContaining({
        kb_ids: [KB_PUBLIC],
        profile_key: PROFILE_KEY,
        chunker_id: 'cdp_native',
      }),
      expect.anything(),
    );
    await waitFor(() => Boolean(host.querySelector('[data-testid="retrieval-console-coverage"]')));

    const queryRoot = host.querySelector('[data-testid="retrieval-console-query"]');
    const textarea = (queryRoot?.matches('textarea') ? queryRoot : queryRoot?.querySelector('textarea')) as HTMLTextAreaElement;
    await act(async () => {
      nativeSet(textarea, '全局 Query');
    });
    const submit = Array.from(host.querySelectorAll('button')).find(
      (item) => item.textContent?.includes('开始检索'),
    ) as HTMLButtonElement;
    await waitFor(() => submit.disabled === false);
    await act(async () => {
      submit.click();
      await new Promise((resolve) => setTimeout(resolve, 30));
    });
    expect(searchSpy).toHaveBeenCalledTimes(1);
    expect(searchSpy).toHaveBeenCalledWith(
      expect.objectContaining({
        kb_ids: [KB_PUBLIC],
        profile_key: PROFILE_KEY,
        chunker_id: 'cdp_native',
        query: '全局 Query',
        top_k: 10,
        top_n: 10,
        rerank: false,
      }),
    );
    await waitFor(() => host.textContent?.includes('全局检索命中的 Chunk。') === true);
    expect(host.textContent).not.toContain(KB_PUBLIC);
    const hit = host.querySelector('[data-testid="retrieval-result-item"]')!;
    expect(hit.textContent).toContain('版本对应报告');
    expect(hit.textContent).toContain('report.md');
    expect(hit.textContent).toContain('#1');
    expect(hit.textContent).toContain('Chunk #0');
    expect(hit.textContent).toContain('向量 0.8800');
    expect(hit.textContent).toContain('PUBLIC');
    expect(hit.querySelector('a')?.getAttribute('href')).toBe(`/documents/${DOCUMENT_ID}?kb_id=${KB_PUBLIC}`);
    const numbers = host.querySelectorAll<HTMLInputElement>('input[type="number"]');
    await act(async () => nativeSet(numbers[1], '11'));
    expect(submit.disabled).toBe(true);
    expect(host.textContent).toContain('TopN 不得大于 TopK');
    await act(async () => host.querySelector<HTMLButtonElement>('button[aria-expanded="false"]')!.click());
    expect(host.textContent).toContain('10 / 5');
    await act(async () => Array.from(host.querySelectorAll('button')).find(b => b.textContent === '重置')!.click());
    await waitFor(() => !host.contains(hit));
    expect(numbers[1].value).toBe('10');
    expect(host.textContent).not.toContain('检索覆盖情况');
  });

  it('keeps coverage scoped to the latest model and strategy and retries errors without reporting zero', async () => {
    const second = { ...profile, profile_key: 'version-two', revision: '2', is_default: false };
    const third = { ...second, profile_key: 'version-three', revision: '3' };
    vi.mocked(v5RetrievalApi.consoleOptions).mockResolvedValue({
      ...consoleOptions, embedding_profiles: [profile, second, third],
      chunkers: [
        ...consoleOptions.chunkers,
        { strategy_id: 'native', display_name: 'Native', strategy_revision: '2' },
        { strategy_id: 'token_window', display_name: 'Token Window Splitter',
          strategy_revision: `s7.3c.1+tokenizer+${'a'.repeat(64)}+library-1` },
      ],
      reranker: { available: true, display_name: 'reranker', model: 'mock/ranker', reason: null },
    });
    let release!: () => void;
    const pending = new Promise<void>(resolve => { release = resolve; });
    const spy = vi.spyOn(v5RetrievalApi, 'consoleCoverage').mockImplementation(async body => {
      if (body.profile_key === PROFILE_KEY) await pending;
      if (body.profile_key === third.profile_key && spy.mock.calls.length === 3) throw new Error('加载异常');
      const count = body.profile_key === PROFILE_KEY ? 4 : body.profile_key === third.profile_key ? 0 : 3;
      return {
        profile: body.profile_key === PROFILE_KEY ? profile : body.profile_key === third.profile_key ? third : second, chunker_id: body.chunker_id ?? null,
        coverage: {
          selected_kb_count: 1, authorized_document_count: 4, searchable_document_count: count,
          with_embedding_document_count: count, milvus_not_ready_document_count: 0,
          missing_embedding_document_count: 4 - count, no_chunk_build_document_count: 0,
        },
      };
    });
    const host = render(<RetrievalConsole />);
    await waitFor(() => Boolean(host.textContent?.includes('1 · counter')));
    await openSelectByLabel(host, '知识库');
    await chooseOption('PUBLIC');
    await waitFor(() => spy.mock.calls.length === 1);
    await openSelectByLabel(host, 'Embedding 模型');
    await chooseOption('2 · counter');
    await waitFor(() => Boolean(host.textContent?.includes('75%')));
    await act(async () => { release(); await pending; });
    expect(host.textContent).toContain('75%');
    expect(spy.mock.calls[1][0].profile_key).toBe('version-two');
    await act(async () => nativeSet(host.querySelector('textarea')!, 'test'));
    const submit = host.querySelector<HTMLButtonElement>('button[type="submit"]')!;
    expect(submit.disabled).toBe(false);
    await act(async () => host.querySelector<HTMLInputElement>('input[type="checkbox"]')!.click());
    expect(host.textContent).not.toContain('ranker');
    const fixed = Array.from(host.querySelectorAll('input')).find(f => f.value.includes('CDP Native V2'));
    expect(fixed?.readOnly).toBe(true);
    expect(host.textContent).not.toContain('Token Window Splitter');
    await openSelectByLabel(host, 'Embedding 模型');
    await chooseOption('3 · counter');
    await waitFor(() => Boolean(host.textContent?.includes('加载异常')));
    expect(host.textContent).not.toContain('75%');
    expect(host.textContent).not.toContain('0%');
    expect(submit.disabled).toBe(true);
    await act(async () => Array.from(host.querySelectorAll('button')).find(b => b.textContent === '重试')!.click());
    await waitFor(() => Boolean(host.textContent?.includes('全部 4 个文档暂不可检索')));
    expect(submit.disabled).toBe(true);
    expect(spy).toHaveBeenCalledTimes(4);
    await openSelectByLabel(host, 'Embedding 模型');
    await chooseOption('2 · counter');
    await waitFor(() => Boolean(host.textContent?.includes('75%')));
    if (spy.mock.calls.length === 4) {
      // The previous profile is still fresh. Its cached coverage must remain scoped to V2.
      expect(spy.mock.calls[1][0].profile_key).toBe('version-two');
    }
    expect(new Set(spy.mock.calls.map(([scope]) => scope.chunker_id))).toEqual(new Set(['cdp_native']));
    expect(host.textContent).not.toContain('Token Window Splitter');
    expect(host.textContent).not.toContain('s7.3c.1');
  });

  it('reloads embeddings and clears the old selection when ChunkBuild changes', async () => {
    vi.spyOn(v5RetrievalApi, 'freshness').mockResolvedValue(freshness);
    vi.spyOn(v5RetrievalApi, 'documentOptions').mockResolvedValue(documentOptions);
    const embeddingB: EmbeddingOption = {
      ...embeddingOption,
      embedding_id: EMBEDDING_B,
      build_id: BUILD_B,
      label: '离线 Mock · counter · 8 维 · 新 Build',
      index_version_id: 'bbbbbbbb-8888-8888-8888-888888888888',
      index_label: 'Index V2',
    };
    const buildEmbeddingsSpy = vi.spyOn(v5RetrievalApi, 'buildEmbeddings')
      .mockImplementation(async (_documentId, buildId) => ({
        build_id: buildId,
        build: null,
        items: buildId === BUILD_A ? [embeddingOption] : [embeddingB],
        unavailable_count: 0,
      }));
    const host = render(
      <DocumentRetrievalPanel
        documentId={DOCUMENT_ID}
        kbId={KB_PUBLIC}
      />,
    );
    await waitFor(() => buildEmbeddingsSpy.mock.calls.length === 1);
    const embeddingControl = (() => {
      const label = Array.from(host.querySelectorAll('label')).find(
        (item) => item.textContent?.includes('Embedding'),
      );
      return label?.closest<HTMLElement>('.MuiFormControl-root');
    })();
    await waitFor(() => {
      const trigger = embeddingControl?.querySelector<HTMLElement>('[role="combobox"]');
      return Boolean(
        trigger
        && trigger.getAttribute('aria-disabled') !== 'true'
        && !trigger.classList.contains('Mui-disabled'),
      );
    });
    await openSelectByLabel(host, 'Embedding');
    await chooseOption('counter');
    expect(embeddingControl?.querySelector<HTMLInputElement>('input')?.value).toBe(EMBEDDING_A);

    await openSelectByLabel(host, 'ChunkBuild');
    await chooseOption('Native');
    await waitFor(() => buildEmbeddingsSpy.mock.calls.some(
      (call) => call[1] === BUILD_B,
    ));
    await waitFor(() => embeddingControl?.querySelector<HTMLInputElement>('input')?.value === EMBEDDING_B);
    expect(host.querySelector('[data-testid="document-embedding-freshness"]')).toBeNull();
  });

  it('ignores the previous build response when it arrives last', async () => {
    vi.spyOn(v5RetrievalApi, 'documentOptions').mockResolvedValue(documentOptions);
    let finish!: () => void;
    const pending = new Promise<void>(resolve => { finish = resolve; });
    const load = vi.spyOn(v5RetrievalApi, 'buildEmbeddings').mockImplementation(async (_, id) => {
      if (id === BUILD_A) await pending;
      return {
        build_id: id, build: null, unavailable_count: 0,
        items: id === BUILD_A ? [embeddingOption] : [{
          ...embeddingOption, build_id: BUILD_B, embedding_id: EMBEDDING_B, model: 'second',
        }],
      };
    });
    const host = render(<DocumentRetrievalPanel documentId={DOCUMENT_ID} />);
    await waitFor(() => load.mock.calls.length === 1);
    await openSelectByLabel(host, 'ChunkBuild');
    await chooseOption('Native');
    await waitFor(() => Boolean(host.textContent?.includes('second')));
    await act(async () => { finish(); await pending; });
    expect(host.textContent).toContain('second');
    expect(host.textContent).not.toContain('counter');
  });

  it('lists disabled catalog profiles without granting search and retains historical resources', async () => {
    vi.spyOn(v5RetrievalApi, 'documentOptions').mockResolvedValue({
      ...documentOptions,
      freshness: { ...freshness, builds: documentOptions.builds.map(build => ({
        ...build, state: 'missing', embedding_ready: false, dense_ready: false,
        current_ready: false, reason: 'EMBEDDING_MISSING',
      })) },
    });
    const historical = {
      ...embeddingOption, profile_key: 'old', model: 'archive', revision: 'v1',
      resource_state: 'historical', is_default_profile: false,
    };
    vi.spyOn(v5RetrievalApi, 'buildEmbeddings').mockImplementation(async (_, id) => ({
      build_id: id, build: null, unavailable_count: 1,
      items: id === BUILD_A ? [historical, {
        ...historical, profile_key: 'other', embedding_id: EMBEDDING_B, revision: 'v2',
      }] : [],
    }));
    const host = render(<DocumentRetrievalPanel documentId={DOCUMENT_ID} />);
    await waitFor(() => Boolean(host.textContent?.includes('archive')));
    await openSelectByLabel(host, 'Embedding');
    const unavailable = document.querySelector('[role="option"][aria-disabled="true"]');
    expect(unavailable?.textContent).toContain('未生成');
    await chooseOption('2 · archive');
    expect(host.querySelector<HTMLInputElement>('input[value="'+EMBEDDING_B+'"]')).toBeTruthy();
    await act(async () => nativeSet(host.querySelector('textarea')!, 'query'));
    expect(host.querySelector<HTMLButtonElement>('button[type="submit"]')?.disabled).toBe(false);
    await openSelectByLabel(host, 'ChunkBuild');
    await chooseOption('Native');
    await waitFor(() => Boolean(host.textContent?.includes('暂无可用模型')));
    expect(host.querySelector<HTMLButtonElement>('button[type="submit"]')?.disabled).toBe(true);
  });

  it.each(['failed', 'unavailable'])('keeps zero vector scores and hides rerank scores on %s', async status => {
    vi.spyOn(v5RetrievalApi, 'documentOptions').mockResolvedValue({
      ...documentOptions, reranker: { available: true, display_name: 'Mock', model: 'mock', reason: null },
    });
    vi.spyOn(v5RetrievalApi, 'buildEmbeddings').mockResolvedValue({
      build_id: BUILD_A, build: null, items: [embeddingOption], unavailable_count: 0,
    });
    vi.spyOn(v5RetrievalApi, 'searchDocument').mockResolvedValue({
      document_id: DOCUMENT_ID, document_code: 'DOC', document_name: 'report.md',
      build_id: BUILD_A, embedding_profile: profile, top_k: 10, top_n: 10, unique_candidate_count: 1,
      reranked: false, reranker_status: status, reranker_error: '服务暂不可用', reranker_model: null,
      items: [{
        rank: 1, score: 0, vector_score: 0, rerank_score: 0.8, seq: 34, text: '测试正文',
        document_id: DOCUMENT_ID, document_code: 'DOC', document_name: 'report.md',
        chunk_id: 'chunk', build_id: BUILD_A, build_label: 'A', build_strategy_id: 'recursive',
        build_strategy_revision: '1', embedding_id: EMBEDDING_A, embedding_label: 'mock',
        embedding_profile_key: PROFILE_KEY, embedding_provider: profile.provider,
        embedding_model: profile.model, embedding_dimension: 8, index_version_id: 'index',
        index_label: 'Index', index_state: 'current', source_kbs: [],
      }],
    });
    const host = render(<DocumentRetrievalPanel documentId={DOCUMENT_ID} />);
    await waitFor(() => Boolean(host.textContent?.includes('counter')));
    await act(async () => nativeSet(host.querySelector('textarea')!, 'query'));
    await act(async () => host.querySelector<HTMLButtonElement>('button[type="submit"]')!.click());
    await waitFor(() => Boolean(host.textContent?.includes('重排降级')));
    expect(host.textContent).toContain('服务暂不可用');
    expect(host.textContent).toContain('Chunk #34');
    expect(host.textContent).toContain('向量 0.0000');
    expect(host.textContent).not.toContain('重排 0.8000');
  });

  it('shows Embedding freshness and submits one incremental refresh request', async () => {
    const outdated: DocumentFreshness = {
      ...freshness,
      status: 'OUTDATED',
      covered_build_count: 1,
      missing_embedding_count: 2,
      milvus_not_ready_count: 2,
      builds: [
        {
          build_id: BUILD_A,
          build_code: 'CB-AAAAAA',
          label: 'Recursive · CB-AAAAAA · 1',
          strategy_id: 'recursive',
          strategy_revision: '1',
          chunk_count: 4,
          state: 'CURRENT',
          embedding_ready: true,
          dense_ready: true,
          current_ready: true,
          reason: null,
        },
        {
          build_id: BUILD_B,
          build_code: 'CB-BBBBBB',
          label: 'Native · CB-BBBBBB · 1',
          strategy_id: 'cdp_native',
          strategy_revision: '1',
          chunk_count: 3,
          state: 'OUTDATED',
          embedding_ready: false,
          dense_ready: false,
          current_ready: false,
          reason: 'EMBEDDING_MISSING',
        },
      ],
    };
    vi.spyOn(v5RetrievalApi, 'freshness').mockResolvedValue(outdated);
    vi.spyOn(v5RetrievalApi, 'buildEmbeddings').mockImplementation(async (_, id) => ({
      build_id: id, build: null, unavailable_count: 0,
      items: id === BUILD_B ? [{
        ...embeddingOption, build_id: id, profile_key: 'legacy', model: 'archive',
        resource_state: 'historical', is_default_profile: false,
      }] : [],
    }));
    const refreshSpy = vi.spyOn(v5RetrievalApi, 'startEmbeddingRefresh').mockResolvedValue({
      action: 'embedding_refresh',
      run: refreshRun,
      target_profile: profile,
      missing_build_count: 2,
      total_build_count: 3,
      message: '已创建增量更新任务',
    });
    const host = render(
      <DocumentEmbeddingFreshness
        documentId={DOCUMENT_ID}
        kbId={KB_PUBLIC}
        canManage
      />,
    );
    await waitFor(() => host.textContent?.includes('已过时') === true);
    expect(host.textContent).toContain('默认模型覆盖 1/2');
    await waitFor(() => Boolean(host.textContent?.includes('archive')));
    const table = host.querySelector('table')!;
    expect(table.textContent).not.toContain('CB-');
    expect(Array.from(table.rows[0].cells, c => c.textContent)).toEqual([
      '模型 / 切分策略', 'Recursive4 个 Chunk', 'Native3 个 Chunk',
    ]);
    expect(Array.from(table.rows[1].cells, c => c.textContent)).toEqual(['counter默认', '已是最新', '未生成']);
    expect(Array.from(table.rows[2].cells, c => c.textContent)).toEqual(['archive', '不可用', '可检索']);

    const updateButton = Array.from(host.querySelectorAll('button')).find(
      (item) => item.textContent?.includes('更新 Embedding'),
    ) as HTMLButtonElement;
    await act(async () => updateButton.click());
    await waitFor(() => Boolean(document.querySelector('[data-testid="embedding-refresh-dialog"]')));
    expect(document.body.textContent).toContain('不会重新执行 MinerU、Markdown 或 Chunker');

    const confirm = Array.from(document.querySelectorAll('button')).find(
      (item) => item.textContent?.includes('开始更新'),
    ) as HTMLButtonElement;
    await act(async () => {
      confirm.click();
      await new Promise((resolve) => setTimeout(resolve, 30));
    });
    expect(refreshSpy).toHaveBeenCalledTimes(1);
    expect(refreshSpy).toHaveBeenCalledWith(DOCUMENT_ID, KB_PUBLIC);
  });

  it('shows Embedding refresh details in Task Center run drawer', async () => {
    vi.spyOn(taskCenterApi, 'runDetail').mockResolvedValue({
      run: refreshRun,
      document_id: DOCUMENT_ID,
      document_code: 'DOC-12345678',
      document_name: 'report.md',
      extension: 'md',
      confidential: false,
      source_version_id: '99999999-9999-9999-9999-999999999999',
      source_revision: 1,
      source_version_label: 'V1',
      upload_target_stage: 'PUBLISHED',
      context_kb_id: KB_PUBLIC,
      can_continue: false,
      can_retry: false,
      can_cancel: true,
      can_reprocess: false,
      can_publish: true,
      maximum_open_stage: 'PUBLISHED',
    });
    render(
      <TaskDetailDrawer
        runId={refreshRun.run_id}
        onClose={() => undefined}
        onAction={() => undefined}
      />,
    );
    await waitFor(() => Boolean(document.querySelector('[data-testid="embedding-refresh-summary"]')));
    const summary = document.querySelector('[data-testid="embedding-refresh-summary"]')!;
    expect(summary.textContent).toContain('Embedding 增量更新');
    expect(summary.textContent).toContain('已完成 1 / 3');
    expect(summary.textContent).toContain('待补齐 2');
    expect(summary.textContent).toContain('Recursive · CB-AAAAAA');
  });
});
