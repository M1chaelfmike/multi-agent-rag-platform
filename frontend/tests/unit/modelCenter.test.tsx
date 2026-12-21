import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { MemoryRouter } from 'react-router-dom';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { LegacyModels as Models, ObservationsPage } from '../../src/features/models/Models';
import { ModelAdminBar } from '../../src/features/models/ModelAdminBar';
import { KnowledgeBaseForm } from '../../src/features/knowledge-bases/KnowledgeBaseForms';
import { Indexing } from '../../src/features/indexing/Indexing';
import { Retrieval } from '../../src/features/retrieval/Retrieval';
import type { AdminSessionStatus, ProviderInfo, RegisteredModel } from '../../src/api/types';

(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const PROVIDERS: ProviderInfo[] = [
  {
    id: 'local',
    display_name: 'Local LlamaSwap',
    kind: 'local',
    enabled: true,
    adapter: 'llama_swap',
    capabilities: ['vlm_caption', 'embedding', 'reranker'],
    capability_status: { vlm_caption: 'configured', embedding: 'configured', reranker: 'configured' },
  },
  {
    id: 'cloud',
    display_name: 'SiliconFlow',
    kind: 'cloud',
    enabled: true,
    adapter: 'siliconflow',
    capabilities: ['vlm_caption', 'embedding', 'reranker'],
    capability_status: { vlm_caption: 'configured', embedding: 'configured', reranker: 'configured' },
  },
  {
    id: 'deepseek',
    display_name: 'DeepSeek',
    kind: 'cloud',
    enabled: false,
    adapter: 'deepseek_chat',
    capabilities: ['chat'],
    capability_status: { chat: 'PROVIDER_DISABLED' },
  },
];

const INITIAL_MODELS: RegisteredModel[] = [
  {
    id: '11111111-1111-4111-8111-111111111111',
    provider: 'local',
    provider_id: 'local',
    purpose: 'embedding',
    capability: 'embedding',
    model: 'qwen3-embedding-0.6b',
    api_model_name: 'qwen3-embedding-0.6b',
    display_name: 'Qwen3 Embedding 0.6B',
    status: 'unchecked',
    verification_status: 'pending',
    verification_error: null,
    verified_at: null,
    enabled: false,
    configured_enabled: false,
    visible: true,
    default: false,
    is_default: false,
    origin: 'user',
    dimension: null,
    error: null,
    provider_error: null,
    paired_reranker: null,
    context_tokens: 8192,
    row_version: 1,
    model_metadata: { context_tokens: 8192 },
  },
  {
    id: '22222222-2222-4222-8222-222222222222',
    provider: 'cloud',
    provider_id: 'cloud',
    purpose: 'embedding',
    capability: 'embedding',
    model: 'BAAI/bge-m3',
    api_model_name: 'BAAI/bge-m3',
    display_name: 'BGE-M3 Cloud',
    status: 'verified',
    verification_status: 'verified',
    verification_error: null,
    verified_at: '2026-12-09T12:00:00Z',
    enabled: true,
    configured_enabled: true,
    visible: true,
    default: true,
    is_default: true,
    origin: 'seed',
    dimension: 1024,
    error: null,
    provider_error: null,
    paired_reranker: 'BAAI/bge-reranker-v2-m3',
    context_tokens: 8192,
    row_version: 2,
    model_metadata: { dimension: 1024, context_tokens: 8192 },
  },
  {
    id: '33333333-3333-4333-8333-333333333333',
    provider: 'cloud',
    provider_id: 'cloud',
    purpose: 'reranker',
    capability: 'reranker',
    model: 'BAAI/bge-reranker-v2-m3',
    api_model_name: 'BAAI/bge-reranker-v2-m3',
    display_name: 'BGE Reranker Cloud',
    status: 'verified',
    verification_status: 'verified',
    verification_error: null,
    verified_at: '2026-12-09T12:00:00Z',
    enabled: true,
    configured_enabled: true,
    visible: true,
    default: true,
    is_default: true,
    origin: 'seed',
    dimension: null,
    error: null,
    provider_error: null,
    paired_reranker: null,
    context_tokens: null,
    row_version: 2,
    model_metadata: {},
  },
];

async function flush() {
  for (let i = 0; i < 6; i += 1) {
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 10));
    });
  }
}

function jsonResponse(data: unknown, status = 200) {
  return new Response(JSON.stringify(data), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

describe('V4 legacy Model Center compatibility, KB Binding & Retrieval Lab', () => {
  let container: HTMLDivElement;
  let root: Root;
  let storageSetSpy: ReturnType<typeof vi.fn>;

  beforeEach(() => {
    storageSetSpy = vi.fn();
    vi.stubGlobal('localStorage', {
      length: 0,
      clear: vi.fn(),
      getItem: vi.fn(() => null),
      setItem: storageSetSpy,
      removeItem: vi.fn(),
      key: vi.fn(() => null),
    });
    container = document.createElement('div');
    document.body.appendChild(container);
    root = createRoot(container);
  });

  afterEach(async () => {
    if (root) {
      await act(async () => {
        root.unmount();
      });
    }
    container?.remove();
    vi.unstubAllGlobals();
  });

  function renderWithProviders(node: React.ReactNode) {
    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false, staleTime: 0 }, mutations: { retry: false } },
    });
    return act(async () => {
      root.render(
        <QueryClientProvider client={queryClient}>
          <MemoryRouter>{node}</MemoryRouter>
        </QueryClientProvider>,
      );
    });
  }

  async function expandModels() {
    const button = Array.from(document.querySelectorAll('button')).find((item) => item.textContent === '全部展开');
    await act(async () => { button!.click(); });
    await flush();
  }

  it('groups by Provider (including disabled DeepSeek), triggers zero auto-probes, and keeps localStorage free of credentials', async () => {
    const calls: { url: string; method: string }[] = [];
    const session: AdminSessionStatus = { configured: true, authenticated: false, actor: null, auth_mode: null };

    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = init?.method ?? 'GET';
      calls.push({ url, method });
      if (url.endsWith('/api/v1/providers')) return jsonResponse({ providers: PROVIDERS });
      if (url.endsWith('/api/v1/models/admin/session')) return jsonResponse(session);
      if (url.includes('/api/v1/models')) return jsonResponse({ models: INITIAL_MODELS });
      if (url.endsWith('/api/v1/studio/model-observations')) {
        return jsonResponse({ sample_limit: 20, items: [], api_process_calls: [] });
      }
      return jsonResponse({}, 404);
    }));

    await renderWithProviders(<Models />);
    await flush();

    const text = document.body.textContent ?? '';
    expect(text).toContain('Local LlamaSwap (local)');
    expect(text).toContain('SiliconFlow (cloud)');
    expect(text).toContain('DeepSeek (deepseek)');
    expect(text).toContain('Provider 已停用');
    expect(calls.some((call) => call.url.includes('model-observations'))).toBe(false);
    // Zero write / verify / probe calls on mount.
    expect(calls.filter((call) => call.method !== 'GET')).toEqual([]);
    expect(calls.some((call) => call.url.includes('/verify') || call.url.includes('/probe'))).toBe(false);
    expect(localStorage.length).toBe(0);
  });

  it('enforces single-flight idempotent explicit Verify with zero retries on rapid double-click', async () => {
    const verifyBodies: { request_id: string }[] = [];
    let resolveVerify: ((res: Response) => void) | undefined;
    const session: AdminSessionStatus = { configured: true, authenticated: true, actor: 's6-op', auth_mode: 'session' };

    vi.stubGlobal('fetch', vi.fn((input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = init?.method ?? 'GET';
      if (url.endsWith('/api/v1/providers')) return Promise.resolve(jsonResponse({ providers: PROVIDERS }));
      if (url.endsWith('/api/v1/models/admin/session')) return Promise.resolve(jsonResponse(session));
      if (url.includes('/verify') && method === 'POST') {
        verifyBodies.push(JSON.parse(String(init?.body ?? '{}')));
        return new Promise<Response>((resolve) => { resolveVerify = resolve; });
      }
      if (url.includes('/api/v1/models')) return Promise.resolve(jsonResponse({ models: [INITIAL_MODELS[0]] }));
      if (url.endsWith('/api/v1/studio/model-observations')) {
        return Promise.resolve(jsonResponse({ sample_limit: 20, items: [], api_process_calls: [] }));
      }
      return Promise.resolve(jsonResponse({}, 404));
    }));

    await renderWithProviders(<Models />);
    await flush();
    await expandModels();

    const verifyButton = document.querySelector<HTMLButtonElement>('button[aria-label^="Embedding，待验证"]');
    expect(verifyButton).toBeTruthy();
    expect(verifyButton?.getAttribute('aria-disabled')).toBe('false');
    await act(async () => verifyButton!.click());
    expect(verifyBodies).toEqual([]);
    const confirm = Array.from(document.querySelectorAll('[role="dialog"] button')).find(
      (button) => button.textContent === '确认验证',
    ) as HTMLButtonElement;

    // Double-click synchronously before the first verify finishes.
    await act(async () => {
      confirm.click();
      confirm.click();
    });
    expect(verifyBodies).toHaveLength(1);
    expect(document.querySelector('button[aria-busy="true"]')?.textContent).toBe('Embedding');
    expect(verifyBodies[0].request_id).toMatch(/^[0-9a-f-]{36}$/i);

    await act(async () => {
      resolveVerify?.(jsonResponse({ detail: 'PROVIDER_TIMEOUT' }, 502));
    });
    await flush();
    // Must not auto-retry failed verification.
    expect(verifyBodies).toHaveLength(1);
    expect(document.body.textContent).toContain('PROVIDER_TIMEOUT');
  });

  it('keeps model actions visible and toggles only Provider groups', async () => {
    let model = INITIAL_MODELS[1];
    let finishPatch: (() => void) | undefined;
    const writes: unknown[] = [];
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith('/providers')) return jsonResponse({ providers: PROVIDERS });
      if (url.endsWith('/admin/session')) return jsonResponse({ configured: true, authenticated: true });
      if (init?.method === 'PATCH') {
        writes.push(JSON.parse(String(init.body)));
        return new Promise<Response>((resolve) => {
          finishPatch = () => {
            model = { ...model, visible: false, row_version: 3 };
            resolve(jsonResponse(model));
          };
        });
      }
      return jsonResponse({ models: [model] });
    }));
    await renderWithProviders(<Models />);
    await flush();
    const row = container.querySelector('[data-testid="registry-cloud-BAAI/bge-m3"]')!;
    const group = row.querySelector('[aria-label="模型操作"]')!;
    expect(row.querySelector('button[aria-expanded]')).toBeNull();
    expect(row.querySelector('h4')?.textContent).toBe('BGE-M3 Cloud');
    expect(Array.from(group.querySelectorAll('button'), (button) => button.getAttribute('aria-label'))).toEqual([
      '添加能力', '编辑模型', '已启用，停用模型', '正常显示，隐藏模型',
    ]);
    expect(group.querySelector<HTMLButtonElement>('button[aria-label="添加能力"]')?.disabled).toBe(true);
    expect(row.textContent).not.toContain('已启用');
    const collapse = Array.from(container.querySelectorAll('button')).find((button) => button.textContent === '全部折叠')!;
    await act(async () => collapse.click());
    const provider = container.querySelector('#registry-provider-cloud')!;
    expect(provider.querySelector('[aria-expanded]')?.getAttribute('aria-expanded')).toBe('false');
    await act(async () => provider.querySelector<HTMLButtonElement>('[aria-label="在此 Provider 添加模型"]')!.click());
    expect(document.querySelector('[role="dialog"]')?.textContent).toContain('新增模型草稿');
    expect(provider.querySelector('[aria-expanded]')?.getAttribute('aria-expanded')).toBe('false');
    const cancel = Array.from(document.querySelectorAll<HTMLButtonElement>('[role="dialog"] button'))
      .find((button) => button.textContent === '取消')!;
    await act(async () => cancel.click());
    await expandModels();
    const eye = group.querySelector<HTMLButtonElement>('button[aria-label="正常显示，隐藏模型"]')!;
    await act(async () => eye.click());
    await flush();
    expect(eye.getAttribute('aria-busy')).toBe('true');
    expect(eye.disabled).toBe(true);
    expect(writes).toEqual([{ row_version: 2, visible: false }]);
    await act(async () => finishPatch!());
    await flush();
    expect(group.querySelector('button[aria-label="已隐藏，恢复显示"]')).not.toBeNull();
  });

  it('renders verification colors and accessible names for only the declared Registry features', async () => {
    const model: RegisteredModel = { ...INITIAL_MODELS[0], purpose: 'chat', capability: 'chat',
      verification: { status: 'verified' },
      model_metadata: { features: { streaming: 'unknown', json_object: 'declared', tool_calling: 'failed' } },
      feature_verification: { json_object: { status: 'declared' }, tool_calling: { status: 'failed' },
        json_schema: { status: 'declared', can_verify: false } },
      addable_features: ['reasoning'],
    };
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith('/providers')) return jsonResponse({ providers: PROVIDERS });
      if (url.endsWith('/admin/session')) return jsonResponse({ configured: true, authenticated: true });
      return jsonResponse({ models: [model] });
    }));
    await renderWithProviders(<Models />);
    await flush();
    const group = container.querySelector('[role="group"][aria-label="模型能力"]');
    const chat = group?.querySelector('button[aria-label^="Chat，验证通过"]');
    const json = group?.querySelector('button[aria-label^="JSON Object，待验证"]');
    const tools = group?.querySelector('button[aria-label^="Tool Calling，验证失败"]');
    expect(chat?.classList.contains('MuiChip-colorSuccess')).toBe(true);
    expect(json?.classList.contains('MuiChip-colorWarning')).toBe(true);
    expect(tools?.classList.contains('MuiChip-colorError')).toBe(true);
    expect(chat?.textContent).toBe('Chat');
    expect(chat?.getAttribute('tabindex')).toBe('0');
    expect(chat?.parentElement?.closest('button')).toBeNull();
    expect(container.textContent).not.toContain('Thinking');
    expect(container.textContent).not.toContain('Streaming');
    const schema = group?.querySelector<HTMLButtonElement>('button[aria-label^="JSON Schema，待验证，暂不支持独立验证"]');
    expect(schema?.getAttribute('aria-disabled')).toBe('true');
    await act(async () => schema!.click());
    expect(document.querySelector('[role="dialog"]')).toBeNull();
  });

  it('defaults KnowledgeBaseForm to Cloud and excludes cross-provider models', async () => {
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith('/api/v1/retrieval/defaults')) {
        return jsonResponse({ provider: 'cloud', embedding: null, reranker: null, error: null });
      }
      if (url.includes('/api/v1/models')) return jsonResponse({ models: INITIAL_MODELS });
      return jsonResponse({}, 404);
    }));

    await renderWithProviders(<KnowledgeBaseForm />);
    await flush();

    const text = document.body.textContent ?? '';
    expect(text).toContain('新知识库默认使用 SiliconFlow（Cloud）组合');
    expect(text).toContain('BGE-M3 Cloud');
    expect(text).toContain('BGE Reranker Cloud');
    expect(text).not.toContain('Qwen3 Embedding 0.6B');
  });

  it('loads S5 search limits in Retrieval Lab and sends explicit mode without mixing unrelated fields', async () => {
    const searchPayloads: Record<string, unknown>[] = [];
    const kbId = 'aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa';

    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith('/api/v1/retrieval/defaults')) {
        return jsonResponse({
          provider: 'cloud',
          embedding: null,
          reranker: null,
          error: null,
          search: {
            default_mode: 'keyword',
            candidate_top_k: 12,
            keyword_top_k: 8,
            final_top_k: 4,
            rrf_k: 50,
            max_candidate_top_k: 30,
            max_keyword_top_k: 25,
            max_final_top_k: 10,
            max_query_chars: 2048,
            rerank_max_candidates: 25,
          },
        });
      }
      if (url.includes('/embedding')) {
        return jsonResponse({
          binding: { provider: 'cloud', model: 'BAAI/bge-m3', dimension: 1024 },
          indexed_documents: 1,
          rebuild: null,
          reranker_binding: { model_id: INITIAL_MODELS[2].id, model: INITIAL_MODELS[2], version: 1, source: 'default' },
        });
      }
      if (url.includes('/vector-indexes')) return jsonResponse({ items: [] });
      if (url.includes('/api/v1/models')) return jsonResponse({ models: INITIAL_MODELS });
      if (url.includes('/search') && init?.method === 'POST') {
        searchPayloads.push(JSON.parse(String(init.body)));
        return jsonResponse({
          result: 'SEARCHED',
          mode: 'keyword',
          candidate_count: 1,
          ready_index_count: 1,
          embedding_config: { provider: 'cloud', model: 'BAAI/bge-m3', dimension: 1024 },
          reranker: null,
          timings_ms: { keyword: 4.5, total: 5.2 },
          matches: [],
        });
      }
      return jsonResponse({}, 404);
    }));

    await renderWithProviders(<Retrieval kbId={kbId} />);
    await flush();

    const text = document.body.textContent ?? '';
    expect(text).toContain('返回 ≤ 10');
    expect(text).toContain('向量候选 ≤ 30');
    expect(text).toContain('关键词候选 ≤ 25');
    expect(text).toContain('查询 ≤ 2048 字符');

    // Fill query text and submit using S5 default keyword mode.
    const textarea = document.querySelector('textarea') as HTMLTextAreaElement;
    expect(textarea).toBeTruthy();
    const nativeSetter = Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value')!.set!;
    await act(async () => {
      nativeSetter.call(textarea, 'ECG calibration');
      textarea.dispatchEvent(new Event('input', { bubbles: true }));
    });
    await flush();

    const submit = Array.from(document.querySelectorAll('button')).find(
      (btn) => btn.getAttribute('type') === 'submit',
    );
    expect(submit?.disabled).toBe(false);
    await act(async () => {
      submit!.click();
    });
    await flush();

    expect(searchPayloads).toHaveLength(1);
    expect(searchPayloads[0]).toEqual({
      query: 'ECG calibration',
      mode: 'keyword',
      final_top_k: 4,
      keyword_top_k: 8,
      rerank_mode: 'off',
    });
    // Keyword mode must not send unrelated candidate_top_k or rrf_k fields.
    expect('candidate_top_k' in searchPayloads[0]).toBe(false);
    expect('rrf_k' in searchPayloads[0]).toBe(false);
  });

  it('supports admin session unlock, draft creation without probe, lifecycle updates, and audit events without touching localStorage', async () => {
    const requests: { url: string; method: string; body?: unknown }[] = [];
    let session: AdminSessionStatus = { configured: true, authenticated: false, actor: null, auth_mode: null };
    const models: RegisteredModel[] = [INITIAL_MODELS[1]];

    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = init?.method ?? 'GET';
      const body = init?.body ? JSON.parse(String(init.body)) : undefined;
      requests.push({ url, method, body });
      if (url.endsWith('/api/v1/providers')) return jsonResponse({ providers: PROVIDERS });
      if (url.endsWith('/api/v1/models/admin/session') && method === 'GET') return jsonResponse(session);
      if (url.endsWith('/api/v1/models/admin/session') && method === 'POST') {
        session = { configured: true, authenticated: true, actor: 's6-operator', auth_mode: 'session' };
        return jsonResponse(session);
      }
      if (url.endsWith('/api/v1/models') && method === 'POST') {
        const created: RegisteredModel = {
          ...INITIAL_MODELS[0],
          id: '44444444-4444-4444-8444-444444444444',
          display_name: body.display_name,
          api_model_name: body.api_model_name,
          model: body.api_model_name,
        };
        models.push(created);
        return jsonResponse(created, 201);
      }
      if (url.includes('/events')) {
        return jsonResponse({
          events: [{
            id: 'evt-1',
            event_type: 'registered',
            actor: 's6-operator',
            request_id: 'req-12345678',
            details: {},
            created_at: '2026-12-09T12:00:00Z',
          }],
        });
      }
      if (url.includes('/disable-impact')) {
        return jsonResponse({
          dry_run: true,
          model_id: INITIAL_MODELS[1].id,
          provider_id: 'cloud',
          api_model_name: INITIAL_MODELS[1].api_model_name,
          display_name: INITIAL_MODELS[1].display_name,
          capability: 'embedding',
          currently_enabled: true,
          visible: true,
          is_default: true,
          row_version: 2,
          impact_digest: 'a'.repeat(64),
          counts: {
            bound_knowledge_bases: 1,
            active_vector_indexes: 2,
            processing_runs_total: 0,
            active_processing_runs: 0,
            failed_processing_runs: 0,
            completed_processing_runs: 0,
            queued_index_jobs: 0,
            running_index_jobs: 0,
            active_index_jobs: 0,
            active_rebuild_jobs: 0,
            pending_auto_index_requests: 0,
            other_dependent_tasks: 0,
          },
          bound_knowledge_bases: [{ id: 'kb-1', name: '生产文档库', status: 'active' }],
          blocked_capabilities: ['vector_search', 'hybrid_search', 'manual_index', 'auto_index', 'embedding_rebuild'],
          preserved_capabilities: ['keyword_bm25_search', 'historical_vectors_and_indexes'],
          warnings: ['已绑定该模型的 1 个知识库将无法执行向量检索。'],
        });
      }
      if (url.includes('/api/v1/models/') && method === 'PATCH') {
        return jsonResponse({ ...INITIAL_MODELS[1], enabled: false, configured_enabled: false, row_version: 3 });
      }
      if (url.includes('/api/v1/models')) return jsonResponse({ models });
      if (url.includes('/api/v1/model-calls?')) return jsonResponse({
        summary: { requests: 2, logical_requests: 1, successes: 1, groups: 0, average_ms: 18,
          total_known: 1, input_known: 1, output_known: 1, total_tokens: 23, input_tokens: 20, output_tokens: 3 },
        items: [], usage: [],
      });
      if (url.endsWith('/api/v1/studio/model-observations')) {
        return jsonResponse({ sample_limit: 20, items: [], api_process_calls: [] });
      }
      return jsonResponse({}, 404);
    }));

    await renderWithProviders(<Models />);
    await flush();

    // Only initial bootstrap accepts a machine credential.
    expect(document.body.textContent).toContain('配置修改仅限 SUPER_ADMIN');
    expect(document.querySelector('input[type="password"]')).toBeNull();
    await renderWithProviders(<ModelAdminBar bootstrap session={session} />);
    const unlockBtn = Array.from(document.querySelectorAll('button')).find((b) => b.textContent?.includes('解锁管理操作'));
    expect(unlockBtn).toBeTruthy();
    await act(async () => { unlockBtn!.click(); });
    await flush();

    const tokenInput = document.querySelector('input[type="password"]') as HTMLInputElement;
    expect(tokenInput).toBeTruthy();
    const inputSetter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!;
    await act(async () => {
      inputSetter.call(tokenInput, 'S6_Admin_Token_0123456789_abcdefghijklmnopqrstuvwxyz');
      tokenInput.dispatchEvent(new Event('input', { bubbles: true }));
    });
    const confirmUnlock = Array.from(document.querySelectorAll('button')).find((b) => b.textContent === '解锁');
    await act(async () => { confirmUnlock!.click(); });
    await flush();

    expect(requests.filter(r => r.url.endsWith('/models/admin/session') && r.method === 'POST')).toHaveLength(1);
    await renderWithProviders(<Models />);
    await flush();
    expect(document.body.textContent).toContain('超级管理员已授权 · s6-operator');
    expect(storageSetSpy).not.toHaveBeenCalled();

    // Toggle disable on verified Cloud model opens disable-impact confirmation dialog before PATCH.
    const disableBtn = document.querySelector<HTMLButtonElement>('button[aria-label="已启用，停用模型"]');
    expect(disableBtn).toBeTruthy();
    await act(async () => { disableBtn!.click(); });
    await flush();
    expect(document.body.textContent).toContain('影响范围预检（只读）');
    expect(document.body.textContent).toContain('已绑定知识库：1');
    expect(document.body.textContent).toContain('有效索引：2');
    expect(document.body.textContent).toContain('生产文档库');
    expect(requests.some((r) => r.method === 'PATCH')).toBe(false);

    const confirmDisableBtn = Array.from(document.querySelectorAll('button')).find((b) => b.textContent === '确认停用模型');
    expect(confirmDisableBtn).toBeTruthy();
    await act(async () => { confirmDisableBtn!.click(); });
    await flush();
    expect(requests.some((r) =>
      r.method === 'PATCH'
      && r.url.includes(INITIAL_MODELS[1].id!)
      && (r.body as { row_version?: number; confirm_disable?: boolean; expected_impact_digest?: string })?.row_version === 2
      && (r.body as { confirm_disable?: boolean })?.confirm_disable === true
      && (r.body as { expected_impact_digest?: string })?.expected_impact_digest === 'a'.repeat(64),
    )).toBe(true);

    await renderWithProviders(<ObservationsPage />);
    await flush();
    expect(document.body.textContent).toContain('读取模型审计事件');
    expect(document.body.textContent).toContain('按服务商实际调用次数统计，含重试');
    expect(document.body.textContent).toContain('总量覆盖 1 / 2 次');
    expect(requests.some((r) => r.method === 'DELETE' && r.url.includes('/models/') && !r.url.includes('/admin/session'))).toBe(false);
    expect(requests.some((r) => r.url.includes('/verify') || r.url.includes('/probe'))).toBe(false);
  });

  it('preserves Reranker save success feedback across version increment without remount loss', async () => {
    const kbId = 'bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb';
    let version = 1;
    let boundRankerId: string | null = INITIAL_MODELS[2].id!;
    const secondRanker: RegisteredModel = {
      ...INITIAL_MODELS[2],
      id: '55555555-5555-4555-8555-555555555555',
      model: 'Qwen/Qwen3-Reranker-0.6B',
      api_model_name: 'Qwen/Qwen3-Reranker-0.6B',
      display_name: 'Qwen3 Reranker Cloud',
      default: false,
      is_default: false,
    };

    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = init?.method ?? 'GET';
      if (url.endsWith(`/api/v1/knowledge-bases/${kbId}/embedding`)) {
        const activeRanker = boundRankerId === secondRanker.id ? secondRanker : boundRankerId ? INITIAL_MODELS[2] : null;
        return jsonResponse({
          binding: { provider: 'cloud', model: 'BAAI/bge-m3', dimension: 1024, fingerprint_version: 2 },
          indexed_documents: 1,
          rebuild: null,
          reranker_binding: { model_id: boundRankerId, model: activeRanker, version, source: 'settings' },
          embedding_model: INITIAL_MODELS[1],
        });
      }
      if (url.endsWith(`/api/v1/knowledge-bases/${kbId}/reranker`) && method === 'PUT') {
        const body = JSON.parse(String(init?.body ?? '{}')) as { reranker_model_id: string | null; version: number };
        expect(body.version).toBe(version);
        boundRankerId = body.reranker_model_id;
        version += 1;
        return jsonResponse({
          reranker_binding: { model_id: boundRankerId, model: null, version, source: 'settings' },
        });
      }
      if (url.includes('/vector-indexes')) return jsonResponse({ items: [] });
      if (url.includes('/vector-index-jobs')) return jsonResponse({ items: [] });
      if (url.includes('/documents')) return jsonResponse({ items: [], total: 0, offset: 0, limit: 15 });
      if (url.includes('/api/v1/models')) return jsonResponse({ models: [INITIAL_MODELS[1], INITIAL_MODELS[2], secondRanker] });
      return jsonResponse({}, 404);
    }));

    await renderWithProviders(<Indexing kbId={kbId} />);
    await flush();

    // Open the Reranker select and switch to 关闭重排 (empty string).
    const selectInput = Array.from(document.querySelectorAll('input')).find((el) => el.value === INITIAL_MODELS[2].id);
    expect(selectInput).toBeTruthy();
    const combobox = selectInput!.parentElement?.querySelector('[role="combobox"]') as HTMLElement;
    expect(combobox).toBeTruthy();
    await act(async () => {
      combobox.dispatchEvent(new MouseEvent('mousedown', { bubbles: true }));
    });
    await flush();
    const offOption = Array.from(document.querySelectorAll('[role="option"]')).find((el) => el.textContent === '关闭重排') as HTMLElement;
    expect(offOption).toBeTruthy();
    await act(async () => { offOption.click(); });
    await flush();

    const saveBtn = Array.from(document.querySelectorAll('button')).find((b) => b.textContent === '保存 Reranker 绑定');
    expect(saveBtn?.disabled).toBe(false);
    await act(async () => { saveBtn!.click(); });
    await flush();

    expect(version).toBe(2);
    expect(document.body.textContent).toContain('已更新默认 Reranker 绑定。');
  });

  it('shows unavailable Embedding warning on KB Retrieval Lab while keeping BM25 usable, and explicitly marks degraded un-reranked results when Reranker is disabled', async () => {
    const kbId = 'cccccccc-cccc-4ccc-8ccc-cccccccccccc';
    let modeCase: 'embed_disabled' | 'ranker_disabled' = 'embed_disabled';
    const searchBodies: Record<string, unknown>[] = [];

    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith('/api/v1/retrieval/defaults')) {
        return jsonResponse({ provider: 'cloud', embedding: null, reranker: null, error: null });
      }
      if (url.includes('/embedding')) {
        return jsonResponse({
          binding: { provider: 'cloud', model: 'BAAI/bge-m3', dimension: 1024, fingerprint_version: 2 },
          indexed_documents: 1,
          rebuild: null,
          reranker_binding: { model_id: INITIAL_MODELS[2].id, model: INITIAL_MODELS[2], version: 1, source: 'default' },
          embedding_model: INITIAL_MODELS[1],
          availability: modeCase === 'embed_disabled'
            ? {
                embedding: {
                  available: false, code: 'MODEL_DISABLED', lifecycle_state: 'disabled',
                  model_id: INITIAL_MODELS[1].id, provider_id: 'cloud', capability: 'embedding',
                  provider_error: null, recovery_action: 're_enable_model_or_rebuild_kb_embedding_or_use_bm25',
                  message: '该知识库绑定的 Embedding 模型已停用，已禁止执行向量检索。关键词 BM25 独立检索仍可使用。',
                },
                reranker: {
                  available: true, code: null, lifecycle_state: 'enabled',
                  model_id: INITIAL_MODELS[2].id, provider_id: 'cloud', capability: 'reranker',
                  provider_error: null, recovery_action: null, message: null,
                },
                operations: { vector_search: false, hybrid_search: false, keyword_search: true, rerank: true, indexing: false },
              }
            : {
                embedding: {
                  available: true, code: null, lifecycle_state: 'hidden',
                  model_id: INITIAL_MODELS[1].id, provider_id: 'cloud', capability: 'embedding',
                  provider_error: null, recovery_action: null, message: null,
                },
                reranker: {
                  available: false, code: 'MODEL_DISABLED', lifecycle_state: 'disabled',
                  model_id: INITIAL_MODELS[2].id, provider_id: 'cloud', capability: 'reranker',
                  provider_error: null, recovery_action: 're_enable_model_or_switch_kb_reranker_or_use_rerank_mode_off',
                  message: '该 Reranker 模型已停用，已禁止执行 Reranker 重排。',
                },
                operations: { vector_search: true, hybrid_search: true, keyword_search: true, rerank: false, indexing: true },
              },
        });
      }
      if (url.includes('/vector-indexes')) return jsonResponse({ items: [] });
      if (url.includes('/api/v1/models')) return jsonResponse({ models: INITIAL_MODELS });
      if (url.includes('/search') && init?.method === 'POST') {
        searchBodies.push(JSON.parse(String(init.body)));
        return jsonResponse({
          result: 'SEARCHED',
          mode: modeCase === 'embed_disabled' ? 'keyword' : 'vector',
          candidate_count: 1,
          ready_index_count: 1,
          embedding_config: { provider: 'cloud', model: 'BAAI/bge-m3', dimension: 1024 },
          reranker: null,
          reranked: false,
          reranker_degraded: modeCase === 'ranker_disabled',
          reranker_status: modeCase === 'ranker_disabled' ? 'degraded_unavailable' : 'off',
          reranker_unavailable: modeCase === 'ranker_disabled'
            ? {
                code: 'MODEL_DISABLED', error_code: 'MODEL_DISABLED', model_id: INITIAL_MODELS[2].id,
                provider_id: 'cloud', capability: 'reranker', affected_operation: 'rerank',
                recovery_action: 're_enable_model_or_switch_kb_reranker_or_use_rerank_mode_off',
                message: '该 Reranker 模型已停用，已禁止执行 Reranker 重排。',
              }
            : null,
          timings_ms: { total: 4.1 },
          matches: [{
            chunk_id: 'chk-1', chunk_index: 0, chunk_build_id: 'bld-1', document_id: 'doc-1',
            rank: 1, keyword_rank: 1, keyword_score: 1.5, rerank_score: null,
            text: 'BM25 fallback match', heading_path: ['Section 1'], block_kinds: ['paragraph'],
            source_start_line: 1, source_end_line: 2,
          }],
        });
      }
      return jsonResponse({}, 404);
    }));

    // Case 1: Embedding disabled -> Vector blocked, switch to BM25 succeeds!
    await renderWithProviders(<Retrieval kbId={kbId} />);
    await flush();
    expect(document.body.textContent).toContain('Embedding 模型已停用');
    const textarea = document.querySelector('textarea') as HTMLTextAreaElement;
    const setter = Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value')!.set!;
    await act(async () => {
      setter.call(textarea, 'BM25 query');
      textarea.dispatchEvent(new Event('input', { bubbles: true }));
    });
    await flush();
    const submitBefore = Array.from(document.querySelectorAll('button')).find((b) => b.getAttribute('type') === 'submit');
    expect(submitBefore?.disabled).toBe(true);

    const switchBm25 = Array.from(document.querySelectorAll('button')).find((b) => b.textContent?.includes('切至 BM25'));
    expect(switchBm25).toBeTruthy();
    await act(async () => { switchBm25!.click(); });
    await flush();
    const submitBm25 = Array.from(document.querySelectorAll('button')).find((b) => b.getAttribute('type') === 'submit');
    expect(submitBm25?.disabled).toBe(false);
    await act(async () => { submitBm25!.click(); });
    await flush();
    expect(searchBodies[0]).toMatchObject({ mode: 'keyword', rerank_mode: 'off' });

    // Case 2: Embedding hidden (available!) + Reranker disabled -> base search explicitly shows degraded status!
    modeCase = 'ranker_disabled';
    await renderWithProviders(<Retrieval key="case-2" kbId={kbId} />);
    await flush();
    expect(document.body.textContent).toContain('已隐藏（可用）');
    expect(document.body.textContent).toContain('Reranker 已停用/不可用');
    const textarea2 = document.querySelector('textarea') as HTMLTextAreaElement;
    await act(async () => {
      setter.call(textarea2, 'Vector base query');
      textarea2.dispatchEvent(new Event('input', { bubbles: true }));
    });
    await flush();
    const submitDegraded = Array.from(document.querySelectorAll('button')).find((b) => b.getAttribute('type') === 'submit');
    expect(submitDegraded?.disabled).toBe(false);
    await act(async () => { submitDegraded!.click(); });
    await flush();
    expect(document.body.textContent).toContain('已降级为无 Reranker 基础检索（未重排）');
    expect(document.body.textContent).toContain('已降级 · 未重排（Reranker 不可用）');
  });

  it('refreshes DisableModelDialog impact counts and digest when backend returns MODEL_DISABLE_IMPACT_CHANGED', async () => {
    const patchDigests: string[] = [];
    const session: AdminSessionStatus = { configured: true, authenticated: true, actor: 's7-op', auth_mode: 'session' };
    const baseImpact = {
      dry_run: true,
      model_id: INITIAL_MODELS[1].id,
      provider_id: 'cloud',
      api_model_name: INITIAL_MODELS[1].api_model_name,
      display_name: INITIAL_MODELS[1].display_name,
      capability: 'embedding',
      currently_enabled: true,
      visible: true,
      is_default: true,
      row_version: 2,
      impact_digest: '1'.repeat(64),
      counts: {
        bound_knowledge_bases: 0,
        active_vector_indexes: 0,
        processing_runs_total: 0,
        active_processing_runs: 0,
        failed_processing_runs: 0,
        completed_processing_runs: 0,
        queued_index_jobs: 0,
        running_index_jobs: 0,
        active_index_jobs: 0,
        active_rebuild_jobs: 0,
        pending_auto_index_requests: 0,
        other_dependent_tasks: 0,
      },
      bound_knowledge_bases: [],
      blocked_capabilities: ['vector_search', 'hybrid_search'],
      preserved_capabilities: ['keyword_bm25_search'],
      warnings: [],
    };
    const refreshedImpact = {
      ...baseImpact,
      impact_digest: '2'.repeat(64),
      counts: { ...baseImpact.counts, bound_knowledge_bases: 1, active_vector_indexes: 1 },
      bound_knowledge_bases: [{ id: 'kb-race', name: '并发新建知识库', status: 'active' }],
    };

    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = init?.method ?? 'GET';
      if (url.endsWith('/api/v1/providers')) return jsonResponse({ providers: PROVIDERS });
      if (url.endsWith('/api/v1/models/admin/session')) return jsonResponse(session);
      if (url.includes('/disable-impact')) return jsonResponse(baseImpact);
      if (url.includes('/api/v1/models/') && method === 'PATCH') {
        const body = JSON.parse(String(init?.body ?? '{}')) as { expected_impact_digest?: string };
        patchDigests.push(body.expected_impact_digest ?? '');
        if (body.expected_impact_digest === '1'.repeat(64)) {
          return jsonResponse({
            detail: {
              code: 'MODEL_DISABLE_IMPACT_CHANGED',
              message: '停用影响预检后检测到并发变更，请重新确认。',
              impact: refreshedImpact,
            },
          }, 409);
        }
        return jsonResponse({ ...INITIAL_MODELS[1], enabled: false, configured_enabled: false, row_version: 3 });
      }
      if (url.includes('/api/v1/models')) return jsonResponse({ models: [INITIAL_MODELS[1]] });
      if (url.endsWith('/api/v1/studio/model-observations')) {
        return jsonResponse({ sample_limit: 20, items: [], api_process_calls: [] });
      }
      return jsonResponse({}, 404);
    }));

    await renderWithProviders(<Models />);
    await flush();

    const disableBtn = document.querySelector<HTMLButtonElement>('button[aria-label="已启用，停用模型"]');
    await act(async () => { disableBtn!.click(); });
    await flush();
    expect(document.body.textContent).toContain('已绑定知识库：0');

    // First confirm triggers 409 MODEL_DISABLE_IMPACT_CHANGED and updates dialog with fresh impact.
    const confirm1 = Array.from(document.querySelectorAll('button')).find((b) => b.textContent === '确认停用模型');
    await act(async () => { confirm1!.click(); });
    await flush();
    expect(document.body.textContent).toContain('并发新建知识库');
    expect(document.body.textContent).toContain('已绑定知识库：1');

    // Second confirm sends the refreshed impact_digest and succeeds!
    const confirm2 = Array.from(document.querySelectorAll('button')).find((b) => b.textContent === '确认停用模型');
    await act(async () => { confirm2!.click(); });
    await flush();
    expect(patchDigests).toEqual(['1'.repeat(64), '2'.repeat(64)]);
  });

  it('shows 2-request roundtrip confirmation copy for Tool Calling and 1-request copy for single probes', async () => {
    const session: AdminSessionStatus = { configured: true, authenticated: true, actor: 'f44-op', auth_mode: 'session' };
    const chatModel: RegisteredModel = {
      id: '44444444-4444-4444-8444-444444444444',
      identity_id: '44444444-4444-4444-8444-444444444444',
      provider: 'local',
      provider_id: 'local',
      purpose: 'chat',
      capability: 'chat',
      model: 'qwen3.5-4b',
      api_model_name: 'qwen3.5-4b',
      display_name: 'Qwen3.5 4B',
      status: 'verified',
      verification_status: 'verified',
      verification_error: null,
      verified_at: '2026-12-10T12:00:00Z',
      enabled: true,
      global_enabled: true,
      configured_enabled: true,
      visible: true,
      default: false,
      is_default: false,
      origin: 'user',
      dimension: null,
      error: null,
      provider_error: null,
      paired_reranker: null,
      context_tokens: 32768,
      row_version: 2,
      verification: { status: 'verified', checked_at: '2026-12-10T12:00:00Z', method: 'chat_probe' },
      feature_verification: {
        tool_calling: { status: 'declared', can_verify: true },
        streaming: { status: 'declared', can_verify: true },
      },
      model_metadata: { features: { tool_calling: 'declared', streaming: 'declared' } },
    };

    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith('/api/v1/providers')) return jsonResponse({ providers: [{ ...PROVIDERS[0], capabilities: ['chat', 'vlm_caption', 'embedding', 'reranker'] }] });
      if (url.endsWith('/api/v1/models/admin/session')) return jsonResponse(session);
      if (url.includes('/api/v1/models')) return jsonResponse({ models: [chatModel] });
      return jsonResponse({}, 404);
    }));

    await renderWithProviders(<Models />);
    await flush();

    // Clicking Tool Calling chip opens 2-request roundtrip confirmation copy.
    const toolChip = Array.from(document.querySelectorAll('button')).find((b) => b.textContent === 'Tool Calling');
    await act(async () => { toolChip!.click(); });
    await flush();
    expect(document.body.textContent).toContain('最多 2 次模型请求');
    expect(document.body.textContent).toContain('第 1 轮自动工具调用 + 第 2 轮工具结果回传');

    const cancel1 = Array.from(document.querySelectorAll('button')).find((b) => b.textContent === '取消');
    await act(async () => { cancel1!.click(); });
    await flush();

    // Clicking Streaming chip opens 1-request confirmation copy.
    const streamChip = Array.from(document.querySelectorAll('button')).find((b) => b.textContent === 'Streaming');
    await act(async () => { streamChip!.click(); });
    await flush();
    expect(document.body.textContent).toContain('将向 Provider 发送 1 次模型请求');
  });
});
