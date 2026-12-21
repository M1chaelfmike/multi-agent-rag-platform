import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { MemoryRouter } from 'react-router-dom';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { DefaultModels } from '../../src/features/models/DefaultModels';
import type {
  AdminSessionStatus,
  GlobalDefaultModelsResponse,
  ProviderInfo,
  RegisteredModel,
} from '../../src/api/types';

(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const PROVIDERS: ProviderInfo[] = [
  {
    id: 'local',
    display_name: 'Local LlamaSwap',
    kind: 'local',
    enabled: true,
    adapter: 'llama_swap',
    capabilities: ['chat', 'vlm_caption', 'embedding', 'reranker'],
    capability_status: { chat: 'configured', vlm_caption: 'configured', embedding: 'configured', reranker: 'configured' },
  },
  {
    id: 'cloud',
    display_name: 'SiliconFlow',
    kind: 'cloud',
    enabled: true,
    adapter: 'siliconflow',
    capabilities: ['chat', 'vlm_caption', 'embedding', 'reranker'],
    capability_status: { chat: 'configured', vlm_caption: 'configured', embedding: 'configured', reranker: 'configured' },
  },
  {
    id: 'deepseek',
    display_name: 'DeepSeek',
    kind: 'cloud',
    enabled: true,
    adapter: 'deepseek_chat',
    capabilities: ['chat', 'vlm_caption'],
    capability_status: { chat: 'configured', vlm_caption: 'configured' },
  },
];

function makeModel(overrides: Partial<RegisteredModel> & { id: string; provider: 'local' | 'cloud' | 'deepseek'; purpose: RegisteredModel['purpose']; model: string; display_name: string }): RegisteredModel {
  return {
    provider_id: overrides.provider,
    capability: overrides.purpose === 'answer_llm' ? 'chat' : overrides.purpose,
    api_model_name: overrides.model,
    status: 'verified',
    verification_status: 'verified',
    verification_error: null,
    verified_at: '2026-12-10T10:00:00Z',
    enabled: true,
    configured_enabled: true,
    visible: true,
    selectable: true,
    default: false,
    is_default: false,
    origin: 'user',
    dimension: overrides.purpose === 'embedding' ? 1024 : null,
    error: null,
    provider_error: null,
    paired_reranker: null,
    context_tokens: 8192,
    row_version: 2,
    model_metadata: {},
    ...overrides,
  };
}

const MODELS: RegisteredModel[] = [
  makeModel({ id: '11111111-1111-4111-8111-111111111111', provider: 'deepseek', purpose: 'chat', model: 'deepseek-v4-pro', display_name: 'DeepSeek V4 Pro' }),
  makeModel({ id: '11111111-1111-4111-8111-111111111112', provider: 'local', purpose: 'chat', model: 'qwen3.5-4b', display_name: 'Qwen3.5 Chat' }),
  makeModel({ id: '22222222-2222-4222-8222-222222222221', provider: 'local', purpose: 'vlm_caption', model: 'qwen3.5-4b', display_name: 'Qwen3.5 VLM Local' }),
  makeModel({ id: '22222222-2222-4222-8222-222222222222', provider: 'cloud', purpose: 'vlm_caption', model: 'Qwen/Qwen3.8-27B', display_name: 'Qwen3.8 VLM Cloud' }),
  makeModel({ id: '33333333-3333-4333-8333-333333333331', provider: 'local', purpose: 'embedding', model: 'qwen3-embedding-0.6b', display_name: 'Qwen3 Embedding Local' }),
  makeModel({ id: '33333333-3333-4333-8333-333333333332', provider: 'cloud', purpose: 'embedding', model: 'Qwen/Qwen3-Embedding-0.6B', display_name: 'Qwen3 Embedding Cloud' }),
  makeModel({ id: '44444444-4444-4444-8444-444444444441', provider: 'local', purpose: 'reranker', model: 'qwen3-reranker-0.6b', display_name: 'Qwen3 Reranker Local' }),
  makeModel({ id: '44444444-4444-4444-8444-444444444442', provider: 'cloud', purpose: 'reranker', model: 'Qwen/Qwen3-Reranker-0.6B', display_name: 'Qwen3 Reranker Cloud' }),
  // Disabled model must NOT appear as selectable candidate
  makeModel({ id: '55555555-5555-4555-8555-555555555555', provider: 'local', purpose: 'chat', model: 'disabled-chat', display_name: 'Disabled Chat', enabled: false, selectable: false }),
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

describe('F4.3 Global Default Models UI', () => {
  let container: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    container = document.createElement('div');
    document.body.appendChild(container);
    root = createRoot(container);
  });

  afterEach(async () => {
    await act(async () => {
      root.unmount();
    });
    container.remove();
    vi.restoreAllMocks();
  });

  it('renders a single compact 3-row list without per-provider forms and distinguishes available/warning/unavailable states', async () => {
    const defaultsState: GlobalDefaultModelsResponse = {
      row_version: 3,
      updated_by: 'admin',
      updated_at: '2026-12-10T10:00:00Z',
      chat: {
        slot: 'chat',
        configured: true,
        source: 'global',
        status: 'available',
        code: null,
        reason: '当前绑定已验证并启用，满足业务可用性要求',
        consumer_note: '系统默认文本对话预设',
        provider_id: 'deepseek',
        provider_display_name: 'DeepSeek',
        model: MODELS[0],
      },
      vlm_caption: {
        slot: 'vlm_caption',
        configured: false,
        source: 'unconfigured',
        status: 'warning',
        code: 'UNCONFIGURED',
        reason: '尚未配置全局默认模型，请点击编辑选择',
        consumer_note: '文档上传与图片理解默认模型',
        provider_id: null,
        provider_display_name: null,
        model: null,
      },
      knowledge_base: {
        slot: 'knowledge_base',
        configured: true,
        source: 'global',
        status: 'unavailable',
        code: 'MODEL_DISABLED',
        reason: 'Embedding：模型已停用',
        consumer_note: '新建知识库时自动载入',
        provider_id: 'cloud',
        provider_display_name: 'SiliconFlow',
        embedding: { status: 'unavailable', code: 'MODEL_DISABLED', reason: '模型已停用', model: MODELS[5] },
        reranker: { status: 'available', code: null, reason: '可用', model: MODELS[7] },
      },
    };

    const adminSession: AdminSessionStatus = { configured: true, authenticated: true, actor: 'admin', auth_mode: 'session' };
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = typeof input === 'string' ? input : input instanceof Request ? input.url : String(input);
      if (url.includes('/models/admin/session')) return jsonResponse(adminSession);
      if (url.includes('/models/defaults')) return jsonResponse(defaultsState);
      if (url.includes('/providers')) return jsonResponse({ providers: PROVIDERS });
      if (url.includes('/models')) return jsonResponse({ models: MODELS });
      return jsonResponse({});
    });

    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    await act(async () => {
      root.render(
        <QueryClientProvider client={client}>
          <MemoryRouter>
            <DefaultModels />
          </MemoryRouter>
        </QueryClientProvider>,
      );
    });
    await flush();

    // Must render exactly the 3 logical rows (no per-provider form panels, no embedded YAML settings).
    expect(container.querySelector('[data-testid="default-row-chat"]')).not.toBeNull();
    expect(container.querySelector('[data-testid="default-row-vlm_caption"]')).not.toBeNull();
    expect(container.querySelector('[data-testid="default-row-knowledge_base"]')).not.toBeNull();
    expect(container.querySelectorAll('[role="combobox"]').length).toBe(0);
    expect(container.textContent).not.toContain('预览变更');

    // Displays model names & providers without raw UUIDs.
    expect(container.textContent).toContain('DeepSeek V4 Pro');
    expect(container.textContent).toContain('DeepSeek');
    expect(container.textContent).toContain('未配置');
    expect(container.textContent).toContain('Qwen3 Embedding Cloud');
    expect(container.textContent).toContain('Qwen3 Reranker Cloud');
    expect(container.textContent).not.toContain('11111111-1111-4111-8111-111111111111');

    // Three distinct status icons: green available, orange warning, red unavailable.
    expect(container.querySelector('[data-testid="default-status-available"]')).not.toBeNull();
    expect(container.querySelector('[data-testid="default-status-warning"]')).not.toBeNull();
    expect(container.querySelector('[data-testid="default-status-unavailable"]')).not.toBeNull();

    // Right edit icon buttons have proper aria-labels.
    expect(container.querySelector('button[aria-label="编辑默认 Chat 模型"]')).not.toBeNull();
    expect(container.querySelector('button[aria-label="编辑默认 VLM Caption 模型"]')).not.toBeNull();
    expect(container.querySelector('button[aria-label="编辑知识库默认模型"]')).not.toBeNull();
  });

  it('opens provider-grouped Chat edit dialog, filters by capability & eligibility, and saves via PUT', async () => {
    let savedBody: Record<string, unknown> | null = null;
    const defaultsState: GlobalDefaultModelsResponse = {
      row_version: 5,
      updated_by: null,
      updated_at: null,
      chat: {
        slot: 'chat',
        configured: false,
        source: 'unconfigured',
        status: 'warning',
        code: 'UNCONFIGURED',
        reason: '尚未配置',
        consumer_note: '默认文本对话',
        provider_id: null,
        provider_display_name: null,
        model: null,
      },
      vlm_caption: {
        slot: 'vlm_caption',
        configured: false,
        source: 'unconfigured',
        status: 'warning',
        code: 'UNCONFIGURED',
        reason: '尚未配置',
        consumer_note: '图片理解',
        provider_id: null,
        provider_display_name: null,
        model: null,
      },
      knowledge_base: {
        slot: 'knowledge_base',
        configured: false,
        source: 'unconfigured',
        status: 'warning',
        code: 'UNCONFIGURED',
        reason: '尚未配置',
        consumer_note: '新建知识库',
        provider_id: null,
        provider_display_name: null,
        embedding: null,
        reranker: null,
      },
    };

    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = typeof input === 'string' ? input : input instanceof Request ? input.url : String(input);
      const method = init?.method ?? (input instanceof Request ? input.method : 'GET');
      if (url.includes('/models/admin/session')) {
        return jsonResponse({ configured: true, authenticated: true, actor: 'admin', auth_mode: 'session' });
      }
      if (url.includes('/models/defaults/chat') && method === 'PUT') {
        savedBody = JSON.parse(String(init?.body ?? '{}'));
        return jsonResponse({
          ...defaultsState,
          row_version: 6,
          chat: {
            ...defaultsState.chat,
            configured: true,
            source: 'global',
            status: 'available',
            code: null,
            provider_id: 'deepseek',
            provider_display_name: 'DeepSeek',
            model: MODELS[0],
          },
        });
      }
      if (url.includes('/models/defaults')) return jsonResponse(defaultsState);
      if (url.includes('/providers')) return jsonResponse({ providers: PROVIDERS });
      if (url.includes('/models')) return jsonResponse({ models: MODELS });
      return jsonResponse({});
    });

    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    await act(async () => {
      root.render(
        <QueryClientProvider client={client}>
          <MemoryRouter>
            <DefaultModels />
          </MemoryRouter>
        </QueryClientProvider>,
      );
    });
    await flush();

    // Open Chat edit dialog
    const editBtn = container.querySelector('button[aria-label="编辑默认 Chat 模型"]') as HTMLButtonElement;
    await act(async () => {
      editBtn.click();
    });
    await flush();

    const dialog = document.body.querySelector('[role="dialog"]') as HTMLElement;
    expect(dialog).not.toBeNull();
    expect(dialog.textContent).toContain('编辑默认 Chat 模型');

    // Open select menu -> verify grouped by Provider, excludes non-chat & disabled models.
    const combo = dialog.querySelector('[role="combobox"]') as HTMLElement;
    await act(async () => {
      combo.dispatchEvent(new MouseEvent('mousedown', { bubbles: true }));
    });
    await flush();

    const listbox = document.body.querySelector('[role="listbox"]') as HTMLElement;
    expect(listbox.textContent).toContain('Local LlamaSwap');
    expect(listbox.textContent).toContain('DeepSeek');
    expect(listbox.textContent).toContain('DeepSeek V4 Pro');
    expect(listbox.textContent).toContain('Qwen3.5 Chat');
    expect(listbox.textContent).not.toContain('Disabled Chat');
    expect(listbox.textContent).not.toContain('Qwen3 Embedding Local');

    // Pick DeepSeek V4 Pro
    const deepseekOption = Array.from(listbox.querySelectorAll('[role="option"]')).find((el) =>
      el.textContent?.includes('DeepSeek V4 Pro'),
    ) as HTMLElement;
    await act(async () => {
      deepseekOption.click();
    });
    await flush();

    const saveBtn = Array.from(dialog.querySelectorAll('button')).find((b) => b.textContent === '保存') as HTMLButtonElement;
    expect(saveBtn.disabled).toBe(false);
    await act(async () => {
      saveBtn.click();
    });
    await flush();

    expect(savedBody).toEqual({ row_version: 5, model_id: MODELS[0].id });
    expect(document.body.querySelector('[role="dialog"]')).toBeNull();
  });

  it('restricts KB Reranker options to the same provider as selected Embedding and saves atomically', async () => {
    let savedKbBody: Record<string, unknown> | null = null;
    const defaultsState: GlobalDefaultModelsResponse = {
      row_version: 7,
      updated_by: null,
      updated_at: null,
      chat: {
        slot: 'chat', configured: false, source: 'unconfigured', status: 'warning', code: 'UNCONFIGURED',
        reason: '未配置', consumer_note: 'Chat', provider_id: null, provider_display_name: null, model: null,
      },
      vlm_caption: {
        slot: 'vlm_caption', configured: false, source: 'unconfigured', status: 'warning', code: 'UNCONFIGURED',
        reason: '未配置', consumer_note: 'VLM', provider_id: null, provider_display_name: null, model: null,
      },
      knowledge_base: {
        slot: 'knowledge_base', configured: false, source: 'unconfigured', status: 'warning', code: 'UNCONFIGURED',
        reason: '未配置', consumer_note: 'KB', provider_id: null, provider_display_name: null, embedding: null, reranker: null,
      },
    };

    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = typeof input === 'string' ? input : input instanceof Request ? input.url : String(input);
      const method = init?.method ?? (input instanceof Request ? input.method : 'GET');
      if (url.includes('/models/admin/session')) {
        return jsonResponse({ configured: true, authenticated: true, actor: 'admin', auth_mode: 'session' });
      }
      if (url.includes('/models/defaults/knowledge-base') && method === 'PUT') {
        savedKbBody = JSON.parse(String(init?.body ?? '{}'));
        return jsonResponse({
          ...defaultsState,
          row_version: 8,
          knowledge_base: {
            ...defaultsState.knowledge_base,
            configured: true,
            source: 'global',
            status: 'available',
            code: null,
            provider_id: 'cloud',
            provider_display_name: 'SiliconFlow',
            embedding: { status: 'available', code: null, reason: '可用', model: MODELS[5] },
            reranker: { status: 'available', code: null, reason: '可用', model: MODELS[7] },
          },
        });
      }
      if (url.includes('/models/defaults')) return jsonResponse(defaultsState);
      if (url.includes('/providers')) return jsonResponse({ providers: PROVIDERS });
      if (url.includes('/models')) return jsonResponse({ models: MODELS });
      return jsonResponse({});
    });

    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    await act(async () => {
      root.render(
        <QueryClientProvider client={client}>
          <MemoryRouter>
            <DefaultModels />
          </MemoryRouter>
        </QueryClientProvider>,
      );
    });
    await flush();

    // Open joint KB edit dialog
    const editBtn = container.querySelector('button[aria-label="编辑知识库默认模型"]') as HTMLButtonElement;
    await act(async () => {
      editBtn.click();
    });
    await flush();

    const dialog = document.body.querySelector('[role="dialog"]') as HTMLElement;
    const combos = dialog.querySelectorAll('[role="combobox"]');
    expect(combos.length).toBe(2);

    // Choose Cloud Embedding -> Reranker auto-restricts to Cloud only!
    await act(async () => {
      combos[0].dispatchEvent(new MouseEvent('mousedown', { bubbles: true }));
    });
    await flush();
    const embedList = document.body.querySelector('[role="listbox"]') as HTMLElement;
    const cloudEmbedOpt = Array.from(embedList.querySelectorAll('[role="option"]')).find((el) =>
      el.textContent?.includes('Qwen3 Embedding Cloud'),
    ) as HTMLElement;
    await act(async () => {
      cloudEmbedOpt.click();
    });
    await flush();

    // Open Reranker combobox -> MUST show Cloud Reranker and MUST NOT show Local Reranker!
    await act(async () => {
      combos[1].dispatchEvent(new MouseEvent('mousedown', { bubbles: true }));
    });
    await flush();
    const rankerList = document.body.querySelector('[role="listbox"]') as HTMLElement;
    expect(rankerList.textContent).toContain('Qwen3 Reranker Cloud');
    expect(rankerList.textContent).not.toContain('Qwen3 Reranker Local');
    const cloudRankerOpt = Array.from(rankerList.querySelectorAll('[role="option"]')).find((el) =>
      el.textContent?.includes('Qwen3 Reranker Cloud'),
    ) as HTMLElement;
    await act(async () => {
      cloudRankerOpt.click();
    });
    await flush();

    const saveBtn = Array.from(dialog.querySelectorAll('button')).find((b) => b.textContent === '保存') as HTMLButtonElement;
    expect(saveBtn.disabled).toBe(false);
    await act(async () => {
      saveBtn.click();
    });
    await flush();

    expect(savedKbBody).toEqual({
      row_version: 7,
      embedding_model_id: MODELS[5].id,
      reranker_model_id: MODELS[7].id,
    });
  });
});
