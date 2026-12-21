import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { MemoryRouter } from 'react-router-dom';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { CanonicalDefaults } from '../../src/features/models/CanonicalDefaults';
import { CanonicalLifecycleButtons } from '../../src/features/models/CanonicalLifecycle';
import { ObservationsPage } from '../../src/features/models/Models';
import { CanonicalRegistry } from '../../src/features/models/CanonicalRegistry';
import type { CanonicalManagedModel, CanonicalRegistryResponse } from '../../src/api/canonicalModelTypes';
import type { AdminSessionStatus, ProviderInfo } from '../../src/api/types';
import { scope } from '../../src/hooks/useQueries';

(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
const providers: ProviderInfo[] = [
  { id: 'local', display_name: 'Local LlamaSwap', kind: 'local', enabled: true, adapter: 'llama_swap', capabilities: ['chat', 'vlm_caption', 'embedding'], capability_status: {} },
  { id: 'deepseek', display_name: 'DeepSeek', kind: 'cloud', enabled: false, adapter: 'deepseek_chat', capabilities: ['chat'], capability_status: {} },
];
const chat: CanonicalManagedModel = {
  id: 'chat-id', identity_id: 'identity-a', provider_id: 'local', api_model_name: 'qwen', display_name: 'Qwen Local',
  model_type: 'chat', visible: true, lifecycle_state: 'enabled', row_version: 7,
  base_verification: { status: 'verified', source_registry_id: 'chat-id' }, legacy_caption_registry_id: 'caption-id',
  migration_issues: [], configuration: { context_tokens: 8192 }, origin: 'user', configured_enabled: true,
  selectable: true, usable_for_existing: true, provider_error: null, addable_features: ['vision', 'json_object'],
  features: {
    vision: { status: 'removed', source_registry_id: 'caption-id', scope: 'image_input', source_status: 'verified',
      migration_required: false, evidence_contract: null, source_usable_for_existing: false,
      configuration: {}, usable_for_existing: false, selectable: false },
    reasoning: { status: 'verified', source_registry_id: 'chat-id', scope: 'text_input', can_verify: true },
    tool_calling: { status: 'declared', source_registry_id: 'chat-id', scope: 'text_input', can_verify: true },
    json_object: { status: 'unknown', source_registry_id: 'chat-id', scope: 'text_input', can_verify: false },
    streaming: { status: 'stale', source_registry_id: 'chat-id', scope: 'text_input', can_verify: true },
  },
};
const embedding: CanonicalManagedModel = { ...chat, id: 'vector-id', identity_id: 'identity-vector', model_type: 'embedding',
  display_name: 'Vector Model', api_model_name: 'embed', legacy_caption_registry_id: null,
  configuration: { dimension: 1024 }, features: {}, addable_features: [] };
const orphan: CanonicalManagedModel = { ...chat, id: null, identity_id: 'identity-orphan', row_version: null,
  lifecycle_state: 'legacy', migration_issues: ['CHAT_RECORD_REQUIRED'], selectable: false, usable_for_existing: false,
  base_verification: { status: 'unknown', source_registry_id: null } };
const registry: CanonicalRegistryResponse = { schema_version: 1, preview_only: false, models: [chat, embedding, orphan] };
const impact = { dry_run: true, model_id: 'chat-id', capability: 'chat', row_version: 7, impact_digest: 'a'.repeat(64), counts: { active_processing_runs: 2 }, bound_knowledge_bases: [], warnings: [], global_default_slots: ['vlm_caption'], blocked_capabilities: ['chat', 'vlm_caption'], preserved_capabilities: [] };
const candidate = (model_id: string, provider_id: string, display_name: string, model_type: string) => ({ model_id, provider_id, display_name, model_type, identity_id: model_id, api_model_name: model_id });
const defaultState = { row_version: 9, chat: { configured: false, status: 'warning', reason: '未配置', consumer_note: 'Chat', model: null, canonical_model_id: null, canonical_selection_code: null },
  vlm_caption: { configured: true, status: 'unavailable', reason: 'Vision 已移除', consumer_note: 'Caption', model: { id: 'caption-id', display_name: '历史 Caption', provider: 'local' }, canonical_model_id: 'chat-id', canonical_selection_code: 'MODEL_NOT_SELECTABLE' },
  knowledge_base: { configured: false, status: 'warning', reason: '未配置', consumer_note: '检索', embedding: null, reranker: null },
  candidates: { chat: [candidate('chat-id', 'local', 'Qwen Local', 'chat')], vlm_caption: [candidate('vision-chat-id', 'local', 'Vision Chat', 'chat')], embedding: [candidate('embed-local', 'local', 'Local Embed', 'embedding'), candidate('embed-cloud', 'cloud', 'Cloud Embed', 'embedding')], reranker: [candidate('rank-local', 'local', 'Local Rank', 'reranker'), candidate('rank-cloud', 'cloud', 'Cloud Rank', 'reranker')] } };
const unlocked: AdminSessionStatus = { configured: true, authenticated: true, actor: 'operator', auth_mode: 'session' };
const locked: AdminSessionStatus = { configured: true, authenticated: false, actor: null, auth_mode: null };
function json(data: unknown, status = 200) {
  return new Response(JSON.stringify(data), { status, headers: { 'Content-Type': 'application/json' } });
}
async function flush() {
  for (let i = 0; i < 6; i += 1) await act(async () => { await new Promise((resolve) => setTimeout(resolve, 10)); });
}

describe('V4.1.2 Canonical Model Center read view', () => {
  let root: Root;
  let container: HTMLDivElement;
  let client: QueryClient;
  let session: AdminSessionStatus;
  let registryStatus: number;
  let providerData: Promise<ProviderInfo[]>;
  let requests: { url: string; method: string; body?: unknown }[];
  let verifyAttempts: number;
  let uncertainFirst: boolean;
  let lifecycleAttempts: number;
  let conflictFirst: boolean;
  let defaultStatus: number;
  let auditStatus: number;
  let deleteBlockers: Record<string, number>;
  let deleted: boolean;
  beforeEach(() => {
    session = unlocked;
    registryStatus = 200;
    providerData = Promise.resolve(providers);
    requests = [];
    verifyAttempts = 0;
    uncertainFirst = false;
    lifecycleAttempts = 0;
    conflictFirst = false;
    defaultStatus = 200;
    auditStatus = 200;
    deleteBlockers = {};
    deleted = false;
    container = document.createElement('div');
    document.body.appendChild(container);
    root = createRoot(container);
    client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } });
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = init?.method ?? 'GET';
      requests.push({ url, method, body: typeof init?.body === 'string' ? JSON.parse(init.body) : undefined });
      if (url.endsWith('/models/registry/catalog/local')) return json({ models: ['qwen-new', 'qwen-vl', 'qwen-new'] });
      if (url.endsWith('/models/registry/catalog/deepseek')) return json({ detail: 'UNAVAILABLE' }, 502);
      if (url.endsWith('/models/admin/session')) {
        if (method === 'DELETE') session = locked;
        return json(session);
      }
      if (/\/models\/(chat-id|caption-id)\/events\?limit=50$/.test(url)) {
        const caption = url.includes('/caption-id/');
        return auditStatus === 200 ? json({ events: [{ id: 'event-id', event_type: 'verify_succeeded', actor: caption ? 'vision-auditor' : 'chat-auditor', request_id: 'audit-request-id', details: {}, created_at: '2026-01-01T00:00:00Z' }] }) : json({ detail: 'MODEL_ADMIN_AUTH_REQUIRED' }, auditStatus);
      }
      if (url.endsWith('/models/registry/chat-id/delete-impact')) return json({ model_id: 'chat-id', row_version: 7, impact_digest: 'a'.repeat(64), blockers: deleteBlockers, can_delete: Object.keys(deleteBlockers).length === 0, includes_vision: true });
      if (url.endsWith('/models/registry/chat-id') && method === 'DELETE') { deleted = true; return json({ deleted: true, model_id: 'chat-id' }); }
      if (url.endsWith('/models/registry/chat-id/disable-impact')) return json(impact);
      if (url.endsWith('/models/registry/chat-id/lifecycle')) {
        lifecycleAttempts += 1;
        if (conflictFirst && lifecycleAttempts === 1) return json({ detail: { code: 'MODEL_DISABLE_IMPACT_CHANGED', impact: { ...impact, impact_digest: 'b'.repeat(64), counts: { active_processing_runs: 5 } } } }, 409);
        return json({ id: 'chat-id', row_version: 8 });
      }
      if (url.endsWith('/models/registry/defaults')) return defaultStatus === 200 ? json(defaultState) : json({ detail: 'MODEL_ADMIN_AUTH_REQUIRED' }, defaultStatus);
      if (url.endsWith('/models/registry/defaults/vlm-caption') || url.endsWith('/models/defaults/knowledge-base') || url.endsWith('/models/defaults/chat')) return json(defaultState);
      if (url.endsWith('/models/registry/chat-id/verify')) {
        verifyAttempts += 1;
        if (uncertainFirst && verifyAttempts === 1) return json({ detail: 'TEMPORARY_FAILURE' }, 503);
        return json({ model_id: 'chat-id', capability: 'chat', source_registry_id: 'chat-id', request_id: (JSON.parse(String(init?.body)) as {request_id: string}).request_id, attempt: { status: 'verified', error: null } });
      }
      if (url.endsWith('/models/registry/chat-id') && method === 'PATCH') return json({ id: 'chat-id', row_version: 8 });
      if (url.endsWith('/models/registry') && method === 'POST') return json({ id: 'new-id', row_version: 1 });
      if (url.endsWith('/models/registry')) return registryStatus === 200 ? json(deleted ? { ...registry, models: registry.models.filter(m => m.id !== 'chat-id') } : registry) : json({ detail: 'MODEL_ADMIN_AUTH_REQUIRED' }, registryStatus);
      if (url.endsWith('/providers')) return json({ providers: await providerData });
      return json({}, 404);
    }));
  });
  afterEach(async () => {
    await act(async () => { root.unmount(); });
    client.clear();
    container.remove();
    vi.unstubAllGlobals();
  });
  async function render(page = <CanonicalRegistry />) {
    await act(async () => { root.render(<QueryClientProvider client={client}><MemoryRouter>{page}</MemoryRouter></QueryClientProvider>); });
    await flush();
  }
  const rows = () => Array.from(document.querySelectorAll('[data-testid^="canonical-model-"]'));
  it('reads only canonical Registry and preserves independent states without empty groups', async () => {
    await render();
    expect(rows()).toHaveLength(3);
    const primary = document.querySelector('[data-testid="canonical-model-identity-a:chat"]')!;
    const capabilities = primary.querySelector('[aria-label="模型能力"]')!;
    expect(Array.from(capabilities.children).map(node => node.textContent)).toEqual(['文本对话', '深度思考', '+2']);
    expect(capabilities.querySelector('[aria-label^="深度思考，验证通过"]')).not.toBeNull();
    await click('+2', primary);
    expect(document.body.textContent).toContain('验证已失效');
    expect(document.body.textContent).toContain('流式输出');
    await click('关闭');
    expect(primary.textContent).not.toContain('Vision · 已移除');
    expect(primary.textContent).not.toContain('VLM Caption');
    expect(primary.textContent).not.toContain('验证能力');
    expect(primary.textContent).not.toContain('审计事件');
    expect(document.querySelector('[data-testid="canonical-model-identity-vector:embedding"] [aria-label="模型能力"]')?.children).toHaveLength(1);
    expect(document.body.textContent).toContain('历史身份需处理');
    expect(document.body.textContent).not.toContain('DeepSeek');
    expect(requests.every(({ method }) => method === 'GET')).toBe(true);
    expect(requests.some(({ url }) => url.endsWith('/api/v1/models'))).toBe(false);
    expect(requests.some(({ url }) => url.includes('/verify') || url.includes('/probe'))).toBe(false);
  });
  it('does not fetch or expose the registry when admin session is locked even with cached data', async () => {
    session = locked;
    client.setQueryData(scope.canonicalRegistry, registry);
    await render();
    expect(rows()).toHaveLength(0);
    expect(requests.some(({ url }) => url.endsWith('/models/registry'))).toBe(false);
    expect(document.body.textContent).toContain('请先解锁管理会话');
  });
  it('hides previously loaded management data after 403 on refresh without legacy fallback', async () => {
    await render();
    expect(rows()).toHaveLength(3);
    registryStatus = 403;
    const refresh = document.querySelector<HTMLButtonElement>('button[aria-label="刷新模型目录"]')!;
    await act(async () => { refresh.click(); });
    await flush();
    expect(rows()).toHaveLength(0);
    expect(requests.some(({ url }) => url.endsWith('/api/v1/models'))).toBe(false);
    expect(document.body.textContent).not.toContain('Qwen Local');
  });
  it('manual session lock removes the management view and cached registry', async () => {
    await render();
    expect(rows()).toHaveLength(3);
    await act(async () => { client.setQueryData(scope.adminSession, locked); });
    await flush();
    expect(rows()).toHaveLength(0);
    expect(client.getQueryData(scope.canonicalRegistry)).toBeUndefined();
  });
  it('does not collapse distinct same-name identities into a single model row', async () => {
    await render();
    expect(document.querySelector('[data-testid="canonical-model-identity-a:chat"]')).not.toBeNull();
    expect(document.querySelector('[data-testid="canonical-model-identity-orphan:chat"]')).not.toBeNull();
  });
  const button = (label: string, root: ParentNode = document) => Array.from(root.querySelectorAll<HTMLButtonElement>('button, [role="button"]')).find((item) => item.textContent === label || item.getAttribute('aria-label') === label)!;
  const dialog = () => Array.from(document.querySelectorAll('[role="dialog"]')).at(-1) ?? null!;
  async function click(label: string, root: ParentNode = document) {
    const target = button(label, root);
    expect(target).toBeTruthy();
    await act(async () => { target.click(); });
    await flush();
  }
  it('keeps the filtered table stable when providers finish loading', async () => {
    let releaseProviders!: (items: ProviderInfo[]) => void;
    providerData = new Promise(resolve => { releaseProviders = resolve; });
    await render();
    const search = document.querySelector('input[id]')!;
    await act(async () => {
      Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(search, 'embed');
      search.dispatchEvent(new Event('input', { bubbles: true }));
    });
    releaseProviders(providers);
    await flush();
    expect(rows()).toHaveLength(1);
    expect(rows()[0].textContent).toContain('Vector Model');
    expect(rows()[0].textContent).toContain('Local LlamaSwap');
    expect(document.querySelector('.MuiAccordion-root')).toBeNull();
  });
  async function chooseAction(label: string) {
    await click('更多操作', rows()[0]);
    const option = Array.from(document.querySelectorAll<HTMLElement>('[role="menuitem"]')).find(item => item.textContent === label)!;
    await act(async () => { option.click(); });
    await flush();
  }
  async function fill(label: string, value: string) {
    const input = Array.from(dialog().querySelectorAll<HTMLInputElement>('input')).find((item) => item.labels && Array.from(item.labels).some((l) => l.textContent?.replace('*', '').trim() === label))!;
    expect(input).toBeTruthy();
    await act(async () => {
      Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(input, value);
      input.dispatchEvent(new Event('input', { bubbles: true }));
    });
  }
  it('only discovers on request and isolates catalogs when switching provider', async () => {
    providerData = Promise.resolve(providers.map(item => ({ ...item, enabled: true })));
    await render();
    await click('＋ 注册模型');
    const catalogs = () => requests.filter(({url}) => url.includes('/catalog/'));
    expect(catalogs()).toHaveLength(0);
    await click('获取目录', dialog());
    expect(dialog().textContent).toContain('目录共 2 个模型');
    await selectOption(0, 'DeepSeek');
    expect(dialog().textContent).not.toContain('目录共');
    expect(catalogs()).toHaveLength(1);
    await click('获取目录', dialog());
    expect(dialog().textContent).toContain('获取目录失败');
    await fill('API Model ID', 'manual');
    await fill('显示名称', 'Manual');
    expect(button('保存', dialog()).disabled).toBe(false);
    expect(catalogs().map(({ url }) => url)).toEqual(['/api/v1/models/registry/catalog/local', '/api/v1/models/registry/catalog/deepseek']);
    expect(requests.every(({ method }) => method === 'GET')).toBe(true);
  });
  it('registers a Chat draft with Vision declaration but never probes automatically', async () => {
    await render();
    await click('＋ 注册模型');
    await fill('API Model ID', 'qwen-new');
    await fill('显示名称', 'New Qwen');
    const checkbox = Array.from(dialog().querySelectorAll<HTMLInputElement>('input[type="checkbox"]')).find((item) => item.closest('label')?.textContent === '视觉理解')!;
    await act(async () => { checkbox.click(); });
    await click('保存', dialog());
    expect(requests.filter(({method}) => method === 'POST')).toEqual([{url: '/api/v1/models/registry', method: 'POST', body: {provider_id: 'local', model_type: 'chat', display_name: 'New Qwen', api_model_name: 'qwen-new', model_metadata: {input_modalities: ['text', 'image'], features: {}}}}]);
    expect(requests.filter(({url,method}) => url.endsWith('/models/registry') && method === 'GET').length).toBeGreaterThan(1);
  });
  it('edits one scope and refreshes full Registry instead of replacing it with a projection', async () => {
    await render();
    await chooseAction('编辑模型');
    await fill('显示名称', 'Renamed');
    await click('保存', dialog());
    expect(requests.filter(({method}) => method === 'PATCH')).toEqual([{url: '/api/v1/models/registry/chat-id', method: 'PATCH', body: {row_version: 7, display_name: 'Renamed'}}]);
    expect(rows()).toHaveLength(3);
  });
  it('restores Vision through add feature without probe or direct Caption mutation', async () => {
    await render();
    await chooseAction('添加能力');
    await click('保存', dialog());
    expect(requests.filter(({method}) => method !== 'GET')).toEqual([{url: '/api/v1/models/registry/chat-id', method: 'PATCH', body: {row_version: 7, add_feature: 'vision'}}]);
  });
  it('requires explicit confirmation and guards double-click with one request ID', async () => {
    await render();
    await click('+2', rows()[0]);
    await click('验证文本对话');
    expect(verifyAttempts).toBe(0);
    const confirm = button('确认验证', dialog());
    await act(async () => { confirm.click(); confirm.click(); });
    await flush();
    expect(verifyAttempts).toBe(1);
    expect(requests.find(({url}) => url.endsWith('/verify'))?.body).toEqual({capability: 'chat', request_id: expect.any(String)});
    expect(dialog().textContent).toContain('验证通过');
  });
  it('clicking Tool Calling targets only that capability and shows the two-call confirmation', async () => {
    await render();
    await click('+2', rows()[0]);
    await click('验证工具调用');
    expect(dialog().textContent).toContain('验证 Tool Calling');
    expect(dialog().textContent).toContain('2 次模型探针请求');
    expect(dialog().querySelector('[role="combobox"]')).toBeNull();
    expect(verifyAttempts).toBe(0);
    await click('确认验证', dialog());
    expect(requests.find(({url}) => url.endsWith('/verify'))?.body).toEqual({capability: 'tool_calling', request_id: expect.any(String)});
  });
  it('explicit replay after uncertain transport reuses the original Request ID', async () => {
    uncertainFirst = true;
    await render();
    await click('+2', rows()[0]);
    await click('验证文本对话');
    await click('确认验证', dialog());
    expect(verifyAttempts).toBe(1);
    await click('重放原请求', dialog());
    expect(verifyAttempts).toBe(2);
    const attempts = requests.filter(({url}) => url.endsWith('/verify'));
    expect(attempts[0].body).toEqual(attempts[1].body);
    expect(dialog().textContent).toContain('验证通过');
  });
  async function confirmImpact() {
    const checkbox = dialog().querySelector<HTMLInputElement>('input[type="checkbox"]')!;
    expect(checkbox).toBeTruthy();
    await act(async () => { checkbox.click(); });
    await flush();
  }
  async function selectOption(index: number, label: string) {
    const combo = dialog().querySelectorAll('[role="combobox"]')[index];
    await act(async () => { combo.dispatchEvent(new MouseEvent('mousedown', { bubbles: true })); });
    await flush();
    const option = Array.from(document.querySelectorAll<HTMLElement>('[role="option"]')).find((item) => item.textContent?.includes(label));
    expect(option).toBeTruthy();
    await act(async () => { option!.click(); });
    await flush();
  }
  it('hides an enabled model through the canonical lifecycle route without probing', async () => {
    await render();
    await chooseAction('隐藏模型');
    expect(lifecycleAttempts).toBe(0);
    await click('确认隐藏模型', dialog());
    expect(requests.filter(({method}) => method !== 'GET')).toEqual([{url: '/api/v1/models/registry/chat-id/lifecycle', method: 'PUT', body: {row_version: 7, state: 'hidden'}}]);
  });
  it('requires a fresh explicit confirmation after a 409 impact change', async () => {
    conflictFirst = true;
    await render();
    await act(async () => { document.querySelector<HTMLInputElement>('input[aria-label="停用模型"]')!.click(); });
    await flush();
    expect(button('确认停用模型', dialog()).disabled).toBe(true);
    expect(dialog().textContent).toContain('活动处理任务：2');
    await confirmImpact();
    await click('确认停用模型', dialog());
    expect(lifecycleAttempts).toBe(1);
    expect(dialog().textContent).toContain('活动处理任务：5');
    expect(button('确认停用模型', dialog()).disabled).toBe(true);
    await confirmImpact();
    await click('确认停用模型', dialog());
    expect(requests.filter(({url, method}) => url.endsWith('/lifecycle') && method === 'PUT').map(({body}) => body)).toEqual([{row_version: 7, state:'disabled', confirm_disable:true, expected_impact_digest:'a'.repeat(64)}, {row_version: 7, state:'disabled', confirm_disable:true, expected_impact_digest:'b'.repeat(64)}]);
  });
  it('deletes the canonical model only after explicit impact confirmation', async () => {
    await render();
    await chooseAction('删除模型');
    expect(button('确认删除', dialog()).disabled).toBe(true);
    expect(requests.every(({method}) => method === 'GET')).toBe(true);
    await confirmImpact();
    await click('确认删除', dialog());
    expect(requests.filter(({method}) => method !== 'GET')).toEqual([{url: '/api/v1/models/registry/chat-id', method: 'DELETE', body: {row_version: 7, confirm_delete: true, expected_impact_digest: 'a'.repeat(64)}}]);
    expect(document.querySelector('[data-testid="canonical-model-identity-a:chat"]')).toBeNull();
  });
  it('blocks deletion of a referenced model without changing its binding', async () => {
    deleteBlockers = { default_bindings: 1 };
    await render();
    await chooseAction('删除模型');
    expect(dialog().textContent).toContain('默认模型绑定：1');
    expect(button('确认删除', dialog()).disabled).toBe(true);
    expect(requests.every(({method}) => method === 'GET')).toBe(true);
  });
  it('verified Vision does not expose a separate removal action', async () => {
    const model = { ...chat, model_type: 'chat' as const, features: { ...chat.features, vision: { ...chat.features.vision, status: 'verified' } } };
    const onAction = vi.fn();
    await render(<CanonicalLifecycleButtons model={model} onAction={onAction} />);
    expect(button('移除 Vision')).toBeUndefined();
    expect(button('停用模型')).toBeTruthy();
    expect(button('隐藏模型')).toBeTruthy();
    expect(onAction).not.toHaveBeenCalled();
    expect(requests.filter(({method}) => method !== 'GET')).toEqual([]);
  });
  it('preserves unavailable Caption binding and requires explicit canonical selection', async () => {
    await render(<CanonicalDefaults />);
    expect(document.body.textContent).toContain('历史 Caption');
    await click('编辑图片分析 Vision');
    expect(button('保存', dialog()).disabled).toBe(true);
    await selectOption(0, 'Vision Chat');
    await click('保存', dialog());
    expect(requests.filter(({method}) => method !== 'GET')).toEqual([{url: '/api/v1/models/registry/defaults/vlm-caption', method: 'PUT', body: {row_version: 9, model_id: 'vision-chat-id'}}]);
  });
  it('clears Caption only by explicit choice and confirmation', async () => {
    await render(<CanonicalDefaults />);
    await click('编辑图片分析 Vision');
    await selectOption(0, '明确清空默认绑定');
    expect(requests.every(({method}) => method === 'GET')).toBe(true);
    await click('确认清空', dialog());
    expect(requests.filter(({method}) => method !== 'GET')).toEqual([{url: '/api/v1/models/registry/defaults/vlm-caption', method: 'PUT', body: {row_version: 9, model_id: null}}]);
  });
  it.each([
    ['文本向量化 Embedding', 'Cloud Embed', { embedding_model_id: 'embed-cloud' }],
    ['文本重排 Reranker', 'Local Rank', { reranker_model_id: 'rank-local' }],
    ['文本重排 Reranker', '明确清空默认绑定', { reranker_model_id: null }],
  ] as const)('edits %s independently via %s', async (label, candidate, body) => {
    await render(<CanonicalDefaults />);
    await click('编辑' + label);
    expect(button('保存', dialog()).disabled).toBe(true);
    await selectOption(0, candidate);
    await click(candidate === '明确清空默认绑定' ? '确认清空' : '保存', dialog());
    expect(requests.filter(({method}) => method !== 'GET')).toEqual([{url: '/api/v1/models/defaults/knowledge-base', method: 'PUT', body: {row_version: 9, ...body}}]);
  });
  it('hides cached default bindings on authorization failure without legacy fallback', async () => {
    await render(<CanonicalDefaults />);
    expect(document.body.textContent).toContain('历史 Caption');
    defaultStatus = 403;
    await click('刷新默认模型');
    expect(document.body.textContent).not.toContain('历史 Caption');
    expect(requests.some(({url}) => url.endsWith('/models/defaults'))).toBe(false);
  });
  async function selectAudit(label: string) {
    const combo = Array.from(document.querySelectorAll<HTMLElement>('[role="combobox"]')).find((item) => item.getAttribute('aria-labelledby')?.split(' ').some((id) => document.getElementById(id)?.textContent?.includes('读取模型审计事件')))!;
    expect(combo).toBeTruthy();
    await act(async () => { combo.dispatchEvent(new MouseEvent('mousedown', { bubbles: true })); });
    await flush();
    const option = Array.from(document.querySelectorAll<HTMLElement>('[role="option"]')).find((item) => item.textContent?.includes(label))!;
    expect(option).toBeTruthy();
    await act(async () => { option.click(); });
    await flush();
  }
  it('reads Chat and historical Vision audit sources only after explicit user selection', async () => {
    await render(<ObservationsPage />);
    expect(requests.some(({ url }) => url.includes('/events'))).toBe(false);
    await selectAudit('identity-a');
    expect(dialog().textContent).toContain('chat-auditor');
    expect(dialog().textContent).toContain('audit-request-id');
    await click('Vision（历史 Caption 记录）', dialog());
    expect(dialog().textContent).toContain('vision-auditor');
    expect(dialog().textContent).not.toContain('chat-auditor');
    expect(requests.filter(({ url }) => url.includes('/events')).map(({ url }) => url)).toEqual([
      '/api/v1/models/chat-id/events?limit=50', '/api/v1/models/caption-id/events?limit=50',
    ]);
    expect(requests.every(({ method }) => method === 'GET')).toBe(true);
  });
  it('keeps an orphan audit readable but exposes no model management writes', async () => {
    await render();
    const row = document.querySelector('[data-testid="canonical-model-identity-orphan:chat"]')!;
    expect(button('编辑模型', row)).toBeUndefined();
    await render(<ObservationsPage />);
    await selectAudit('identity-orphan');
    expect(dialog().textContent).toContain('vision-auditor');
    expect(requests.filter(({ url }) => url.includes('/events')).map(({ url }) => url)).toEqual(['/api/v1/models/caption-id/events?limit=50']);
  });
  it('hides prior audit details after authorization fails on refresh', async () => {
    await render(<ObservationsPage />);
    await selectAudit('identity-a');
    expect(dialog().textContent).toContain('chat-auditor');
    auditStatus = 403;
    await click('刷新审计', dialog());
    expect(dialog().textContent).not.toContain('chat-auditor');
    expect(dialog().textContent).not.toContain('audit-request-id');
    expect(requests.filter(({ url }) => url.includes('/events'))).toHaveLength(2);
  });
  it('unmounts audit details and clears its inactive query when session locks', async () => {
    await render(<ObservationsPage />);
    await selectAudit('identity-a');
    expect(dialog().textContent).toContain('chat-auditor');
    await act(async () => { client.setQueryData(scope.adminSession, locked); });
    await flush();
    expect(dialog()).toBeNull();
    expect(document.body.textContent).not.toContain('chat-auditor');
    expect(client.getQueryData([...scope.canonicalModels, 'audit', 'chat-id'])).toBeUndefined();
  });

});
