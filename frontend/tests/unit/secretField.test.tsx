import { act, useState } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { MemoryRouter } from 'react-router-dom';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  type CredentialFieldMeta,
  FIXED_SECRET_MASK,
  SecretField,
  type SecretDraft,
  defaultSecretDraft,
} from '../../src/features/settings/SecretField';
import { Diagnostics, SystemSettings } from '../../src/features/settings/SystemSettings';

(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const jsonResponse = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });
const flush = () => act(async () => { await new Promise((resolve) => setTimeout(resolve, 25)); });
const field = (path: string, effective: string | number | boolean | string[], source = 'yaml', yaml_source = 'yaml') =>
  ({ path, effective, yaml: effective, source, yaml_source });

const INFRA_CREDS: CredentialFieldMeta[] = [
  {
    logical_name: 'infrastructure.database.password', service: 'database', target: 'database',
    field_key: 'password', label: 'Password', secret_ref: 'DATABASE_PASSWORD', legacy_secret_ref: '',
    configured: true, source_kind: 'secrets_dir', source_name: 'DATABASE_PASSWORD',
    required: true, allow_clear: false, advanced: false, pair_group: null,
    storage_hint: 'Secret 目录（CDP_SECRETS_DIR/DATABASE_PASSWORD）',
  },
  {
    logical_name: 'infrastructure.minio.access_key', service: 'minio', target: 'minio',
    field_key: 'access_key', label: 'Access Key', secret_ref: 'MINIO_ACCESS_KEY', legacy_secret_ref: '',
    configured: true, source_kind: 'secrets_dir', source_name: 'MINIO_ACCESS_KEY',
    required: true, allow_clear: false, advanced: false, pair_group: 'minio_credentials',
    storage_hint: 'Secret 目录（CDP_SECRETS_DIR/MINIO_ACCESS_KEY）',
  },
  {
    logical_name: 'infrastructure.minio.secret_key', service: 'minio', target: 'minio',
    field_key: 'secret_key', label: 'Secret Key', secret_ref: 'MINIO_SECRET_KEY', legacy_secret_ref: '',
    configured: true, source_kind: 'secrets_dir', source_name: 'MINIO_SECRET_KEY',
    required: true, allow_clear: false, advanced: false, pair_group: 'minio_credentials',
    storage_hint: 'Secret 目录（CDP_SECRETS_DIR/MINIO_SECRET_KEY）',
  },
  {
    logical_name: 'infrastructure.milvus.token', service: 'milvus', target: 'milvus',
    field_key: 'token', label: 'Token', secret_ref: 'CDP_MILVUS_TOKEN', legacy_secret_ref: '',
    configured: true, source_kind: 'env', source_name: 'CDP_MILVUS_TOKEN',
    required: false, allow_clear: true, advanced: false, pair_group: null,
    storage_hint: '环境变量（CDP_MILVUS_TOKEN）',
  },
];

const PROVIDER_CREDS: CredentialFieldMeta[] = [
  {
    logical_name: 'providers.local.auth', service: 'local', target: 'provider.local',
    field_key: 'auth', label: 'API Key', secret_ref: 'CDP_LOCAL_API_KEY', legacy_secret_ref: '',
    configured: false, source_kind: 'unset', source_name: 'CDP_LOCAL_API_KEY',
    required: false, allow_clear: true, advanced: false, pair_group: null,
    storage_hint: '未配置（目标引用：CDP_LOCAL_API_KEY）',
  },
  {
    logical_name: 'providers.local.embedding_auth', service: 'local', target: 'provider.local',
    field_key: 'embedding_auth', label: 'Embedding API Key', secret_ref: 'CDP_LOCAL_EMBEDDING_API_KEY', legacy_secret_ref: '',
    configured: false, source_kind: 'unset', source_name: 'CDP_LOCAL_EMBEDDING_API_KEY',
    required: false, allow_clear: true, advanced: true, pair_group: null,
    storage_hint: '未配置（目标引用：CDP_LOCAL_EMBEDDING_API_KEY）',
  },
  {
    logical_name: 'providers.cloud.auth', service: 'cloud', target: 'provider.cloud',
    field_key: 'auth', label: 'API Key', secret_ref: 'CDP_CLOUD_API_KEY', legacy_secret_ref: 'VLM_API_KEY',
    configured: true, source_kind: 'env', source_name: 'CDP_CLOUD_API_KEY',
    required: true, allow_clear: false, advanced: false, pair_group: null,
    storage_hint: '环境变量（CDP_CLOUD_API_KEY）',
  },
  {
    logical_name: 'providers.cloud.retrieval_override.auth', service: 'cloud', target: 'provider.cloud.retrieval',
    field_key: 'retrieval_auth', label: 'Retrieval API Key', secret_ref: 'CDP_CLOUD_RETRIEVAL_API_KEY', legacy_secret_ref: '',
    configured: true, source_kind: 'env', source_name: 'CDP_CLOUD_RETRIEVAL_API_KEY',
    required: true, allow_clear: false, advanced: true, pair_group: null,
    storage_hint: '环境变量（CDP_CLOUD_RETRIEVAL_API_KEY）',
  },
  {
    logical_name: 'providers.deepseek.auth', service: 'deepseek', target: 'provider.deepseek',
    field_key: 'auth', label: 'API Key', secret_ref: 'CDP_DEEPSEEK_API_KEY', legacy_secret_ref: '',
    configured: false, source_kind: 'unset', source_name: 'CDP_DEEPSEEK_API_KEY',
    required: true, allow_clear: false, advanced: false, pair_group: null,
    storage_hint: '未配置（目标引用：CDP_DEEPSEEK_API_KEY）',
  },
];

const INFRA = {
  mode: 'yaml', profile: 'docker', editable: true, revision: 'a'.repeat(64), secret_revision: 'b'.repeat(64),
  configuration_state: 'applied',
  secrets: { 'infrastructure.database.password': true },
  credential_fields: INFRA_CREDS,
  fields: [
    field('infrastructure.database.host', 'db'), field('infrastructure.database.port', 5432),
    field('infrastructure.database.name', 'document_rag'), field('infrastructure.database.user', 'cdp_app'),
    field('infrastructure.database.ssl_mode', ''),
    field('infrastructure.minio.endpoint', 'minio:9000'), field('infrastructure.minio.secure', false),
    field('infrastructure.minio.bucket', 'assets'),
    field('infrastructure.milvus.uri', 'http://milvus:19530'),
    field('infrastructure.milvus.trusted_http_hosts', ['milvus']),
    field('infrastructure.mineru.api_base_url', 'http://mineru:18080'),
  ],
};

const PROVIDERS = {
  ...INFRA,
  secrets: {},
  credential_fields: PROVIDER_CREDS,
  provider_kinds: { local: 'local', cloud: 'cloud', deepseek: 'cloud' },
  fields: [
    field('providers.providers.local.enabled', true),
    field('providers.providers.local.base_url', 'http://llama-swap:8080/v1'),
    field('providers.providers.cloud.enabled', true),
    field('providers.providers.cloud.base_url', 'https://api.siliconflow.cn/v1'),
    field('providers.providers.cloud.retrieval_override.base_url', 'https://retrieval.example.com/v1'),
    field('providers.providers.deepseek.enabled', false),
    field('providers.providers.deepseek.base_url', 'https://api.deepseek.com/v1'),
  ],
};

describe('SecretField standalone behavior', () => {
  let container: HTMLElement;
  let root: Root;

  beforeEach(() => {
    container = document.createElement('div');
    document.body.append(container);
    root = createRoot(container);
  });

  afterEach(async () => {
    await act(async () => { root.unmount(); });
    container.remove();
  });

  async function type(el: HTMLInputElement, value: string) {
    await act(async () => {
      Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(el, value);
      el.dispatchEvent(new Event('input', { bubbles: true }));
    });
  }
  const click = (el: HTMLElement) => act(async () => { el.click(); });
  const btn = (text: string) =>
    Array.from(container.querySelectorAll('button')).find((b) => b.textContent?.trim() === text) as HTMLButtonElement;

  it('shows fixed mask by default, toggles eye for new input only, validates empty & mask, and clears on cancel', async () => {
    const latest: { draft: SecretDraft } = { draft: defaultSecretDraft() };
    function Harness() {
      const [draft, setDraft] = useState<SecretDraft>(defaultSecretDraft());
      return (
        <SecretField
          field={INFRA_CREDS[0]!}
          draft={draft}
          onChange={(next) => { latest.draft = next; setDraft(next); }}
        />
      );
    }

    await act(async () => { root.render(<Harness />); });
    expect(container.textContent).toContain('已配置');
    expect(container.textContent).toContain(FIXED_SECRET_MASK);
    // Required field must NOT offer 清除
    expect(btn('清除')).toBeUndefined();

    // Click 更换 -> empty password input, masked by default
    await click(btn('更换'));
    const pwInput = container.querySelector('input[aria-label="Password 新凭据"]') as HTMLInputElement;
    expect(pwInput).not.toBeNull();
    expect(pwInput.type).toBe('password');
    expect(pwInput.value).toBe('');
    expect(container.textContent).toContain('待更新（未应用）');
    // Empty input rejected, never treated as clear
    expect(container.textContent).toContain('空输入不会清除已保存凭据');

    // Mask sentinel rejected
    await type(pwInput, FIXED_SECRET_MASK);
    expect(container.textContent).toContain('不能提交固定掩码占位符');

    // Valid new credential + eye toggle reveals/hides ONLY newly typed input
    await type(pwInput, 'TempNewSecret-99!');
    expect(pwInput.type).toBe('password');
    const eyeBtn = container.querySelector('button[aria-label="显示新凭据"]') as HTMLButtonElement;
    await click(eyeBtn);
    expect(pwInput.type).toBe('text');
    expect(pwInput.value).toBe('TempNewSecret-99!');
    const hideBtn = container.querySelector('button[aria-label="隐藏新凭据"]') as HTMLButtonElement;
    await click(hideBtn);
    expect(pwInput.type).toBe('password');

    // Cancel wipes typed secret and restores unchanged state
    await click(btn('取消'));
    expect(latest.draft.action).toBe('unchanged');
    expect(container.querySelector('input[aria-label="Password 新凭据"]')).toBeNull();
    expect(container.textContent).not.toContain('TempNewSecret-99!');
  });

  it('requires explicit confirmation before clearing an optional secret', async () => {
    const latest: { draft: SecretDraft } = { draft: defaultSecretDraft() };
    function Harness() {
      const [draft, setDraft] = useState<SecretDraft>(defaultSecretDraft());
      return (
        <SecretField
          field={INFRA_CREDS[3]!}
          draft={draft}
          onChange={(next) => { latest.draft = next; setDraft(next); }}
        />
      );
    }

    await act(async () => { root.render(<Harness />); });
    expect(btn('清除')).toBeDefined();
    await click(btn('清除'));
    expect(latest.draft.action).toBe('unchanged');
    expect(container.textContent).toContain('确认清除 Token');
    await click(btn('确认清除'));
    expect(latest.draft.action).toBe('clear');
    expect(container.textContent).toContain('待清除（未应用）');
  });
});

describe('SystemSettings credential workflows, hygiene, and Diagnostics audit', () => {
  let container: HTMLElement;
  let root: Root;
  let client: QueryClient;
  let authenticated: boolean;
  let calls: { url: string; method: string; body?: Record<string, unknown> }[];

  beforeEach(() => {
    container = document.createElement('div');
    document.body.append(container);
    root = createRoot(container);
    authenticated = true;
    calls = [];
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = init?.method ?? 'GET';
      calls.push({ url, method, body: init?.body ? JSON.parse(String(init.body)) : undefined });
      if (url.endsWith('/models/admin/session')) {
        return jsonResponse({ configured: true, authenticated, actor: authenticated ? 'op' : null, auth_mode: 'session' });
      }
      if (url.endsWith('/settings/infrastructure')) return jsonResponse(INFRA);
      if (url.endsWith('/settings/providers')) return jsonResponse(PROVIDERS);
      if (url.includes('/settings/connections/') && url.endsWith('/draft')) {
        const body = init?.body ? JSON.parse(String(init.body)) : {};
        return jsonResponse({
          status: 'ok', mode: 'draft', draft: true, credential_mode: body.credential_mode ?? 'existing',
          latency_ms: 11.4, details: { host: 'db', database: 'document_rag' }, checked_at: 'now',
        });
      }
      if (url.includes('/settings/connections/')) {
        return jsonResponse({
          status: 'failed', mode: 'current', draft: false,
          error: 'SETTINGS_DATABASE_AUTH_FAILED', error_message: '数据库认证失败', latency_ms: 4.0, checked_at: 'now',
        });
      }
      if (url.endsWith('/preview')) {
        const body = init?.body ? JSON.parse(String(init.body)) : {};
        const secChanges = (body.secret_changes ?? {}) as Record<string, { action: string }>;
        return jsonResponse({
          state: 'validated_unapplied',
          apply_state: 'validated_unapplied',
          restart: ['api', 'worker'],
          scope: 'process',
          requires_endpoint_confirmation: true,
          requires_data_compatibility_review: false,
          requires_host_apply: true,
          apply_plan: {
            apply_mode: 'host_cli',
            command_hint: 'python -m scripts.v4_1_apply_settings cdp-config-candidate.json --config-dir ./config --profile docker --confirm-endpoint --secrets-dir <host-secrets-dir>',
            secret_delivery: '宿主机交互式提示或 --secrets-stdin-json',
            restart_services: ['api', 'worker'],
          },
          candidate: { section: 'infrastructure', profile: 'docker', revision: 'a'.repeat(64), changes: body.changes ?? {}, secret_plan: Object.keys(secChanges).map((k) => ({ logical_name: k, secret_ref: 'DATABASE_PASSWORD', action: secChanges[k]!.action, label: 'Password' })) },
          diff: [],
          secret_diff: Object.entries(secChanges).map(([k, v]) => ({
            logical_name: k, service: 'database', label: 'Password', secret_ref: 'DATABASE_PASSWORD',
            action: v.action, status_label: v.action === 'clear' ? '待清除' : '待更新', source_kind: 'secrets_dir', configured_before: true,
          })),
        });
      }
      if (url.endsWith('/settings/diagnostics')) {
        return jsonResponse({
          mode: 'yaml', profile: 'docker', sources: ['config/infrastructure.yaml'],
          shared_config_digest: 'd'.repeat(64),
          database: { status: 'ok', name: 'document_rag', role: 'cdp_app', revision: '20261210_0014' },
          worker_config: { state: 'matched', shared_digest: 'd'.repeat(64), last_seen: '2026-12-10T00:00:00Z' },
          connections: {}, environment_overrides: [], warnings: [],
        });
      }
      if (url.includes('/settings/audit')) {
        return jsonResponse({
          items: [{
            id: 'aud-1', timestamp: '2026-12-10T08:00:00Z', actor: 'op', service: 'database',
            credential_fields: ['infrastructure.database.password'], actions: { 'infrastructure.database.password': 'replace' },
            operation: 'draft_probe', config_revision: 'a'.repeat(64), success: true, error_code: null, apply_state: null,
          }],
        });
      }
      return jsonResponse({}, 404);
    }));
  });

  afterEach(async () => {
    await act(async () => { root.unmount(); });
    container.remove();
    vi.unstubAllGlobals();
  });

  async function mount(node: React.ReactElement, waitForText: string) {
    client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } });
    await act(async () => { root.render(<QueryClientProvider client={client}><MemoryRouter><SettingsTestSession>{node}</SettingsTestSession></MemoryRouter></QueryClientProvider>); });
    for (let i = 0; i < 40 && !container.textContent?.includes(waitForText); i += 1) await flush();
  }

  let scope: HTMLElement | null = null;
  const button = (text: string, rootEl: HTMLElement = scope ?? container) =>
    Array.from(rootEl.querySelectorAll('button')).find((b) => b.textContent?.includes(text)) as HTMLButtonElement;
  const exactButton = (text: string, rootEl: HTMLElement = scope ?? container) =>
    Array.from(rootEl.querySelectorAll('button')).find((b) => b.textContent?.trim() === text) as HTMLButtonElement;
  const open = async (name: string) => {
    const b = button(name, container);
    await act(async () => { b.click(); });
    scope = b.closest('.MuiAccordion-root') as HTMLElement;
  };
  async function type(el: HTMLInputElement, value: string) {
    await act(async () => {
      Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(el, value);
      el.dispatchEvent(new Event('input', { bubbles: true }));
    });
  }
  const click = (el: HTMLElement) => act(async () => { el.click(); });

  it('probes with candidate password, invalidates on edit, keeps running status intact, previews sanitized diff, and keeps zero secrets in storage/cache', async () => {
    const SECRET_VAL = 'UI3-Super-Secret-PW-Never-Persist-77!';
    await mount(<SystemSettings section="infrastructure" />, 'PostgreSQL');
    await open('PostgreSQL');

    // 1. Current connection fails (no draft -> auto routes to current) -> running status icon is failed
    await click(button('测试连接'));
    await flush();
    const summaryStatus = scope!.querySelector('.MuiAccordionSummary-root [data-connection-state]')!;
    expect(summaryStatus.getAttribute('data-connection-state')).toBe('failed');

    // 2. Replace Password ONLY -> unified button auto routes to draft replacement mode
    await click(exactButton('更换'));
    const pwInput = scope!.querySelector('input[aria-label="Password 新凭据"]') as HTMLInputElement;
    await type(pwInput, SECRET_VAL);
    expect(button('测试连接').disabled).toBe(false);
    await click(button('测试连接'));
    await flush();

    const draftCall = calls.find((c) => c.url.endsWith('/connections/database/draft'))!;
    expect(draftCall.body).toEqual({
      revision: 'a'.repeat(64),
      changes: {},
      credential_mode: 'replacement',
      credentials: { 'infrastructure.database.password': { action: 'replace', value: SECRET_VAL } },
    });
    // Draft succeeded with 候选凭据 badge, while running card status icon stays failed!
    expect(scope!.textContent).toContain('候选连接（尚未应用）');
    expect(scope!.textContent).toContain('候选凭据');
    expect(scope!.querySelector('.MuiAccordionSummary-root [data-connection-state]')?.getAttribute('data-connection-state')).toBe('failed');

    // 3. Edit password again -> prior draft result marked stale immediately!
    await type(pwInput, SECRET_VAL + '2');
    expect(scope!.textContent).toContain('结果已失效');

    // 4. Preview sends metadata-only secret_changes (ZERO raw password!) and displays sanitized diff
    await click(button('校验并预览差异', container));
    await flush();
    const previewCall = calls.find((c) => c.url.endsWith('/preview'))!;
    expect(JSON.stringify(previewCall.body)).not.toContain(SECRET_VAL);
    expect(previewCall.body!.secret_changes).toEqual({
      'infrastructure.database.password': { action: 'replace' },
    });
    expect(container.textContent).toContain('凭据变更摘要（已脱敏');
    expect(container.textContent).toContain('待更新');
    expect(container.textContent).toContain('DATABASE_PASSWORD');
    expect(container.textContent).not.toContain(SECRET_VAL);

    // 5. Hygiene check: ZERO secrets in localStorage, sessionStorage, URL, or TanStack Query cache!
    const storageDump = JSON.stringify([
      typeof localStorage !== 'undefined' ? { ...localStorage } : {},
      typeof sessionStorage !== 'undefined' ? { ...sessionStorage } : {},
    ]);
    expect(storageDump).not.toContain(SECRET_VAL);
    expect(window.location.href).not.toContain(SECRET_VAL);
    const cacheDump = JSON.stringify({
      queries: client.getQueryCache().getAll().map((q) => q.state.data),
      mutations: client.getMutationCache().getAll().map((m) => ({ v: m.state.variables, d: m.state.data })),
    });
    expect(cacheDump).not.toContain(SECRET_VAL);

    // 6. MinerU has ZERO credential fields!
    await open('MinerU');
    expect(scope!.querySelectorAll('[data-secret-field]').length).toBe(0);

    // 7. MinIO changing Endpoint + only Access Key blocked until Secret Key also supplied
    await open('MinIO');
    const epInput = scope!.querySelector('input[aria-label="Endpoint"]') as HTMLInputElement;
    await type(epInput, 'http://minio-new:9000');
    const akSection = scope!.querySelector('[data-secret-field="infrastructure.minio.access_key"]') as HTMLElement;
    await click(exactButton('更换', akSection));
    await type(scope!.querySelector('input[aria-label="Access Key 新凭据"]') as HTMLInputElement, 'new-ak-123');
    expect(scope!.textContent).toContain('须同时提供完整的 Access Key 与 Secret Key');
    expect(button('测试连接').disabled).toBe(true);
  });

  it('keeps SiliconFlow API Key and Retrieval API Key independent and clears drafts when admin session locks', async () => {
    await mount(<SystemSettings section="providers" />, 'SiliconFlow');
    await open('SiliconFlow');

    // Expand advanced settings to access Retrieval API Key independently
    await click(button('高级配置'));
    const retBox = scope!.querySelector('[data-secret-field="providers.cloud.retrieval_override.auth"]') as HTMLElement;
    expect(retBox).not.toBeNull();
    await click(exactButton('更换', retBox));
    await type(scope!.querySelector('input[aria-label="Retrieval API Key 新凭据"]') as HTMLInputElement, 'sk-ret-only-key');

    // Main API Key remains unchanged; Retrieval draft test sends ONLY retrieval key!
    expect(button('测试 Retrieval 连接').disabled).toBe(false);
    await click(button('测试 Retrieval 连接'));
    await flush();
    const retCall = calls.find((c) => c.url.endsWith('/connections/provider.cloud.retrieval/draft'))!;
    expect(retCall.body!.credentials).toEqual({
      'providers.cloud.retrieval_override.auth': { action: 'replace', value: 'sk-ret-only-key' },
    });

    const changeRole = (role: 'ADMIN' | 'SUPER_ADMIN') => act(async () => root.render(
      <QueryClientProvider client={client}><MemoryRouter><SettingsTestSession role={role}>
        <SystemSettings section="providers" />
      </SettingsTestSession></MemoryRouter></QueryClientProvider>,
    ));
    await changeRole('ADMIN');
    expect(container.textContent).toContain('系统级配置仅限 SUPER_ADMIN');
    expect(container.textContent).not.toContain('SiliconFlow');
    expect(container.querySelector('input[type="password"]')).toBeNull();
    await changeRole('SUPER_ADMIN');
    await flush();
    expect(container.textContent).toContain('SiliconFlow');
    expect(container.querySelector('input[aria-label="Retrieval API Key 新凭据"]')).toBeNull();
    expect(container.textContent).not.toContain('sk-ret-only-key');
  });

  it('renders non-sensitive credential audit table in Diagnostics', async () => {
    await mount(<Diagnostics />, '配置操作记录');
    expect(container.textContent).not.toContain('infrastructure.database.password');
    await click(exactButton('详情', container));
    expect(document.body.textContent).toContain('infrastructure.database.password');
    expect(document.body.textContent).toContain('draft_probe');
    expect(document.body.textContent).toContain('op');
  });
});
import { SettingsTestSession } from './settingsTestSession';
