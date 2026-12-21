import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { MemoryRouter } from 'react-router-dom';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { SystemSettings } from '../../src/features/settings/SystemSettings';

(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const jsonResponse = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });
const flush = () => act(async () => { await new Promise((resolve) => setTimeout(resolve, 25)); });
const field = (path: string, effective: string | number | boolean | string[], source = 'yaml', yaml_source = 'yaml', yaml?: string | number | boolean | string[] | null) =>
  ({ path, effective, yaml: yaml === undefined ? effective : yaml, source, yaml_source });

describe('V4.1 F2: unified connection test routing, card-level restore, async race safety, and non-connection restore', () => {
  let container: HTMLElement;
  let root: Root;
  let calls: { url: string; method: string; body?: Record<string, unknown> }[];
  let deferredDraftResolve: ((res: Response) => void) | null;
  let draftShouldFail: boolean;
  let draftReturn409: boolean;
  let infraConfigState: string;

  beforeEach(() => {
    container = document.createElement('div');
    document.body.append(container);
    root = createRoot(container);
    calls = [];
    deferredDraftResolve = null;
    draftShouldFail = false;
    draftReturn409 = false;
    infraConfigState = 'applied';

    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = init?.method ?? 'GET';
      const body = init?.body ? JSON.parse(String(init.body)) as Record<string, unknown> : undefined;
      calls.push({ url, method, body });

      if (url.endsWith('/models/admin/session')) {
        return jsonResponse({ configured: true, authenticated: true, actor: 'op', auth_mode: 'session' });
      }
      if (url.endsWith('/settings/infrastructure')) {
        return jsonResponse({
          mode: 'yaml', profile: 'preview', editable: true, revision: 'a'.repeat(64),
          secret_revision: 'b'.repeat(64), configuration_state: infraConfigState,
          worker_config: { state: 'matched' },
          connection_probes: {
            database: {
              target: 'database', status: 'ok', probe_state: 'last_ok', valid_for_current: true,
              latency_ms: 3.5, checked_at: '2026-12-10T08:00:00Z',
            },
            minio: {
              target: 'minio', status: 'ok', probe_state: 'last_ok', valid_for_current: true,
              latency_ms: 4.1, checked_at: '2026-12-10T08:00:00Z',
            },
          },
          credential_fields: [
            {
              logical_name: 'infrastructure.database.password', service: 'database', target: 'database',
              field_key: 'password', label: 'Password', secret_ref: 'DATABASE_PASSWORD', legacy_secret_ref: '',
              configured: true, source_kind: 'secrets_dir', source_name: 'DATABASE_PASSWORD',
              required: true, allow_clear: false, advanced: false, pair_group: null, storage_hint: 'secrets_dir',
            },
            {
              logical_name: 'infrastructure.milvus.token', service: 'milvus', target: 'milvus',
              field_key: 'token', label: 'Token', secret_ref: 'MILVUS_TOKEN', legacy_secret_ref: '',
              configured: true, source_kind: 'secrets_dir', source_name: 'MILVUS_TOKEN',
              required: false, allow_clear: true, advanced: false, pair_group: null, storage_hint: 'secrets_dir',
            },
          ],
          fields: [
            field('infrastructure.database.host', 'db'),
            field('infrastructure.database.port', 5432),
            field('infrastructure.database.name', 'document_rag'),
            field('infrastructure.database.user', 'cdp_app'),
            field('infrastructure.database.pool.size', 3),
            field('infrastructure.minio.endpoint', 'minio:9000'),
            field('infrastructure.minio.secure', false),
            field('infrastructure.milvus.uri', 'http://milvus:19530'),
            field('infrastructure.milvus.trusted_http_hosts', ['milvus']),
            field('infrastructure.mineru.api_base_url', 'http://mineru:18080'),
          ],
        });
      }
      if (url.endsWith('/settings/providers')) {
        return jsonResponse({
          mode: 'yaml', profile: 'preview', editable: true, revision: 'a'.repeat(64),
          secret_revision: 'b'.repeat(64), configuration_state: 'applied',
          provider_kinds: { local: 'local', cloud: 'cloud' },
          credential_fields: [
            {
              logical_name: 'providers.cloud.api_key', service: 'cloud', target: 'provider.cloud',
              field_key: 'api_key', label: 'API Key', secret_ref: 'SILICONFLOW_API_KEY', legacy_secret_ref: '',
              configured: true, source_kind: 'secrets_dir', source_name: 'SILICONFLOW_API_KEY',
              required: true, allow_clear: false, advanced: false, pair_group: null, storage_hint: 'secrets_dir',
            },
            {
              logical_name: 'providers.cloud.retrieval_api_key', service: 'cloud', target: 'provider.cloud.retrieval',
              field_key: 'retrieval_api_key', label: 'Retrieval API Key', secret_ref: 'SILICONFLOW_RETRIEVAL_API_KEY', legacy_secret_ref: '',
              configured: true, source_kind: 'secrets_dir', source_name: 'SILICONFLOW_RETRIEVAL_API_KEY',
              required: false, allow_clear: true, advanced: true, pair_group: null, storage_hint: 'secrets_dir',
            },
          ],
          fields: [
            field('providers.providers.local.enabled', true),
            field('providers.providers.local.base_url', 'http://llama-swap:8080/v1'),
            field('providers.providers.cloud.enabled', true),
            field('providers.providers.cloud.base_url', 'https://api.siliconflow.cn/v1'),
            field('providers.providers.cloud.retrieval_override.base_url', 'https://retrieval.example.com/v1'),
          ],
        });
      }
      if (url.endsWith('/settings/processing')) {
        return jsonResponse({
          mode: 'yaml', profile: 'preview', editable: true, revision: 'a'.repeat(64),
          configuration_state: 'applied',
          fields: [
            field('processing.upload.max_file_size_mb', 100),
            field('processing.pipeline.stage_timeout_seconds', 300),
          ],
        });
      }
      if (url.endsWith('/settings/worker')) {
        return jsonResponse({
          mode: 'yaml', profile: 'preview', editable: true, revision: 'a'.repeat(64),
          configuration_state: 'applied',
          fields: [
            field('processing.worker.poll_seconds', 5),
            field('processing.worker.lease_seconds', 90),
          ],
        });
      }
      if (url.endsWith('/settings/chunking')) {
        return jsonResponse({
          mode: 'yaml', profile: 'preview', editable: true, revision: 'a'.repeat(64),
          configuration_state: 'applied',
          fields: [
            field('processing.chunking.max_chars', 1600),
            field('processing.chunking.min_chars', 300),
          ],
        });
      }
      if (url.includes('/settings/connections/') && url.endsWith('/draft')) {
        if (draftReturn409) {
          return jsonResponse({ detail: 'SETTINGS_REVISION_CHANGED' }, 409);
        }
        if (deferredDraftResolve) {
          return new Promise<Response>((resolve) => { deferredDraftResolve = resolve; });
        }
        return jsonResponse(draftShouldFail
          ? { status: 'failed', mode: 'draft', draft: true, error: 'SETTINGS_PROBE_FAILED', error_message: '连接被拒绝', latency_ms: 5.0, checked_at: '2026-12-10T09:00:00Z' }
          : { status: 'ok', mode: 'draft', draft: true, latency_ms: 11.2, details: { host: 'db2' }, checked_at: '2026-12-10T09:00:00Z' });
      }
      if (url.includes('/settings/connections/')) {
        return jsonResponse({ status: 'ok', mode: 'current', draft: false, latency_ms: 2.5, details: { revision: '0014' }, checked_at: '2026-12-10T09:00:00Z' });
      }
      if (url.endsWith('/preview')) {
        return jsonResponse({
          restart: ['api'], scope: 'infrastructure', requires_endpoint_confirmation: true,
          requires_data_compatibility_review: false, candidate: {}, diff: [],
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

  async function mount(section: 'infrastructure' | 'providers' | 'processing' | 'worker' | 'chunking', waitText: string) {
    const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } });
    await act(async () => {
      root.render(
        <QueryClientProvider client={client}>
          <MemoryRouter><SettingsTestSession>
            {section === 'providers' || section === 'infrastructure' ? <SystemSettings section={section} />
              : <LegacyEditorFixture key={section} section={section} />}
          </SettingsTestSession></MemoryRouter>
        </QueryClientProvider>,
      );
    });
    for (let i = 0; i < 40 && !container.textContent?.includes(waitText); i += 1) await flush();
  }

  const click = (el: HTMLElement) => act(async () => { el.click(); });
  async function type(el: HTMLInputElement, value: string) {
    await act(async () => {
      Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(el, value);
      el.dispatchEvent(new Event('input', { bubbles: true }));
    });
  }
  const openCard = async (title: string): Promise<HTMLElement> => {
    const btn = Array.from(container.querySelectorAll('.MuiAccordionSummary-root')).find((el) => el.textContent?.includes(title)) as HTMLElement;
    await click(btn);
    return btn.closest('.MuiAccordion-root') as HTMLElement;
  };
  const exactBtn = (rootEl: HTMLElement, text: string) =>
    Array.from(rootEl.querySelectorAll('button')).find((b) => b.textContent?.trim() === text) as HTMLButtonElement;
  const dialogConfirmBtn = () =>
    Array.from(document.body.querySelectorAll('[role="dialog"] button')).find((b) => b.textContent?.trim() === '确认恢复') as HTMLButtonElement;

  it('auto-routes current vs draft per target, isolates unrelated service drafts, returns to current when reverted, and blocks invalid input', async () => {
    await mount('infrastructure', 'PostgreSQL');
    expect(calls.filter((c) => c.method === 'POST')).toEqual([]);

    const pgCard = await openCard('PostgreSQL');
    const minioCard = await openCard('MinIO');

    // 1. Unmodified PG -> routes to current
    await click(exactBtn(pgCard, '测试连接'));
    await flush();
    expect(calls.filter((c) => c.url.endsWith('/connections/database')).length).toBe(1);
    expect(calls.filter((c) => c.url.endsWith('/connections/database/draft')).length).toBe(0);

    // 2. Modify PG Endpoint -> routes PG to draft; MinIO remains unmodified -> MinIO STILL routes to current!
    const pgEndpoint = pgCard.querySelector('input[aria-label="Endpoint"]') as HTMLInputElement;
    await type(pgEndpoint, 'db2:6432');
    await click(exactBtn(pgCard, '测试连接'));
    await flush();
    expect(calls.filter((c) => c.url.endsWith('/connections/database/draft')).length).toBe(1);

    await click(exactBtn(minioCard, '测试连接'));
    await flush();
    expect(calls.filter((c) => c.url.endsWith('/connections/minio')).length).toBe(1);
    expect(calls.filter((c) => c.url.endsWith('/connections/minio/draft')).length).toBe(0);

    // 3. Revert PG Endpoint manually back to original db:5432 -> routes back to current!
    await type(pgEndpoint, 'db:5432');
    await click(exactBtn(pgCard, '测试连接'));
    await flush();
    expect(calls.filter((c) => c.url.endsWith('/connections/database')).length).toBe(2);

    // 4. Modify PG Password only -> routes to draft with replacement credentials
    await click(exactBtn(pgCard, '更换'));
    const pwInput = pgCard.querySelector('input[aria-label="Password 新凭据"]') as HTMLInputElement;
    await type(pwInput, 'TempSecret-F2-99!');
    await click(exactBtn(pgCard, '测试连接'));
    await flush();
    const credDraftCalls = calls.filter((c) => c.url.endsWith('/connections/database/draft'));
    expect(credDraftCalls.length).toBe(2);
    expect(credDraftCalls[1]!.body?.credential_mode).toBe('replacement');

    // 5. Invalid candidate blocks request completely
    await type(pgEndpoint, 'db:99999');
    expect(exactBtn(pgCard, '测试连接').disabled).toBe(true);
    const beforeBlockedCount = calls.length;
    await click(exactBtn(pgCard, '测试连接'));
    expect(calls.length).toBe(beforeBlockedCount);
  });

  it('keeps SiliconFlow main and SiliconFlow Retrieval connection targets cleanly separated', async () => {
    await mount('providers', 'SiliconFlow');
    const sfCard = await openCard('SiliconFlow');
    // Expand advanced settings to edit Retrieval Endpoint ONLY
    await click(Array.from(sfCard.querySelectorAll('.MuiAccordionSummary-root')).find((el) => el.textContent?.includes('高级配置')) as HTMLElement);
    const retrievalInput = sfCard.querySelector('input[aria-label="Retrieval Endpoint"]') as HTMLInputElement;
    await type(retrievalInput, 'https://retrieval-v2.example.com/v1');

    // Main SiliconFlow button still has NO main draft -> calls current provider.cloud!
    await click(exactBtn(sfCard, '测试连接'));
    await flush();
    expect(calls.filter((c) => c.url.endsWith('/connections/provider.cloud')).length).toBe(1);
    expect(calls.filter((c) => c.url.endsWith('/connections/provider.cloud/draft')).length).toBe(0);

    // Retrieval button has Retrieval draft -> calls draft provider.cloud.retrieval!
    await click(exactBtn(sfCard, '测试 Retrieval 连接'));
    await flush();
    expect(calls.filter((c) => c.url.endsWith('/connections/provider.cloud.retrieval/draft')).length).toBe(1);
  });

  it('restores a single service card (basic, advanced, credentials, errors) with confirmation without affecting other cards or persisted status, and handles failed-draft shortcut', async () => {
    draftShouldFail = true;
    await mount('infrastructure', 'PostgreSQL');
    const pgCard = await openCard('PostgreSQL');
    const minioCard = await openCard('MinIO');

    // Restore disabled when clean
    const pgRestoreBtn = pgCard.querySelector('button[aria-label="恢复当前配置"]') as HTMLButtonElement;
    expect(pgRestoreBtn.disabled).toBe(true);

    // Edit BOTH PostgreSQL (endpoint + pool size + password) AND MinIO (endpoint)
    const pgEndpoint = pgCard.querySelector('input[aria-label="Endpoint"]') as HTMLInputElement;
    await type(pgEndpoint, 'db-broken:6432');
    await click(Array.from(pgCard.querySelectorAll('.MuiAccordionSummary-root')).find((el) => el.textContent?.includes('高级配置')) as HTMLElement);
    const poolInput = pgCard.querySelector('input[aria-label="Pool Size"]') as HTMLInputElement;
    await type(poolInput, '9');
    await click(exactBtn(pgCard, '更换'));
    const pwInput = pgCard.querySelector('input[aria-label="Password 新凭据"]') as HTMLInputElement;
    await type(pwInput, 'TempBrokenSecret!');

    const minioEndpoint = minioCard.querySelector('input[aria-label="Endpoint"]') as HTMLInputElement;
    await type(minioEndpoint, 'http://minio-new:9000');

    expect(pgRestoreBtn.disabled).toBe(false);

    // Failed draft probe on PG shows shortcut "恢复当前配置" button and does NOT overwrite persisted green ok status icon!
    await click(exactBtn(pgCard, '测试连接'));
    await flush();
    expect(pgCard.textContent).toContain('连接失败');
    expect(pgCard.querySelector('.MuiAccordionSummary-root [data-connection-state]')?.getAttribute('data-connection-state')).toBe('ok');

    // Click shortcut "恢复当前配置" inside failed draft alert -> confirm dialog -> confirm!
    const shortcutRestore = exactBtn(pgCard, '恢复当前配置');
    expect(shortcutRestore).toBeDefined();
    await click(shortcutRestore);
    await flush();
    expect(document.body.textContent).toContain('恢复「PostgreSQL」当前配置');
    await click(dialogConfirmBtn());
    await flush();

    // PG completely restored (basic, advanced, secret wiped, draft feedback cleared, persisted status still ok)
    expect((pgCard.querySelector('input[aria-label="Endpoint"]') as HTMLInputElement).value).toBe('db:5432');
    expect((pgCard.querySelector('input[aria-label="Pool Size"]') as HTMLInputElement).value).toBe('3');
    expect(pgCard.querySelector('input[aria-label="Password 新凭据"]')).toBeNull();
    expect(pgCard.textContent).not.toContain('TempBrokenSecret!');
    expect(pgCard.textContent).not.toContain('连接失败');
    expect(pgCard.querySelector('.MuiAccordionSummary-root [data-connection-state]')?.getAttribute('data-connection-state')).toBe('ok');
    expect((pgCard.querySelector('button[aria-label="恢复当前配置"]') as HTMLButtonElement).disabled).toBe(true);

    // MinIO draft MUST remain untouched!
    expect((minioCard.querySelector('input[aria-label="Endpoint"]') as HTMLInputElement).value).toBe('http://minio-new:9000');
    expect((minioCard.querySelector('button[aria-label="恢复当前配置"]') as HTMLButtonElement).disabled).toBe(false);
  });

  it('drops stale in-flight async draft probe responses after restore so expired feedback never reappears', async () => {
    let resolveInFlight!: (res: Response) => void;
    deferredDraftResolve = () => {};
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith('/models/admin/session')) {
        return jsonResponse({ configured: true, authenticated: true, actor: 'op', auth_mode: 'session' });
      }
      if (url.endsWith('/settings/infrastructure')) {
        return jsonResponse({
          mode: 'yaml', profile: 'preview', editable: true, revision: 'a'.repeat(64), configuration_state: 'applied',
          fields: [field('infrastructure.database.host', 'db'), field('infrastructure.database.port', 5432)],
        });
      }
      if (url.endsWith('/connections/database/draft') && init?.method === 'POST') {
        return new Promise<Response>((resolve) => { resolveInFlight = resolve; });
      }
      return jsonResponse({}, 404);
    }));

    await mount('infrastructure', 'PostgreSQL');
    const pgCard = await openCard('PostgreSQL');
    await type(pgCard.querySelector('input[aria-label="Endpoint"]') as HTMLInputElement, 'db-slow:6432');

    // Start slow draft probe
    await click(exactBtn(pgCard, '测试连接'));
    expect(pgCard.textContent).toContain('测试中…');

    // Restore card while probe is still in-flight!
    await click(pgCard.querySelector('button[aria-label="恢复当前配置"]') as HTMLElement);
    await flush();
    await click(dialogConfirmBtn());
    await flush();
    expect((pgCard.querySelector('input[aria-label="Endpoint"]') as HTMLInputElement).value).toBe('db:5432');

    // Now the old slow async probe resolves -> MUST NOT reappear!
    await act(async () => {
      resolveInFlight(jsonResponse({
        status: 'failed', mode: 'draft', draft: true, error: 'STALE_ERR', error_message: '过期失败不应出现', checked_at: '2026-12-10T09:00:00Z',
      }));
    });
    await flush();
    expect(pgCard.textContent).not.toContain('过期失败不应出现');
    expect(pgCard.textContent).not.toContain('STALE_ERR');
  });

  it('supports card-level restore on Processing, Worker, and Chunking without adding fake connection test buttons, and alerts on 409 revision conflict', async () => {
    for (const [section, inputLabel, origVal, nextVal] of [
      ['processing', '单文件大小上限（MB）', '100', '250'],
      ['worker', '队列轮询间隔（秒）', '5', '12'],
      ['chunking', 'max chars', '1600', '2400'],
    ] as const) {
      await mount(section, inputLabel);
      const card = container.querySelector('.MuiAccordion-root') as HTMLElement;
      expect(card.textContent).not.toContain('测试连接');
      const input = card.querySelector(`input[aria-label="${inputLabel}"]`) as HTMLInputElement;
      expect(input.value).toBe(origVal);
      const restoreBtn = card.querySelector('button[aria-label="恢复当前配置"]') as HTMLButtonElement;
      expect(restoreBtn.disabled).toBe(true);

      await type(input, nextVal);
      expect(restoreBtn.disabled).toBe(false);
      await click(restoreBtn);
      await flush();
      await click(dialogConfirmBtn());
      await flush();
      expect((card.querySelector(`input[aria-label="${inputLabel}"]`) as HTMLInputElement).value).toBe(origVal);
      expect((card.querySelector('button[aria-label="恢复当前配置"]') as HTMLButtonElement).disabled).toBe(true);
    }

    // Also verify restart_required warning & 409 revision conflict prompt
    infraConfigState = 'restart_required';
    draftReturn409 = true;
    await mount('infrastructure', 'PostgreSQL');
    const pgCard = await openCard('PostgreSQL');
    await type(pgCard.querySelector('input[aria-label="Endpoint"]') as HTMLInputElement, 'db-conflict:5432');
    await click(exactBtn(pgCard, '测试连接'));
    await flush();
    expect(container.textContent).toContain('检测到部署配置或凭据版本在编辑期间已发生变化');
    expect(container.textContent).toContain('重新加载最新配置');
  });

  it('rechecks history revision before replacing a non-connection draft', async () => {
    const version = { id: 'c'.repeat(32), revision: 'a'.repeat(64), created_at: '2026-12-10T08:00:00Z',
      kind: 'baseline', state: 'confirmed', restorable: true, current: false, changed_paths: [], credential_changed: false };
    let detailReads = 0;
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      calls.push({ url, method: init?.method ?? 'GET' });
      if (url.endsWith('/models/admin/session')) return jsonResponse({ configured: true, authenticated: true, actor: 'op' });
      if (url.endsWith('/settings/worker')) return jsonResponse({ mode: 'yaml', profile: 'fixture', editable: true,
        revision: 'a'.repeat(64), secret_revision: 'b'.repeat(64), configuration_state: 'applied',
        fields: [field('processing.worker.poll_seconds', 8)] });
      if (url.endsWith('/settings/history/worker/worker')) return jsonResponse({ items: [version] });
      if (url.includes(`/settings/history/worker/worker/${version.id}?`)) {
        if (++detailReads > 1) return jsonResponse({ detail: 'SETTINGS_REVISION_CHANGED' }, 409);
        return jsonResponse({ ...version, diff: [{ path: 'processing.worker.poll_seconds', current: 8,
          historical: 5, effective: 8, overridden: false }], changes: { 'processing.worker.poll_seconds': 5 },
        historical: { 'processing.worker.poll_seconds': 5 }, credentials: [], probes: {} });
      }
      return jsonResponse({}, 404);
    }));

    await mount('worker', '队列轮询间隔（秒）');
    const card = container.querySelector('.MuiAccordion-root') as HTMLElement;
    const input = card.querySelector('input[aria-label="队列轮询间隔（秒）"]') as HTMLInputElement;
    await type(input, '12');
    await click(card.querySelector('button[aria-label="历史配置"]') as HTMLElement);
    const dialog = () => document.body.querySelector('[role="dialog"]') as HTMLElement;
    for (let i = 0; i < 25 && !dialog()?.textContent?.includes('初始化基线'); i += 1) await flush();
    await click(Array.from(dialog().querySelectorAll<HTMLElement>('[role="button"]')).find((node) =>
      node.textContent?.includes('初始化基线'))!);
    for (let i = 0; i < 25 && exactBtn(dialog(), '恢复为候选配置').disabled; i += 1) await flush();
    await click(exactBtn(dialog(), '恢复为候选配置'));
    await click(exactBtn(dialog(), '确认覆盖并恢复'));
    for (let i = 0; i < 25 && !dialog().textContent?.includes('配置版本已变化'); i += 1) await flush();
    expect(dialog().textContent).toContain('配置版本已变化');
    expect(input.value).toBe('12');
    expect(detailReads).toBe(2);
    expect(calls.filter(({ method }) => method !== 'GET')).toEqual([]);
  });
});
import { LegacyEditorFixture, SettingsTestSession } from './settingsTestSession';
