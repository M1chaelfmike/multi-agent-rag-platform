import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { MemoryRouter } from 'react-router-dom';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { SystemSettings } from '../../src/features/settings/SystemSettings';
import {
  buildTaskScopeTooltip,
  buildWorkerTooltipLines,
  formatRelativeHeartbeat,
  type WorkerRuntimeStatusData,
} from '../../src/features/settings/WorkerRuntimeOverview';

(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const jsonResponse = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });
const flush = () => act(async () => { await new Promise((resolve) => setTimeout(resolve, 25)); });
const field = (path: string, effective: string | number | boolean | string[], source = 'yaml', yaml_source = 'yaml') =>
  ({ path, effective, yaml: effective, source, yaml_source });

function makeStatus(overrides: Partial<WorkerRuntimeStatusData['worker']> = {}, taskOverrides: Partial<WorkerRuntimeStatusData['tasks']> = {}): WorkerRuntimeStatusData {
  return {
    checked_at: '2026-12-10T11:00:00Z',
    worker: {
      status: 'healthy',
      reason: 'active_heartbeat',
      basis: 'worker_instance_heartbeat',
      basis_label: 'Worker 实例级心跳（独立于任务租约心跳，空闲时亦持续上报）',
      last_heartbeat_at: '2026-12-10T10:59:52Z',
      heartbeat_ttl_seconds: 45,
      instance_count: 1,
      instances: [{
        worker_id: 'cdp-worker-alpha1', role: 'active', activity: 'idle',
        heartbeat_at: '2026-12-10T10:59:52Z', fresh: true, config_matched: true,
      }],
      config_consistency: 'matched',
      api_shared_digest: 'a'.repeat(64),
      worker_shared_digest: 'a'.repeat(64),
      ...overrides,
    },
    tasks: {
      available: true,
      scope: 'processing_runs (p3-live-unpinned-v1 / p3-live-recaption-v1)',
      scope_label: 'Durable Worker 文档处理任务（PDF 解析与图片重解读）',
      failed_scope_note: '累计终态失败数',
      waiting_claim: 2,
      running: 1,
      waiting_retry: 3,
      failed: 4,
      expired_lease: 0,
      secondary_queues: {
        vector_index_jobs: { queued: 1, running: 0, failed: 0 },
        embedding_rebuilds: { queued: 0, running: 0, failed: 0 },
      },
      ...taskOverrides,
    },
  };
}

describe('V4.1 F3 + F3.1: concise WorkerRuntimeOverview, task labels, Worker 配置 card, and draft isolation', () => {
  let container: HTMLElement;
  let root: Root;
  let calls: { url: string; method: string }[];
  let statusPayload: WorkerRuntimeStatusData;

  beforeEach(() => {
    container = document.createElement('div');
    document.body.append(container);
    root = createRoot(container);
    calls = [];
    statusPayload = makeStatus();

    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = init?.method ?? 'GET';
      calls.push({ url, method });
      if (url.endsWith('/models/admin/session')) {
        return jsonResponse({ configured: true, authenticated: true, actor: 'op', auth_mode: 'session' });
      }
      if (url.endsWith('/settings/worker-status')) {
        return jsonResponse(statusPayload);
      }
      if (url.endsWith('/settings/worker')) {
        return jsonResponse({
          mode: 'yaml', profile: 'preview', editable: true, revision: 'a'.repeat(64),
          configuration_state: 'applied', worker_config: { state: 'matched' },
          fields: [
            field('processing.worker.poll_seconds', 5),
            field('processing.worker.lease_seconds', 90),
            field('processing.worker.heartbeat_interval_seconds', 30),
          ],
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

  async function mountWorker(legacy = false) {
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    await act(async () => {
      root.render(
        <QueryClientProvider client={client}>
          <MemoryRouter><SettingsTestSession>
            <SystemSettings section="worker" />
            {legacy && <LegacyEditorFixture section="worker" />}
          </SettingsTestSession></MemoryRouter>
        </QueryClientProvider>,
      );
    });
    await vi.waitFor(async () => {
      await flush();
      expect(container.querySelector('[data-testid="worker-status-summary"]')?.textContent).toContain('最近心跳');
      if (legacy) expect(container.textContent).toContain('队列轮询间隔（秒）');
    });
  }

  const click = (el: HTMLElement) => act(async () => { el.click(); });
  async function type(el: HTMLInputElement, value: string) {
    await act(async () => {
      Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(el, value);
      el.dispatchEvent(new Event('input', { bubbles: true }));
    });
  }

  it('computes real relative heartbeat times from actual timestamps', () => {
    expect(formatRelativeHeartbeat('2026-12-10T10:59:52Z', '2026-12-10T11:00:00Z')).toBe('8 秒前');
    expect(formatRelativeHeartbeat('2026-12-10T10:57:00Z', '2026-12-10T11:00:00Z')).toBe('3 分钟前');
    expect(formatRelativeHeartbeat('2026-12-10T09:00:00Z', '2026-12-10T11:00:00Z')).toBe('2 小时前');
    expect(formatRelativeHeartbeat(null, '2026-12-10T11:00:00Z')).toBe('尚无记录');
  });

  it('renders concise healthy Worker summary, user-friendly task labels, Worker 配置 card, detailed Tooltip, and zero auto probes', async () => {
    await mountWorker();
    const overview = container.querySelector('[data-testid="worker-runtime-overview"]') as HTMLElement;
    expect(overview).not.toBeNull();
    expect(overview.querySelector('[data-worker-status="healthy"]')?.getAttribute('data-worker-icon')).toBe('checkCircle');

    // Concise summary: 运行正常 · 1 个实例 · 最近心跳 8 秒前 (NO permanent full timestamp or 更新于)
    const summary = overview.querySelector('[data-testid="worker-status-summary"]')?.textContent ?? '';
    expect(summary).toBe('运行正常 · 1 个实例 · 最近心跳 8 秒前');
    expect(overview.textContent).not.toContain('更新于');
    expect(overview.textContent).not.toContain('配置已同步');
    expect(overview.textContent).not.toContain('Durable Worker 文档处理任务');

    // User-friendly task section & labels
    expect(overview.textContent).toContain('文档处理任务');
    expect(overview.querySelector('[data-worker-stat="waiting_claim"]')?.textContent).toBe('待处理2');
    expect(overview.querySelector('[data-worker-stat="running"]')?.textContent).toBe('处理中1');
    expect(overview.querySelector('[data-worker-stat="waiting_retry"]')?.textContent).toBe('等待重试3');
    expect(overview.querySelector('[data-worker-stat="failed"]')?.textContent).toBe('最终失败4');
    expect(overview.querySelector('a[href="/tasks"]')).not.toBeNull();

    expect(container.textContent).toContain('执行参数与实例信息（只读）');
    expect(container.textContent).toContain('任务租约由部署设置');
    expect(container.querySelector('input')).toBeNull();
    expect(calls.some(c => c.url.endsWith('/settings/worker'))).toBe(false);

    // Zero POST connection tests or model probes
    expect(calls.filter((c) => c.method === 'POST')).toEqual([]);

    // Technical details preserved cleanly inside Tooltips
    const tip = buildWorkerTooltipLines(statusPayload).join('\n');
    expect(tip).toContain('Worker 实例级心跳');
    expect(tip).toContain('完整心跳时间：');
    expect(tip).toContain('状态更新时间：');
    expect(tip).toContain('心跳有效期：45 秒');
    expect(tip).toContain('cdp-worker-alpha1（active / idle）');
    expect(tip).toContain('配置一致性：与 API 配置一致');

    const taskTip = buildTaskScopeTooltip(statusPayload.tasks);
    expect(taskTip).toContain('Durable Worker 文档处理任务');
    expect(taskTip).toContain('向量索引队列');
  });

  it('renders abnormal red icon, expired-lease warning badge, and config mismatch alert when abnormal + mismatched', async () => {
    statusPayload = makeStatus(
      { status: 'abnormal', reason: 'heartbeat_expired', instance_count: 0, config_consistency: 'mismatch' },
      { running: 0, expired_lease: 2 },
    );
    await mountWorker();
    const overview = container.querySelector('[data-testid="worker-runtime-overview"]') as HTMLElement;
    expect(overview.querySelector('[data-worker-status="abnormal"]')?.getAttribute('data-worker-icon')).toBe('errorCircle');
    expect(overview.querySelector('[data-testid="worker-status-summary"]')?.textContent).toContain('运行异常 · 0 个实例');
    expect(overview.textContent).toContain('Worker 心跳已过期');
    expect(overview.textContent).toContain('API 与 Worker 运行配置不一致');
    expect(overview.textContent).toContain('租约过期未回收 2');
    expect(overview.querySelector('[data-worker-stat="running"]')?.textContent).toBe('处理中0');
  });

  it('renders unknown orange icon without fabricating instance count when status is unavailable', async () => {
    statusPayload = makeStatus(
      { status: 'unknown', reason: 'no_heartbeat_record', instance_count: null, last_heartbeat_at: null, instances: [], config_consistency: 'unknown' },
    );
    await mountWorker();
    const overview = container.querySelector('[data-testid="worker-runtime-overview"]') as HTMLElement;
    expect(overview.querySelector('[data-worker-status="unknown"]')?.getAttribute('data-worker-icon')).toBe('helpCircle');
    expect(overview.querySelector('[data-testid="worker-status-summary"]')?.textContent).toBe('状态未知 · 实例数未知 · 最近心跳 尚无记录');
  });

  it('refreshes Worker status independently without wiping unsaved Worker parameter drafts or breaking F2 restore', async () => {
    await mountWorker(true);
    expect(container.textContent).toContain('Worker 配置');
    expect(container.textContent).toContain('任务租约、心跳、轮询与重试策略');
    const pollInput = container.querySelector('input[aria-label="队列轮询间隔（秒）"]') as HTMLInputElement;
    expect(pollInput.value).toBe('5');
    await type(pollInput, '15');
    expect(pollInput.value).toBe('15');

    statusPayload = makeStatus({}, { waiting_claim: 9 });
    const refreshBtn = container.querySelector('button[aria-label="刷新 Worker 状态"]') as HTMLButtonElement;
    await click(refreshBtn);
    await flush();

    expect(container.querySelector('[data-worker-stat="waiting_claim"]')?.textContent).toBe('待处理9');
    expect((container.querySelector('input[aria-label="队列轮询间隔（秒）"]') as HTMLInputElement).value).toBe('15');

    const restoreBtn = container.querySelector('button[aria-label="恢复当前配置"]') as HTMLButtonElement;
    expect(restoreBtn.disabled).toBe(false);
    await click(restoreBtn);
    await flush();
    const confirmBtn = Array.from(document.body.querySelectorAll('[role="dialog"] button')).find((b) => b.textContent?.trim() === '确认恢复') as HTMLButtonElement;
    await click(confirmBtn);
    await flush();
    expect((container.querySelector('input[aria-label="队列轮询间隔（秒）"]') as HTMLInputElement).value).toBe('5');
  });
});
import { LegacyEditorFixture, SettingsTestSession } from './settingsTestSession';
