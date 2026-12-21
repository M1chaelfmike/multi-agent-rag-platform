import { act } from 'react';
import { createRoot } from 'react-dom/client';
import { describe, expect, it, vi } from 'vitest';
import { ProbeFeedback, ServiceConfigCard, connectionState } from '../../src/features/settings/ServiceConfigCard';

(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

function mount(node: React.ReactNode) {
  const host = document.createElement('div');
  document.body.append(host);
  const root = createRoot(host);
  act(() => root.render(node));
  return { host, unmount: () => { act(() => root.unmount()); host.remove(); } };
}

describe('connection state', () => {
  it('never reports unknown as connected', () => {
    expect(connectionState(undefined)).toBe('unknown');
    expect(connectionState({ status: 'ok' })).toBe('ok');
    expect(connectionState({ status: 'error', error: 'x' })).toBe('failed');
  });
});

describe('ProbeFeedback', () => {
  it('renders structured details instead of raw JSON and closes via X', () => {
    const onClose = vi.fn();
    const view = mount(<ProbeFeedback title="PostgreSQL" probe={{ status: 'ok', details: { revision: '0014' } }} onClose={onClose} />);
    expect(view.host.textContent).toContain('连接成功');
    expect(view.host.textContent).toContain('revision');
    expect(view.host.textContent).not.toContain('{"revision"');
    act(() => (view.host.querySelector('[aria-label="关闭测试反馈"]') as HTMLElement).click());
    expect(onClose).toHaveBeenCalled();
    view.unmount();
  });

  it('shows failure with error message', () => {
    const view = mount(<ProbeFeedback title="MinIO" probe={{ status: 'error', error: 'refused' }} onClose={() => undefined} />);
    expect(view.host.textContent).toContain('连接失败');
    expect(view.host.textContent).toContain('refused');
    view.unmount();
  });
});

describe('ServiceConfigCard', () => {
  it('shows summary and iconified unknown status while collapsed by default', () => {
    const view = mount(<ServiceConfigCard title="PostgreSQL" purpose="用途" address="db:5432" state="unknown"
      basic={<span>basic-body</span>} />);
    expect(view.host.textContent).toContain('db:5432');
    expect(view.host.textContent).not.toContain('未测试');
    expect(view.host.textContent).not.toContain('连接成功');
    const icon = view.host.querySelector('[data-connection-state="unknown"]');
    expect(icon).not.toBeNull();
    expect(icon?.getAttribute('aria-label')).toContain('未测试');
    expect(view.host.querySelector('[aria-expanded="true"]')).toBeNull();
    view.unmount();
  });
});
