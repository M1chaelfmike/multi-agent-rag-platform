import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { WorkflowPage } from '../../../src/features/workflow/WorkflowPage';
import { workflows, type Snapshot } from '../../../src/api/workflows';
import { ApiError } from '../../../src/api/client';
import { catalog, settings } from './fixtures';

const auth = { role: 'ADMIN', principal_id: 'one' };
vi.mock('../../../src/hooks/useAuth', () => ({ useAuth: () => auth }));
Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
let root: Root;
const snapshot: Snapshot = { graph_version: 's8.1-f', config: settings, scheme_name: null, row_version: null,
  bindings: {}, retrieval_revision: 1, allowed_modes: [], embedding_profiles: [], prompt_ids: catalog.prompt_ids };
const question = '比较这两份报告';
const first = { id: '1', title: '报告一', filename: 'same.pdf', description: '<script>拒绝</script>', keywords: ['甲'], kb_names: ['库一'] };
const second = { ...first, id: '2', title: '', description: '', kb_names: ['库二'] };
beforeEach(async () => {
  root = createRoot(document.body.appendChild(document.createElement('div')));
  auth.principal_id = 'one';
  vi.spyOn(workflows, 'capabilities').mockResolvedValue(catalog);
  vi.spyOn(workflows, 'schemes').mockResolvedValue([]);
  vi.spyOn(workflows, 'history').mockResolvedValue([]);
  vi.spyOn(workflows, 'validate').mockResolvedValue({ valid: true, errors: [], snapshot });
  vi.spyOn(workflows, 'enqueue').mockRejectedValue(new Error('模拟网络中断'));
  vi.spyOn(workflows, 'sources').mockImplementation(async ({ offset, q }) =>
    ({ items: [offset || q ? second : first], total: q ? 1 : 11 }));
  await act(async () => root.render(<WorkflowPage />));
  edit('textarea', question);
});
afterEach(() => {
  act(() => root.unmount());
  document.body.replaceChildren();
  vi.restoreAllMocks();
});
function edit(selector: string, value: string) {
  const field = document.querySelector(selector)!;
  act(() => {
    Object.getOwnPropertyDescriptor(Object.getPrototypeOf(field), 'value')!.set!.call(field, value);
    field.dispatchEvent(new Event('input', { bubbles: true }));
  });
}
function button(text: string) {
  const element = [...document.querySelectorAll('button')].find(e => e.textContent === text);
  if (!element) throw Error('Missing ' + text);
  return element;
}
const click = async (el: HTMLElement) => { await act(async () => el.click()); };
async function choose(option: string) {
  const combo = [...document.querySelectorAll('[role=combobox]')].find(e => e.textContent === '自动选择')!;
  act(() => { combo.dispatchEvent(new MouseEvent('mousedown', { bubbles: true })); });
  await click([...document.querySelectorAll<HTMLElement>('[role=option]')].find(e => e.textContent === option)!);
}
const checks = () => document.querySelectorAll<HTMLInputElement>('[role=dialog] input[type=checkbox]');
it('shares only IDs across modes and pages, searches remotely, and resets to the legacy request', async () => {
  expect(workflows.sources).not.toHaveBeenCalled();
  await choose('指定文档');
  expect(button('运行').disabled).toBe(true);
  expect(document.body.textContent).toContain(first.description);
  expect(document.querySelector('script')).toBeNull();
  await click(checks()[1]);
  await click(button('2'));
  expect(workflows.sources).toHaveBeenLastCalledWith({ kind: 'only_documents', offset: 10, limit: 10, q: '' }, expect.anything());
  expect(document.body.textContent).toContain('库二');
  await click(checks()[1]);
  edit('[role=dialog] input[type=text]', 'test');
  await click(button('搜索'));
  expect(workflows.sources).toHaveBeenLastCalledWith({ kind: 'only_documents', offset: 0, limit: 10, q: 'test' }, expect.anything());
  await click(checks()[0]);
  expect(checks()).toHaveLength(3);
  expect(checks()[1].checked && checks()[2].checked).toBe(true);
  await click(button('完成'));
  await click(button('多智能体分析'));
  await click(button('运行'));
  const args = { overrides: { ...settings, mode: 'agents' }, source_scope: { kind: 'only_documents', ids: ['1', '2'] } };
  expect(workflows.validate).toHaveBeenCalledWith(args);
  expect(workflows.enqueue).toHaveBeenCalledWith({ ...args, question }, expect.any(String));
  await click(button('恢复自动'));
  await click(button('运行'));
  expect(workflows.enqueue).toHaveBeenLastCalledWith({ overrides: args.overrides, question }, expect.any(String));
  const calls = vi.mocked(workflows.enqueue).mock.calls;
  expect(calls[1][1]).not.toBe(calls[0][1]);
});
it('clears prior results when a later page denies access', async () => {
  await choose('指定文档');
  await click(checks()[1]);
  vi.mocked(workflows.sources).mockRejectedValueOnce(new ApiError(403, null));
  await click(button('2'));
  expect(document.body.textContent).toContain('会话或访问权限已变化');
  expect(document.body.textContent).not.toContain('报告一');
});
it('keeps an unavailable selection visible, blocks submission and clears it on principal change', async () => {
  await choose('指定知识库');
  await click(checks()[1]);
  await click(button('完成'));
  vi.mocked(workflows.validate).mockResolvedValue({ valid: false, errors: [
    { field: 'source_scope', code: 'SOURCE_SCOPE_UNAVAILABLE' }], snapshot });
  await click(button('运行'));
  expect(workflows.validate).toHaveBeenCalledWith(expect.objectContaining({ source_scope: { kind: 'only_kb', ids: ['1'] } }));
  expect(workflows.enqueue).not.toHaveBeenCalled();
  expect(document.body.textContent).toContain('所选资料已失效');
  expect(document.body.textContent).toContain('报告一');
  auth.principal_id = 'two';
  await act(async () => root.render(<WorkflowPage />));
  expect(document.body.textContent).toContain('自动选择');
  expect(document.body.textContent).not.toContain('报告一');
});
