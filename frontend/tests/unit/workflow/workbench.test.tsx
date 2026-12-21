import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { WorkflowWorkbench, type RunView, type WorkbenchProps } from '../../../src/features/workflow';
import { bypass, cancelled, failure, fallback, preview, rag, retry, system } from './fixtures';

Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
let root: Root;
beforeEach(() => {
  root = createRoot(document.body.appendChild(document.createElement('div')));
});
afterEach(() => {
  act(() => root.unmount());
  document.body.replaceChildren();
});
function render(run: RunView | undefined, props: Partial<WorkbenchProps> = {}) {
  act(() => root.render(<WorkflowWorkbench {...preview} running={false} run={run} {...props} />));
}
function find(selector: string, text: string) {
  const item = [...document.querySelectorAll<HTMLElement>(selector)].find(el => el.textContent?.includes(text));
  if (!item) throw Error('Missing ' + selector + ' ' + text);
  return item;
}
function click(text: string) {
  act(() => find('button', text).click());
}
function choose(label: string, option: string) {
  act(() => find('[role=combobox]', label).dispatchEvent(new MouseEvent('mousedown', { bubbles: true })));
  act(() => find('[role=option]', option).click());
}
function edit(selector: string, value: string) {
  const field = document.querySelector(selector)!;
  act(() => {
    Object.getOwnPropertyDescriptor(Object.getPrototypeOf(field), 'value')!.set!.call(field, value);
    field.dispatchEvent(new Event('input', { bubbles: true }));
  });
}
it('projects six business nodes while retaining original executions and the old graph', () => {
  const catalog = { ...preview.catalog, graph_version: 's8.1-f' as const };
  render({ ...rag, graphVersion: 's8.1-f', steps: { ...rag.steps, rerank: [{ status: 'disabled' }] } }, { catalog });
  expect(find('button', '04 重排与上下文').textContent).toContain('已完成');
  expect(find('button', '04 重排与上下文').textContent).toContain('跳过重排');
  expect(document.body.textContent).not.toContain('07 答案生成');
  click('05 答案生成');
  expect(find('[role=dialog]', '子步骤').textContent).toContain('P04 生成与 P06 修正');
  click('下一节点');
  expect(find('[role=dialog]', '答案校验').textContent).toContain('06 答案校验');
  render({ ...rag, id: 'old', graphVersion: 's8.1' }, { catalog });
  expect(find('button', '07 答案生成')).toBeTruthy();
});
it('shows assessment termination without a generated answer', () => {
  render({ ...rag, graphVersion: 's8.1-f', source: 'INSUFFICIENT_EVIDENCE', answer: undefined,
    steps: { ...rag.steps, generation: [{ status: 'skipped' }], insufficient: [{ status: 'completed' }] } });
  expect(find('button', '05 答案生成').textContent).toContain('证据不足 · 未生成');
  expect(document.body.textContent).not.toContain('正式回答');
});
it('RAG exposes authorized citations, trace and token counts', () => {
  const onLocate = vi.fn();
  render(rag, { onLocate });
  expect(document.body.textContent).toContain('正式回答');
  expect(document.body.textContent).toContain('1480 Token');
  click('[1]');
  expect(document.body.textContent).toContain('ChunkBuild B');
  click('定位原文');
  expect(onLocate).toHaveBeenCalledWith('rag', 'e1');
});
it('retrieval detail opens a candidate with missing rerank scores', () => {
  render(rag);
  click('03 检索与融合');
  const detail = find('[role=dialog]', '脱敏 JSON');
  expect(detail.textContent).toContain('重排 #— / —');
  expect(detail.textContent).toContain('{"count":1}');
  click('查看证据');
  expect(document.body.textContent).toContain('第 4 页');
});
it('system query skips RAG and history never triggers execution', () => {
  const onRun = vi.fn();
  const onHistory = vi.fn();
  render(rag, { onHistory, onRun });
  choose('当前工作台', system.question);
  expect(onHistory).toHaveBeenCalledWith(system.id);
  render(system, { historyId: system.id, onRun });
  expect(find('button', '只读系统查询').textContent).toContain('已完成');
  expect(find('button', '03 检索').textContent).toContain('已跳过');
  expect(document.body.textContent).toContain('SYSTEM');
  expect(document.querySelector('textarea')).toBeNull();
  expect(onRun).not.toHaveBeenCalled();
});
it('labels fallback and distinguishes unavailable checks', () => {
  render(fallback);
  expect(document.body.textContent).toContain('回答来自模型知识');
  expect(document.body.textContent).toContain('证据检查 N/A');
  expect(find('button', '06 检索').textContent).toContain('已降级');
});
it('distinguishes disabled and skipped branches', () => {
  render(bypass);
  expect(find('button', '04 重排序').textContent).toContain('已禁用');
  expect(find('button', '直接回答').textContent).toContain('已跳过');
});
it('model failure is distinct from fallback', () => {
  render(failure);
  expect(document.body.textContent).toContain('模型调用失败');
  expect(document.body.textContent).not.toContain('正式回答');
  expect(document.body.textContent).not.toContain('LLM_FALLBACK');
});
it('streams corrections into an open detail and preserves previous rounds', () => {
  render(retry, { running: true });
  expect(document.body.textContent).toContain('样本数与证据不一致');
  expect(document.body.textContent).not.toContain('正式回答');
  click('07 答案生成');
  const detail = find('[role=dialog]', '核对样本数');
  render({ ...retry, draft: '修正草稿', steps: { ...retry.steps,
    generation: [retry.steps.generation![0], { status: 'running', output: '更新的输出' }] } }, { running: true });
  expect(detail.textContent).toContain('更新的输出');
  expect(document.body.textContent).toContain('修正草稿');
  choose('第 2 轮', '第 1 轮');
  expect(detail.textContent).toContain('共 800 条');
  click('下一节点');
  expect(detail.textContent).toContain('样本数与证据不一致');
});
it('uses controlled run and stop actions and reflects confirmed cancellation', () => {
  const onRun = vi.fn();
  const onStop = vi.fn();
  render(undefined, { onRun });
  click('运行');
  expect(onRun).toHaveBeenCalledWith(preview.question, preview.draft);
  render(retry, { running: true, onStop });
  click('停止');
  expect(onStop).toHaveBeenCalledOnce();
  render(cancelled);
  expect(find('button', '03 检索').textContent).toContain('已取消');
});
it('saves only the current scheme configuration without copying or deleting', () => {
  const onSave = vi.fn();
  render(rag, { onSave });
  expect(document.body.textContent).not.toMatch(/新建|另存为|删除|方案名称|全局方案/);
  click('保存');
  expect(onSave).toHaveBeenCalledWith(preview.draft);
  expect(onSave).toHaveBeenCalledOnce();
});
it('guards template variables and restores defaults without mutating saved settings', () => {
  const onChange = vi.fn();
  render(undefined, { onChange });
  click('工作流设置');
  edit('[role=dialog] textarea', '{{secret}}');
  expect(find('button', '应用设置').hasAttribute('disabled')).toBe(true);
  click('恢复默认 Prompt');
  expect((document.querySelector('[role=dialog] textarea') as HTMLTextAreaElement).value).toBe('处理 {{query}}');
  click('应用设置');
  expect(onChange.mock.calls[0][0].settings.nodes.intent.prompt).toBeNull();
  expect(preview.draft.settings.nodes.intent!.prompt).toBe('分析 {{query}}');
});
it('opens a node before any execution without inventing results', () => {
  render(undefined);
  click('01 意图识别');
  expect(find('[role=dialog]', '暂无执行记录').textContent).toContain('意图识别');
});
it('keeps a run hidden while a different history entry is loading', () => {
  render(rag, { historyId: system.id });
  expect(document.body.textContent).toContain('等待历史记录');
  expect(document.body.textContent).not.toContain(rag.answer!);
});
it('keeps rejected drafts separate from accepted answers and reports insufficient evidence', () => {
  render({ ...retry, status: 'failed', verification: '校验未通过' });
  expect(document.body.textContent).toContain('校验未通过');
  expect(document.body.textContent).not.toContain('正式回答');
  render({ ...fallback, source: 'INSUFFICIENT_EVIDENCE', answer: undefined });
  expect(find('[role=alert]', '证据不足')).toBeTruthy();
  expect(document.body.textContent).not.toContain('回答来自模型知识');
});
it('renders bilingual Markdown, GFM tables and code while linking only unambiguous evidence', () => {
  render({ ...rag, answer: [
    '## 实验 Results', '- **训练集** 和 *test* 见 [1] [99] [01]', '',
    '|样本|来源|', '|---|---|', '|8000|[1]|', '', '`[1]`', '', '```js', 'const x = [1]', '```',
  ].join('\n') });
  expect(find('h2', '实验 Results')).toBeTruthy();
  expect(find('li strong', '训练集')).toBeTruthy();
  expect(find('em', 'test')).toBeTruthy();
  expect(find('.table-wrap td button', '[1]')).toBeTruthy();
  expect(find('pre code', 'const x = [1]')).toBeTruthy();
  expect(document.querySelectorAll('.md-preview button')).toHaveLength(2);
  render({ ...rag, evidence: [...rag.evidence, { ...rag.evidence[0], id: 'duplicate' }] });
  expect(document.querySelector('.md-preview button')).toBeNull();
});
it('strips unsafe markup and ignores numbers in linked text', () => {
  render({ ...rag, answer: '<script>alert(1)</script>\n\n<img src="x" onerror="alert(1)"><a href="javascript:x">[1]</a>\n<button data-evidence="bad">fake</button>' });
  expect(document.querySelector('.md-preview :is(script,img,[href],[onerror],button)')).toBeNull();
});
it('keeps an unfinished stream readable and preserves code scroll across updates', () => {
  const stream = (draft: string) => render({ ...retry, draft }, { running: true });
  stream('**尚未闭合 [');
  expect(find('.md-preview', '尚未闭合')).toBeTruthy();
  stream('**完成** [1]\n\n```py\nx = [1]');
  const citation = find('.md-preview button', '[1]');
  citation.focus();
  find('pre', 'x = [1]').scrollLeft = 36;
  stream('**完成** [1]\n\n```py\nx = [1, 2]\n```');
  expect(find('pre', 'x = [1, 2]').scrollLeft).toBe(36);
  expect(document.activeElement).toBe(find('.md-preview button', '[1]'));
  expect(document.querySelectorAll('.md-preview button')).toHaveLength(1);
});
