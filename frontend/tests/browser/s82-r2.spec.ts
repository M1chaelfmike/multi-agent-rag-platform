import { expect, test, type Page } from '@playwright/test';
import { build } from 'esbuild';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import type { AgentStep, RunView } from '../../src/features/workflow/view';

// Render the production workbench without a server, cookies, or backend requests.
let script: string;
test.beforeAll(async () => {
  const result = await build({
    stdin: { resolveDir: process.cwd(), loader: 'tsx', contents: `
      import {createRoot} from 'react-dom/client';
      import {CssBaseline, ThemeProvider} from '@mui/material';
      import {theme} from './src/theme';
      import {WorkflowWorkbench} from './src/features/workflow/WorkflowWorkbench';
      import {preview} from './tests/unit/workflow/fixtures';
      const root = createRoot(document.getElementById('app'));
      window.replay = run => root.render(<ThemeProvider theme={theme}><CssBaseline />
        <WorkflowWorkbench {...preview} history={[run]} historyId={run.id} run={run} running={false} />
      </ThemeProvider>);
    ` },
    jsx: 'automatic', bundle: true, write: false, define: { 'process.env.NODE_ENV': '"production"' },
  });
  script = result.outputFiles[0].text;
});

const sources = ['春季实验报告', '秋季实验报告'];
const findings = ['训练集共 8,000 条样本。', '训练集共 9,600 条样本。'];
const branch = (index: number): AgentStep => ({
  role: 'research', number: index + 1, status: 'completed', execution: 'exec-r' + (index + 1),
  meta: { task_id: 'r' + (index + 1), plan_version: 1, parent_id: 'o1', depends_on: ['o1'],
    documents: [sources[index]], refs: [], goal: '核对训练集样本量和来源' },
  report: { summary: findings[index], refs: [index + 1], gaps: [],
    tools: [{ name: 'SEARCH', input: { query: '训练集样本量' }, output: { refs: [index + 1] } }] },
});
const main = (no: number): AgentStep => ({
  role: 'orchestrator', number: no, status: 'completed', execution: 'exec-o' + no,
  meta: { task_id: 'o' + no, plan_version: no, parent_id: null, depends_on: no === 1 ? [] : ['r1', 'r2'],
    documents: sources, refs: [], goal: no === 1 ? '分头取证' : '汇总两期结果' },
  report: { action: no === 1 ? 'DELEGATE' : 'FINISH', plan: ['按报告分别核对样本量', '汇总引用'],
    summary: '', refs: [], gaps: [], tools: [], tasks: no === 1 ? [0, 1].map(i => ({
      role: 'research', ...branch(i).meta,
    })) : [] },
});
const history: RunView = {
  id: 'offline', started: '12-20 16:30', scheme: '合成历史', status: 'completed', source: 'RAG',
  graphVersion: 's8.2', question: '春、秋两季各使用了多少训练样本？请列出出处。',
  steps: {}, links: [], agentSteps: [main(1), branch(1), branch(0), main(2)],
  answer: '春季 8,000 条 [1]，秋季 9,600 条 [2]。',
  evidence: sources.map((document, index) => ({
    document, citation: index + 1, id: 'e' + (index + 1), excerpt: findings[index],
    kbNames: ['训练资料'], truncated: false, location: '实验设置 / 样本统计', trace: '来源版本 · 合成记录 V1',
    chunks: Array.from({ length: 7 }, (_, i) => {
      const text = i ? '此处按去重后的有效记录数统计。' : findings[index];
      return { id: 'chunk-' + (index + 1) + '-' + i, label: 'Chunk ' + i, pages: [i + 2], hit: !i,
        text: '说明：' + text + '（附表）', ranges: [{ start: 3, end: 3 + text.length }] };
    }),
  })),
};

async function shot(page: Page, label: string) {
  if (process.env.CDP_S82_CAPTURE !== '1') return;
  const { width, height } = page.viewportSize()!;
  await page.screenshot({ path: resolve('../docs/assets/s82/r2/ui', width + 'x' + height + '-' + label + '.png'),
    animations: 'disabled' });
}

async function replay(page: Page, run: RunView) {
  await page.evaluate(value => Reflect.get(window, 'replay')(JSON.parse(value)), JSON.stringify(run));
}

for (const [width, height] of [[1366, 768], [1920, 1080]]) {
  test('agent history, evidence and terminal states at ' + width + 'x' + height, async ({ page }) => {
    const problems: string[] = [];
    page.on('pageerror', error => problems.push(error.message));
    await page.route('**/*', route => { problems.push('unexpected request'); return route.abort(); });
    await page.setViewportSize({ width, height });
    await page.setContent('<!doctype html><html lang="zh-CN"><body><main id="app" style="padding:24px"></main></body></html>');
    await page.addStyleTag({ content: readFileSync('src/theme/studio.css', 'utf8') });
    await page.addScriptTag({ content: script });
    await replay(page, history);
    const button = (name: string) => page.getByRole('button', { name, exact: true });
    await expect(page.locator('g[data-from=o1]')).toHaveCount(2);
    await expect(page.locator('g[data-to=o2]')).toHaveCount(2);
    for (const index of [0, 1]) {
      const node = page.getByTestId('agent-node-r' + (index + 1));
      await node.click();
      const dialog = page.getByRole('dialog', { name: '节点详情' });
      await expect(dialog).toContainText(findings[index]);
      await expect(dialog).not.toContainText(findings[1 - index]);
      const tool = dialog.getByRole('button', { name: /SEARCH/ });
      await tool.click();
      const source = dialog.getByTitle('查看证据 [' + (index + 1) + ']');
      await source.click();
      const locate = button('定位原文');
      await expect(locate).toBeVisible();
      await locate.scrollIntoViewIfNeeded();
      const clickable = await locate.evaluate(b => {
        const r = b.getBoundingClientRect();
        return b.contains(document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2));
      });
      if (!clickable) await shot(page, 'covered');
      expect(clickable, 'the node modal covers the evidence drawer').toBe(true);
      await locate.click();
      await expect(page.locator('mark').first()).toHaveText(findings[index]);
      if (!index) await shot(page, 'highlight');
      const drawer = page.getByRole('dialog', { name: '证据详情' });
      const scroll = () => drawer.evaluate(el => el.scrollTop);
      await drawer.hover();
      await page.mouse.wheel(0, 2000);
      await expect.poll(scroll).toBeGreaterThan(0);
      await expect(drawer.getByText('来源版本 · 合成记录 V1')).toBeInViewport();
      if (index) await page.keyboard.press('Escape');
      else await button('关闭证据').click();
      await expect(source).toBeFocused();
      await expect(tool).toHaveAttribute('aria-expanded', 'true');
      await button('关闭').click();
      await expect(node).toBeFocused();
    }
    const ref = button('查看证据 [1]');
    await ref.click();
    await button('定位原文').click();
    await expect(page.locator('mark').first()).toHaveText(findings[0]);
    await page.keyboard.press('Escape');
    await expect(ref).toBeFocused();
    for (const [error, note] of [
      ['EXTERNAL_BUDGET_EXHAUSTED', '外部调用总额度已用尽'],
      ['AGENT_BUDGET_EXHAUSTED', '单次执行预算已用尽'],
      ['WORKFLOW_INVALID_OUTPUT', '模型输出不符合结构要求'],
      ['CHAT_JSON_OUTPUT_INVALID', '模型输出无法解析为 JSON'],
      ['INVALID_SPECIALIST_DECISION', '专业角色输出不符合结构要求'],
    ]) {
      await replay(page, { ...history, status: 'failed', error, answer: undefined, source: undefined,
        agentSteps: [main(1), branch(0), branch(1), { ...main(2), status: 'failed', error, report: undefined }] });
      await expect(page.getByRole('alert')).toContainText(note);
      await expect(page.getByRole('alert')).toContainText(error);
      await expect(page.getByText('证据不足')).toHaveCount(0);
    }
    await replay(page, { ...history, source: 'INSUFFICIENT_EVIDENCE', answer: undefined });
    await expect(page.getByRole('alert')).toHaveText('证据不足');
    expect(problems).toEqual([]);
  });
}
