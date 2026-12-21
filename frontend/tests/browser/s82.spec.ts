import { expect, test, type Page } from '@playwright/test';
import { resolve } from 'node:path';

const address = 'https://127.0.0.1:38283';
test.skip(process.env.CDP_TEST_URL !== address, 'Requires the isolated S8.2 PG17 and HTTPS fixture');
const fixturePin = process.env.CDP_S82_TLS_PIN;
test.use({ locale: 'zh-CN', viewport: { width: 1600, height: 1120 },
  launchOptions: {
    executablePath: process.env.CDP_CHROMIUM_PATH,
    args: fixturePin ? ['--ignore-certificate-errors-spki-list=' + fixturePin] : [],
  },
});

const compare = '比较我能访问的最近两份经营月报的营业收入，计算环比并逐条注明出处';
const supplement = '核对最近两份经营月报的营业收入，若上期数据不完整请补查，再计算环比并给出出处';
const node = (page: Page, id: string) => page.getByTestId('agent-node-' + id);
const button = (page: Page, name: string) => page.getByRole('button', { name, exact: true });

async function shot(page: Page, name: string) {
  await page.screenshot({
    path: resolve(process.env.CDP_S82_SCREENSHOTS ?? '../docs/assets/s82', name + '.png'), animations: 'disabled', fullPage: true,
  });
}

async function submit(page: Page, question: string) {
  await page.getByLabel('输入问题').fill(question);
  const response = page.waitForResponse(res => res.url().endsWith('/workflows/runs') && res.request().method() === 'POST');
  await button(page, '运行').click();
  const receipt = await response;
  expect(receipt.status()).toBe(202);
  return await receipt.json() as { run_id: string; graph_version: string };
}

test('authenticated plan, reverse completion, tool inputs, references, history and cancellation', async ({ page }) => {
  test.setTimeout(180000);
  const problems: string[] = [];
  let creations = 0;
  page.on('pageerror', err => problems.push(err.message));
  page.on('request', req => {
    if (req.url().endsWith('/workflows/runs') && req.method() === 'POST') creations++;
  });
  page.on('response', res => {
    if (res.url().includes('/api/v1/workflows/') && res.status() >= 400) {
      problems.push(new URL(res.url()).pathname + ' ' + res.status());
    }
  });
  await page.goto(address + '/fixture');
  await button(page, '多智能体分析').click();
  await button(page, 'Agent 设置').click();
  const dialog = page.getByRole('dialog');
  await dialog.getByRole('combobox', { name: '配置角色' }).click();
  await expect(page.getByRole('option')).toHaveCount(3);
  await page.getByRole('option', { name: /Analysis/ }).click();
  await dialog.getByLabel('最大输出 Token').fill('768');
  await shot(page, '01-settings');
  await button(page, '应用设置').click();
  await expect(dialog).toBeHidden();
  await page.setViewportSize({ width: 1600, height: 824 });
  const first = await submit(page, compare);
  expect(first.graph_version).toBe('s8.2');
  await expect(node(page, 'r1')).toHaveAttribute('data-status', 'running', { timeout: 25000 });
  await expect(node(page, 'r2')).toHaveAttribute('data-status', 'running');
  await expect(page.getByTestId('agent-plan')).toContainText('按报告期选取授权月报');
  await expect(page.getByTestId('agent-plan')).not.toContainText('按创建时间选取授权月报');
  await shot(page, '02-parallel');
  await expect(node(page, 'r2')).toHaveAttribute('data-status', 'completed', { timeout: 25000 });
  await expect(node(page, 'o4')).toHaveAttribute('data-status', 'completed', { timeout: 45000 });
  await expect(button(page, '查看证据 [1]').first()).toBeVisible({ timeout: 20000 });
  await expect(page.getByText(/按文件名中的报告期倒序选取最近两份授权月报，期间以正文为准/).first()).toBeVisible();
  await expect(page.getByText(/环比增长 20%/).first()).toBeVisible();
  await expect(button(page, '运行')).toBeEnabled();
  await page.setViewportSize({ width: 1600, height: 1240 });
  await shot(page, '03-comparison');
  await page.setViewportSize({ width: 1600, height: 1650 });
  for (const [id, name, value, file] of [
    ['r1', 'SEARCH', '营业收入', '04-research'], ['a1', 'CALCULATE', 'change_rate', '05-analysis'],
  ]) {
    await node(page, id).click();
    await expect(dialog).toContainText('节点详情');
    await expect(dialog).toContainText('模型与用量');
    const tool = dialog.getByRole('button', { name: new RegExp(name) });
    await expect(tool).toHaveAttribute('aria-expanded', 'false');
    await tool.click();
    await expect(dialog).toContainText(value);
    await expect(dialog).toContainText('工具返回');
    if (name === 'CALCULATE') await expect(dialog).toContainText('"result": "20"');
    await dialog.getByText('工具返回').scrollIntoViewIfNeeded();
    await shot(page, file);
    await dialog.getByRole('button', { name: '关闭', exact: true }).click();
    await expect(dialog).toBeHidden();
  }
  await page.setViewportSize({ width: 1600, height: 1210 });
  await button(page, '查看证据 [1]').first().click();
  await expect(page.getByText('证据详情 [1]')).toBeVisible();
  await expect(page.getByText(/2026年10月 营业收入 100 万元/).first()).toBeVisible();
  await button(page, '定位原文').click();
  await expect(page.getByText(/同版本原文 · 高亮实际纳入的部分/)).toBeVisible();
  await expect(page.locator('mark').filter({ hasText: '2026年10月 营业收入 100 万元' })).toBeVisible();
  await shot(page, '06-evidence');
  await button(page, '关闭证据').click();

  // Break only the first stream request. Recovery must load the real persisted snapshot and cursor.
  let streams = 0;
  await page.route(/\/runs\/[^/]+\/events(?:\?|$)/, async route => {
    streams++;
    if (streams === 1) await route.abort('connectionreset');
    else await route.continue();
  });
  const second = await submit(page, supplement);
  await expect(node(page, 'r3')).toHaveAttribute('data-status', 'completed', { timeout: 50000 });
  await expect(page.getByTestId('agent-plan')).toContainText('首次检索未找到上期收入');
  await expect(node(page, 'o5')).toHaveAttribute('data-status', 'completed', { timeout: 30000 });
  await expect(button(page, '运行')).toBeEnabled();
  expect(streams).toBeGreaterThanOrEqual(2);
  await page.reload();
  await page.getByRole('combobox', { name: /执行记录/ }).click();
  await page.getByTestId('history-' + second.run_id).click();
  await expect(node(page, 'o5')).toHaveAttribute('data-status', 'completed', { timeout: 20000 });
  await expect(page.getByTestId('agent-plan')).toContainText('调整原因');
  await expect(node(page, 'r2')).toHaveAttribute('data-status', 'completed');
  await expect(page.getByText(/按文件名中的报告期倒序选取最近两份授权月报，期间以正文为准/).first()).toBeVisible();
  await expect(page.getByText(/环比增长 20%/).first()).toBeVisible();
  expect(creations).toBe(2);
  await page.setViewportSize({ width: 1600, height: 1300 });
  await shot(page, '07-replan-history');
  await node(page, 'r2').click();
  await expect(dialog).toContainText('缺少上期营业收入');
  await dialog.getByRole('button', { name: '关闭', exact: true }).click();
  await page.reload();
  await button(page, '多智能体分析').click();
  await submit(page, compare);
  await expect(node(page, 'r2')).toHaveAttribute('data-status', 'running', { timeout: 25000 });
  await button(page, '停止').click();
  await expect(page.getByText('本次执行提前结束，未交付回答。')).toBeVisible({ timeout: 20000 });
  await expect(node(page, 'r1')).toHaveAttribute('data-status', 'cancelled');
  await expect(node(page, 'r2')).toHaveAttribute('data-status', 'cancelled');
  await expect(node(page, 'a1')).toHaveCount(0);
  await page.setViewportSize({ width: 1600, height: 854 });
  await shot(page, '08-cancelled');
  await button(page, '知识问答').click();
  const fixed = await submit(page, '最近一份经营月报中的营业收入是多少？');
  expect(fixed.graph_version).toBe('s8.1-f');
  await expect(button(page, '查看证据 [1]').first()).toBeVisible({ timeout: 45000 });
  await expect(page.getByTestId('agent-graph')).toHaveCount(0);
  expect(problems).toEqual([]);
  expect(creations).toBe(4);
});

test('both workbench modes render the complete authorized inventory from PG17', async ({ page }) => {
  await page.goto(address + '/fixture');
  for (const [mode, graph] of [['知识问答', 's8.1-f'], ['多智能体分析', 's8.2']]) {
    await button(page, mode).click();
    const receipt = await submit(page, '当前有什么知识库 ，每个知识库有多少文档？');
    expect(receipt.graph_version).toBe(graph);
    const expected = process.env.CDP_S82_INVENTORY === '1'
      ? '当前可访问 1 个知识库。MMLongBench-Doc 有 35 份文档。'
      : '当前可访问 1 个知识库。经营资料（合成） 有 2 份文档。';
    await expect(page.getByText(expected, { exact: true }))
      .toBeVisible({ timeout: 20000 });
    await expect(page.getByTestId('agent-node-r1')).toHaveCount(0);
    await expect(button(page, '运行')).toBeEnabled();
    await shot(page, 'inventory-' + graph);
  }
});
