import { expect, test, type Page } from '@playwright/test';
import { build } from 'esbuild';
import { readFileSync } from 'node:fs';
import { catalog, settings } from '../unit/workflow/fixtures';

// No dev server or authenticated browser context. Exercise the real menu and lazy route.
let script: string;
test.beforeAll(async () => {
  const bundle = await build({ stdin: { resolveDir: process.cwd(), loader: 'tsx', contents: `
    import {createRoot} from 'react-dom/client';
    import {createMemoryRouter, RouterProvider} from 'react-router-dom';
    import {QueryClientProvider, QueryClient} from '@tanstack/react-query';
    import {ThemeProvider, CssBaseline} from '@mui/material';
    import {theme} from './src/theme';
    import {workspaceRoutes} from './src/routes';
    import {AuthProvider} from './src/hooks/useAuth';
    const router = createMemoryRouter([{...workspaceRoutes, children: [
      {index:true, element:<p>Home</p>}, workspaceRoutes.children.find(r=>r.path==='workflows')
    ]}], {initialEntries:['/workflows']});
    const root = createRoot(document.body);
    const client = new QueryClient();
    window.switchTo=(role,id='me')=>root.render(<QueryClientProvider client={client}>
      <ThemeProvider theme={theme}><CssBaseline/><AuthProvider user={{principal_id:id,role,employee_id:id,name:id}}>
        <RouterProvider router={router}/>
      </AuthProvider></ThemeProvider></QueryClientProvider>);
  ` }, loader: { '.svg': 'dataurl', '.png': 'dataurl' }, jsx: 'automatic', bundle: true, write: false, define: { 'process.env.NODE_ENV': '"production"' } });
  script = bundle.outputFiles[0].text;
});

async function mount(page: Page, role: string) {
  page.on('pageerror', error => console.error(error.message));
  await page.goto('https://workflow.invalid/');
  await page.addStyleTag({ content: readFileSync('src/theme/studio.css', 'utf8') });
  await page.addScriptTag({ content: script });
  await page.evaluate(value => Reflect.get(window, 'switchTo')(value), role);
}

test.beforeEach(async ({ page }) => {
  await page.route('**/*', route => route.request().isNavigationRequest()
    ? route.fulfill({ contentType: 'text/html', body: '<html><body></body></html>' }) : route.abort());
});

test('six-node preview retains context when rerank is off and opens substeps', async ({ page }) => {
  await page.route('**/api/v1/workflows/**', route => route.fulfill({ json: route.request().url().endsWith('/capabilities')
    ? { ...catalog, graph_version: 's8.1-f', defaults: { ...settings, rerank: { ...settings.rerank, enabled: false } } } : [] }));
  await mount(page, 'ADMIN');
  await expect(page.getByRole('button', { name: /^0[1-6] / })).toHaveCount(6);
  await expect(page.getByRole('button', { name: /FC 只读查询/ })).toBeVisible();
  await expect(page.getByRole('button', { name: /普通 Chat/ })).toBeVisible();
  await expect(page.getByRole('button', { name: /04 重排与上下文/ })).toContainText('跳过重排');
  await page.getByRole('button', { name: /05 答案生成/ }).click();
  await expect(page.getByRole('dialog')).toContainText('证据评估');
});

test('manual selection survives mode changes and viewing frozen history', async ({ page }) => {
  const source = { id: 'one', title: '现代科学'.repeat(50), filename: 'one.pdf', kb_names: ['库一'],
    description: '示例', keywords: ['一次选择'] };
  const summary = { run_id: 'past', status: 'completed', created_at: new Date().toISOString(), details_available: true,
    last_seq: 1, graph_version: 's8.1-f', usage: {} };
  await page.route('**/api/v1/workflows/**', route => {
    const url = new URL(route.request().url());
    switch (url.pathname.split('/workflows/')[1]) {
      case 'capabilities': return route.fulfill({ json: catalog });
      case 'runs': return route.fulfill({ json: [summary] });
      case 'runs/past': return route.fulfill({ json: { ...summary, question: '此前问题',
        snapshot: { graph_version: 's8.1-f', config: settings, source_scope: { kind: 'only_kb', ids: ['kb2'], labels: ['库二'] } } } });
      case 'sources': return route.fulfill({ json: { items: [source], total: 1 } });
      default: return route.fulfill({ json: [] });
    }
  });
  await mount(page, 'ADMIN');
  await page.getByLabel('输入问题').fill('原问题');
  await page.getByRole('combobox', { name: '资料范围' }).click();
  await page.getByRole('option', { name: '指定文档' }).click();
  await page.getByRole('checkbox', { name: /one.pdf/ }).check();
  await page.getByRole('button', { name: '完成' }).click();
  await page.getByRole('button', { name: '多智能体分析' }).click();
  await expect(page.getByRole('button', { name: '运行', exact: true })).toBeEnabled();
  await page.getByRole('combobox', { name: '执行记录' }).click();
  await page.getByTestId('history-past').click();
  await expect(page.getByText('执行时资料范围 · 指定知识库 · 库二')).toBeVisible();
  await page.getByRole('combobox', { name: '执行记录' }).click();
  await page.getByRole('option', { name: '当前工作台' }).click();
  await expect(page.getByRole('button', { name: '已选 1 · 修改' })).toBeVisible();
  await expect(page.getByLabel('输入问题')).toHaveValue('原问题');
  await expect(page.getByLabel('输入问题')).toBeInViewport();
});

test('USER cannot enter the workbench or request capabilities', async ({ page }) => {
  const calls: string[] = [];
  page.on('request', request => { if (request.url().includes('/api/v1/workflows')) calls.push(request.url()); });
  await mount(page, 'USER');
  await expect(page.getByText('Home')).toBeVisible();
  await expect(page.getByText('智能工作台')).toHaveCount(0);
  expect(calls).toEqual([]);
});

for (const role of ['ADMIN', 'SUPER_ADMIN']) test(role + ' can validate, queue and stop, identity changes clear state', async ({ page }) => {
  let enqueues = 0;
  let stopped = false;
  let subscriptions = 0;
  const summary = { run_id: 'r', created_at: new Date().toISOString(), details_available: true, last_seq: 1, usage: {} };
  await page.route('**/api/v1/workflows/**', async route => {
    const req = route.request();
    const path = new URL(req.url()).pathname.split('/workflows/')[1];
    if (path === 'capabilities') return route.fulfill({ json: catalog });
    if (path === 'schemes' || (path === 'runs' && req.method() === 'GET')) return route.fulfill({ json: [] });
    if (path === 'validate') return route.fulfill({ json: { valid: true, snapshot: { bindings: {} } } });
    if (path === 'runs') {
      enqueues++;
      expect(req.postDataJSON()).toEqual({ question: '独立试运行', overrides: { ...settings, mode: 'workflow' } });
      expect(req.headers()['idempotency-key']).toBeTruthy();
      return route.fulfill({ status: 202, json: { ...summary, status: 'queued' } });
    }
    if (path === 'runs/r/events') {
      subscriptions++;
      return route.fulfill({ contentType: 'text/event-stream', body: 'data: {"run_id":"r","seq":1,"kind":"run.queued","payload":{}}\n\n' });
    }
    if (path === 'runs/r/cancel') stopped = true;
    if (path === 'runs/r/nodes') return route.fulfill({ json: [] });
    return route.fulfill({ json: { ...summary, status: 'cancelled', question: '独立试运行' } });
  });
  await mount(page, role);
  await expect(page.getByRole('link', { name: '智能工作台' })).toBeVisible();
  await expect(page.getByText(/执行器尚未就绪/)).toBeVisible();
  const input = page.getByLabel('输入问题');
  await input.fill('独立试运行');
  const button = (name: string) => page.getByRole('button', { name, exact: true });
  await button('运行').click();
  await expect(page.getByText(/已排队，等待/)).toBeVisible();
  await expect(page.getByRole('button', { name: /意图识别/ })).toContainText('待执行');
  await expect.poll(() => subscriptions).toBeGreaterThan(0);
  if (role === 'ADMIN') {
    await button('停止').click();
    await expect(page.getByText('已取消')).toBeVisible();
    expect(stopped).toBe(true);
  }
  await page.evaluate(() => Reflect.get(window, 'switchTo')('ADMIN', 'next'));
  await expect(input).toHaveValue('');
  const count = subscriptions;
  await page.waitForTimeout(800);
  expect(subscriptions).toBe(count);
  expect(enqueues).toBe(1);
});

test('Thinking inheritance, model switch preflight and effort reset', async ({ page }) => {
  const caps = { adapter: 'deepseek_chat', can_enable: true, can_disable: true, temperature_conflict: true,
    thinking_on_by_default: true, reasoning_efforts: ['low', 'high', 'max'], max_output_tokens: null,
    timeout_seconds: 90, features: { reasoning: 'verified', streaming: 'verified', json_object: 'verified' } };
  const models = [
    { ...catalog.models[0], display_name: 'DeepSeek Flash', provider: 'deepseek', generation_capabilities: caps },
    { ...catalog.models[1], display_name: 'Qwen3.8-27B', provider: 'cloud', generation_capabilities:
      { ...caps, adapter: 'openai_vision', reasoning_efforts: [], temperature_conflict: false, thinking_on_by_default: false } },
  ];
  const validations: string[] = [];
  await page.route('**/api/v1/workflows/**', route => {
    const path = new URL(route.request().url()).pathname;
    if (path.endsWith('/capabilities')) return route.fulfill({ json: { ...catalog, models,
      defaults: { ...settings, nodes: {}, strategy: 'strict_rag' } } });
    if (path.endsWith('/validate')) {
      const draft = route.request().postDataJSON().overrides;
      validations.push(JSON.stringify(draft.nodes.correction ?? {}));
      return route.fulfill({ json: { valid: true, errors: [] } });
    }
    return route.fulfill({ json: [] });
  });
  await mount(page, 'ADMIN');
  const open = () => page.getByRole('button', { name: '工作流设置' }).click();
  const pick = async (name: string, option: RegExp) => {
    await page.getByRole('combobox', { name }).click();
    await page.getByRole('option', { name: option }).click();
  };
  await open();
  await expect(page.getByText(/P01 · DeepSeek Flash · Thinking 禁用/)).toBeVisible();
  await pick('全局 Thinking', /^开启$/);
  await pick('全局 Reasoning Effort', /high/);
  await pick('配置节点', /^P04/);
  await pick('节点 Reasoning Effort', /low/);
  await pick('配置节点', /^P06/);
  await expect(page.getByText(/P06 · DeepSeek Flash · Thinking 开启 · 推理强度 低/)).toBeVisible();
  await expect(page.getByText(/不发送 Temperature/)).toBeVisible();
  if (process.env.CDP_E5_SCREENSHOT) {
    await page.getByRole('dialog').locator('.MuiDialogContent-root').evaluate(el => { el.scrollTop = 0; });
    await page.screenshot({ path: process.env.CDP_E5_SCREENSHOT, animations: 'disabled' });
  }
  await pick('节点 Chat', /^Qwen/);
  await expect.poll(() => validations.at(-1)).toContain('"model_id":"b"');
  await expect(page.getByRole('combobox', { name: '节点 Reasoning Effort' })).toHaveCount(0);
  await page.getByRole('button', { name: '清除强度' }).click();
  await expect.poll(() => validations.at(-1)).toContain('"reasoning_effort":"provider_default"');
  await page.getByRole('button', { name: '应用设置' }).click();
  await open();
  await pick('配置节点', /^P06/);
  await expect(page.getByText(/^P06 · Qwen3.8-27B · Thinking 开启$/)).toBeVisible();
  await expect(page.getByRole('button', { name: '清除强度' })).toHaveCount(0);
  await page.getByRole('button', { name: '恢复本节点默认值' }).click();
  await expect(page.getByText(/P06 · DeepSeek Flash · Thinking 开启 · 推理强度 低/)).toBeVisible();
});

test('scheme mutations keep row_version and locate failed preflight without enqueue', async ({ page }) => {
  let version = 1;
  const writes: string[] = [];
  const item = () => ({ scheme_id: 's', name: '知识问答', row_version: version, config: { ...settings, mode: 'workflow' },
    description: '', created_at: new Date().toISOString(), updated_at: new Date().toISOString() });
  await page.route('**/api/v1/workflows/**', async route => {
    const req = route.request();
    const url = new URL(req.url());
    const path = url.pathname.split('/workflows/')[1];
    if (req.method() !== 'GET') writes.push(req.method() + ' ' + path);
    if (path === 'capabilities') return route.fulfill({ json: catalog });
    if (path === 'schemes' && req.method() === 'GET') return route.fulfill({ json: version > 1 ? [item()] : [] });
    if (path === 'schemes') expect(req.postDataJSON()).toEqual({ name: '知识问答', description: '', config: item().config });
    if (path === 'runs') return route.fulfill({ json: [] });
    if (path === 'validate') {
      expect(req.postDataJSON()).toEqual({ scheme_id: 's', expected_row_version: 2, overrides: item().config });
      return route.fulfill({ json: { valid: false, errors: [{ field: 'nodes.system.prompt', code: 'INVALID_TEMPLATE' }] } });
    }
    if (req.method() === 'PUT') {
      expect(req.postDataJSON().row_version).toBe(version);
      version++;
      return route.fulfill({ status: 409, json: { detail: { code: 'SCHEME_VERSION_CONFLICT' } } });
    }
    expect(req.method()).toBe('POST');
    expect(path).toBe('schemes');
    return route.fulfill({ json: item() });
  });
  await mount(page, 'ADMIN');
  const click = (name: string) => page.getByRole('button', { name, exact: true }).click();
  await expect(page.getByRole('button', { name: '知识问答' })).toHaveAttribute('aria-pressed', 'true');
  await expect(page.getByRole('button', { name: /新建|另存为|删除/ })).toHaveCount(0);
  await expect(page.getByLabel('方案名称')).toHaveCount(0);
  await click('保存');
  await expect(page.getByText('已保存全局方案')).toBeVisible();
  await click('保存');
  await click('重新加载方案');
  await click('配置预检');
  await page.getByRole('button', { name: /定位字段/ }).click();
  await expect(page.getByRole('dialog')).toContainText('P08');
  expect(writes).toEqual(['POST schemes', 'PUT schemes/s', 'POST validate']);
});

test('two official modes keep separate versions, overrides and model preflights', async ({ page }) => {
  const saved = (id: string, name: string, mode: string, version: number, top_k: number) => ({
    scheme_id: id, name, row_version: version, config: { ...settings, mode, retrieval: { ...settings.retrieval, top_k } },
    description: '', created_at: new Date().toISOString(), updated_at: new Date().toISOString(),
  });
  const items = [saved('old', 'E4', 'workflow', 1, 99), saved('a', '多智能体分析', 'agents', 3, 11),
    saved('w', '知识问答', 'workflow', 7, 20)];
  const checks: unknown[] = [];
  await page.route('**/api/v1/workflows/**', async route => {
    const req = route.request();
    const path = new URL(req.url()).pathname.split('/workflows/')[1];
    if (path === 'capabilities') return route.fulfill({ json: catalog });
    if (path === 'schemes') return route.fulfill({ json: items });
    if (path === 'validate') {
      checks.push(req.postDataJSON());
      return route.fulfill({ json: { valid: true, errors: [], snapshot: { bindings: {} } } });
    }
    expect(req.method()).toBe('GET');
    expect(path).toBe('runs');
    return route.fulfill({ json: [] });
  });
  await mount(page, 'ADMIN');
  const click = (name: string) => page.getByRole('button', { name, exact: true }).click();
  await expect(page.getByRole('group', { name: '执行模式' }).getByRole('button')).toHaveCount(2);
  await expect(page.getByText(/TopK 20/)).toBeVisible();
  await expect(page.getByText(/E4/)).toHaveCount(0);
  await click('多智能体分析');
  await expect(page.getByText(/TopK 11/)).toBeVisible();
  await click('Agent 设置');
  await page.getByLabel('最大输出 Token').fill('768');
  await expect.poll(() => checks.length).toBe(1);
  expect(checks[0]).toMatchObject({ scheme_id: 'a', expected_row_version: 3,
    overrides: { mode: 'agents', nodes: { orchestrator: { max_tokens: 768 } } } });
  await click('应用设置');
  await click('知识问答');
  await click('配置预检');
  await expect.poll(() => checks.length).toBe(2);
  expect(checks[1]).toEqual({ scheme_id: 'w', expected_row_version: 7, overrides: items[2].config });
  await click('多智能体分析');
  await click('配置预检');
  await expect.poll(() => checks.length).toBe(3);
  expect(checks[2]).toEqual(checks[0]);
});

test('historical runs display server rounds, approved citations and expiry without replay', async ({ page }) => {
  const calls: string[] = [];
  const row = { run_id: 'r', status: 'completed', created_at: new Date().toISOString(), details_available: true,
    source: 'RAG', last_seq: 10, usage: {}, result: { kind: 'answer', answer: '最终答复 [1] [2]', refs: [1] } };
  const rounds = [1, 2].map(n => ({ execution_id: 'e' + n, node_key: 'generation', status: 'completed',
    calls: [], usage: {}, round_no: n, inputs: '输入', outputs: { draft: '草稿第' + n + '次' } }));
  await page.route('**/api/v1/workflows/**', route => {
    const path = new URL(route.request().url()).pathname.split('/workflows/')[1];
    calls.push(path);
    if (path === 'capabilities') return route.fulfill({ json: catalog });
    if (path === 'schemes') return route.fulfill({ json: [] });
    if (path === 'runs') return route.fulfill({ json: [row, { ...row, run_id: 'expired', details_available: false }] });
    if (path === 'runs/r') return route.fulfill({ json: row });
    if (path === 'runs/r/nodes') return route.fulfill({ json: rounds });
    if (path.startsWith('runs/r/nodes/')) return route.fulfill({ json: rounds.find(n => path.endsWith(n.execution_id)) });
    if (path === 'runs/r/evidence/1') return route.fulfill({ json: { run_id: 'r', ref: 1, evidence_id: 'ev', chunk_id: 'c',
      chunks: [{ chunk_id: 'c', seq: 22, text: '原文段落' }], provenance: { ranks: [], hit_chunks: ['c'] } } });
    return route.abort();
  });
  await mount(page, 'SUPER_ADMIN');
  const history = page.getByRole('combobox', { name: /执行记录/ });
  await history.click();
  await page.getByRole('option', { name: /已完成/ }).first().click();
  await page.getByRole('button', { name: /07 答案生成/ }).click();
  await expect(page.getByRole('dialog')).toContainText('草稿第2次');
  await page.getByRole('combobox', { name: /执行轮次/ }).click();
  await page.getByRole('option', { name: '第 1 轮' }).click();
  await expect(page.getByRole('dialog')).toContainText('草稿第1次');
  await page.keyboard.press('Escape');
  await page.getByRole('button', { name: '查看证据 [1]' }).click();
  await page.getByRole('button', { name: '定位原文' }).click();
  await expect(page.getByText('命中 · Chunk 22')).toBeVisible();
  await page.keyboard.press('Escape');
  await history.click();
  await page.getByRole('option', { name: /详情已过期/ }).click();
  await expect(page.getByText(/仅保留执行摘要/)).toBeVisible();
  await expect(page.getByText(/最终答复/)).toHaveCount(0);
  expect(calls.filter(path => path === 'runs')).toHaveLength(1);
  expect(calls.some(path => /events|expired|evidence\/2/.test(path))).toBe(false);
});
