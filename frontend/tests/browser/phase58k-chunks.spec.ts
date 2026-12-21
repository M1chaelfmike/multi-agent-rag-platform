import { expect, test } from '@playwright/test';

const created_at = '2026-12-19T03:20:00Z';
const source = { source_version_id: 'v1', revision: 1, filename: '实验报告.pdf', extension: 'pdf',
  mime_type: 'application/pdf', size_bytes: 423123, target_stage: 'CHUNK', created_at, current: true };
const filename = 'c'.repeat(64) + '.png';
const figure = 'http://127.0.0.1:18181/api/v1/assets/documents/' + 'a'.repeat(32) + '/' + 'b'.repeat(32) + '/images/' + filename;
const body = ['## 负载与响应时间', '![并发测试](' + figure + ')', '图 1　请求数与平均响应时间的关系。',
  '> **Image description:** 两组的响应时间均随请求数增加，详细数值请核对原图。',
  '| 请求数 | A 组 | B 组 |\n| --- | --- | --- |\n| 10 | 40 ms | 30 ms |\n| 20 | 75 ms | 55 ms |',
  '平均值采用公式 $\\bar{x}=\\sum x_i/n$。'].join('\n\n');
const builds = ['b1', 'b2'].map((build_id, i) => ({
  build_id, strategy_id: 'cdp_native', strategy_display_name: 'CDP Native Chunker', chunk_count: 4, is_effective: !i,
}));
const structure = { version: 'layout-1', count: 2, status: 'repaired', pages: [1], warnings: ['脚注位置不确定，已保留'] };
const chart = '<svg xmlns="http://www.w3.org/2000/svg" width="460" height="154" viewBox="0 0 460 154">' +
  '<rect width="460" height="154" fill="#f5f8ff"/><path d="M55 15V125H430" fill="none" stroke="#718096"/>' +
  '<path d="M100 85L365 50" fill="none" stroke="#2563eb" stroke-width="3"/>' +
  '<path d="M100 95L365 70" fill="none" stroke="#0891b2" stroke-width="3"/>' +
  '<text x="15" y="20">ms</text><text x="90" y="145">10</text><text x="360" y="145">20</text>' +
  '<text x="375" y="50" fill="#2563eb">A</text><text x="375" y="76" fill="#0891b2">B</text></svg>';

function pdfSample() {
  const stream = 'BT /F1 20 Tf 32 660 Td (Performance report) Tj 0 -44 Td /F1 14 Tf (01   Load and response time) Tj ET';
  const objects = [
    '<< /Type /Catalog /Pages 2 0 R >>',
    '<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
    '<< /Type /Page /Parent 2 0 R /MediaBox [0 0 480 720] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>',
    '<< /Length ' + stream.length + ' >>\nstream\n' + stream + '\nendstream',
    '<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>',
  ];
  let pdf = '%PDF-1.4\n';
  let xref = 'xref\n0 6\n0000000000 65535 f \n';
  objects.forEach((obj, i) => {
    xref += String(pdf.length).padStart(10, '0') + ' 00000 n \n';
    pdf += (i + 1) + ' 0 obj\n' + obj + '\nendobj\n';
  });
  return pdf + xref + 'trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n' + pdf.length + '\n%%EOF';
}

for (const [role, width] of [['USER', 1440], ['ADMIN', 960], ['SUPER_ADMIN', 390]] as const) {
  test(role + ' · 分块与版本 ' + width, async ({ page, baseURL }) => {
    const errors: string[] = [];
    const inputs: string[] = [];
    let retry = false;
    let loading = true;
    let legacy = false;
    let revoked = false;
    page.on('pageerror', error => errors.push(error.message));
    page.on('console', event => {
      if (event.type() !== 'error') return;
      if (retry && event.text().includes('status of 503')) return;
      if (legacy && event.text().includes('status of 404')) return;
      if (revoked && event.text().includes('status of 403')) return;
      errors.push(event.text());
    });
    await page.setViewportSize({ width, height: width === 390 ? 844 : 980 });
    await page.route('**/*', async route => {
      const url = new URL(route.request().url());
      const { pathname, searchParams } = url;
      if (url.protocol === 'chrome:' && url.host === 'resources') return route.continue();
      if (url.protocol === 'chrome-extension:' && url.host === 'mhjfbmdgcfjbbpaeojofohoefgiehjai') return route.continue();
      if (url.origin !== new URL(baseURL!).origin) { errors.push('External ' + url.protocol + url.host); return route.abort(); }
      if (pathname.startsWith('/ui-v2/')) {
        if (process.env.CDP_PHASE58K_DIST && /^\/ui-v2\/(assets\/[\w.-]+)?$/.test(pathname)) {
          return route.fulfill({ path: 'dist/' + (pathname.slice(7) || 'index.html') });
        }
        return route.continue();
      }
      const path = pathname.replace(/^\/api\/v1/, '');
      const reply = (json: object) => route.fulfill({ json });
      if (path === '/setup/status') return reply({ state: 'DATABASE_READY', configured: true, database_ready: true });
      if (path === '/auth/session') return reply({ principal_id: 'test', employee_id: 'TEST', name: '测试用户', role });
      if (path === '/knowledge') return reply({ items: [], total: 0 });
      if (path === '/v5/documents/configurations') return reply({ chunkers: [{ strategy_id: 'cdp_native' }] });
      const suffix = path.replace(/^\/v5\/documents\/doc/, '');
      if (revoked && (suffix === '' || suffix.startsWith('/chunks'))) {
        return route.fulfill({ status: 403, json: { detail: '无权访问' } });
      }
      if (suffix === '') return reply({ document_id: 'doc', name: source.filename,
        current_source: source, extension: 'pdf', size_bytes: source.size_bytes, upload_state: 'uploaded',
        latest_source_revision: 1, updated_at: created_at, knowledge_bases: [], confidential: false, permissions: {} });
      if (suffix === '/embedding-freshness') return reply({ status: 'NO_CHUNK_BUILD', builds: [] });
      if (suffix === '/retrieval/options') return reply({ builds, freshness: { builds: [] } });
      if (suffix === '/source-versions') return reply([source]);
      if (suffix === '/source-versions/v1/content') return route.fulfill({ contentType: 'application/pdf', body: pdfSample() });
      if (suffix === '/markdown-versions') return reply(['md', 'captioned'].map((markdown_id, i) => ({
        markdown_id, created_at, kind: i ? 'vlm_captioned' : 'mineru', source_version_id: 'v1', structure,
      })));
      if (suffix === '/markdown-versions/md/content') return route.fulfill({ body: searchParams.has('raw') ? '# 原始标题' : '# 修复结果' });
      if (suffix === '/markdown-versions/captioned/content') return route.fulfill({ body: '# 图片增强结果' });
      if (suffix === '/markdown-versions/md/images/' + filename && searchParams.get('kb_id') === 'kb') {
        return route.fulfill({ contentType: 'image/svg+xml', body: chart });
      }
      if (suffix === '/chunks') {
        const build_id = searchParams.get('build_id') || 'b1';
        const items = [body, '连续性能观测记录。'.repeat(2400) + '文末标记', '历史分块', '下一页'].map((text, seq) => ({
          chunk_id: 'c' + seq, build_id, seq, text, strategy_id: 'cdp_native', strategy_revision: '1',
          markdown_id: 'md', source_version_id: 'v1', source_extension: 'pdf', params: { max_chars: 1600 },
          span: { start: 0, end: text.length },
          metadata: seq === 2 ? {} : { heading_path: ['性能评估', seq ? '实验记录' : '负载与响应时间'],
            pages: [1], implementation_rev: 'v2', structure_type: seq ? 'paragraph' : 'image',
            sources: seq ? [] : ['image', 'vlm', 'caption'], warnings: seq ? ['结构例外'] : [], token_count: seq ? null : 104 },
        }));
        if (searchParams.has('cursor')) return reply({ items: items.slice(3), total: 4, next_cursor: null });
        return reply({ items: items.slice(0, 3), total: 4, next_cursor: 2 });
      }
      if (suffix.endsWith('/embeddings')) return reply({ items: ['e1', 'e2', 'e3'].map(embedding_id => ({
        embedding_id, build_id: 'b1', model: '离线测试模型', created_at,
      })) });
      if (suffix.startsWith('/chunks/')) {
        expect(searchParams.get('kb_id')).toBe('kb');
        const id = searchParams.get('embedding_id');
        inputs.push(id ?? 'preview');
        if (!retry) {
          retry = true;
          await expect.poll(() => loading, { timeout: 4000 }).toBe(false);
          return route.fulfill({ status: 503, json: {} });
        }
        if (legacy) return route.fulfill({ status: 404, json: {} });
        const text = '负载与响应时间\n图 1 请求数与平均响应时间的关系。\n请求数 10，A 组 40 ms，B 组 30 ms。\n请求数 20，A 组 75 ms，B 组 55 ms。';
        return reply({
          embeddings: !id ? ['e1', 'e4', 'excluded'].map(embedding_id => ({
            embedding_id, build_id: embedding_id === 'excluded' ? 'other' : 'b1',
            label: '测试模型', created_at, projection_version: 'projection-1',
          })) : undefined,
          status: !id ? 'preview' : id === 'e1' || id === 'e4' ? 'verified' : id === 'e2' ? 'persisted' : 'unavailable',
          retrieval_text: id === 'e3' ? null : text, content_verified: true, parameters: { heading: 'nearest' },
          char_count: text.length, byte_count: Buffer.byteLength(text), projection_version: 'projection-1',
          token_count: 62, token_source: '离线 tokenizer', embedding_id: id, warnings: [] });
      }
      errors.push(path);
      return route.fulfill({ status: 403, json: {} });
    });
    const tab = (name: string) => page.getByRole('tab', { name, exact: true }).click();
    const action = (name: string) => page.getByRole('button', { name, exact: true }).click();
    const shot = async (name: string) => {
      await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
      await page.screenshot({ path: (process.env.CDP_SCREENSHOT_DIR ?? '../docs/assets/phase5') + '/phase58k-' + name + '-' + width + '.png', animations: 'disabled' });
    };
    await page.goto('/ui-v2/#/documents/doc?kb_id=kb');
    await tab('Chunk');
    await expect(page.getByText('历史分块')).toBeVisible();
    if (width === 1440) await shot('list');
    await action('下一页');
    await expect(page.getByLabel('查看分块 3')).toBeVisible();
    await action('上一页');
    await action('查看分块 0');
    const drawer = page.getByRole('dialog');
    await expect(drawer.getByRole('img', { name: '并发测试' })).toBeVisible();
    await expect(drawer.getByRole('cell', { name: '40 ms' })).toBeVisible();
    expect(inputs).toHaveLength(0);
    if (width !== 960) await shot('content');
    await action('Markdown 原文');
    await expect(drawer.getByText(/18181/)).toBeVisible();
    await tab('检索文本');
    await expect(drawer.getByRole('status')).toBeVisible();
    loading = false;
    await action('重试');
    await expect(drawer.getByText('当前规则预览', { exact: true }).last()).toBeVisible();
    await action('对照原文');
    await expect(drawer.getByText(/18181/)).toBeVisible();
    if (width === 1440) await shot('compare');
    for (const [i, state] of ['历史摘要验证通过', '已持久化输入', '历史输入无法可靠恢复'].entries()) {
      await drawer.getByRole('combobox').click();
      await page.getByRole('option').nth(i + 1).click();
      await expect(drawer.getByText(new RegExp(state))).toBeVisible();
      if (width === 960 && !i) await shot('verified');
    }
    await drawer.getByRole('combobox').click();
    await expect(page.getByRole('option')).toHaveCount(5);
    await page.getByRole('option', { name: /未列入检索/ }).click();
    await expect(drawer.getByText(/历史摘要验证通过/)).toBeVisible();
    await tab('元数据');
    await expect(drawer.getByText('校验通过')).toBeVisible();
    await drawer.getByText('高级信息').click();
    await expect(drawer.getByText('e4')).toBeVisible();
    if (width === 390) await shot('metadata');
    await action('下一块');
    await expect(drawer.getByText(/文末标记/)).toHaveCount(1);
    await action('下一块');
    await tab('元数据');
    await expect(drawer.getByText('未提供').first()).toBeVisible();
    await action('关闭分块详情');
    await page.getByRole('combobox', { name: /ChunkBuild/ }).click();
    await page.getByRole('option').nth(1).click();
    await expect(page.getByRole('combobox', { name: /ChunkBuild/ })).toContainText('（2）');
    await tab('原文与 Markdown');
    await expect(page.getByText(/结构修复 2 处/)).toBeVisible();
    if (width === 1440) {
      await expect(page.getByTitle('原始 PDF')).toBeVisible();
      // Chrome's built-in PDF viewer paints asynchronously after the iframe has loaded.
      await page.waitForTimeout(1200);
      await shot('structure');
    }
    await page.getByRole('combobox', { name: /Markdown 版本/ }).click();
    await page.getByRole('option', { name: /原始解析/ }).click();
    await expect(page.getByText('原始标题')).toBeVisible();
    await page.getByRole('combobox', { name: /Markdown 版本/ }).click();
    await page.getByRole('option', { name: /图片增强/ }).click();
    await expect(page.getByText('图片增强结果')).toBeVisible();
    legacy = true;
    await tab('Chunk');
    await action('查看分块 0');
    await tab('检索文本');
    await expect(drawer.getByText('此服务或资源暂未提供检索文本。')).toBeVisible();
    revoked = true;
    await drawer.getByRole('combobox').click();
    await page.getByRole('option').nth(1).click();
    await expect(drawer).toHaveCount(0);
    await expect(page.getByText('历史分块')).toHaveCount(0);
    expect(inputs).toEqual(expect.arrayContaining(['preview', 'e1', 'e2', 'e3', 'e4']));
    expect(errors).toEqual([]);
  });
}
