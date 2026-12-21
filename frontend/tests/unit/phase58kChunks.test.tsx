import { act } from 'react';
import { createRoot } from 'react-dom/client';
import { renderToStaticMarkup } from 'react-dom/server';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { createMemoryRouter, RouterProvider } from 'react-router-dom';
import { describe, expect, it, vi } from 'vitest';
import { documentManagementApi, type ChunkItem, type ChunkProjection } from '../../src/api/documentManagement';
import { markdownFragment } from '../../src/components/MarkdownPreview';
import { chunkFacts, TokenCounts } from '../../src/features/documents/ChunkDrawer';
import { structureSummary, resultLines } from '../../src/features/processing/history';
import { AuthGate, authQueryKey } from '../../src/hooks/useAuth';

Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });

describe('V5 document evidence', () => {
  it('rewrites only controlled images in the authorized Markdown scope', () => {
    const file = 'c'.repeat(64) + '.jpg';
    const url = 'http://127.0.0.1:18181/api/v1/assets/documents/' + 'a'.repeat(32) + '/' + 'b'.repeat(32) + '/images/' + file;
    const md = '![](' + url + ')\n\n![](images/' + file + ')\n\n<img src="https://elsewhere.example/a.jpg" onerror="alert(1)">';
    const scope = { documentId: 'doc', markdownId: 'md', kbId: 'kb &1' };
    const dom = markdownFragment(md, scope);
    expect(dom.querySelectorAll('img')).toHaveLength(2);
    for (const img of dom.querySelectorAll('img')) {
      expect(img.getAttribute('src')).toBe('/api/v1/v5/documents/doc/markdown-versions/md/images/' + file + '?kb_id=kb%20%261');
      expect(img.hasAttribute('onerror')).toBe(false);
    }
    expect(markdownFragment(md, { documentId: 'doc' }).querySelector('img')).toBeNull();
  });

  it('distinguishes missing evidence from zero values and source span length', () => {
    const item: ChunkItem = { chunk_id: 'id', build_id: 'b', strategy_id: 's', strategy_revision: '1',
      index_version_id: 'i', seq: 1, text: '🚀中', span: { start: 0, end: 2000 }, stale: false, metadata: {} };
    expect(chunkFacts(item)).toMatchObject({ tokens: null, pages: [], length: 2 });
    expect(chunkFacts({ ...item, metadata: { token_count: 0, pages: [1, 0, -1], heading_path: ['A', 'B'],
      sources: ['vlm', 'mineru', 'caption'] } })).toMatchObject({
      tokens: 0, pages: [1], heading: 'A › B', sources: ['VLM 图片描述（待核验）', 'MinerU 派生内容（待核验）', '原始图注'],
    });
  });

  it('distinguishes the offline body window, projected input and provider usage', () => {
    const chunk: ChunkItem = { chunk_id: 'id', build_id: 'b', strategy_id: 'token_window', strategy_revision: '1',
      index_version_id: 'i', seq: 1, text: '正文', stale: false, metadata: { token_size: 400, token_count: 398 } };
    const data: ChunkProjection = { status: 'preview', retrieval_text: '一章 正文', retrieval_text_hash: null,
      projection_version: 'retrieval/1', char_count: 5, byte_count: null, token_count: 417, token_source: 'offline',
      parameters: {}, warnings: [], content_verified: true, embedding_id: null };
    const show = (fields: Partial<ChunkProjection>) => {
      const host = document.createElement('div');
      host.innerHTML = renderToStaticMarkup(<TokenCounts chunk={chunk} data={{ ...data, ...fields }} />);
      return host.textContent;
    };
    const current = show({ body_tokens: 400, retrieval_tokens: 455 });
    expect(current).toContain('正文 Token400检索文本 Token455');
    expect(current).toContain('切分窗口 400 Token 仅限制原始正文');
    expect(current).toContain('实际用量以服务商返回为准');
    expect(show({})).toContain('正文 Token398检索文本 Token417');
    expect(show({ status: 'unavailable', body_tokens: 0 })).toContain('正文 Token0检索文本 Token未提供');
  });

  it('keeps repair details on the recorded Markdown stage', () => {
    expect(structureSummary(null)).toBe('');
    expect(structureSummary({ count: 0, warnings: ['版面信息不足'] })).toContain('保留原文');
    expect(structureSummary({ count: 0 })).toBe('无需修复');
    const lines = resultLines({ event_id: 'event', kind: 'stage.succeeded', stage: 'MARKDOWN',
      created_at: '', parent_id: null, state: 'succeeded', detail: { structure: { count: 2, pages: [4] } } });
    expect(lines).toEqual(['结构修复 2 处 · 第 4 页']);
  });

  it('binds projection reads to the document, build, optional embedding and KB', async () => {
    const request = vi.fn<(path: string) => Promise<Response>>(async () => Response.json({}));
    vi.stubGlobal('fetch', request);
    try {
      await documentManagementApi.projection('doc', 'x', 'build', 'vector', 'kb');
      await documentManagementApi.projection('doc', 'x', 'build');
      expect(request.mock.calls.map(([path]) => path)).toEqual([
        '/api/v1/v5/documents/doc/chunks/x?build_id=build&embedding_id=vector&kb_id=kb',
        '/api/v1/v5/documents/doc/chunks/x?build_id=build',
      ]);
    } finally { vi.unstubAllGlobals(); }
  });

  it('removes chunk and projection caches on permission, role and session changes', async () => {
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const host = document.createElement('div');
    const root = createRoot(host);
    const session = { principal_id: 'one', role: 'ADMIN', can_view_confidential: true };
    const router = createMemoryRouter([{ element: <AuthGate />, children: [
      { path: '/', element: <div>已认证</div> }, { path: '/login', element: <div>登录</div> },
    ] }]);
    vi.stubGlobal('fetch', vi.fn(async () => Response.json(session)));
    try {
      await act(async () => root.render(<QueryClientProvider client={client}>
        <RouterProvider router={router} />
      </QueryClientProvider>));
      await vi.waitFor(async () => {
        await act(async () => { await new Promise(resolve => setTimeout(resolve, 5)); });
        expect(host.textContent).toBe('已认证');
      });
      for (const next of [{ ...session, can_view_confidential: false }, { ...session, role: 'USER' }, null]) {
        const keys = ['v5-doc-chunks', 'v5-chunk-projection', 'phase3-markdown-content'];
        keys.forEach(key => client.setQueryData([key, 'doc'], 'private'));
        await act(async () => {
          if (next) client.setQueryData(authQueryKey, next);
          else {
            vi.stubGlobal('fetch', vi.fn(async () => Response.json({}, { status: 401 })));
            await client.invalidateQueries({ queryKey: authQueryKey });
          }
          await new Promise(resolve => setTimeout(resolve, 10));
        });
        keys.forEach(key => expect(client.getQueryData([key, 'doc'])).toBeUndefined());
      }
      expect(host.textContent).toBe('登录');
    } finally {
      act(() => root.unmount());
      router.dispose();
      client.clear();
      vi.unstubAllGlobals();
    }
  });
});
