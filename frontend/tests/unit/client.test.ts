import { afterEach, describe, expect, it, vi } from 'vitest';
import { ApiError, pathWith, request } from '../../src/api/client';
import { documentManagementApi } from '../../src/api/documentManagement';

afterEach(() => vi.unstubAllGlobals());

describe('API client', () => {
  it('submits document AI previews and field restores through the contextual V5 API', async () => {
    const fetcher = vi.fn().mockImplementation(async () => Response.json({}));
    vi.stubGlobal('fetch', fetcher);
    const patch = { revision: 3, markdown_version_id: 'md', title: null };
    await documentManagementApi.updateAiInfo('doc/1', patch, 'kb+1');
    const batch = { document_ids: ['d1'], kb_id: 'kb+1', mode: 'missing' as const, dry_run: true };
    await documentManagementApi.generateAiInfo(batch);
    expect(fetcher.mock.calls.map(([path, init]) => [path, init.method, JSON.parse(init.body)])).toEqual([
      ['/api/v1/v5/documents/doc%2F1/ai-info?kb_id=kb%2B1', 'PATCH', patch],
      ['/api/v1/v5/documents/ai-info/batch', 'POST', batch],
    ]);
    for (const [, init] of fetcher.mock.calls) {
      expect(init.headers['X-CDP-CSRF']).toBe('1');
      expect(init.credentials).toBe('same-origin');
    }
  });
  it('encodes filters and preserves a zero offset', () => {
    expect(pathWith('/documents', { q: 'a+b & c', offset: 0, status: '', missing: undefined })).toBe('/documents?q=a%2Bb+%26+c&offset=0');
  });
  it('handles JSON and empty 204 responses', async () => {
    const fetcher = vi.fn().mockResolvedValueOnce(new Response('{"ok":true}', { status: 200 }))
      .mockResolvedValueOnce(new Response(null, { status: 204 }));
    vi.stubGlobal('fetch', fetcher);
    await expect(request('/health')).resolves.toEqual({ ok: true });
    await expect(request('/document', { method: 'DELETE' })).resolves.toBeUndefined();
    expect(fetcher).toHaveBeenLastCalledWith('/document', expect.objectContaining({ method: 'DELETE' }));
  });
  it('surfaces FastAPI validation and application errors', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValueOnce(new Response(JSON.stringify({ detail: [{ loc: ['body', 'query'], msg: 'Required' }] }), { status: 422 }))
      .mockResolvedValueOnce(new Response('{"detail":"SEARCH_RERANKER_PAIR_MISMATCH"}', { status: 409 })));
    await expect(request('/validation')).rejects.toMatchObject({ status: 422, message: 'body › query · Required' });
    await expect(request('/pair')).rejects.toBeInstanceOf(ApiError);
  });
  it('passes through user cancellation', async () => {
    const controller = new AbortController();
    vi.stubGlobal('fetch', vi.fn().mockImplementation((_url, init: { signal: AbortSignal }) => {
      return new Promise((_resolve, reject) => init.signal.addEventListener('abort', () => reject(init.signal.reason)));
    }));
    const pending = request('/query', { signal: controller.signal });
    controller.abort(new DOMException('Cancelled test', 'AbortError'));
    await expect(pending).rejects.toThrow('Cancelled test');
  });
});
