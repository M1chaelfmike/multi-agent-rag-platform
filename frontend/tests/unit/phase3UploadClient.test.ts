import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  ApiError,
  isDocumentDuplicateError,
  isUploadOutcomeUnknownError,
  uploadMultipart,
} from '../../src/api/client';

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

type Listener = (event: ProgressEvent) => void;

class FakeUploadTarget {
  listeners = new Map<string, Listener[]>();

  addEventListener(type: string, listener: Listener) {
    const list = this.listeners.get(type) ?? [];
    list.push(listener);
    this.listeners.set(type, list);
  }

  emit(type: string, event: Partial<ProgressEvent> & { loaded: number; total: number }) {
    const actual = {
      lengthComputable: true,
      ...event,
    } as ProgressEvent;
    for (const listener of this.listeners.get(type) ?? []) listener(actual);
  }
}

class FakeXMLHttpRequest {
  static latest: FakeXMLHttpRequest | null = null;

  method = '';
  url = '';
  headers: Record<string, string> = {};
  timeout = 0;
  responseType = '';
  status = 0;
  response: unknown = null;
  upload = new FakeUploadTarget();
  onload: (() => void) | null = null;
  onerror: (() => void) | null = null;
  ontimeout: (() => void) | null = null;
  onabort: (() => void) | null = null;
  aborted = false;

  constructor() {
    FakeXMLHttpRequest.latest = this;
  }

  open(method: string, url: string) {
    this.method = method;
    this.url = url;
  }

  setRequestHeader(name: string, value: string) {
    this.headers[name] = value;
  }

  addEventListener() {}

  send() {}

  abort() {
    this.aborted = true;
    this.onabort?.();
  }
}

describe('Phase 3 multipart upload client', () => {
  it('reports real XHR upload progress and resolves the V5 JSON response', async () => {
    vi.stubGlobal('XMLHttpRequest', FakeXMLHttpRequest);
    const progress = vi.fn();
    const pending = uploadMultipart<{ document_id: string }>(
      '/v5/documents',
      new FormData(),
      progress,
    );
    const request = FakeXMLHttpRequest.latest!;
    expect(request.method).toBe('POST');
    expect(request.url).toBe('/api/v1/v5/documents');
    expect(request.headers['X-CDP-CSRF']).toBe('1');

    request.upload.emit('progress', { loaded: 37, total: 100 });
    expect(progress).toHaveBeenCalledWith(37);
    request.status = 201;
    request.response = { document_id: 'doc-1' };
    request.onload?.();
    await expect(pending).resolves.toEqual({ document_id: 'doc-1' });
  });

  it('marks timeout and interrupted connections as UNKNOWN outcomes', async () => {
    vi.stubGlobal('XMLHttpRequest', FakeXMLHttpRequest);
    const timeout = uploadMultipart('/v5/documents', new FormData(), vi.fn());
    FakeXMLHttpRequest.latest!.ontimeout?.();
    await expect(timeout).rejects.toSatisfy(isUploadOutcomeUnknownError);

    const interrupted = uploadMultipart('/v5/documents', new FormData(), vi.fn());
    FakeXMLHttpRequest.latest!.onerror?.();
    await expect(interrupted).rejects.toSatisfy(isUploadOutcomeUnknownError);
  });

  it('keeps explicit HTTP validation failures as known FAILED results', async () => {
    vi.stubGlobal('XMLHttpRequest', FakeXMLHttpRequest);
    const pending = uploadMultipart('/v5/documents', new FormData(), vi.fn());
    const request = FakeXMLHttpRequest.latest!;
    request.status = 400;
    request.response = { detail: 'invalid PDF file' };
    request.onload?.();
    await expect(pending).rejects.toBeInstanceOf(ApiError);
    await expect(pending).rejects.toMatchObject({ message: 'PDF 文件内容无效或已损坏。' });
  });

  it('maps 409 duplicate content errors to deterministic Chinese messages', async () => {
    vi.stubGlobal('XMLHttpRequest', FakeXMLHttpRequest);
    const dup = uploadMultipart('/v5/documents', new FormData(), vi.fn());
    const req1 = FakeXMLHttpRequest.latest!;
    req1.status = 409;
    req1.response = { detail: 'DOCUMENT_CONTENT_DUPLICATE' };
    req1.onload?.();
    await expect(dup).rejects.toSatisfy((err: unknown) =>
      err instanceof ApiError
      && isDocumentDuplicateError(err)
      && !isUploadOutcomeUnknownError(err)
      && err.message === '检测到相同文件内容，已阻止重复上传。请使用已有文档关联功能。');

    const same = uploadMultipart('/v5/documents/doc-1/replace', new FormData(), vi.fn());
    const req2 = FakeXMLHttpRequest.latest!;
    req2.status = 409;
    req2.response = { detail: 'DOCUMENT_CONTENT_SAME_AS_CURRENT' };
    req2.onload?.();
    await expect(same).rejects.toSatisfy((err: unknown) =>
      err instanceof ApiError
      && isDocumentDuplicateError(err)
      && err.message === '替换文件与当前文档内容完全相同，无需创建新版本。');
  });
});
