import { api, pathWith } from './client';
import type { CaptionLanguage, Chunk, ModelSelection, Page, PaginationParams, ProcessingRun, RunContent, RunStatus } from './types';
const path = (id: string) => '/processing-runs/' + encodeURIComponent(id);
export const processingRunsApi = {
  list: (params: PaginationParams & { kb_id?: string; document_id?: string; status?: string; chunk_build_id?: string; include_details?: string }, signal?: AbortSignal) =>
    api<Page<ProcessingRun>>(pathWith('/processing-runs', { ...params }), { signal }),
  get: (id: string, signal?: AbortSignal) => api<ProcessingRun>(path(id), { signal }),
  content: (id: string, signal?: AbortSignal, summary?: boolean) =>
    api<RunContent>(pathWith(path(id) + '/content', { include_summary: summary ? 'true' : undefined }), { signal }),
  chunks: (id: string, build: string, params: PaginationParams, signal?: AbortSignal) =>
    api<Pick<Page<Chunk>, 'items' | 'total'>>(pathWith(path(id) + '/chunk-builds/' + encodeURIComponent(build) + '/chunks', { ...params }), { signal }),
  retry: (id: string) => api(path(id) + '/retry', { body: {} }),
  retryAutoIndex: (id: string, kbId: string) => api(path(id) + '/auto-index/' + encodeURIComponent(kbId) + '/retry', { body: {} }),
  regenerateCaptions: (id: string, body: ModelSelection & { language: CaptionLanguage; request_id: string }) =>
    api<{ run_id: string; source_run_id: string; status: RunStatus }>(path(id) + '/regenerate-captions', { body, timeout: 120000 }),
};
