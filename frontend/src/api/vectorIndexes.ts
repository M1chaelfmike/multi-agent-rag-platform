import { api } from './client';
import { kbPath } from './knowledgeBases';
import type { Compatibility, EmbeddingSelection, EmbeddingState, IndexJob, Rebuild, RerankerBinding, VectorIndex } from './types';
export const vectorIndexesApi = {
  state: (id: string, signal?: AbortSignal) => api<EmbeddingState>(kbPath(id) + '/embedding', { signal }),
  bind: (id: string, body: EmbeddingSelection) => api<EmbeddingState>(kbPath(id) + '/embedding', { method: 'PUT', body }),
  rebuild: (id: string, body: EmbeddingSelection) => api<Rebuild>(kbPath(id) + '/embedding/rebuild', { body, timeout: 180000 }),
  setReranker: (id: string, reranker_model_id: string | null, version: number) =>
    api<{ reranker_binding: RerankerBinding | null }>(kbPath(id) + '/reranker', { method: 'PUT', body: { reranker_model_id, version } }),
  list: (id: string, signal?: AbortSignal) => api<{ items: VectorIndex[] }>(kbPath(id) + '/vector-indexes', { signal }),
  compatibility: (id: string, runId: string) => api<Compatibility>(kbPath(id) + '/vector-indexes/compatibility', { body: { run_id: runId } }),
  create: (id: string, runId: string, scope?: string) => api<{ result: string; job?: IndexJob }>(kbPath(id) + '/vector-index-jobs', { body: { run_id: runId, replaces_scope_id: scope }, timeout: 180000 }),
  jobs: (id: string, signal?: AbortSignal) => api<{ items: IndexJob[] }>(kbPath(id) + '/vector-index-jobs', { signal }),
  job: (id: string, signal?: AbortSignal) => api<IndexJob>('/vector-index-jobs/' + encodeURIComponent(id), { signal }),
  retry: (id: string) => api<{ result: string; job?: IndexJob }>('/vector-index-jobs/' + encodeURIComponent(id) + '/retry', { body: {} }),
};
