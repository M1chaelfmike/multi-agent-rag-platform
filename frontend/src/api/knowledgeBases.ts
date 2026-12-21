import { api, pathWith } from './client';
import type { KnowledgeBase, KnowledgeBaseEdit, Page, PaginationParams, RetrievalDefaults } from './types';
export const kbPath = (kbId: string) => '/knowledge-bases/' + encodeURIComponent(kbId);
export const knowledgeBasesApi = {
  list: (params: PaginationParams & { status?: string }, signal?: AbortSignal) => api<Page<KnowledgeBase>>(pathWith('/knowledge-bases', { ...params }), { signal }),
  get: (id: string, signal?: AbortSignal) => api<KnowledgeBase>(kbPath(id), { signal }),
  create: (body: Omit<KnowledgeBaseEdit, 'status'> & { embedding_model_id?: string; reranker_model_id?: string }) => api<KnowledgeBase>('/knowledge-bases', { body }),
  defaults: (signal?: AbortSignal) => api<RetrievalDefaults>('/retrieval/defaults', { signal }),
  update: (id: string, body: KnowledgeBaseEdit) => api<KnowledgeBase>(kbPath(id), { body, method: 'PATCH' }),
  remove: (id: string) => api<void>(kbPath(id), { method: 'DELETE' }),
};
