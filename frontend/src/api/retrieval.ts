import { api } from './client';
import { kbPath } from './knowledgeBases';
import type { SearchParams, SearchResult } from './types';
export const retrievalApi = {
  search: (id: string, body: SearchParams, signal?: AbortSignal) =>
    api<SearchResult>(kbPath(id) + '/search', { body, signal, timeout: 180000 }),
};
