import { api, pathWith, uploadMultipart } from './client';
import { kbPath } from './knowledgeBases';
import type { CaptionConfig, DocumentEdit, LibraryDocument, Page, PaginationParams, UploadResult } from './types';
const path = (id: string) => '/documents/' + encodeURIComponent(id);
const membership = (kbId: string, id: string) => kbPath(kbId) + path(id);
export const documentsApi = {
  list: (kbId: string | undefined, params: PaginationParams & { q?: string; run_status?: string; details?: string; document_id?: string }, signal?: AbortSignal) =>
    api<Page<LibraryDocument>>(pathWith((kbId ? kbPath(kbId) : '') + '/documents', { ...params }), { signal }),
  get: (id: string, signal?: AbortSignal) => api<LibraryDocument>(path(id), { signal }),
  update: (id: string, body: DocumentEdit) => api<LibraryDocument>(path(id), { method: 'PATCH', body }),
  attach: (kbId: string, id: string) => api(membership(kbId, id), { method: 'PUT' }),
  detach: (kbId: string, id: string) => api<void>(membership(kbId, id), { method: 'DELETE' }),
  upload: (kbId: string, files: File[], config: CaptionConfig, progress: (value: number) => void,
    options: { signal?: AbortSignal; autoIndex?: boolean } = {}) => {
    const form = new FormData();
    files.forEach((file) => form.append('files', file));
    form.set('kb_id', kbId);
    form.set('vlm_config', JSON.stringify(config));
    if (options.autoIndex) form.set('auto_index', 'true');
    return uploadMultipart<UploadResult>('/documents/upload', form, progress, options.signal);
  },
};
