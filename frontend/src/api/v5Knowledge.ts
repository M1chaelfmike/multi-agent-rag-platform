import { api, pathWith } from './client';

export type KnowledgeLibraryState = 'active' | 'archived' | 'deleting' | 'gone';
export type KnowledgeVisibility = 'private' | 'public';
export type KnowledgeUserRole = 'USER' | 'ADMIN' | 'SUPER_ADMIN';
export type OwnerStatus = 'normal' | 'deleted' | 'unknown';

export interface KnowledgeLibrary {
  kb_id: string;
  owner_id: string | null;
  name: string;
  slug: string;
  description: string | null;
  visibility: KnowledgeVisibility;
  confidential: boolean;
  confidentiality: boolean;
  state: KnowledgeLibraryState;
  lifecycle_status: KnowledgeLibraryState;
  settings: Record<string, unknown>;
  config_rev: number;
  rev: number;
  created_at: string;
  updated_at: string;
  owner_display: string | null;
  document_count: number;
  deletion_id?: string | null;
  undo_expires_at?: string | null;
}

export interface KnowledgeLibraryPage {
  items: KnowledgeLibrary[];
  total: number;
}

export interface OwnerOption {
  label: string;
  employee_id?: string | null;
  owner_id: string | null;
  owner_status: OwnerStatus;
}

export interface OwnerOptions {
  items: OwnerOption[];
}

export type KnowledgeMemberStatus = 'ACTIVE' | 'DISABLED' | 'DELETED' | 'UNKNOWN';

export interface KnowledgeMember {
  grantee_id: string;
  employee_id: string;
  name: string;
  role: KnowledgeUserRole;
  status: KnowledgeMemberStatus;
  actions: Array<'view' | 'add'>;
  system_managed: boolean;
}

export interface KnowledgeMemberOption {
  user_id: string;
  employee_id: string;
  name: string;
  role: KnowledgeUserRole;
}

export interface KnowledgeMemberOptions {
  items: KnowledgeMemberOption[];
}

export interface KnowledgeMembershipUpdate {
  rev: number;
  actions: Array<'view' | 'add'>;
}

export interface KnowledgeBatchMembership {
  rev: number;
  user_ids: string[];
}


export interface KnowledgeDocument {
  kb_document_id: string;
  kb_id: string;
  asset_id: string | null;
  name: string;
  file_type: string;
  size_bytes: number;
  confidential: boolean;
  overrides: Record<string, unknown> | null;
  state: string;
  rev: number;
  creator_display: string | null;
}

export interface KnowledgeDocumentPage {
  items: KnowledgeDocument[];
  total: number;
}

export interface KnowledgeDocumentReceipt {
  batch_id: string;
  kb_document_id: string;
}

export interface PrivateAsset {
  asset_id: string;
  name: string;
  file_type: string;
  size_bytes: number;
  ephemeral: boolean;
  expires_at: string | null;
  rev: number;
  owner_display: string | null;
}

export interface PrivateAssetPage {
  items: PrivateAsset[];
  total: number;
}

export interface KnowledgeLibraryFilters {
  offset?: number;
  limit?: number;
  q?: string;
  owner_id?: string;
  owner_status?: 'deleted' | 'unknown';
  lifecycle_status?: KnowledgeLibraryState;
  visibility?: KnowledgeVisibility;
  confidentiality?: boolean;
}

export interface KnowledgeDocumentFilters {
  offset?: number;
  limit?: number;
  q?: string;
  file_type?: string;
}

export interface PrivateAssetFilters {
  offset?: number;
  limit?: number;
  q?: string;
  kb_id?: string;
}

export interface KnowledgeLibraryCreate {
  name: string;
  description?: string | null;
  visibility: KnowledgeVisibility;
  confidentiality: boolean;
  settings?: Record<string, unknown>;
}

export interface KnowledgeLibraryEdit {
  rev: number;
  name?: string;
  description?: string | null;
  visibility?: KnowledgeVisibility;
  confidentiality?: boolean;
  settings?: Record<string, unknown>;
  state?: 'active' | 'archived';
}

export interface AdmitKnowledgeDocument {
  asset_id: string;
  name: string;
  promote?: boolean;
  confidential?: boolean;
  overrides?: Record<string, unknown> | null;
  selected_id?: string;
}

const libraryPath = (kbId: string) => '/knowledge/' + encodeURIComponent(kbId);
const documentPath = (kbId: string, documentId: string) =>
  libraryPath(kbId) + '/documents/' + encodeURIComponent(documentId);
const assetPath = (assetId: string) => '/private-assets/' + encodeURIComponent(assetId);

export const knowledgeApi = {
  list: (params: KnowledgeLibraryFilters = {}, signal?: AbortSignal) =>
    api<KnowledgeLibraryPage>(pathWith('/knowledge', {
      offset: params.offset ?? 0,
      limit: params.limit ?? 20,
      q: params.q,
      owner_id: params.owner_id,
      owner_status: params.owner_status,
      lifecycle_status: params.lifecycle_status,
      visibility: params.visibility,
      confidentiality: params.confidentiality === undefined ? undefined : String(params.confidentiality),
    }), { signal }),
  ownerOptions: (q?: string, signal?: AbortSignal) =>
    api<OwnerOptions>(pathWith('/knowledge/owner-options', { q }), { signal }),
  get: (kbId: string, signal?: AbortSignal) =>
    api<KnowledgeLibrary>(libraryPath(kbId), { signal }),
  create: (body: KnowledgeLibraryCreate) =>
    api<KnowledgeLibrary>('/knowledge', { method: 'POST', body }),
  update: (kbId: string, body: KnowledgeLibraryEdit) =>
    api<KnowledgeLibrary>(libraryPath(kbId), { method: 'PATCH', body }),
  remove: (kbId: string, rev: number) =>
    api<KnowledgeLibrary>(libraryPath(kbId), { method: 'DELETE', body: { rev } }),
  undoDelete: (kbId: string, deletionId: string) =>
    api<KnowledgeLibrary>(
      libraryPath(kbId) + '/deletions/' + encodeURIComponent(deletionId) + '/undo',
      { method: 'POST' },
    ),
  members: (kbId: string, signal?: AbortSignal) =>
    api<KnowledgeMember[]>(libraryPath(kbId) + '/members', { signal }),
  memberOptions: (kbId: string, q?: string, signal?: AbortSignal) =>
    api<KnowledgeMemberOptions>(pathWith(libraryPath(kbId) + '/member-options', { q }), { signal }),
  updateMember: (kbId: string, userId: string, body: KnowledgeMembershipUpdate) =>
    api<KnowledgeLibrary>(
      libraryPath(kbId) + '/members/' + encodeURIComponent(userId),
      { method: 'PUT', body },
    ),
  batchAddMembers: (kbId: string, body: KnowledgeBatchMembership) =>
    api<KnowledgeLibrary>(
      libraryPath(kbId) + '/members/batch',
      { method: 'POST', body },
    ),
  undoMember: (kbId: string, userId: string, rev: number) =>
    api<KnowledgeLibrary>(
      libraryPath(kbId) + '/members/' + encodeURIComponent(userId) + '/undo',
      { method: 'POST', body: { rev } },
    ),
  listDocuments: (kbId: string, params: KnowledgeDocumentFilters = {}, signal?: AbortSignal) =>
    api<KnowledgeDocumentPage>(pathWith(libraryPath(kbId) + '/documents', {
      offset: params.offset ?? 0,
      limit: params.limit ?? 20,
      q: params.q,
      file_type: params.file_type,
    }), { signal }),
  getDocument: (kbId: string, documentId: string, signal?: AbortSignal) =>
    api<KnowledgeDocument>(documentPath(kbId, documentId), { signal }),
  removeDocument: (kbId: string, documentId: string, rev: number) =>
    api<KnowledgeDocument>(documentPath(kbId, documentId), {
      method: 'DELETE',
      body: { rev },
    }),
  admitDocument: (kbId: string, body: AdmitKnowledgeDocument, idempotencyKey: string) =>
    api<KnowledgeDocumentReceipt>(libraryPath(kbId) + '/documents', {
      method: 'POST',
      body,
      headers: { 'Idempotency-Key': idempotencyKey },
    }),
};

export const privateAssetsApi = {
  list: (params: PrivateAssetFilters = {}, signal?: AbortSignal) =>
    api<PrivateAssetPage>(pathWith('/private-assets', {
      offset: params.offset ?? 0,
      limit: params.limit ?? 20,
      q: params.q,
      kb_id: params.kb_id,
    }), { signal }),
  get: (assetId: string, kbId?: string, signal?: AbortSignal) =>
    api<PrivateAsset>(pathWith(assetPath(assetId), { kb_id: kbId }), { signal }),
};

export function idempotencyKey() {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID();
  }
  return `kb-${Date.now()}-${Math.random().toString(36).slice(2, 14)}`;
}

/** V5 consumers that adopt the newer module path keep the established client name. */
export const knowledgeBasesApi = knowledgeApi;
