import { api, pathWith, uploadMultipart } from './client';

export type ProcessingStatus = 'processed' | 'stale' | 'unprocessed';

export interface StrategyConfig {
  strategy_id: string;
  display_name: string;
  strategy_revision: string;
}

export interface EmbeddingConfig {
  identity: string;
  display_name: string;
  provider: string;
  model: string;
  revision: string;
  dimension: number;
  metric: 'cosine' | 'l2' | 'ip';
  binding_revision: number;
  target_space: string;
}

export interface VlmModelConfig {
  id: string;
  display_name: string;
  api_model_name: string;
  provider_id: string;
  enabled: boolean;
}

export interface EnabledConfigurations {
  chunkers: StrategyConfig[];
  embeddings: EmbeddingConfig[];
  vlm_models?: VlmModelConfig[];
}

export interface DocumentCard {
  document_id: string;
  name: string;
  display_title?: string | null;
  extension: 'pdf' | 'md';
  size_bytes: number;
  confidential: boolean;
  latest_source_revision: number;
  updated_at: string;
  upload_state: 'uploaded';
  linked_kb_count: number | null;
  retrieval_enabled?: boolean | null;
}

export interface DocumentPage {
  items: DocumentCard[];
  total: number;
}

export interface DocumentCandidate {
  document_id: string;
  name: string;
  display_title?: string | null;
  extension: 'pdf' | 'md';
  size_bytes: number;
  confidential: boolean;
  latest_source_revision: number;
  updated_at: string;
}

export interface DocumentCandidatePage {
  items: DocumentCandidate[];
  total: number;
}

export interface DocumentLinkResult {
  document_id: string;
  kb_id: string;
  state: 'linked' | 'already_linked';
}

export interface SourceVersion {
  source_version_id: string;
  revision: number;
  filename: string;
  extension: 'pdf' | 'md';
  mime_type: string;
  size_bytes: number;
  sha256: string;
  target_stage: TargetStage;
  created_at: string;
  current: boolean;
}

export interface KBLink {
  kb_id: string;
  name: string;
  slug: string;
  visibility: string;
  kb_confidential: boolean;
  state: string;
  retrieval_enabled?: boolean;
}

export type TargetStage =
  | 'UPLOAD'
  | 'MARKDOWN'
  | 'VLM_CAPTION'
  | 'CHUNK'
  | 'EMBEDDING'
  | 'MILVUS'
  | 'PUBLISHED';

export interface DocumentPermissions {
  can_manage: boolean;
  can_manage_confidentiality: boolean;
  can_delete: boolean;
  can_update_embedding?: boolean;
}

export interface MatrixCell {
  chunker_id: string;
  chunker_revision: string;
  embedding_identity: string;
  status: ProcessingStatus;
  build_id: string | null;
  embedding_id: string | null;
  effective_index_version_id: string | null;
  source_revision: number | null;
}

export interface ProcessingMatrix {
  source_version_id: string;
  source_revision: number;
  cells: MatrixCell[];
}

export type DocumentAiField = 'title' | 'description' | 'keywords';

export interface DocumentAiInfo {
  title: string | null;
  description: string | null;
  keywords: string[] | null;
  protected_fields: DocumentAiField[];
  ai_fields: DocumentAiField[];
  model: string | null;
  generated_at: string | null;
  status: 'missing' | 'queued' | 'running' | 'completed' | 'failed' | 'stale' | 'restricted' | 'cancelled';
  error: string | null;
  revision: number;
  markdown_version_id: string | null;
  job_id: string | null;
  can_generate: boolean;
  can_edit: boolean;
}

export type DocumentAiPatch = Pick<DocumentAiInfo, 'revision' | 'markdown_version_id'>
  & Partial<Pick<DocumentAiInfo, DocumentAiField>>;

export interface DocumentAiBatch {
  document_ids: string[];
  kb_id?: string;
  mode: 'missing' | 'regenerate';
  dry_run: boolean;
}

export interface DocumentAiResult {
  total: number;
  eligible: number;
  skipped: number;
  items: { document_id: string; reason: string | null; job_id: string | null }[];
}

export interface DocumentDetail {
  document_id: string;
  name: string;
  display_title?: string | null;
  description?: string | null;
  ai_info?: DocumentAiInfo | null;
  extension: 'pdf' | 'md';
  mime_type: string;
  size_bytes: number;
  confidential: boolean;
  latest_source_revision: number;
  updated_at: string;
  upload_state: 'uploaded';
  upload_status: string;
  current_source: SourceVersion | null;
  knowledge_bases: KBLink[];
  permissions: DocumentPermissions;
}

export interface UploadResult {
  document_id: string;
  source_version_id: string;
  confidential: boolean;
  target_stage: TargetStage;
  upload_state: 'uploaded';
  upload_status: string;
  kb_ids: string[];
  auto_started?: boolean;
  run_id?: string | null;
  run_number?: number | null;
}

export interface ReplacementResult {
  document_id: string;
  source_version_id: string;
  target_stage: TargetStage;
  upload_state: 'uploaded';
  upload_status: string;
  auto_started?: boolean;
  run_id?: string | null;
  run_number?: number | null;
}

export interface UploadKBOption {
  kb_id: string;
  name: string;
  visibility: string;
  confidential: boolean;
}

export interface UploadOptions {
  processing_defaults?: { target_stage: TargetStage; analyze_images: boolean } | null;
  knowledge_bases: UploadKBOption[];
  can_confidential: boolean;
  maximum_open_stage: TargetStage;
  stages: TargetStage[];
}

export interface StructureSummary {
  version: string;
  count: number;
  pages: number[];
  warnings: string[];
  status: string;
}

export interface MarkdownVersion {
  structure?: StructureSummary | null;
  enhanced?: boolean;
  markdown_id: string;
  source_version_id: string;
  source_revision: number;
  kind: 'mineru' | 'direct_md' | 'vlm_captioned';
  created_at: string;
}

export interface ProjectionEmbedding {
  embedding_id: string;
  build_id: string;
  label: string;
  projection_version: string | null;
  created_at: string;
}

export interface ChunkProjection {
  embeddings?: ProjectionEmbedding[];
  status: 'preview' | 'verified' | 'persisted' | 'unavailable';
  retrieval_text: string | null;
  retrieval_text_hash: string | null;
  projection_version: string | null;
  char_count: number | null;
  byte_count: number | null;
  body_tokens?: number | null;
  retrieval_tokens?: number | null;
  token_count: number | null;
  token_source: string | null;
  warnings: string[];
  parameters: Record<string, unknown>;
  content_verified: boolean;
  embedding_id: string | null;
}

export interface ChunkItem {
  markdown_id?: string;
  source_version_id?: string;
  source_extension?: string;
  params?: Record<string, unknown>;
  span?: Record<string, unknown>;
  seq: number;
  chunk_id: string;
  text: string;
  metadata: Record<string, unknown>;
  build_id: string;
  strategy_id: string;
  strategy_revision: string;
  index_version_id: string;
  stale: boolean;
}

export interface ChunkPage {
  items: ChunkItem[];
  total: number;
  next_cursor: number | null;
  stale: boolean;
}

export interface HistoryAttempt {
  stage_row_id: string;
  attempt_row_id: string;
  stage: string;
  attempt_number: number;
  state: string;
  started_at: string | null;
  finished_at: string | null;
  duration_ms: number | null;
  error_code: string | null;
}

export interface HistoryEvent {
  source_version_id?: string | null;
  revision?: number | null;
  run_kind?: string | null;
  parent_job_id?: string | null;
  target_stage?: string | null;
  started_at?: string | null;
  finished_at?: string | null;
  skipped_stages?: string[] | null;
  attempts?: HistoryAttempt[] | null;
  event_id: string;
  kind: string;
  state: string;
  created_at: string;
  parent_id: string | null;
  actor_type?: string | null;
  actor_name?: string | null;
  actor_employee_id?: string | null;
  executor_type?: string | null;
  executor_label?: string | null;
  job_id?: string | null;
  run_number?: number | null;
  attempt_number?: number | null;
  stage?: string | null;
  duration_ms?: number | null;
  error_code?: string | null;
  error_message?: string | null;
  detail: Record<string, unknown>;
}

export interface BulkUpdateItem {
  document_id: string;
  update_job_id: string | null;
  missing: Array<Record<string, string>>;
  state: 'queued' | 'already_queued' | 'up_to_date' | 'failed';
  error: string | null;
}

export interface BulkUpdateResult {
  scanned: number;
  queued: number;
  up_to_date: number;
  items: BulkUpdateItem[];
}

export interface DeleteAccepted {
  job_id: string;
  document_id: string;
  state: string;
}

export interface DeleteStatus extends DeleteAccepted {
  attempt: number;
  last_error: string | null;
  resources: Array<Record<string, unknown>>;
  plan: Record<string, unknown>;
}

export interface RetrievalRequest {
  kb_id: string;
  chunker_id: string;
  embedding_identity: string;
  query: string;
  top_k: number;
}

export interface RetrievalHit {
  document_id: string;
  canonical_document_id: string;
  chunk_id: string;
  seq: number;
  text: string;
  score: number;
  index_version_id: string;
  build_id: string;
  embedding_id: string;
}

export interface RetrievalResult {
  kb_id: string;
  chunker_id: string;
  embedding_identity: string;
  index_versions: string[];
  available_documents: number;
  skipped_documents: string[];
  items: RetrievalHit[];
  message: string | null;
}

const documentPath = (documentId: string) =>
  '/v5/documents/' + encodeURIComponent(documentId);

const contextQuery = (kbId?: string) => kbId ? { kb_id: kbId } : {};

const sourceContentUrl = (documentId: string, sourceVersionId: string, kbId?: string) =>
  pathWith(`/api/v1${documentPath(documentId)}/source-versions/${encodeURIComponent(sourceVersionId)}/content`, contextQuery(kbId));

async function content(url: string, signal?: AbortSignal): Promise<Response> {
  const response = await fetch(url, {
    credentials: 'same-origin',
    signal,
  });
  if (!response.ok) {
    const payload = await response.json().catch(() => undefined) as { detail?: unknown } | undefined;
    throw new Error(typeof payload?.detail === 'string' ? payload.detail : `HTTP ${response.status}`);
  }
  return response;
}

export const documentManagementApi = {
  configurations: (signal?: AbortSignal, historical = false) =>
    api<EnabledConfigurations>('/v5/documents/configurations' + (historical ? '?historical=true' : ''), { signal }),
  uploadOptions: (signal?: AbortSignal) =>
    api<UploadOptions>('/v5/documents/upload-options', { signal }),
  list: (params: {
    limit?: number;
    offset?: number;
    q?: string;
    linkage?: 'unlinked';
    confidential?: boolean;
  } = {}, signal?: AbortSignal) =>
    api<DocumentPage>(pathWith('/v5/documents', {
      ...params,
      confidential: params.confidential === undefined ? undefined : String(params.confidential),
    }), { signal }),
  listByKb: (kbId: string, params: {
    limit?: number;
    offset?: number;
    q?: string;
    extension?: 'pdf' | 'md';
    confidential?: boolean;
  } = {}, signal?: AbortSignal) =>
    api<DocumentPage>(
      pathWith('/v5/kb/' + encodeURIComponent(kbId) + '/documents', {
        ...params,
        confidential: params.confidential === undefined ? undefined : String(params.confidential),
      }),
      { signal },
    ),
  documentCandidates: (
    kbId: string,
    params: {
      limit?: number;
      offset?: number;
      q?: string;
      extension?: 'pdf' | 'md';
    } = {},
    signal?: AbortSignal,
  ) =>
    api<DocumentCandidatePage>(
      pathWith(`/v5/kb/${encodeURIComponent(kbId)}/document-candidates`, {
        limit: params.limit,
        offset: params.offset,
        q: params.q,
        extension: params.extension,
      }),
      { signal },
    ),
  get: (documentId: string, kbId?: string, signal?: AbortSignal) =>
    api<DocumentDetail>(
      pathWith(documentPath(documentId), contextQuery(kbId)),
      { signal },
    ),
  updateAiInfo: (documentId: string, body: DocumentAiPatch, kbId?: string) =>
    api<DocumentAiInfo>(pathWith(documentPath(documentId) + '/ai-info', contextQuery(kbId)), { method: 'PATCH', body }),
  generateAiInfo: (body: DocumentAiBatch, signal?: AbortSignal) =>
    api<DocumentAiResult>('/v5/documents/ai-info/batch', { method: 'POST', body, signal, timeout: 120000 }),
  upload: (
    file: File,
    input: {
      kbIds: string[];
      confidential: boolean;
      targetStage: TargetStage;
      analyzeImages?: boolean;
    },
    onProgress: (value: number) => void,
    signal?: AbortSignal,
  ) => {
    const form = new FormData();
    form.append('file', file);
    for (const kbId of input.kbIds) form.append('kb_ids', kbId);
    form.append('confidential', String(input.confidential));
    form.append('target_stage', input.targetStage);
    if (input.analyzeImages !== undefined) form.append('analyze_images', String(input.analyzeImages));
    return uploadMultipart<UploadResult>('/v5/documents', form, onProgress, signal);
  },
  replace: (
    documentId: string,
    file: File,
    targetStage: TargetStage,
    kbId: string | undefined,
    onProgress: (value: number) => void,
    signal?: AbortSignal,
  ) => {
    const form = new FormData();
    form.append('file', file);
    form.append('target_stage', targetStage);
    if (kbId) form.append('kb_id', kbId);
    return uploadMultipart<ReplacementResult>(
      `${documentPath(documentId)}/replace`,
      form,
      onProgress,
      signal,
    );
  },
  remove: (documentId: string, signal?: AbortSignal) =>
    api<DeleteAccepted>(documentPath(documentId), { method: 'DELETE', signal }),
  deletion: (jobId: string, signal?: AbortSignal) =>
    api<DeleteStatus>(`/v5/document-deletions/${encodeURIComponent(jobId)}`, { signal }),
  retryDeletion: (jobId: string, signal?: AbortSignal) =>
    api<DeleteStatus>(
      `/v5/document-deletions/${encodeURIComponent(jobId)}/retry`,
      { signal },
    ),
  sourceVersions: (documentId: string, kbId?: string, signal?: AbortSignal) =>
    api<SourceVersion[]>(
      pathWith(`${documentPath(documentId)}/source-versions`, contextQuery(kbId)),
      { signal },
    ),
  sourceContentUrl,
  sourceContent: (
    documentId: string,
    sourceVersionId: string,
    kbId?: string,
    signal?: AbortSignal,
  ) => content(sourceContentUrl(documentId, sourceVersionId, kbId), signal),
  markdownVersions: (
    documentId: string,
    sourceVersionId?: string,
    kbId?: string,
    signal?: AbortSignal,
  ) =>
    api<MarkdownVersion[]>(
      pathWith(`${documentPath(documentId)}/markdown-versions`, {
        source_version_id: sourceVersionId,
        kb_id: kbId,
      }),
      { signal },
    ),
  markdownContent: (
    documentId: string,
    markdownId: string,
    kbId?: string,
    signal?: AbortSignal,
    raw = false,
  ) =>
    content(
      pathWith(`/api/v1${documentPath(documentId)}/markdown-versions/`
        + `${encodeURIComponent(markdownId)}/content`, { kb_id: kbId, raw: raw ? 'true' : undefined }),
      signal,
    ).then((response) => response.text()),
  regenerateCaptions: (
    documentId: string,
    body: { vlm_model_id?: string | null; target_stage?: TargetStage },
    kbId?: string,
  ) =>
    api<{ run: { job_id: string; run_number: number }; action: string }>(
      pathWith(`${documentPath(documentId)}/regenerate-captions`, { kb_id: kbId }),
      { method: 'POST', body },
    ),
  projection: (
    documentId: string, chunkId: string, buildId: string, embeddingId?: string,
    kbId?: string, signal?: AbortSignal,
  ) => api<ChunkProjection>(
    pathWith(`${documentPath(documentId)}/chunks/${encodeURIComponent(chunkId)}`, {
      build_id: buildId, embedding_id: embeddingId, kb_id: kbId,
    }), { signal },
  ),
  chunks: (
    documentId: string,
    chunkerId: string,
    cursor?: number,
    pageSize = 50,
    kbId?: string,
    signal?: AbortSignal,
    buildId?: string,
  ) =>
    api<ChunkPage>(
      pathWith(`${documentPath(documentId)}/chunks`, {
        chunker_id: chunkerId,
        build_id: buildId,
        cursor,
        page_size: pageSize,
        kb_id: kbId,
      }),
      { signal },
    ),
  history: (documentId: string, kbId?: string, signal?: AbortSignal) =>
    api<HistoryEvent[]>(
      pathWith(`${documentPath(documentId)}/history`, contextQuery(kbId)),
      { signal },
    ),
  linkKb: (documentId: string, kbId: string, signal?: AbortSignal) =>
    api<DocumentLinkResult>(
      `${documentPath(documentId)}/kb/${encodeURIComponent(kbId)}`,
      { method: 'POST', signal },
    ),
  unlinkKb: (documentId: string, kbId: string, signal?: AbortSignal) =>
    api<void>(
      `${documentPath(documentId)}/kb/${encodeURIComponent(kbId)}`,
      { method: 'DELETE', signal },
    ),
  setRetrievalEnabled: (
    documentId: string,
    kbId: string,
    retrievalEnabled: boolean,
  ) =>
    api<DocumentDetail>(`${documentPath(documentId)}/retrieval`, {
      method: 'PATCH',
      body: { kb_id: kbId, retrieval_enabled: retrievalEnabled },
    }),
  updateConfidentiality: (documentId: string, confidential: boolean, kbId?: string) =>
    api<DocumentDetail>(`${documentPath(documentId)}/confidentiality`, {
      method: 'PATCH',
      body: { confidential, kb_id: kbId ?? null, confirm: true },
    }),
  retrieve: (body: RetrievalRequest, signal?: AbortSignal) =>
    api<RetrievalResult>('/v5/retrieval/search', {
      body,
      signal,
      timeout: 180000,
    }),
};
