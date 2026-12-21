import { api, pathWith } from './client';
import type { TaskRunSummary } from './taskCenter';

export type FreshnessStatus =
  | 'CURRENT'
  | 'OUTDATED'
  | 'UPDATING'
  | 'PARTIAL'
  | 'FAILED'
  | 'NO_CHUNK_BUILD';

export interface EmbeddingProfileView {
  profile_key: string;
  identity: string;
  provider: string;
  provider_display_name: string;
  model: string;
  display_name: string;
  revision: string;
  revision_status: string;
  dimension: number;
  metric: 'cosine' | 'l2' | 'ip';
  binding_revision: number;
  target_space: string;
  contract_version: string;
  is_default: boolean;
}

export interface RerankerOptionView {
  display_name: string;
  model: string;
  available: boolean;
  reason: string | null;
}

export interface ChunkBuildOption {
  build_id: string;
  build_code: string;
  label: string;
  strategy_id: string;
  strategy_display_name: string;
  strategy_revision: string;
  chunk_count: number;
  verification_state: string;
  created_at: string;
  is_effective: boolean;
  embedding_count: number;
}

export interface EmbeddingOption {
  embedding_id: string;
  build_id: string;
  profile_key: string;
  label: string;
  provider: string;
  provider_display_name: string;
  model: string;
  revision: string;
  revision_status: string;
  dimension: number;
  metric: 'cosine' | 'l2' | 'ip';
  created_at: string;
  embedding_state: string;
  resource_state: string;
  index_state: string;
  index_version_id: string;
  index_label: string;
  index_dimension: number;
  searchable: boolean;
  is_default_profile: boolean;
}

export interface BuildFreshness {
  build_id: string;
  build_code: string;
  label: string;
  strategy_id: string;
  strategy_revision: string;
  chunk_count: number;
  state: string;
  embedding_ready: boolean;
  dense_ready: boolean;
  current_ready: boolean;
  reason: string | null;
}

export interface DocumentFreshness {
  current_source_version_id?: string | null;
  completed_stage?: import('./documentManagement').TargetStage | null;
  document_id: string;
  status: FreshnessStatus;
  default_profile: EmbeddingProfileView | null;
  default_profile_error: string | null;
  effective_build_count: number;
  covered_build_count: number;
  missing_embedding_count: number;
  milvus_not_ready_count: number;
  required_kb_count: number;
  last_updated_at: string | null;
  latest_refresh_run_number: number | null;
  latest_refresh_state: string | null;
  latest_refresh_error: string | null;
  active_refresh_run_number: number | null;
  builds: BuildFreshness[];
}

export type RetrievalMode = 'dense' | 'lexical' | 'hybrid';
export interface RetrievalParameters {
  dense_top_k: number;
  lexical_top_k: number;
  fusion_top_k: number;
  rrf_k: number;
  top_n: number;
  min_rerank_score: number | null;
  rerank: boolean | null;
}
export interface RetrievalDefaults extends RetrievalParameters {
  default_mode: RetrievalMode;
  modes: RetrievalMode[];
}
export interface RetrievalOptions {
  modes?: RetrievalMode[];
  defaults?: RetrievalDefaults;
}
export interface RetrievalExecution {
  actual_mode?: RetrievalMode;
  degraded_reason?: string | null;
  insufficient_evidence?: boolean;
  diagnostics?: {
    timings_ms: Record<string, number>;
    before_limit: number;
    after_limit: number;
    duplicates: number;
  };
}
type RetrievalQuery = Partial<RetrievalParameters> & { mode?: RetrievalMode; top_k: number; top_n: number };

export interface DocumentRetrievalOptions extends RetrievalOptions {
  document_id: string;
  document_name: string;
  current_source_version_id: string | null;
  builds: ChunkBuildOption[];
  default_profile: EmbeddingProfileView | null;
  default_profile_error: string | null;
  freshness: DocumentFreshness;
  reranker: RerankerOptionView | null;
}

export interface BuildEmbeddingsResponse {
  build_id: string;
  build: {
    label?: string;
    strategy_id?: string;
    strategy_revision?: string;
    chunk_count?: number;
  } | null;
  items: EmbeddingOption[];
  unavailable_count: number;
}

export interface RetrievalResultItem {
  rank: number;
  score: number;
  vector_score: number | null;
  source_kb_ids?: string[];
  source_version_id?: string | null;
  pages?: number[];
  heading_path?: string[];
  dense_rank?: number | null;
  lexical_rank?: number | null;
  rrf_rank?: number | null;
  lexical_score?: number | null;
  rrf_score?: number | null;
  rerank_score: number | null;
  document_id: string;
  document_code: string;
  document_name: string;
  display_title?: string | null;
  chunk_id: string;
  seq: number;
  text: string;
  build_id: string;
  build_label: string;
  build_strategy_id: string;
  build_strategy_revision: string;
  embedding_id: string;
  embedding_label: string;
  embedding_profile_key: string;
  embedding_provider: string;
  embedding_model: string;
  embedding_dimension: number;
  index_version_id: string;
  index_label: string;
  index_state: string;
  source_kbs: string[];
}

export interface DocumentRetrievalSearchResult extends RetrievalExecution {
  document_id: string;
  document_code: string;
  document_name: string;
  build_id: string;
  embedding_profile: EmbeddingProfileView;
  top_k: number;
  top_n: number;
  unique_candidate_count: number;
  items: RetrievalResultItem[];
  reranked: boolean;
  reranker_status: string;
  reranker_model: string | null;
  reranker_error: string | null;
}

export interface RetrievalCoverage {
  selected_kb_count: number;
  authorized_document_count: number;
  with_embedding_document_count: number;
  missing_embedding_document_count: number;
  milvus_not_ready_document_count: number;
  searchable_document_count: number;
  no_chunk_build_document_count: number;
}

export interface RetrievalConsoleKB {
  id: string;
  name: string;
  visibility: string;
  confidential: boolean;
  scope: string;
}

export interface ChunkerOption {
  strategy_id: string;
  display_name: string;
  strategy_revision: string;
}

export interface RetrievalConsoleOptions extends RetrievalOptions {
  knowledge_bases: RetrievalConsoleKB[];
  embedding_profiles: EmbeddingProfileView[];
  default_profile_key: string | null;
  default_profile_error: string | null;
  chunkers: ChunkerOption[];
  reranker: RerankerOptionView | null;
}

export interface RetrievalConsoleCoverage {
  profile: EmbeddingProfileView;
  chunker_id: string | null;
  coverage: RetrievalCoverage;
}

export interface RetrievalConsoleSearchResult extends RetrievalExecution {
  diversified?: boolean;
  profile: EmbeddingProfileView;
  chunker_id: string;
  coverage: RetrievalCoverage;
  top_k: number;
  top_n: number;
  unique_candidate_count: number;
  items: RetrievalResultItem[];
  reranked: boolean;
  reranker_status: string;
  reranker_model: string | null;
  reranker_error: string | null;
  message: string | null;
}

export interface EmbeddingRefreshResponse {
  action: 'embedding_refresh' | 'already_running' | 'already_current';
  run: TaskRunSummary | null;
  target_profile: EmbeddingProfileView | null;
  missing_build_count: number;
  total_build_count: number;
  message: string | null;
}

const documentPath = (documentId: string) =>
  `/v5/documents/${encodeURIComponent(documentId)}`;

export const v5RetrievalApi = {
  documentOptions: (documentId: string, kbId?: string, signal?: AbortSignal) =>
    api<DocumentRetrievalOptions>(
      pathWith(`${documentPath(documentId)}/retrieval/options`, { kb_id: kbId }),
      { signal },
    ),

  buildEmbeddings: (
    documentId: string,
    buildId: string,
    kbId?: string,
    signal?: AbortSignal,
  ) =>
    api<BuildEmbeddingsResponse>(
      pathWith(
        `${documentPath(documentId)}/retrieval/builds/${encodeURIComponent(buildId)}/embeddings`,
        { kb_id: kbId },
      ),
      { signal },
    ),

  searchDocument: (
    documentId: string,
    body: RetrievalQuery & {
      kb_id?: string;
      build_id: string;
      embedding_id: string;
      query: string;
    },
    signal?: AbortSignal,
  ) =>
    api<DocumentRetrievalSearchResult>(
      `${documentPath(documentId)}/retrieval/search`,
      { method: 'POST', body, signal, timeout: 180000 },
    ),

  freshness: (documentId: string, kbId?: string, signal?: AbortSignal) =>
    api<DocumentFreshness>(
      pathWith(`${documentPath(documentId)}/embedding-freshness`, { kb_id: kbId }),
      { signal },
    ),

  startEmbeddingRefresh: (documentId: string, kbId?: string) =>
    api<EmbeddingRefreshResponse>(
      pathWith(`${documentPath(documentId)}/embedding-refresh`, { kb_id: kbId }),
      { method: 'POST', timeout: 30000 },
    ),

  consoleOptions: (signal?: AbortSignal) =>
    api<RetrievalConsoleOptions>('/v5/retrieval/console/options', { signal }),

  consoleCoverage: (
    body: { kb_ids: string[]; profile_key: string; chunker_id?: string | null },
    signal?: AbortSignal,
  ) =>
    api<RetrievalConsoleCoverage>('/v5/retrieval/console/coverage', {
      method: 'POST',
      body,
      signal,
    }),

  consoleSearch: (
    body: RetrievalQuery & {
      diversify_documents?: boolean;
      kb_ids: string[];
      profile_key: string;
      chunker_id: string;
      query: string;
    },
    signal?: AbortSignal,
  ) =>
    api<RetrievalConsoleSearchResult>('/v5/retrieval/console/search', {
      method: 'POST',
      body,
      signal,
      timeout: 180000,
    }),
};
