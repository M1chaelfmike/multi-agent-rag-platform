export interface Page<T> { items: T[]; total: number; offset: number; limit: number }
export interface PaginationParams { offset?: number; limit?: number }
export interface KnowledgeBase {
  id: string; name: string; description: string | null; status: 'active' | 'archived';
  created_at: string; updated_at: string;
}
export type KnowledgeBaseEdit = Pick<KnowledgeBase, 'name' | 'description'> & Partial<Pick<KnowledgeBase, 'status'>>;
export interface LibraryDocument {
  id: string; source_file_id: string; title: string | null; original_filename: string | null;
  size_bytes: number; sha256: string; storage_status: string; authors: unknown[];
  doi: string | null; language: string | null; document_type: string; page_count: number | null;
  created_at: string; updated_at: string;
  latest_run_status?: RunStatus | null; latest_chunk_count?: number | null;
}
export type DocumentEdit = Pick<LibraryDocument, 'title' | 'language' | 'doi'>;
export type Provider = 'local' | 'cloud' | 'deepseek';
export type RegistryCapability = 'chat' | 'vlm_caption' | 'embedding' | 'reranker';
export type ModelFeature = 'tool_calling' | 'json_object' | 'json_schema' | 'reasoning' | 'streaming';
export interface ModelVerification {
  status: string;
  checked_at?: string | null;
  method?: string | null;
  error?: string | null;
  requires_reverification?: boolean;
  can_verify?: boolean;
  probe_version?: string | null;
  request_count?: number | null;
}
export type Purpose = RegistryCapability | 'answer_llm';
export interface ProviderInfo {
  id: string;
  display_name: string;
  kind: 'local' | 'cloud';
  enabled: boolean;
  adapter: string;
  capabilities: string[];
  capability_status: Record<string, string>;
  available?: boolean;
  errors?: string[];
  registered_models_count?: number;
  bound_knowledge_bases_count?: number;
  affected_models?: {
    id: string;
    capability: RegistryCapability;
    api_model_name: string;
    display_name: string;
    enabled: boolean;
    visible: boolean;
  }[];
}
export interface ModelMetadata {
  features?: Partial<Record<ModelFeature, string>>;
  max_output_tokens?: number;
  input_modalities?: ('text' | 'image')[];
  reasoning_efforts?: ('low' | 'high' | 'max')[];
  generation_parameters?: string[];
  dimension?: number | null;
  context_tokens?: number | null;
  model_revision?: string | null;
  vector_contract?: string | null;
}
export interface ModelSelection { provider: Provider; model: string }
export type CaptionLanguage = 'auto' | 'en' | 'zh';
export interface ModelSnapshot extends ModelSelection {
  dimension?: number | null; purpose?: Purpose; concurrency?: number; retries?: number;
  caption_language?: CaptionLanguage; regenerated_from_run_id?: string;
  registry_id?: string; fingerprint_version?: number; fingerprint?: string;
}
export interface RegisteredModel extends ModelSnapshot {
  identity_id?: string;
  global_enabled?: boolean;
  purpose: Purpose; status: string; enabled: boolean; default: boolean; error: string | null;
  paired_reranker: string | null; context_tokens: number | null;
  id?: string; provider_id?: string; capability?: RegistryCapability; api_model_name?: string;
  display_name?: string; is_default?: boolean; configured_enabled?: boolean; visible?: boolean;
  selectable?: boolean; usable_for_existing?: boolean; lifecycle_state?: 'enabled' | 'hidden' | 'disabled' | 'legacy';
  origin?: string; provider_error?: string | null; verification_status?: string;
  verification_error?: string | null; verified_at?: string | null; row_version?: number;
  verification?: ModelVerification;
  feature_verification?: Partial<Record<ModelFeature, ModelVerification>>;
  verifying_feature?: ModelFeature | null;
  addable_features?: ModelFeature[];
  model_metadata?: ModelMetadata;
}
export interface ModelDisableImpact {
  dry_run: boolean;
  model_id: string;
  provider_id: string;
  api_model_name: string;
  display_name: string;
  capability: RegistryCapability;
  currently_enabled: boolean;
  visible: boolean;
  is_default: boolean;
  global_default_slots?: string[];
  row_version: number;
  impact_digest: string;
  counts: {
    bound_knowledge_bases: number;
    active_vector_indexes: number;
    processing_runs_total: number;
    active_processing_runs: number;
    failed_processing_runs: number;
    completed_processing_runs: number;
    queued_index_jobs: number;
    running_index_jobs: number;
    active_index_jobs: number;
    active_rebuild_jobs: number;
    pending_auto_index_requests: number;
    other_dependent_tasks: number;
    agent_node_profiles?: number;
  };
  bound_knowledge_bases: { id: string; name: string; status: string }[];
  blocked_capabilities: string[];
  preserved_capabilities: string[];
  warnings: string[];
}
export interface ModelAvailabilityStatus {
  available: boolean;
  code: string | null;
  lifecycle_state: 'enabled' | 'hidden' | 'disabled' | 'legacy' | 'unbound' | 'off';
  model_id: string | null;
  provider_id: string | null;
  capability: RegistryCapability;
  provider_error: string | null;
  recovery_action: string | null;
  message: string | null;
}
export interface KbModelAvailability {
  embedding: ModelAvailabilityStatus;
  reranker: ModelAvailabilityStatus;
  operations: {
    vector_search: boolean;
    hybrid_search: boolean;
    keyword_search: boolean;
    rerank: boolean;
    indexing: boolean;
  };
}
export interface ModelUnavailableDetail {
  code: string;
  error_code: string;
  model_id: string | null;
  provider_id: string | null;
  capability: RegistryCapability;
  affected_operation: string;
  recovery_action: string;
  message: string;
  provider_error?: string;
}
export interface ModelDraftInput {
  identity_id?: string;
  provider_id: string;
  capability: RegistryCapability;
  api_model_name: string;
  display_name: string;
  model_metadata?: Omit<ModelMetadata, 'dimension'>;
}
export interface ModelPatchInput {
  row_version: number;
  display_name?: string;
  enabled?: boolean;
  visible?: boolean;
  model_metadata?: Omit<ModelMetadata, 'dimension'>;
  add_feature?: ModelFeature;
  confirm_disable?: boolean;
  expected_impact_digest?: string;
}
export interface ModelDefaultInput {
  row_version: number;
  is_default: boolean;
}
export type GlobalDefaultStatus = 'available' | 'warning' | 'unavailable';
export interface GlobalSingleDefaultSlot {
  slot: 'chat' | 'vlm_caption';
  configured: boolean;
  source: 'global' | 'inherited' | 'unconfigured';
  status: GlobalDefaultStatus;
  code: string | null;
  reason: string;
  consumer_note: string;
  provider_id: string | null;
  provider_display_name: string | null;
  model: RegisteredModel | null;
}
export interface GlobalKbComponentStatus {
  status: GlobalDefaultStatus;
  code: string | null;
  reason: string;
  model: RegisteredModel;
}
export interface GlobalKnowledgeBaseDefaultSlot {
  slot: 'knowledge_base';
  configured: boolean;
  source: 'global' | 'inherited' | 'legacy_provider_default' | 'unconfigured';
  status: GlobalDefaultStatus;
  code: string | null;
  reason: string;
  consumer_note: string;
  provider_id: string | null;
  provider_display_name: string | null;
  embedding: GlobalKbComponentStatus | null;
  reranker: GlobalKbComponentStatus | null;
}
export interface GlobalDefaultModelsResponse {
  row_version: number;
  updated_by: string | null;
  updated_at: string | null;
  chat: GlobalSingleDefaultSlot;
  vlm_caption: GlobalSingleDefaultSlot;
  knowledge_base: GlobalKnowledgeBaseDefaultSlot;
  legacy_compatibility?: {
    retrieval_default_provider_id: string;
    has_ambiguous_provider_defaults: Record<'chat' | 'vlm_caption' | 'knowledge_base', boolean>;
  };
}
export interface GlobalSingleDefaultInput {
  row_version: number;
  model_id: string | null;
}
export interface GlobalKnowledgeBaseDefaultInput {
  row_version: number;
  embedding_model_id: string | null;
  reranker_model_id: string | null;
}
export interface ModelVerifyResponse {
  model: RegisteredModel;
  request_id: string;
  attempt: { status: string; error: string | null; dimension?: number; default_cleared?: boolean };
}
export interface ModelRegistryEvent {
  id: string;
  event_type: string;
  actor: string;
  request_id: string;
  details: Record<string, unknown>;
  created_at: string;
}
export interface AdminSessionStatus {
  configured: boolean;
  authenticated: boolean;
  actor: string | null;
  auth_mode: 'session' | 'bearer' | null;
}
export interface SearchConfigDefaults {
  default_mode: SearchMode;
  candidate_top_k: number;
  keyword_top_k: number;
  final_top_k: number;
  rrf_k: number;
  max_candidate_top_k: number;
  max_keyword_top_k: number;
  max_final_top_k: number;
  max_query_chars: number;
  rerank_max_candidates: number;
}
export interface RetrievalDefaults {
  provider: Provider;
  embedding: ModelSnapshot | null;
  reranker: ModelSnapshot | null;
  error: string | null;
  search?: SearchConfigDefaults;
}
export interface RerankerBinding { model_id: string | null; model: RegisteredModel | null; version: number; source: string }
export type EmbeddingSelection = ModelSelection & { reranker_model_id?: string | null };
export type CaptionConfig = ModelSelection & { concurrency?: number; retries?: number };
export interface UploadResult { batch_id: string; total_documents: number; processing_status: 'queued' }
export type RunStatus = 'queued' | 'running' | 'completed' | 'failed' | 'interrupted' | 'cancelled';
export interface ProcessingRun {
  id: string; document_id: string; document_title?: string | null; status: RunStatus;
  quality_status: string | null; error_message: string | null; can_retry: boolean;
  attempt_count: number; max_attempts: number; created_at: string; finished_at: string | null;
  next_retry_at: string | null; current_stage?: string | null; model_config?: ModelSnapshot | null;
  started_at?: string | null; updated_at?: string;
  kb_names?: string[];
  caption_regeneration_image_count?: number | null;
  auto_index?: AutoIndexRequest[];
  stage_timings_ms?: Record<string, number>;
  image_progress?: { total_images?: number; completed_images?: number; failed_images?: number } | null;
}
export interface AutoIndexRequest {
  kb_id: string; run_id: string; job_id: string | null; status: string; reason: string | null;
  phase: string | null; processing_status: RunStatus; chunk_build_status: string;
  retrieval_ready: boolean; can_retry: boolean; config: ModelSnapshot | null;
}
export interface ChunkBuild { id: string; chunker_version: string; chunk_count: number; config_sha256: string; block_counts?: Record<string, number> }
export interface RunContent {
  markdown: string; document_id: string; artifact_id: string; chunk_builds: ChunkBuild[];
  integrity?: { image_count: number | null; table_count: number | null };
}
export interface Chunk {
  id: string; chunk_index: number; chunk_text: string; heading_path: string[]; block_kinds: string[];
  source_start_line: number; source_end_line: number; content_sha256?: string; char_count?: number; is_oversized?: boolean;
}
export interface VectorIndex {
  id: string; document_id: string; chunk_build_id: string; collection_name: string;
  chunk_count: number; status: string; vector_scope_id: string; model_config: ModelSnapshot;
}
export interface Rebuild {
  id: string; status: string; completed_chunks: number; total_chunks: number; documents: number;
  error_code: string | null; created_at: string; updated_at: string; target: ModelSnapshot;
}
export interface EmbeddingState { binding: ModelSnapshot | null; indexed_documents: number; rebuild: Rebuild | null;
  reranker_binding?: RerankerBinding | null; legacy_binding?: boolean; embedding_model?: RegisteredModel | null;
  availability?: KbModelAvailability;
}
export interface IndexJob {
  id: string; kb_id: string; run_id: string; chunk_build_id: string; document_id?: string; source_file_id?: string;
  status: string; phase: string; completed_chunks: number; total_chunks: number;
  error_code: string | null; created_at: string; updated_at: string; config: ModelSnapshot;
  timings_ms?: Record<string, number> | null;
}
export interface Compatibility { state: 'rebuild_required' | 'compatible' | 'ready_to_index' | 'kb_model_conflict'; index: VectorIndex | null }
export type SearchMode = 'vector' | 'keyword' | 'hybrid';
export interface SearchParams {
  query: string; final_top_k: number; candidate_top_k?: number; reranker?: ModelSelection;
  rerank_mode?: 'default' | 'off' | 'override'; reranker_model_id?: string;
  allow_reranker_degradation?: boolean;
  mode?: SearchMode; keyword_top_k?: number; rrf_k?: number;
}
export interface Match {
  chunk_id: string; chunk_index: number; chunk_build_id: string; document_id: string; rank: number; vector_rank?: number;
  vector_score?: number; keyword_rank?: number; keyword_score?: number; fusion_rank?: number; fusion_score?: number;
  rerank_score: number | null; text: string; heading_path: string[]; block_kinds: string[];
  source_start_line: number; source_end_line: number; document_title?: string;
}
export interface SearchResult {
  matches: Match[]; candidate_count: number; ready_index_count: number; reranker: ModelSnapshot | null; result: string;
  embedding_config?: ModelSnapshot | null;
  reranked?: boolean;
  reranker_degraded?: boolean;
  reranker_status?: 'applied' | 'off' | 'degraded_unavailable';
  reranker_unavailable?: ModelUnavailableDetail | null;
  mode?: SearchMode; timings_ms?: Record<string, number>; dense_candidate_count?: number; keyword_candidate_count?: number;
}
