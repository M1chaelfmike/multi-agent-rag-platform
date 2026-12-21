import { api, pathWith } from './client';

export type ChatKey = 'intent' | 'rewrite' | 'evaluation' | 'generation' | 'verification' | 'direct';
export type AgentRole = 'orchestrator' | 'research' | 'analysis';
export interface AgentMeta {
  task_id: string; plan_version: number; parent_id: string | null; depends_on: string[];
  goal: string; refs: number[]; documents: string[];
}
export interface AgentTask extends Omit<AgentMeta, 'plan_version' | 'parent_id'> { role: AgentRole }
export interface AgentTool { name: string; input: Json; output: Json }
export interface AgentOutput {
  source_scope?: SourceScope;
  documents?: Json[];
  coverage?: { id: string; name: string; tasks: string[]; evidence: number[]; citations: number[]; missing?: boolean }[];
  summary: string; refs: number[]; gaps: string[]; tools: AgentTool[];
  action?: string; reason?: string; plan?: string[]; tasks?: AgentTask[];
}
export type PromptKey = AgentRole | ChatKey | 'correction' | 'system';
export type NodeKey = AgentRole | ChatKey | 'route' | 'retrieval' | 'rerank' | 'context' | 'system'
  | 'clarify' | 'unsupported' | 'insufficient';
export type RunStatus = 'queued' | 'running' | 'cancelling' | 'completed' | 'failed' | 'cancelled';
export type Source = 'RAG' | 'LLM' | 'LLM_FALLBACK' | 'SYSTEM' | 'INSUFFICIENT_EVIDENCE';
export type NodeStatus = 'running' | 'completed' | 'disabled' | 'skipped' | 'degraded' | 'failed' | 'cancelled';
export type EventKind = `run.${'queued' | 'started' | 'cancel_requested' | 'cancelled' | 'completed' | 'failed'}`
  | `node.${Exclude<NodeStatus, 'running'> | 'started' | 'progress' | 'delta' | 'retry'}`;
type Mode = 'dense' | 'lexical' | 'hybrid';
export type Json = string | number | boolean | null | Json[] | { [key: string]: Json };
export type Thinking = 'inherit' | 'enabled' | 'disabled' | 'provider_default';
export type Effort = 'low' | 'high' | 'max';
export interface ReasoningOptions {
  thinking?: Thinking;
  reasoning_effort?: Effort | 'inherit' | 'provider_default';
}
export interface GenerationCapabilities {
  adapter: string; features: Record<'reasoning' | 'json_object' | 'streaming', string>;
  can_enable: boolean; can_disable: boolean; reasoning_efforts: Effort[];
  temperature_conflict: boolean; thinking_on_by_default: boolean | null;
  max_output_tokens: number | null; timeout_seconds: number;
}
export interface ChatOptions extends ReasoningOptions {
  model_id: string | null; prompt: string | null; temperature: number | null; max_tokens: number | null;
  streaming?: boolean | null;
}
export interface WorkflowConfig extends ReasoningOptions {
  schema_version: 1;
  mode?: 'workflow' | 'agents';
  chat_model_id: string | null;
  reranker_model_id: string | null;
  nodes: Partial<Record<PromptKey, ChatOptions>>;
  rewrite_mode: 'disabled' | 'rewrite' | 'original_rewrite' | 'multi';
  max_queries: number;
  retrieval: {
    mode: Mode; top_k: number; fusion: 'rrf' | 'union'; rrf_k: number; hybrid_rrf_k: number;
    candidate_limit: number; profile_key: string | null;
  };
  rerank: {
    enabled: boolean; model_id: string | null; query: 'original' | 'rewrite'; top_n: number;
    threshold: number | null; allow_degraded: boolean;
  };
  context: { neighbors: boolean; before: number; after: number; budget: number; order: 'relevance' | 'document' };
  evaluation: 'rules' | 'llm' | 'hybrid' | 'generation'; no_score: 'rules' | 'llm';
  strategy: 'strict_rag' | 'rag_first' | 'hybrid_knowledge';
  allow_fallback: boolean; streaming: boolean; semantic_verification: boolean;
  failure_policy: 'report_only' | 'self_correction' | 'reject'; max_corrections: number;
}
type Patch<T> = T extends object ? { [K in keyof T]?: Patch<T[K]> } : T;
export type ManualKind = 'only_kb' | 'only_documents';
export interface SourceScope { kind: 'auto' | ManualKind; ids: string[] }
export interface SourceOption {
  id: string; title: string; filename: string; kb_names: string[]; description: string; keywords: string[];
}
export type Trial = { overrides?: Patch<WorkflowConfig>; source_scope?: SourceScope } & (
  { scheme_id: string; expected_row_version: number } | { scheme_id?: never; expected_row_version?: never });
export type RunCreate = Trial & { question: string };
export interface SchemeCreate { name: string; description?: string; config: WorkflowConfig }
export interface SchemeUpdate extends SchemeCreate { row_version: number }
export interface Scheme extends SchemeUpdate {
  scheme_id: string; description: string; created_by: string; created_name: string; updated_by: string;
  updated_name: string; created_at: string; updated_at: string;
}
export interface Binding {
  generation_capabilities?: GenerationCapabilities;
  registry_id: string; identity_id: string; provider: string; model: string; capability: 'chat' | 'reranker';
  provider_revision: number | null; revision: string | null; context_tokens: number | null;
  policy_digest: string; semantic_fingerprint: string; parameters?: Record<string, Json>;
}
export interface EmbeddingProfile {
  profile_key: string; identity: string; provider: string; model: string; revision: string;
  dimension: number; metric: string; target_space: string; binding_revision: number; contract_version: string;
}
export interface Snapshot {
  source_scope?: (SourceScope & { labels?: string[] }) | null;
  requested_generation?: Pick<WorkflowConfig, 'chat_model_id' | 'thinking' | 'reasoning_effort' | 'streaming' | 'nodes'> | null;
  prompt_ids: Record<Exclude<PromptKey, AgentRole>, string> & Partial<Record<AgentRole, string>>;
  graph_version: 's8.1' | 's8.1-f' | 's8.2'; config: WorkflowConfig; bindings: Partial<Record<PromptKey | 'rerank', Binding>>;
  scheme_name: string | null; row_version: number | null; retrieval_revision: number;
  allowed_modes: Mode[]; embedding_profiles: EmbeddingProfile[];
}
export interface Capabilities {
  default_chat_model_id?: string | null;
  graph_version: 's8.1' | 's8.1-f' | 's8.2'; executor_available: boolean; nodes: NodeKey[]; events: EventKind[];
  modes: Mode[]; defaults: WorkflowConfig; variables: Record<Exclude<PromptKey, AgentRole>, string[]> & Partial<Record<AgentRole, string[]>>;
  prompts: Record<Exclude<PromptKey, AgentRole>, string> & Partial<Record<AgentRole, string>>; generation_defaults: Partial<Record<PromptKey, [number, number | null]>>;
  prompt_ids: Record<Exclude<PromptKey, AgentRole>, string> & Partial<Record<AgentRole, string>>;
  inherits: Partial<Record<PromptKey, ChatKey>>;
  profiles: EmbeddingProfile[];
  models: { id: string; provider: string; display_name: string; purpose: 'chat' | 'reranker' | 'embedding';
    model: string; dimension: number | null; context_tokens: number | null; default: boolean;
    generation_capabilities?: GenerationCapabilities }[];
}
export interface Validation {
  valid: boolean; errors: { field: string; code: string }[]; snapshot: Snapshot;
}
export interface RunReceipt { run_id: string; status: RunStatus; last_seq: number; graph_version: 's8.1' | 's8.1-f' | 's8.2' }
export interface RunSummary extends Omit<RunReceipt, 'graph_version'> {
  graph_version?: Snapshot['graph_version'] | null;
  actor_id: string; scheme_id: string | null; source: Source | null; error_code: string | null;
  created_at: string; started_at: string | null; finished_at: string | null; cancel_requested_at: string | null;
  pruned_through: number; details_available: boolean;
}
interface Tokens {
  input_tokens: number | null; cached_input_tokens: number | null; output_tokens: number | null;
  reasoning_tokens: number | null; total_tokens: number | null; retry_count: number | null;
}
export interface Usage extends Tokens { attempts: number; logical_calls: number; missing_usage: number }
export interface RunDetail extends RunSummary {
  question: string | null; snapshot: Snapshot | null; result: Json; usage: Usage;
}
export interface NodeExecution {
  agent?: AgentMeta | null;
  execution_id: string; node_key: NodeKey; round_no: number; status: NodeStatus;
  started_at: string; finished_at: string | null; elapsed_ms: number | null; reason: string | null;
}
export interface ModelCall extends Tokens {
  attempt_id: string; logical_id: string; provider_id: string | null; model_id: string | null;
  model_name: string | null; purpose: string; called_at: string; success: boolean; estimated: boolean;
  latency_ms: number | null; ttft_ms: number | null; error_code: string | null;
}
export interface NodeDetail extends NodeExecution { inputs: Json; outputs: Json; calls: ModelCall[]; usage: Usage }
export interface WorkflowEvent {
  run_id: string; seq: number; kind: EventKind; execution_id: string | null; node_key: NodeKey | null;
  round_no: number | null; created_at: string;
  payload: { agent?: AgentMeta | null; text?: string; percent?: number; retry?: number; reason?: string | null;
    source?: Source | null; error_code?: string | null };
}
/** Zero-based Unicode code points [start, end) in the unmodified chunk text.
 * passage_start is relative to the merged body without citation or heading. */
export interface ChunkRange {
  chunk_id: string; start: number; end: number; passage_start?: number | null;
}
export function includedText(text: string, range: ChunkRange): string {
  const points = Array.from(text);
  if (!Number.isInteger(range.start) || !Number.isInteger(range.end) || range.start < 0
    || range.start >= range.end || range.end > points.length) throw new RangeError('Invalid chunk range');
  return points.slice(range.start, range.end).join('');
}
export interface Rank {
  query_id: string; space: string; rank: number; dense_rank: number | null; lexical_rank: number | null;
  dense_score: number | null; lexical_score: number | null; rrf_score: number | null;
  lexical_projection_id: string | null; embedding_id: string | null; index_version_id?: string | null;
}
export interface Provenance {
  ranks: Rank[]; chunk_ranges?: ChunkRange[];
  merged_chunks: string[]; hit_chunks: string[]; fusion_rank: number | null; fusion_score: number | null;
  rerank_rank: number | null; rerank_score: number | null; truncated: boolean;
}
export interface Evidence {
  display_title?: string | null;
  document_name?: string | null; kb_names?: string[];
  run_id: string; evidence_id: string; ref: number; document_id: string; source_version_id: string;
  markdown_id: string; build_id: string; chunk_id: string; seq: number; index_version_id: string; kb_ids: string[];
  provenance: Provenance;
  chunks: { chunk_id: string; seq: number; text: string; pages: number[] | null; heading_path: string[] | null; notes?: string[] }[];
}

const root = '/workflows';
function reference(ref: number) {
  if (!Number.isInteger(ref) || ref < 1 || ref > 2147483647) throw new RangeError('Invalid evidence reference');
  return ref;
}
export const formatCitations = (refs: readonly number[]) => refs.map(ref => `[${reference(ref)}]`).join('');
const scheme = (id: string) => root + '/schemes/' + encodeURIComponent(id);
const run = (id: string) => root + '/runs/' + encodeURIComponent(id);
export const workflows = {
  sources: (params: { kind: ManualKind; q: string; limit: number; offset: number }, signal: AbortSignal) =>
    api<{ items: SourceOption[]; total: number }>(pathWith(root + '/sources', params), { signal }),
  capabilities: () => api<Capabilities>(root + '/capabilities'),
  schemes: (offset = 0, limit = 50) => api<Scheme[]>(root + `/schemes?offset=${offset}&limit=${limit}`),
  scheme: (id: string) => api<Scheme>(scheme(id)),
  create: (body: SchemeCreate) => api<Scheme>(root + '/schemes', { body }),
  update: (id: string, body: SchemeUpdate) => api<Scheme>(scheme(id), { method: 'PUT', body }),
  copy: (id: string, name: string, row_version: number) => api<Scheme>(scheme(id) + '/copy', { body: { name, row_version } }),
  remove: (id: string, version: number) => api<void>(scheme(id) + '?row_version=' + version, { method: 'DELETE' }),
  validate: (body: Trial) => api<Validation>(root + '/validate', { body }),
  enqueue: (body: RunCreate, key: string) => api<RunReceipt>(root + '/runs', { body, headers: { 'Idempotency-Key': key } }),
  history: (offset = 0, limit = 50) => api<RunSummary[]>(root + `/runs?offset=${offset}&limit=${limit}`),
  detail: (id: string) => api<RunDetail>(run(id)),
  cancel: (id: string) => api<RunReceipt>(run(id) + '/cancel', { method: 'POST' }),
  nodes: (id: string) => api<NodeExecution[]>(run(id) + '/nodes'),
  node: (id: string, execution: string) => api<NodeDetail>(run(id) + '/nodes/' + encodeURIComponent(execution)),
  evidence: (id: string, ref: number) => api<Evidence>(run(id) + '/evidence/' + reference(ref)),
  eventsUrl: (id: string, after = 0) => '/api/v1' + run(id) + '/events?after=' + after,
};
