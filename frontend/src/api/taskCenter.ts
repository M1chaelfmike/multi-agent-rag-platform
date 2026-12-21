import type { Selection } from './chunking';
import { accountName } from './accountName';
import { api, pathWith } from './client';
import type { TargetStage } from './documentManagement';

export type ExecutableStage =
  | 'MARKDOWN'
  | 'VLM_CAPTION'
  | 'CHUNK'
  | 'EMBEDDING'
  | 'MILVUS'
  | 'PUBLISHED';
export type TaskDisplayStage =
  | 'UPLOAD'
  | 'MARKDOWN'
  | 'VLM_CAPTION'
  | 'CHUNK'
  | 'VECTOR_INDEX';
export type ExecutableTaskStage = Exclude<TaskDisplayStage, 'UPLOAD'>;
export type RunKind = 'bulk_update' | 'start' | 'continue' | 'reprocess' | 'document_ai';

// AI runs are independent of the upload and reprocessing stage selectors.
type RunStage = ExecutableStage | 'DOCUMENT_AI';
type TaskStage = TargetStage | 'DOCUMENT_AI';
export type ChainStatus =
  | 'pending_start'
  | 'queued'
  | 'running'
  | 'failed'
  | 'succeeded'
  | 'cancelled'
  | 'uploaded';

export type StageVisualState =
  | 'pre_completed'
  | 'pending'
  | 'queued'
  | 'running'
  | 'succeeded'
  | 'reused'
  | 'failed'
  | 'cancelled'
  | 'skipped'
  | 'uninvolved'
  | 'partial';

export interface ActorView {
  actor_type: string;
  actor_name: string | null;
  actor_employee_id: string | null;
}

export interface StageSegment {
  stage: TaskStage;
  state: StageVisualState;
  is_pre_stage: boolean;
  attempt_count: number;
  reused: boolean;
  reused_from_job_id: string | null;
  reused_from_run_number: number | null;
  artifact_count: number;
  started_at: string | null;
  finished_at: string | null;
  duration_ms: number | null;
  error_code: string | null;
  error_message: string | null;
  detail?: Record<string, unknown>;
}

export interface DisplayStageSegment extends Omit<StageSegment, 'stage'> {
  stage: TaskDisplayStage | 'DOCUMENT_AI';
  substages?: StageSegment[];
}

export interface TaskRunSummary {
  run_id: string;
  run_number: number;
  run_label: string;
  run_kind: RunKind;
  parent_run_id: string | null;
  parent_run_number: number | null;
  is_latest: boolean;
  start_stage: RunStage;
  target_stage: RunStage;
  current_stage: TaskStage;
  state: string;
  cancellation_requested: boolean;
  force_rebuild: boolean;
  attempt_count: number;
  initiator: ActorView;
  executor_type: string;
  executor_label: string;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  duration_ms: number | null;
  last_error: string | null;
  stages: StageSegment[];
  refresh?: EmbeddingRefreshRun | null;
}

export interface RefreshBuildProgress {
  build_id: string | null;
  build_code: string | null;
  label: string;
  strategy_id: string | null;
  strategy_revision: string | null;
  chunk_count: number;
  state: string;
  embedding_id: string | null;
  stored_object_id: string | null;
  message: string | null;
}

export interface EmbeddingRefreshRun {
  target_profile: Record<string, unknown> | null;
  target_profile_key: string | null;
  total_builds: number;
  completed_builds: number;
  pending_builds: number;
  reused_builds: number;
  builds: RefreshBuildProgress[];
  default_changed: boolean;
  current_default_matches: boolean;
  message: string | null;
  parent_run_number: number | null;
  updated_at: string | null;
}

export interface ProcessingChainSummary {
  chain_key: string;
  document_id: string;
  document_code: string;
  document_name: string;
  extension: 'pdf' | 'md';
  confidential: boolean;
  source_version_id: string;
  source_revision: number;
  source_version_label: string;
  upload_target_stage: TargetStage;
  target_stage: TaskStage;
  current_stage: TaskStage;
  status: ChainStatus;
  run_count: number;
  latest_run: TaskRunSummary | null;
  latest_ai_run?: TaskRunSummary | null;
  latest_initiator: ActorView | null;
  updated_at: string;
  uploaded_at: string;
  can_start: boolean;
  can_continue: boolean;
  can_retry: boolean;
  can_cancel: boolean;
  can_reprocess: boolean;
  can_publish: boolean;
  context_kb_id: string | null;
}

export interface TaskCenterStats {
  pending_start: number;
  queued: number;
  running: number;
  failed: number;
  succeeded: number;
}

export interface TaskChainListResponse {
  processing_defaults?: { target_stage: TargetStage; analyze_images: boolean } | null;
  items: ProcessingChainSummary[];
  total: number;
  stats: TaskCenterStats;
  maximum_open_stage: TargetStage;
}

export interface ProcessingChainDetailResponse {
  chain: ProcessingChainSummary;
  runs: TaskRunSummary[];
  maximum_open_stage: TargetStage;
}

export interface RunDetailResponse {
  run: TaskRunSummary;
  document_id: string;
  document_code: string;
  document_name: string;
  extension: 'pdf' | 'md';
  confidential: boolean;
  source_version_id: string;
  source_revision: number;
  source_version_label: string;
  upload_target_stage: TargetStage;
  context_kb_id: string | null;
  can_continue: boolean;
  can_retry: boolean;
  can_cancel: boolean;
  can_reprocess: boolean;
  can_publish: boolean;
  maximum_open_stage: TargetStage;
}

export interface RunAttempt {
  attempt_id: string;
  run_id: string;
  stage: RunStage;
  attempt_number: number;
  state: string;
  reused: boolean;
  reused_from_job_id: string | null;
  artifact_ids: string[];
  error_code: string | null;
  error_message: string | null;
  started_at: string;
  finished_at: string | null;
  duration_ms: number | null;
  executor_label: string;
}

export interface TaskEvent {
  event_id: string;
  document_id: string;
  source_version_id: string | null;
  run_id: string | null;
  run_number: number | null;
  stage: string | null;
  attempt_number: number | null;
  event_type: string;
  state: string;
  initiator: ActorView;
  executor_type: string;
  executor_label: string;
  duration_ms: number | null;
  error_code: string | null;
  error_message: string | null;
  detail: Record<string, unknown>;
  created_at: string;
}

export interface TaskArtifact {
  artifact_type: 'markdown' | 'chunk_build' | 'embedding' | 'milvus_resource' | 'index_version';
  artifact_id: string;
  label: string;
  stage: ExecutableStage;
  state: string;
  reused: boolean;
  reused_from_run_number: number | null;
  created_at: string | null;
  metadata: Record<string, unknown>;
}

export interface RunActionResponse {
  run: TaskRunSummary;
  action: 'start' | 'continue' | 'retry' | 'cancel' | 'reprocess';
}

export interface ChainListFilters {
  limit?: number;
  offset?: number;
  q?: string;
  status?: string;
  stage?: string;
  initiator?: string;
  run_number?: number;
  date_from?: string;
  date_to?: string;
}

const BASE = '/v5/tasks';

export const taskCenterApi = {
  listChains: (filters: ChainListFilters = {}, signal?: AbortSignal) =>
    api<TaskChainListResponse>(
      pathWith(`${BASE}/chains`, {
        limit: filters.limit,
        offset: filters.offset,
        q: filters.q,
        status: filters.status,
        stage: filters.stage,
        initiator: filters.initiator,
        run_number: filters.run_number,
        date_from: filters.date_from,
        date_to: filters.date_to,
      }),
      { signal },
    ),

  chainDetail: (documentId: string, sourceVersionId: string, signal?: AbortSignal) =>
    api<ProcessingChainDetailResponse>(`${BASE}/chains/${documentId}/${sourceVersionId}`, { signal }),

  runDetail: (runId: string, signal?: AbortSignal) =>
    api<RunDetailResponse>(`${BASE}/runs/${runId}`, { signal }),

  runStages: (runId: string, signal?: AbortSignal) =>
    api<StageSegment[]>(`${BASE}/runs/${runId}/stages`, { signal }),

  runAttempts: (runId: string, signal?: AbortSignal) =>
    api<RunAttempt[]>(`${BASE}/runs/${runId}/attempts`, { signal }),

  runEvents: (runId: string, signal?: AbortSignal) =>
    api<TaskEvent[]>(`${BASE}/runs/${runId}/events`, { signal }),

  runArtifacts: (runId: string, signal?: AbortSignal) =>
    api<TaskArtifact[]>(`${BASE}/runs/${runId}/artifacts`, { signal }),

  startRun: (body: { document_id: string; source_version_id: string; target_stage?: ExecutableStage; analyze_images?: boolean; chunkers?: Selection[] }) =>
    api<RunActionResponse>(`${BASE}/runs/start`, { method: 'POST', body }),

  continueRun: (runId: string, body: { target_stage?: ExecutableStage; analyze_images?: boolean; chunkers?: Selection[] } = {}) =>
    api<RunActionResponse>(`${BASE}/runs/${runId}/continue`, { method: 'POST', body }),

  retryRun: (runId: string) =>
    api<RunActionResponse>(`${BASE}/runs/${runId}/retry`, { method: 'POST' }),

  cancelRun: (runId: string) =>
    api<RunActionResponse>(`${BASE}/runs/${runId}/cancel`, { method: 'POST' }),

  reprocessRun: (runId: string, body: { start_stage?: ExecutableStage; target_stage?: ExecutableStage; analyze_images?: boolean; chunkers?: Selection[] } = {}) =>
    api<RunActionResponse>(`${BASE}/runs/${runId}/reprocess`, { method: 'POST', body }),
};

export const STAGE_LABELS: Record<TargetStage, string> = {
  UPLOAD: '上传',
  MARKDOWN: 'Markdown',
  VLM_CAPTION: '图片分析',
  CHUNK: 'Chunk',
  EMBEDDING: 'Embedding',
  MILVUS: 'Milvus',
  PUBLISHED: '已发布',
};

export const EXECUTABLE_STAGE_LIST: ExecutableStage[] = [
  'MARKDOWN',
  'VLM_CAPTION',
  'CHUNK',
  'EMBEDDING',
  'MILVUS',
  'PUBLISHED',
];

export const ALL_STAGES: TargetStage[] = ['UPLOAD', ...EXECUTABLE_STAGE_LIST];

export const TASK_STAGE_LABELS: Record<TaskDisplayStage, string> = {
  UPLOAD: '上传',
  MARKDOWN: 'Markdown',
  VLM_CAPTION: '图片分析',
  CHUNK: 'Chunk',
  VECTOR_INDEX: '向量索引',
};

export const VECTOR_SUBSTAGE_LABELS: Record<'EMBEDDING' | 'MILVUS' | 'PUBLISHED', string> = {
  EMBEDDING: '向量计算',
  MILVUS: '向量入库',
  PUBLISHED: '自动发布',
};

export const EXECUTABLE_TASK_STAGE_LIST: ExecutableTaskStage[] = [
  'MARKDOWN',
  'VLM_CAPTION',
  'CHUNK',
  'VECTOR_INDEX',
];

export const ALL_TASK_STAGES: TaskDisplayStage[] = ['UPLOAD', ...EXECUTABLE_TASK_STAGE_LIST];

export function toTaskStage(stage: TargetStage): TaskDisplayStage;
export function toTaskStage(stage: TaskStage): DisplayStageSegment['stage'];
export function toTaskStage(stage: TaskStage): DisplayStageSegment['stage'] {
  if (stage === 'EMBEDDING' || stage === 'MILVUS' || stage === 'PUBLISHED') {
    return 'VECTOR_INDEX';
  }
  return stage;
}

export function fromTaskStage(stage: TaskDisplayStage): TargetStage {
  if (stage === 'VECTOR_INDEX') return 'PUBLISHED';
  return stage as TargetStage;
}

export function fromExecutableTaskStage(stage: ExecutableTaskStage): ExecutableStage {
  if (stage === 'VECTOR_INDEX') return 'PUBLISHED';
  return stage as ExecutableStage;
}

export function maximumTaskStage(stage: TargetStage): TaskDisplayStage {
  const maximumIndex = ALL_STAGES.indexOf(stage);
  let resolved: TaskDisplayStage = 'UPLOAD';
  for (const candidate of ALL_TASK_STAGES) {
    const representative = fromTaskStage(candidate);
    if (ALL_STAGES.indexOf(representative) <= maximumIndex) resolved = candidate;
  }
  return resolved;
}

export const ALL_TASK_SLIDER_STAGES: TargetStage[] = ALL_TASK_STAGES.map(fromTaskStage);
export const TASK_SLIDER_LABELS: Partial<Record<TargetStage, string>> = {
  PUBLISHED: TASK_STAGE_LABELS.VECTOR_INDEX,
};

export function reprocessStartStage(stage: ExecutableTaskStage): ExecutableStage {
  if (stage === 'VECTOR_INDEX') return 'EMBEDDING';
  return stage as ExecutableStage;
}

export function taskStageLabel(stage: TargetStage | TaskDisplayStage): string {
  if (stage === 'EMBEDDING' || stage === 'MILVUS' || stage === 'PUBLISHED') {
    return TASK_STAGE_LABELS.VECTOR_INDEX;
  }
  return TASK_STAGE_LABELS[stage as TaskDisplayStage] ?? STAGE_LABELS[stage as TargetStage] ?? stage;
}

function mergeVectorStages(parts: StageSegment[]): DisplayStageSegment {
  const states = parts.map((part) => part.state);
  const involved = parts.filter((part) => part.state !== 'uninvolved');
  const completeStates = new Set<StageVisualState>(['succeeded', 'reused']);
  let state: StageVisualState;
  if (states.every((value) => value === 'uninvolved')) {
    state = 'uninvolved';
  } else if (involved.every(part => part.state === 'skipped')) {
    state = 'skipped';
  } else if (states.includes('failed')) {
    state = 'failed';
  } else if (states.includes('running')) {
    state = 'running';
  } else if (states.includes('queued')) {
    state = 'queued';
  } else if (states.includes('cancelled')) {
    state = 'cancelled';
  } else if (involved.length > 0 && involved.every((part) => part.state === 'reused')) {
    state = 'reused';
  } else if (
    involved.length === parts.length
    && involved.length > 0
    && involved.every((part) => completeStates.has(part.state))
  ) {
    state = 'succeeded';
  } else if (involved.some((part) => completeStates.has(part.state))) {
    state = 'partial';
  } else {
    state = 'pending';
  }

  const allReused = parts.length > 0 && parts.every((part) => part.state === 'reused');
  const sameReuseJob = allReused
    && parts.every((part) => part.reused_from_job_id === parts[0]?.reused_from_job_id);
  const sameReuseRun = allReused
    && parts.every((part) => part.reused_from_run_number === parts[0]?.reused_from_run_number);
  const failure = parts.find((part) => part.error_code || part.error_message);
  const timed = involved.filter(part => part.state !== 'skipped');
  const started = timed.map(part => part.started_at).filter((v): v is string => !!v)
    .sort((a, b) => Date.parse(a) - Date.parse(b));
  const finished = timed.map(part => part.finished_at).filter((v): v is string => !!v)
    .sort((a, b) => Date.parse(a) - Date.parse(b));
  const allFinished = timed.length > 0 && finished.length === timed.length;
  const elapsed = allFinished && started.length === timed.length
    ? Date.parse(finished[finished.length - 1]) - Date.parse(started[0]) : NaN;

  return {
    stage: 'VECTOR_INDEX',
    state,
    is_pre_stage: false,
    attempt_count: Math.max(0, ...parts.map((part) => part.attempt_count)),
    reused: allReused,
    reused_from_job_id: sameReuseJob ? parts[0]?.reused_from_job_id ?? null : null,
    reused_from_run_number: sameReuseRun ? parts[0]?.reused_from_run_number ?? null : null,
    artifact_count: parts.reduce((sum, part) => sum + part.artifact_count, 0),
    started_at: started[0] ?? null,
    finished_at: allFinished ? finished[finished.length - 1] ?? null : null,
    duration_ms: elapsed >= 0 ? elapsed : null,
    error_code: failure?.error_code ?? null,
    error_message: failure?.error_message ?? null,
    substages: parts,
  };
}

export function groupTaskStages(segments: StageSegment[]): DisplayStageSegment[] {
  const vectorParts = segments.filter(
    (segment) =>
      segment.stage === 'EMBEDDING'
      || segment.stage === 'MILVUS'
      || segment.stage === 'PUBLISHED',
  );
  const grouped: DisplayStageSegment[] = [];
  let vectorGrouped = false;
  for (const segment of segments) {
    if (
      segment.stage === 'EMBEDDING'
      || segment.stage === 'MILVUS'
      || segment.stage === 'PUBLISHED'
    ) {
      if (vectorGrouped) continue;
      vectorGrouped = true;
      grouped.push(mergeVectorStages(vectorParts));
      continue;
    }
    grouped.push({ ...segment, stage: segment.stage });
  }
  return grouped;
}

export function formatActor(actor?: { actor_type?: string | null; actor_name?: string | null } | null): string {
  if (!actor) return '—';
  if (actor.actor_type === 'system') return '系统';
  if (actor.actor_type === 'deleted') return '账号已删除';
  if (actor.actor_type === 'unknown') return '未知账号';
  return accountName(actor.actor_name);
}

export function formatDuration(ms?: number | null): string {
  if (ms === null || ms === undefined) return '—';
  if (ms < 1000) return `${ms} ms`;
  const sec = ms / 1000;
  if (sec < 60) return `${sec.toFixed(1)} s`;
  const min = Math.floor(sec / 60);
  const rem = Math.round(sec % 60);
  return `${min}m ${rem}s`;
}

export const EVENT_TYPE_LABELS: Record<string, string> = {
  upload: '原始文件上传',
  replace: '原始文件替换',
  'run.created': '创建处理 Run',
  'run.started': '开始执行 Run',
  'run.succeeded': 'Run 执行完成',
  'run.failed': 'Run 执行失败',
  'run.retried': '发起重试',
  'run.cancelled': 'Run 已取消',
  'run.cancellation_requested': '请求取消 Run',
  'stage.started': '阶段开始执行',
  'stage.succeeded': '阶段执行完成',
  'stage.reused': '复用历史产物',
  'stage.failed': '阶段执行失败',
  'index.published': '索引正式发布',
  'embedding_refresh.started': 'Embedding 补齐开始',
  'embedding_refresh.build.started': 'ChunkBuild 开始补齐',
  'embedding.refresh.completed': 'Embedding 生成完成',
  'embedding.refresh.failed': 'Embedding 生成失败',
  'embedding.reused': '复用已有 Embedding',
  'milvus.refresh.started': 'Milvus 写入开始',
  'milvus.refresh.completed': 'Milvus 写入完成',
  'milvus.refresh.failed': 'Milvus 写入失败',
  'milvus.reused': '复用已有 Milvus 资源',
  'embedding_refresh.completed': 'Embedding 更新完成',
  'embedding_refresh.failed': 'Embedding 更新失败',
};
