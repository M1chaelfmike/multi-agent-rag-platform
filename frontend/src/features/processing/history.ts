import type { HistoryAttempt, HistoryEvent } from '../../api/documentManagement';
import { ALL_STAGES, EVENT_TYPE_LABELS, STAGE_LABELS, VECTOR_SUBSTAGE_LABELS } from '../../api/taskCenter';

const stages: Record<string, string> = {
  ...STAGE_LABELS, ...VECTOR_SUBSTAGE_LABELS,
  UPLOAD: '原始文件上传', MARKDOWN: 'Markdown 解析', CHUNK: 'Chunk 构建', PUBLISHED: '索引发布',
  DOCUMENT_AI: '文档 AI 信息',
};
const operations: Record<string, string> = {
  start: '处理文档', continue: '继续处理', reprocess: '重新处理', bulk_update: '批量更新',
  document_ai: '生成文档 AI 信息',
};

export function stageName(stage: string) {
  return stages[stage] ?? stage;
}

export function operation(e: HistoryEvent) {
  if (e.kind === 'processing_job') {
    if (e.detail.embedding_refresh) return '更新 Embedding';
    return operations[e.run_kind ?? ''] ?? '文档处理';
  }
  return EVENT_TYPE_LABELS[e.kind]?.replace(/ ?Run/g, '任务')
    ?? (e.kind === 'markdown' ? 'Markdown 生成' : stages[e.kind.toUpperCase()] ?? e.kind);
}

export interface AttemptRow extends HistoryAttempt {
  events: HistoryEvent[];
}

export interface Batch {
  retry?: HistoryEvent;
  rows: AttemptRow[];
  events: HistoryEvent[];
}

function newBatch(retry?: HistoryEvent): Batch {
  return { retry, rows: [], events: [] };
}

// The API returns the complete ledger. Only an explicit retry action starts
// a retry section. A stage's attempt_number is local to its stage, never a run index.
function batches(job: HistoryEvent, events: HistoryEvent[]) {
  const result = [newBatch()];
  const attempts = new Map<string, AttemptRow>();
  for (const attempt of job.attempts ?? []) {
    // UNIQUE(job_id, stage) and UNIQUE(stage_row_id, attempt_number).
    attempts.set(attempt.stage + ':' + attempt.attempt_number, { ...attempt, events: [] });
  }
  const assigned = new Set<string>();
  let batch = result[0];
  for (const event of events) {
    if (event.kind === 'run.retried') {
      batch = newBatch(event);
      result.push(batch);
    }
    const row = attempts.get(event.stage + ':' + event.attempt_number);
    if (!row) {
      batch.events.push(event);
      continue;
    }
    if (!assigned.has(row.attempt_row_id)) {
      batch.rows.push(row);
      assigned.add(row.attempt_row_id);
    }
    row.events.push(event);
  }
  const unmatched = [...attempts.values()].filter(a => !assigned.has(a.attempt_row_id));
  if (result.length === 1) result[0].rows.push(...unmatched);
  for (const group of result) {
    group.rows.sort((a, b) => (a.started_at ?? '').localeCompare(b.started_at ?? ''));
  }
  return { groups: result, unmatched: result.length > 1 ? unmatched : [] };
}

export function historyTasks(data: HistoryEvent[]) {
  const ordered = [...new Map(data.map(e => [e.event_id, e])).values()]
    .sort((a, b) => a.created_at.localeCompare(b.created_at) || a.event_id.localeCompare(b.event_id));
  const jobs = new Map<string, { job: HistoryEvent; events: HistoryEvent[] }>();
  for (const job of ordered) {
    if (job.kind === 'processing_job' && job.job_id) jobs.set(job.job_id, { job, events: [] });
  }
  const tasks = ordered.filter(e => {
    const owner = e.job_id && jobs.get(e.job_id);
    if (!owner || owner.job === e || e.source_version_id !== owner.job.source_version_id) return true;
    owner.events.push(e);
    return false;
  });
  return tasks.reverse().map(job => {
    const events = job.kind === 'processing_job' && job.job_id ? jobs.get(job.job_id)?.events ?? [] : [job];
    const parent = job.parent_job_id && jobs.get(job.parent_job_id)?.job;
    const order: readonly string[] = ALL_STAGES;
    const skipped = [...(job.skipped_stages ?? [])].sort((a, b) => order.indexOf(a) - order.indexOf(b));
    return { job, skipped, parentNumber: parent && parent.run_number, ...batches(job, events) };
  });
}

const reasons: Record<string, string> = {
  PARSE_BUNDLE_TOO_LARGE: '解析归档超过 32 MiB 上限',
  EMBEDDING_INPUT_INVALID_OR_TOO_LARGE: '检索文本无效或超出向量模型输入限制',
  EMBEDDING_REFRESH_PARTIAL_FAILED: '部分构建的向量更新失败',
  PUBLISH_PERMISSION_INSUFFICIENT: '缺少发布权限',
  ReadTimeout: '服务响应超时', TimeoutError: '处理超时', Unauthorized: '服务认证失败',
  ConfigurationError: '服务配置异常', ModuleNotFoundError: '缺少运行依赖',
  ProgrammingError: '数据库操作失败', InvalidRequestError: '请求无效',
  PROVIDER_INPUT_COUNT_UNSUPPORTED: '模型服务不支持本次输入数量',
  PROCESS_PERMISSION_DENIED: '缺少处理权限', STAGE_LOCKED: '阶段未开放',
};

const recovery = new Map([
  ['PARSE_BUNDLE_TOO_LARGE', '限制针对含图片和版面的解析归档。请保留原件，将副本分卷或压缩图片后另行上传并处理。'],
  ['EMBEDDING_INPUT_INVALID_OR_TOO_LARGE', '请查看分块的检索文本，检查空内容、表格和章节标记。调整切分参数后，从文档切分阶段重新处理。'],
]);

export function failure(code?: string | null) {
  return reasons[code ?? ''] ?? '处理失败';
}

// Provider exceptions can contain SQL, document content and credentials.
// Only display known safe messages and identifier-shaped technical codes.
export function errorText(e: Pick<HistoryEvent, 'error_code' | 'error_message'>) {
  const code = e.error_code && /^[A-Za-z][\w.-]{0,79}$/.test(e.error_code) ? e.error_code : '';
  const message = e.error_message?.trim() ?? '';
  const safe = /^(?:read timed out|request timed out|connection refused|timeout|服务响应超时|处理超时)[.!。]?$/i.test(message);
  const hint = recovery.get(code);
  return [code, hint && failure(code), hint, safe ? message : message ? '原始错误信息已隐藏' : ''].filter(Boolean).join(' · ');
}

type Detail = Record<string, unknown>;
function object(value: unknown): Detail {
  return value && typeof value === 'object' && !Array.isArray(value) ? value as Detail : {};
}

function fields(d: Detail) {
  return [d.build_label, d.build_code, d.strategy_id, d.profile_display, d.profile_key,
    d.provider, d.model, d.vlm_model_name, d.markdown_kind,
    typeof d.completed_builds === 'number' && '已完成 ' + d.completed_builds + ' 个构建',
    typeof d.failed_builds === 'number' && d.failed_builds > 0 && d.failed_builds + ' 个构建失败',
    typeof d.dimensions === 'number' && d.dimensions + ' 维',
    typeof d.captioned_images === 'number' && d.captioned_images + ' 张图片',
    typeof d.index_version_count === 'number' && d.index_version_count + ' 个索引版本',
    typeof d.reused_from_run_number === 'number' && '来自任务 #' + d.reused_from_run_number,
    d.reason === 'no_images' && '无图片',
  ].filter(x => typeof x === 'string' && x).join(' · ');
}

const layoutWarnings: Record<string, string> = {
  missing_layout: '缺少版面数据', image_count_mismatch: '图片数量不符', partial_alignment: '部分内容未能定位',
  no_aligned_blocks: '未找到匹配的原文块', incomplete_geometry: '缺少完整位置数据', invalid_page_order: '页序异常',
};

export function structureSummary(value: unknown) {
  const d = object(value);
  if (typeof d.count !== 'number') return '';
  const pages = Array.isArray(d.pages) ? d.pages.filter(n => Number.isInteger(n) && n > 0) : [];
  const warnings = Array.isArray(d.warnings) ? d.warnings.filter(w => typeof w === 'string') : [];
  return [
    d.count ? '结构修复 ' + d.count + ' 处' : warnings.length || d.status === 'insufficient' ? '保留原文' : '无需修复',
    pages.length && '第 ' + pages.join('、') + ' 页',
    ...warnings.map(w => layoutWarnings[w] ?? w),
  ].filter(Boolean).join(' · ');
}

export function resultLines(e: HistoryEvent, detailed = false) {
  const d = e.detail;
  const lines = [fields(d), structureSummary(d.structure)];
  for (const [strategy, id] of Object.entries(object(d.builds))) {
    const count = object(d.chunk_counts)[String(id)];
    lines.push([strategy, typeof count === 'number' && count + ' 个分块', detailed && id].filter(Boolean).join(' · '));
  }
  for (const key of ['pairs', 'resources', 'embeddings']) {
    const items = d[key];
    if (!Array.isArray(items)) continue;
    for (const item of items) {
      const entry = object(item);
      const meta = object(object(d.embedding_meta)[String(entry.embedding_id)]);
      const id = String(entry.build_id ?? '');
      lines.push([id && '构建 ' + (detailed ? id : id.slice(0, 8)), meta.model ?? entry.embedding_identity,
        meta.dim && meta.dim + ' 维', entry.reused && '已复用',
        detailed && entry.embedding_id, detailed && entry.object_id].filter(Boolean).join(' · '));
    }
  }
  if (typeof d.artifact_count === 'number' && !lines.some(Boolean)) {
    const unit = e.stage === 'PUBLISHED' ? ' 个索引版本' : e.stage === 'MILVUS' ? ' 项入库资源' : ' 项产物';
    lines.push(d.artifact_count + unit);
  }
  if (detailed && Array.isArray(d.index_versions)) {
    for (const version of d.index_versions) lines.push('索引版本 ' + version);
  }
  if (detailed && d.embedding_id) lines.push('向量资源 ' + d.embedding_id);
  return lines.filter(Boolean);
}
