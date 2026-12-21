import type { AgentMeta, AgentOutput, AgentRole, Capabilities, NodeDetail, PromptKey, Snapshot, WorkflowConfig } from '../../api/workflows';
// Only authorized display data belongs here, including pre-redacted JSON and business prompts.
export const labels = {
  intent: '01 意图识别', route: '固定路由', rewrite: '02 问题重写', retrieval: '03 检索与融合',
  rerank: '04 重排序', context: '05 上下文构建', evaluation: '06 检索评估',
  generation: '07 答案生成', verification: '08 答案校验', system: '只读系统查询',
  direct: '直接回答', clarify: '请求澄清', unsupported: '说明能力边界',
  insufficient: '证据不足', rejected: '未通过校验', final: '正式答案',
};
export type NodeId = keyof typeof labels;
export const nodes = Object.keys(labels) as NodeId[];
export const statuses = {
  queued: '已排队', cancelling: '取消中', completed: '已完成', running: '运行中', pending: '待执行', failed: '失败', skipped: '已跳过',
  disabled: '已禁用', cancelled: '已取消', retry: '修正中', degraded: '已降级',
};
export type Status = keyof typeof statuses;
export interface Usage {
  duration?: string;
  inputTokens?: number;
  outputTokens?: number;
  calls?: number;
  attempts?: number;
  retries?: number;
  missing?: number;
}
export interface Evidence {
  id: string;
  citation?: number;
  document: string;
  documentId?: string;
  originalName?: string | null;
  location?: string;
  excerpt: string;
  trace: string;
  canLocate?: boolean;
  kbIds?: string[];
  kbNames?: string[];
  truncated?: boolean;
  chunks?: {
    id: string; label: string; text: string; hit: boolean; pages?: number[]; notes?: string[];
    ranges?: { start: number; end: number; passageStart?: number | null }[];
  }[];
}
export interface Candidate {
  evidenceId: string;
  source: string;
  rank: number;
  score?: number;
  fusionRank?: number;
  fusionScore?: number;
  rerankRank?: number;
  rerankScore?: number;
}
export interface Round extends Usage {
  number?: number;
  execution?: string;
  detail?: NodeDetail;
  evaluationMode?: string;
  progress?: string;
  status: Status;
  model?: string;
  input?: string;
  output?: string;
  configuration?: string;
  prompt?: string;
  safeJson?: string;
  error?: string;
  issues?: string[];
  candidates?: Candidate[];
}
export const agentRoles: AgentRole[] = ['orchestrator', 'research', 'analysis'];
export const agentLabels = {
  orchestrator: '主控 · Orchestrator', research: '研究 · Research', analysis: '分析 · Analysis',
};
export const agentDuties = {
  orchestrator: '规划步骤，查询获准资源，按需委派任务并汇总回答。',
  research: '在指定文档内检索，读取证据和可核实的结构，报告缺口。',
  analysis: '只使用分配的证据，核对口径并进行受控计算。',
};
export function isAgentRole(key: string): key is AgentRole {
  return Object.hasOwn(agentLabels, key);
}
export interface AgentStep extends Round {
  role: AgentRole;
  execution: string;
  meta: AgentMeta;
  report?: AgentOutput;
}
export interface RunSummary {
  graphVersion?: Snapshot['graph_version'];
  id: string;
  question: string;
  scheme: string;
  started: string;
  status: Status;
}
export interface RunView extends RunSummary, Usage {
  agentSteps?: AgentStep[];
  finalizing?: boolean;
  snapshot?: Snapshot;
  answerStatus?: string;
  steps: Partial<Record<NodeId, Round[]>>;
  links: { from: NodeId; to: NodeId; status: Status }[];
  source?: 'RAG' | 'LLM' | 'LLM_FALLBACK' | 'SYSTEM' | 'INSUFFICIENT_EVIDENCE';
  evidence: Evidence[];
  finalRefs?: number[];
  unavailableRefs?: number[];
  draft?: string;
  answer?: string;
  notice?: string;
  verification?: string;
  error?: string;
}
export const slots: PromptKey[] = ['intent', 'rewrite', 'evaluation', 'generation', 'verification', 'correction', 'direct', 'system'];
export type Settings = WorkflowConfig;
export type Catalog = Capabilities;
export type FieldIssue = { field: string; code: string };
export interface SchemeDraft { id?: string; version?: number; name: string; description?: string; settings: Settings }
export interface SchemeSummary {
  id: string;
  name: string;
  createdBy: string;
  createdAt: string;
  updatedBy: string;
  updatedAt: string;
}
const errors: Record<string, string> = {
  SOURCE_SCOPE_UNAVAILABLE: '所选资料已失效、不可检索或无法访问，请重新选择资料范围。',
  SCOPE_CHANGED: '执行中资料范围发生变化，请核对后重新运行。',
  INVALID_ANSWER_STATUS: '回答状态格式错误，未交付', WORKFLOW_CONTEXT_TOO_LONG: '输入超出模型窗口',
  ACCESS_OR_STATE_CHANGED: '访问权限或资源状态已变化', EMPTY_SCOPE: '当前没有可用于检索的资料',
  CONTEXT_BUDGET_EXHAUSTED: '证据预算无法容纳有效片段',
  PROVIDER_TIMEOUT: '模型调用超时', PROVIDER_UNREACHABLE: '无法连接模型服务',
  WORKFLOW_INVALID_OUTPUT: '模型输出不符合结构要求', CHAT_JSON_OUTPUT_INVALID: '模型输出无法解析为 JSON',
  INVENTORY_UNAVAILABLE: '知识库统计暂时不可用',
  INVENTORY_INCOMPLETE: '统计结果不完整，未交付数量', CHAT_OUTPUT_REFUSED: '模型拒绝了请求',
  JSON_SYNTAX_INVALID: 'JSON 语法错误', JSON_ROOT_NOT_OBJECT: '需要 JSON 对象',
  OUTPUT_FIELD_MISSING: '缺少必填字段', OUTPUT_EXTRA_FIELD: '包含多余字段',
  OUTPUT_TYPE_INVALID: '字段类型错误', OUTPUT_ENUM_INVALID: '字段取值无效',
  OUTPUT_ACTION_CONFLICT: '动作与字段不匹配', OUTPUT_RESOURCE_INVALID: '资源标识不符合要求',
  INVALID_SPECIALIST_DECISION: '专业角色输出不符合结构要求',
  WORKFLOW_EXECUTION_FAILED: '工作流执行中断',
  EXTERNAL_BUDGET_EXHAUSTED: '外部调用总额度已用尽',
  AGENT_BUDGET_EXHAUSTED: '单次执行预算已用尽',
};
export function describeError(code: string) {
  return Object.hasOwn(errors, code) ? errors[code] + ' · ' + code : code;
}

export function elapsed(ms: number) {
  if (ms < 1000) return ms + ' ms';
  if (ms < 60000) return (ms / 1000).toFixed(2) + ' s';
  return Math.floor(ms / 60000) + ' 分 ' + Math.floor(ms % 60000 / 1000) + ' 秒';
}
export function usage(stats: Usage) {
  return [stats.duration, stats.calls != null && stats.calls + ' 次调用',
    !!stats.retries && '实际请求 ' + stats.attempts + ' 次，重试 ' + stats.retries + ' 次',
    stats.inputTokens != null && '输入 ' + stats.inputTokens + ' Token',
    stats.outputTokens != null && '输出 ' + stats.outputTokens + ' Token', stats.missing && stats.missing + ' 次用量缺失'].filter(Boolean).join(' · ');
}
