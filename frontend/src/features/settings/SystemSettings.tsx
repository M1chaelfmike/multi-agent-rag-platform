import { ChunkingSettings } from './ChunkingSettings';
import { ProcessingSettings } from './ProcessingSettings';
import { useRef, useState } from 'react';
import { useMutation, useQuery } from '@tanstack/react-query';
import { Link as RouterLink } from 'react-router-dom';
import { Accordion, AccordionDetails, AccordionSummary, Alert, Box, Button, Chip, MenuItem, Stack, TextField, Tooltip, Typography } from '@mui/material';
import { api, ApiError } from '../../api/client';
import { ActionIconButton, ConfirmDialog, DataTable, ErrorState, PageHeader, Panel, QueryStatus, formatDate } from '../../components/ui';
import { canManageSystem, useAuth } from '../../hooks/useAuth';
import { ModelAdminBar } from '../models/ModelAdminBar';
import { type EndpointSpec, endpointSpecs, isIpv6, isValidHost } from './endpointCodec';
import {
  type CredentialFieldMeta,
  SecretField,
  type SecretDraft,
  defaultSecretDraft,
  validateSecretDraft,
} from './SecretField';
import { ConnectionStatusIcon, InfoTip, ProbeFeedback, ServiceConfigCard, connectionState, formatProbeTime, type ProbeResult } from './ServiceConfigCard';
import { WorkerRuntimeOverview } from './WorkerRuntimeOverview';
import { ConfigHistoryDialog, type HistoryDetail } from './ConfigHistoryDialog';
import { AuditLog, SystemDiagnostics, type AuditItem } from './SystemDiagnostics';
import { BootstrapDatabaseCard, useBootstrapStatus } from '../setup/Bootstrap';
import { DynamicInfrastructure } from './DynamicInfrastructure';
import { DynamicProviders } from './DynamicProviders';
import { RetrievalSettings } from './RetrievalSettings';

type Scalar = string | number | boolean;
type FieldValue = Scalar | string[];
type Field = { path: string; effective: FieldValue; yaml: FieldValue | null; source: string; yaml_source: string };
type SettingsData = {
  mode: string; profile: string; editable: boolean; revision: string; secret_revision?: string; configuration_state: string;
  fields: Field[]; secrets?: Record<string, boolean>;
  credential_fields?: CredentialFieldMeta[];
  provider_kinds?: Record<string, 'local' | 'cloud'>;
  connection_probes?: Record<string, Probe>;
  worker_config?: { state: string; shared_digest?: string; last_seen?: string };
};
type Probe = ProbeResult & { checked_at: string };
type TestResult = { probe?: Probe; error?: string; dismissed: boolean };
type DraftTestResult = TestResult & { signature: string };
type SecretPlanAction = { action: 'unchanged' | 'replace' | 'clear'; confirm_clear?: boolean };
type SecretProbeAction = { action: 'unchanged' | 'replace' | 'clear'; value?: string; confirm_clear?: boolean };
type SecretDiffRow = {
  logical_name: string; service: string; label: string; secret_ref: string;
  action: 'unchanged' | 'replace' | 'clear'; status_label: string; source_kind: string; configured_before: boolean;
};
type ApplyPlan = {
  apply_mode: string; command_hint: string; secret_delivery?: string | null; restart_services: string[];
};
type Preview = {
  state?: string; apply_state?: string;
  restart: string[]; scope: string; requires_endpoint_confirmation: boolean; requires_data_compatibility_review: boolean;
  requires_host_apply?: boolean; apply_plan?: ApplyPlan;
  candidate: object;
  diff: { path: string; yaml_before: FieldValue | null; yaml_after: FieldValue; effective_before: FieldValue;
    effective_after: FieldValue; effective_source: string }[];
  secret_diff?: SecretDiffRow[];
};

export const settingsTitles = {
  infrastructure: '基础设施', providers: '服务商管理', processing: '文档处理', worker: '任务执行',
  chunking: '文档切分', retrieval: '检索设置', defaults: '新知识库默认 Provider',
};
type Section = keyof typeof settingsTitles;
const sectionGroups: Record<string, string> = {
  database: 'PostgreSQL', minio: 'MinIO', milvus: 'Milvus', mineru: 'MinerU',
  local: 'Local LlamaSwap', cloud: 'SiliconFlow', deepseek: 'DeepSeek',
  upload: '上传', pipeline: 'Pipeline', caption: 'Caption', worker: 'Worker 配置', chunking: '文档切分',
  search: '搜索', rrf: 'RRF', reranker: 'Reranker', bm25: 'BM25', embedding: 'Embedding',
  default_provider_id: '默认 Provider',
};
const choices: Record<string, string[]> = {
  ssl_mode: ['', 'disable', 'allow', 'prefer', 'require', 'verify-ca', 'verify-full'],
  default_mode: ['vector', 'keyword', 'hybrid'], default_language: ['auto', 'en', 'zh'],
};
const labels: Record<string, string> = {
  host: 'Host', port: 'Port', name: 'Database', user: 'Username', ssl_mode: 'SSL Mode',
  size: 'Pool Size', connect_timeout_seconds: 'Connect Timeout (s)', max_overflow: 'Max Overflow',
  endpoint: 'Endpoint', bucket: 'Assets Bucket', originals_bucket: 'Originals Bucket',
  artifacts_bucket: 'Artifacts Bucket', uri: 'URI', trusted_http_hosts: 'Trusted HTTP Hosts',
  api_base_url: 'API Base URL', base_url: 'Base URL',
  poll_interval_seconds: 'Poll Interval (s)', task_timeout_seconds: 'Task Timeout (s)', default_provider_id: 'Provider ID',
  // Processing
  max_files_per_batch: '单批最大文件数（个）', max_file_size_mb: '单文件大小上限（MB）',
  read_chunk_bytes: '上传读取块大小（Bytes）', stage_timeout_seconds: '单阶段执行超时（秒）',
  max_concurrency: '图片 Caption 并发数', table_max_concurrency: '表格 Caption 并发数',
  runtime_max_concurrency_cap: '运行时并发硬上限', max_retries: '最大重试次数',
  default_language: 'Caption 默认语言',
  // Worker
  poll_seconds: '队列轮询间隔（秒）', lease_seconds: '任务租约时长（秒）',
  heartbeat_interval_seconds: '心跳续约间隔（秒）', max_attempts: '最大尝试次数',
  retry_delay_seconds: '失败重试等待（秒）', auto_index_retry_delay_seconds: '自动索引重试等待（秒）',
  recovery_batch_limit: '失租恢复单批上限（条）', shutdown_grace_seconds: '优雅停机宽限（秒）',
  concurrency: '单进程 Worker 并发数',
  // Retrieval
  default_mode: '默认检索模式', candidate_top_k: '向量候选数量（Top-K）',
  keyword_top_k: '关键词候选数量（Top-K）', final_top_k: '最终返回数量（Top-K）',
  max_candidate_top_k: '向量候选上限（Top-K）', max_keyword_top_k: '关键词候选上限（Top-K）',
  max_final_top_k: '最终返回上限（Top-K）', max_query_chars: '查询最大字符数（字符）',
  max_ready_indexes: '单次最大检索索引数', k: 'RRF 常数 k', max_candidates: '最大候选条数',
  enabled_by_default: '默认启用重排序', max_query_terms: 'BM25 最大词项数',
  batch_size: 'Embedding 批次大小（条）',
};

const purposes: Record<string, string> = {
  database: '业务元数据与任务状态存储', minio: '原始文件与产物对象存储', milvus: '向量检索与索引', mineru: '文档解析服务',
  local: '本地模型网关', cloud: '云端模型服务', deepseek: '对话模型服务',
  upload: '文档上传数量、体积与流式读取限制', pipeline: '多阶段文档处理流水线执行约束', caption: 'VLM 图片与表格语义描述并发与超时',
  worker: '任务租约、心跳、轮询与重试策略',
  chunking: 'Markdown 结构感知文档分块策略与字符预算',
  search: '向量、BM25 与混合检索默认返回量与请求上限', rrf: '混合检索 Reciprocal Rank Fusion 融合参数',
  reranker: '检索结果重排序默认开关、候选上限与超时', bm25: 'PostgreSQL 词法检索词项上限',
  embedding: '索引构建阶段向量化批大小、超时与重试策略',
  default_provider_id: '新建知识库默认绑定的模型 Provider',
};
const fieldHints: Record<string, string> = {
  host: '服务主机名或 IP', port: '服务端口', name: '数据库名称', user: '登录用户名',
  ssl_mode: 'PostgreSQL SSL 连接策略', size: '连接池常驻连接数', max_overflow: '超出连接池大小后允许临时创建的连接数',
  timeout_seconds: '请求或等待超时时间（秒）', connect_timeout_seconds: '建立连接的超时秒数',
  trusted_http_hosts: '允许使用明文 http:// 或 grpc:// 连接的受信任裸主机名或 IP（逗号分隔，不支持通配符 *）。修改 Milvus 明文地址后需显式加入此处。',
  // Processing
  max_files_per_batch: '单次批量上传最多允许提交的 PDF 文件数量（1–200）。',
  max_file_size_mb: '单个 PDF 文件允许的最大体积，单位 MB（1–2048）。',
  read_chunk_bytes: '服务端流式读取上传文件的缓冲区大小，单位字节（默认 1048576 = 1 MiB）。',
  stage_timeout_seconds: '单个处理阶段（解析/恢复/描述等）允许的最长执行时间，单位秒。',
  max_concurrency: '单篇文档图片 Caption 的任务级并发数（受运行时并发硬上限约束）。',
  table_max_concurrency: '单篇文档表格 Caption 的任务级并发数（受运行时并发硬上限约束）。',
  runtime_max_concurrency_cap: '进程级安全并发硬上限，任务快照请求的并发数不会超过此值。',
  max_retries: '失败后的任务/批次级最大重试次数（不与网络层无限叠加）。',
  default_language: '图片与表格描述默认语言：auto（跟随文档）、en 或 zh。',
  // Worker
  poll_seconds: 'Worker 空闲时轮询 PostgreSQL 任务队列的间隔，单位秒。',
  lease_seconds: 'Worker 领取任务后的租约有效期，单位秒（超时失租后允许安全重领）。',
  heartbeat_interval_seconds: '心跳续租间隔，单位秒；必须不超过租约时长的一半。',
  max_attempts: '单个处理任务允许的最大累计尝试次数（含失租或业务失败重试）。',
  retry_delay_seconds: '任务业务失败后重新进入待领取队列前的等待秒数。',
  auto_index_retry_delay_seconds: '上传后自动索引触发失败时的延迟重试间隔，单位秒。',
  recovery_batch_limit: '单次失租扫描最多恢复的过期租约任务条数。',
  shutdown_grace_seconds: '收到停机信号后等待当前任务安全收尾的最长宽限秒数。',
  concurrency: '当前版本固定为 1（单 Worker 进程串行执行，保障租约与检查点一致性）。',
  // Retrieval
  default_mode: '检索实验台与默认检索方式：vector（向量）、keyword（BM25）或 hybrid（混合 RRF）。',
  candidate_top_k: '默认向量召回候选条数（须不超过向量候选上限）。',
  keyword_top_k: '默认 BM25 词法召回候选条数（须不超过关键词候选上限）。',
  final_top_k: '默认最终返回给用户的分块条数（须不超过候选数与最终返回上限）。',
  max_candidate_top_k: '允许单次请求覆盖的向量召回最大候选条数上限。',
  max_keyword_top_k: '允许单次请求覆盖的 BM25 召回最大候选条数上限。',
  max_final_top_k: '允许单次请求返回的最终结果条数硬上限。',
  max_query_chars: '单次检索查询文本允许的最大字符数（Unicode 字符）。',
  max_ready_indexes: '单次检索最多扫描的已就绪索引数量上限。',
  k: '混合检索 RRF 倒数排名融合平滑常数（默认 60）。',
  max_candidates: '融合或重排序阶段参与计算的最大候选分块数上限。',
  enabled_by_default: '知识库绑定了合格 Reranker 时默认是否开启重排序。',
  max_query_terms: 'BM25 词法检索分词后最多保留的查询词项数。',
  batch_size: '单次调用 Embedding 接口发送的分块批次大小（1–16）。',
};
const advancedPattern = /(^|\.)(ssl_mode|size|max_overflow|connect_timeout_seconds|pool\.timeout_seconds|trusted_http_hosts|retrieval_override\..+|auth\..+|concurrency\..+|read_chunk_bytes|runtime_max_concurrency_cap|recovery_batch_limit|shutdown_grace_seconds|concurrency|max_candidate_top_k|max_keyword_top_k|max_final_top_k|max_query_chars|max_ready_indexes|.*timeout.*|.*retries.*|.*secret_ref$|secure|verify.*)$/;
const LOOPBACK_HOSTS = new Set(['localhost', '127.0.0.1', '::1']);

function isAdvanced(path: string) {
  return advancedPattern.test(path.split('.').slice(2).join('.')) || advancedPattern.test(path.split('.').at(-1) ?? '');
}
function label(path: string) {
  const last = path.split('.').at(-1) ?? path;
  if (path.includes('.pool.') && last === 'timeout_seconds') return 'Pool Timeout (s)';
  if (path.includes('.caption.') && last === 'timeout_seconds') return 'Caption 请求超时（秒）';
  if (path.includes('.reranker.') && last === 'timeout_seconds') return 'Reranker 请求超时（秒）';
  if (path.includes('.embedding.') && last === 'timeout_seconds') return 'Embedding 请求超时（秒）';
  if (path.includes('.retrieval_override.') && last === 'base_url') return 'Retrieval Base URL';
  return labels[last] ?? last.replaceAll('_', ' ');
}

function probeStateLabel(probe: Probe | undefined): string {
  if (!probe) return '未测试';
  if (probe.probe_state === 'retest_required' || probe.valid_for_current === false) return '需要重新测试';
  return probe.status === 'ok' ? '上次测试成功' : '上次测试失败';
}

function groupName(path: string) {
  const parts = path.split('.');
  return parts[0] === 'providers' ? parts[2] : parts[1];
}

function formatFieldValue(value: FieldValue | null | undefined): string {
  if (value === null || value === undefined) return '—';
  if (Array.isArray(value)) return value.length > 0 ? value.join(', ') : '—';
  return String(value);
}

function parseTrustedHosts(raw: string): { ok: true; hosts: string[] } | { ok: false; error: string } {
  const parts = raw.split(/[,\n]/).map((item) => item.trim()).filter(Boolean);
  const hosts: string[] = [];
  const seen = new Set<string>();
  if (parts.length > 64) return { ok: false, error: '受信任主机数量不能超过 64 个' };
  for (const part of parts) {
    const host = part.toLowerCase();
    if (host.includes('*')) return { ok: false, error: 'Trusted HTTP Hosts 不支持通配符 *，请填写明确主机名或 IP' };
    if (/[/@?#\s]/.test(host)) return { ok: false, error: '仅支持裸主机名或 IP，不可包含协议、端口或路径' };
    const valid = isIpv6(host) || (!host.includes(':') && isValidHost(host));
    if (!valid) return { ok: false, error: `无效的主机名或 IP：${part}` };
    if (!seen.has(host)) {
      seen.add(host);
      hosts.push(host);
    }
  }
  return { ok: true, hosts };
}

function extractPlaintextMilvusHost(uri: string): string | null {
  const match = /^(http|grpc):\/\/([^/?#]+)/i.exec(uri.trim());
  if (!match) return null;
  const authority = match[2]!;
  if (authority.includes('@')) return null;
  if (authority.startsWith('[')) {
    const end = authority.indexOf(']');
    return end > 0 ? authority.slice(1, end).toLowerCase() : null;
  }
  return authority.split(':')[0]!.toLowerCase();
}

function arrayEqual(a: unknown, b: unknown): boolean {
  return Array.isArray(a) && Array.isArray(b) && a.length === b.length && a.every((v, i) => v === b[i]);
}

function fieldValueEqual(a: FieldValue | null | undefined, b: FieldValue | null | undefined): boolean {
  if (Array.isArray(a) || Array.isArray(b)) return arrayEqual(a, b);
  return a === b;
}

function isRevisionConflict(error: unknown): boolean {
  if (error instanceof ApiError && error.status === 409 && /REVISION_CHANGED/i.test(error.message)) return true;
  if (error instanceof Error && /SETTINGS_(SECRET_)?REVISION_CHANGED/i.test(error.message)) return true;
  return false;
}

type RestoreRequest = {
  name: string;
  title: string;
  paths: string[];
  specIds: string[];
  secretNames: string[];
  probeTargets: string[];
  hasEffectiveDiff: boolean;
  includesRetrieval: boolean;
  hasPreview: boolean;
};
type HistoryRequest = RestoreRequest & { dirty: boolean };

function downloadCandidate(candidate: object) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(candidate, null, 2) + '\n'], { type: 'application/json' }));
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = 'cdp-config-candidate.json';
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function SystemSettings({ section, embedded = false }: { section: Section; embedded?: boolean }) {
  const user = useAuth();
  const canManage = canManageSystem(user);
  const bootstrap = useBootstrapStatus(canManage && section === 'infrastructure');
  const managedDatabase = section === 'infrastructure' && bootstrap.data?.source === 'bootstrap';
  const managedProviders = section === 'providers' && bootstrap.data?.source === 'bootstrap';
  const active = canManage;
  const legacyEditor = section !== 'retrieval' && section !== 'worker' && section !== 'processing'
    && ((section !== 'providers' && section !== 'infrastructure') || bootstrap.data?.source === 'deployment');
  const settings = useQuery({ queryKey: ['settings', section, user.employee_id], enabled: active && legacyEditor && section !== 'chunking',
    queryFn: ({ signal }) => api<SettingsData>('/settings/' + section, { signal }) });
  if (!canManage) return <Alert severity="info">系统级配置仅限 SUPER_ADMIN。请前往个人设置修改自身密码。</Alert>;
  if (section === 'chunking') return <ChunkingSettings />;
  if (section === 'retrieval') return <RetrievalSettings />;
  return <Stack gap={2}>
    {!embedded && <PageHeader title={settingsTitles[section]} actions={<ModelAdminBar />} />}
    {section === 'processing' && <ProcessingSettings />}
    {active && section === 'worker' && <WorkerRuntimeOverview actor={user.employee_id} />}
    {section === 'infrastructure' && bootstrap.isError && <Alert severity="error">无法读取数据库状态</Alert>}
    {active && managedDatabase && <Stack gap={1.5}><BootstrapDatabaseCard detail={bootstrap} /><DynamicInfrastructure readOnly={!canManage} /></Stack>}
    {active && managedProviders && <DynamicProviders readOnly={!canManage} />}
    {active && legacyEditor && <QueryStatus query={settings} />}
    {active && legacyEditor && settings.data && <SettingsEditor
      key={`${section}:${settings.data.revision}:${settings.data.secret_revision ?? ''}`}
      section={section}
      data={settings.data}
      readOnly={!canManage}
      refreshing={settings.isFetching}
      reload={() => { void settings.refetch(); }} />}
  </Stack>;
}

export function SettingsEditor({ section, data, readOnly, refreshing, reload }: { section: Section; data: SettingsData; readOnly: boolean; refreshing: boolean; reload: () => void }) {
  const [edits, setEdits] = useState<Record<string, string>>({});
  const [endpointEdits, setEndpointEdits] = useState<Record<string, string>>({});
  // Short-lived in-memory credential drafts ONLY; never written to browser storage, URL, or query cache.
  const [secretDrafts, setSecretDrafts] = useState<Record<string, SecretDraft>>({});
  const [versionChanged, setVersionChanged] = useState(false);
  const [restoreTarget, setRestoreTarget] = useState<RestoreRequest | null>(null);
  const [historyTarget, setHistoryTarget] = useState<HistoryRequest | null>(null);
  const [historyDrafts, setHistoryDrafts] = useState<Record<string, HistoryDetail>>({});
  const targetSignaturesRef = useRef<Record<string, string>>({});
  const restoreEpochRef = useRef<Record<string, number>>({});
  const draftReqSeqRef = useRef(0);
  const latestDraftReqRef = useRef<Record<string, number>>({});

  const preview = useMutation({
    mutationFn: (payload: { changes: Record<string, FieldValue>; secretChanges: Record<string, SecretPlanAction> }) => {
      const hasSecretChanges = Object.keys(payload.secretChanges).length > 0;
      const body: Record<string, unknown> = { revision: data.revision, changes: payload.changes };
      if (hasSecretChanges) {
        body.secret_changes = payload.secretChanges;
        if (data.secret_revision) body.secret_revision = data.secret_revision;
      }
      if (Object.keys(historyDrafts).length) {
        body.history_restores = Object.fromEntries(Object.entries(historyDrafts).map(([group, detail]) => [group, detail.id]));
        body.secret_revision = data.secret_revision;
      }
      return api<Preview>(`/settings/${section}/preview`, { method: 'POST', body });
    },
    onError: (error: unknown) => {
      if (isRevisionConflict(error)) setVersionChanged(true);
    },
  });
  const [showSources, setShowSources] = useState(false);
  const [currentResults, setCurrentResults] = useState<Record<string, TestResult>>({});
  const [draftResults, setDraftResults] = useState<Record<string, DraftTestResult>>({});
  const [testing, setTesting] = useState<string | null>(null);

  const runCurrentTest = (target: string) => {
    if (testing !== null) return;
    const token = 'current:' + target;
    setTesting(token);
    api<Probe>(`/settings/connections/${target}`, { method: 'POST', timeout: 12000 })
      .then((probe) => setCurrentResults((old) => ({ ...old, [target]: { probe, dismissed: false } })))
      .catch((error: unknown) => setCurrentResults((old) => ({
        ...old, [target]: { error: error instanceof Error ? error.message : String(error), dismissed: false },
      })))
      .finally(() => setTesting((current) => (current === token ? null : current)));
  };

  const runDraftTest = (
    target: string,
    targetChanges: Record<string, FieldValue>,
    targetCredentials: Record<string, SecretProbeAction>,
    signature: string,
    group: string,
  ) => {
    if (testing !== null) return;
    const token = 'draft:' + target;
    const reqId = (draftReqSeqRef.current += 1);
    latestDraftReqRef.current[target] = reqId;
    const epoch = restoreEpochRef.current[target] ?? 0;
    setTesting(token);
    const hasReplacement = Object.keys(targetCredentials).length > 0;
    const body: Record<string, unknown> = { revision: data.revision, changes: targetChanges };
    if (hasReplacement) {
      body.credential_mode = 'replacement';
      body.credentials = targetCredentials;
    }
    if (historyDrafts[group]) {
      body.history_restores = { [group]: historyDrafts[group].id };
      body.secret_revision = data.secret_revision;
    }
    const isStillCurrent = () => (
      latestDraftReqRef.current[target] === reqId
      && (restoreEpochRef.current[target] ?? 0) === epoch
      && targetSignaturesRef.current[target] === signature
    );
    api<Probe>(`/settings/connections/${target}/draft`, {
      method: 'POST',
      body,
      timeout: 12000,
    })
      .then((probe) => {
        if (!isStillCurrent()) return;
        setDraftResults((old) => ({ ...old, [target]: { probe, dismissed: false, signature } }));
      })
      .catch((error: unknown) => {
        if (isRevisionConflict(error)) setVersionChanged(true);
        if (!isStillCurrent()) return;
        setDraftResults((old) => ({
          ...old, [target]: { error: error instanceof Error ? error.message : String(error), dismissed: false, signature },
        }));
      })
      .finally(() => setTesting((current) => (current === token ? null : current)));
  };

  const invalidateDraftTargets = (targets: string[]) => {
    for (const pt of targets) {
      restoreEpochRef.current[pt] = (restoreEpochRef.current[pt] ?? 0) + 1;
      latestDraftReqRef.current[pt] = (draftReqSeqRef.current += 1);
    }
    setTesting((current) => (current && targets.some((pt) => current === 'draft:' + pt) ? null : current));
  };

  const executeCardRestore = (req: RestoreRequest, historical?: HistoryDetail) => {
    const specs = specsByGroup[req.name] ?? [];
    const endpointPaths = new Set(specs.flatMap((spec) => spec.paths));
    setEdits((old) => {
      const next = { ...old };
      for (const path of req.paths) {
        delete next[path];
        const value = historical?.changes[path];
        if (value !== undefined && !endpointPaths.has(path)) {
          next[path] = Array.isArray(value) ? value.join(', ') : String(value);
        }
      }
      return next;
    });
    setEndpointEdits((old) => {
      const next = { ...old };
      for (const id of req.specIds) delete next[id];
      for (const spec of specs) {
        if (!spec.paths.some((path) => historical?.changes[path] !== undefined)) continue;
        next[spec.id] = spec.compose(Object.fromEntries(spec.paths.map((path) => [path,
          (historical?.changes[path] ?? draftBase(path)) as Scalar | undefined])));
      }
      return next;
    });
    if (req.secretNames.length > 0) {
      setSecretDrafts((old) => {
        const next = { ...old };
        for (const logicalName of req.secretNames) {
          const prevVersion = old[logicalName]?.editVersion ?? 0;
          next[logicalName] = { action: 'unchanged', editVersion: prevVersion + 1 };
        }
        return next;
      });
    }
    if (req.probeTargets.length > 0) {
      invalidateDraftTargets(req.probeTargets);
      setDraftResults((old) => {
        const next = { ...old };
        for (const pt of req.probeTargets) delete next[pt];
        return next;
      });
    }
    preview.reset();
    setHistoryDrafts((old) => {
      const next = { ...old };
      if (historical) next[req.name] = historical;
      else delete next[req.name];
      return next;
    });
    setRestoreTarget(null);
    setHistoryTarget(null);
  };

  const clearAllDrafts = () => {
    const allTargets = Array.from(new Set([
      ...Object.keys(targetSignaturesRef.current),
      ...Object.keys(draftResults),
      ...Object.keys(latestDraftReqRef.current),
    ]));
    invalidateDraftTargets(allTargets);
    setEdits({});
    setEndpointEdits({});
    setSecretDrafts({});
    setHistoryDrafts({});
    setDraftResults({});
    preview.reset();
    setRestoreTarget(null);
  };

  if (!data.editable && !readOnly) return <Alert severity="info">当前配置模式为 {data.mode}。YAML 草稿在 YAML 部署配置中可用。</Alert>;
  const fields: Record<string, Field[]> = {};
  for (const field of data.fields) (fields[groupName(field.path)] ??= []).push(field);
  const byPath = new Map(data.fields.map((field) => [field.path, field]));
  const draftBase = (path: string): FieldValue | undefined => { const f = byPath.get(path); return f ? (f.yaml ?? f.effective) : undefined; };
  const changes: Record<string, FieldValue> = {};
  const fieldErrors: Record<string, string> = {};
  let invalid = false;

  for (const field of data.fields) {
    const value = edits[field.path];
    if (value === undefined) continue;
    if (Array.isArray(field.effective)) {
      const parsed = parseTrustedHosts(value);
      if (!parsed.ok) {
        fieldErrors[field.path] = parsed.error;
        invalid = true;
        continue;
      }
      const base = field.yaml ?? field.effective;
      if (!arrayEqual(parsed.hosts, base)) changes[field.path] = parsed.hosts;
      continue;
    }
    if (typeof field.effective === 'number' && (!value.trim() || !Number.isFinite(Number(value)))) {
      fieldErrors[field.path] = '请输入有效的数字';
      invalid = true;
      continue;
    }
    const next = typeof field.effective === 'boolean' ? value === 'true' :
      typeof field.effective === 'number' ? Number(value) : value;
    if (next !== (field.yaml ?? field.effective)) changes[field.path] = next;
  }

  // Endpoint inputs fold several schema fields (e.g. host+port) into one draft value.
  const specsByGroup: Record<string, EndpointSpec[]> = {};
  const endpointErrors: Record<string, string> = {};
  for (const [name, entries] of Object.entries(fields)) {
    const enabledPath = `providers.providers.${name}.enabled`;
    const enabledEdit = edits[enabledPath];
    const enabled = enabledEdit !== undefined ? enabledEdit === 'true' : byPath.get(enabledPath)?.effective !== false;
    const providerKind = data.provider_kinds?.[name];
    const requireHttps = section === 'providers'
      && (providerKind !== undefined ? providerKind === 'cloud' : name !== 'local')
      && enabled;
    specsByGroup[name] = endpointSpecs(entries.map((field) => field.path), { requireHttps });
    for (const spec of specsByGroup[name]) {
      const typed = endpointEdits[spec.id];
      if (typed === undefined) continue;
      const base = Object.fromEntries(spec.paths.map((path) => [path, draftBase(path) as Scalar | undefined]));
      const result = spec.parse(typed, base);
      if (!result.ok) { endpointErrors[spec.id] = result.error; invalid = true; continue; }
      for (const [path, next] of Object.entries(result.changes)) if (next !== draftBase(path)) changes[path] = next;
    }
  }

  const isService = section === 'providers' || section === 'infrastructure';

  // Group credential metadata by service (MinerU intentionally has zero credential fields).
  const credsByService: Record<string, CredentialFieldMeta[]> = {};
  for (const spec of data.credential_fields ?? []) {
    (credsByService[spec.service] ??= []).push(spec);
  }
  const secretErrors: Record<string, string> = {};
  const secretPlanChanges: Record<string, SecretPlanAction> = {};
  const activeSecretDraftCount = Object.values(secretDrafts).filter((d) => d.action !== 'unchanged').length;
  for (const spec of data.credential_fields ?? []) {
    const draft = secretDrafts[spec.logical_name] ?? defaultSecretDraft();
    const err = validateSecretDraft(spec, draft);
    if (err) {
      secretErrors[spec.logical_name] = err;
      invalid = true;
    } else if (draft.action !== 'unchanged') {
      secretPlanChanges[spec.logical_name] = {
        action: draft.action,
        ...(draft.action === 'clear' ? { confirm_clear: draft.confirmClear } : {}),
      };
    }
  }
  // Enforce MinIO Access Key + Secret Key pair completeness when sibling is unset or Endpoint changed.
  if (section === 'infrastructure' && credsByService.minio?.length) {
    const akSpec = credsByService.minio.find((s) => s.logical_name === 'infrastructure.minio.access_key');
    const skSpec = credsByService.minio.find((s) => s.logical_name === 'infrastructure.minio.secret_key');
    if (akSpec && skSpec) {
      const akDraft = secretDrafts[akSpec.logical_name] ?? defaultSecretDraft();
      const skDraft = secretDrafts[skSpec.logical_name] ?? defaultSecretDraft();
      const minioEndpointChanged = 'infrastructure.minio.endpoint' in changes || 'infrastructure.minio.secure' in changes;
      const pairMsg = '更换 MinIO 凭据（或在修改 Endpoint / 另一项未配置时）须同时提供完整的 Access Key 与 Secret Key。';
      if (akDraft.action === 'replace' && skDraft.action === 'unchanged' && (!skSpec.configured || minioEndpointChanged)) {
        secretErrors[skSpec.logical_name] = pairMsg;
        invalid = true;
      }
      if (skDraft.action === 'replace' && akDraft.action === 'unchanged' && (!akSpec.configured || minioEndpointChanged)) {
        secretErrors[akSpec.logical_name] = pairMsg;
        invalid = true;
      }
    }
  }

  for (const detail of Object.values(historyDrafts)) {
    for (const required of detail.credentials) {
      const action = secretPlanChanges[required.logical_name]?.action;
      if (action === 'replace' || (action === 'clear' && required.allow_clear)) continue;
      secretErrors[required.logical_name] ??= '请为历史恢复重新输入凭据。';
      invalid = true;
    }
  }

  const updateSecretDraft = (logicalName: string, next: SecretDraft) => {
    setSecretDrafts((old) => ({ ...old, [logicalName]: next }));
    preview.reset();
  };

  const renderSecret = (spec: CredentialFieldMeta) => readOnly ? (
    <Stack key={spec.logical_name} gap={0.5}>
      <Typography variant="body2">{spec.label}</Typography>
      <Typography variant="body2" color="text.secondary">
        凭据状态：{spec.configured ? '已配置（内容已遮蔽）' : '未配置'}
      </Typography>
    </Stack>
  ) : (
    <SecretField
      key={spec.logical_name}
      field={spec}
      draft={secretDrafts[spec.logical_name] ?? defaultSecretDraft()}
      onChange={(next) => updateSecretDraft(spec.logical_name, next)}
      disabled={testing !== null}
      externalError={secretErrors[spec.logical_name] ?? null}
    />
  );

  const sourceLines = (items: Field[]) => items.map((field) =>
    `${label(field.path)}: 生效 ${formatFieldValue(field.effective)} · 来源 ${field.source} / YAML ${field.yaml_source}`).join('\n');
  const sourcesDiffer = (items: Field[]) => new Set(items.map((field) => field.source)).size > 1 ||
    new Set(items.map((field) => field.yaml_source)).size > 1;

  const renderEndpoint = (spec: EndpointSpec) => {
    const owned = spec.paths.map((path) => byPath.get(path)).filter((field): field is Field => Boolean(field));
    const composed = spec.compose(Object.fromEntries(spec.paths.map((path) => [path, draftBase(path) as Scalar | undefined])));
    const error = endpointErrors[spec.id];
    const differ = sourcesDiffer(owned);
    const sourceText = sourceLines(owned) + (differ ? '\n⚠ 各字段来自不同配置层' : '');
    return <Stack key={spec.id} direction="row" alignItems="flex-start" gap={0.25} sx={{ gridColumn: '1 / -1' }}>
      <TextField fullWidth size="small" label={spec.label} value={endpointEdits[spec.id] ?? composed}
        error={Boolean(error)} slotProps={{ htmlInput: { 'aria-label': spec.label } }} disabled={readOnly}
        onChange={(event) => { setEndpointEdits((old) => ({ ...old, [spec.id]: event.target.value })); preview.reset(); }}
        helperText={error ?? (showSources ? sourceText : spec.hint)}
        FormHelperTextProps={{ sx: { whiteSpace: 'pre-line' } }} />
      <Box sx={{ pt: 1 }}><InfoTip text={[spec.hint, sourceText].join('\n')} /></Box>
    </Stack>;
  };

  const renderField = (field: Field) => {
    const isList = Array.isArray(field.effective);
    const options = isList ? undefined : (typeof field.effective === 'boolean' ? ['true', 'false'] : choices[field.path.split('.').at(-1) ?? '']);
    const hint = fieldHints[field.path.split('.').at(-1) ?? ''];
    const sourceText = sourceLines([field]);
    const error = fieldErrors[field.path];
    const baseDisplay = isList ? ((field.yaml ?? field.effective) as string[]).join(', ') : String(field.yaml ?? field.effective);
    return <Stack key={field.path} direction="row" alignItems="flex-start" gap={0.25} sx={isList ? { gridColumn: '1 / -1' } : undefined}>
      <TextField fullWidth label={label(field.path)} size="small"
        select={Boolean(options)} error={Boolean(error)}
        disabled={readOnly}
        slotProps={{ htmlInput: { 'aria-label': label(field.path) } }}
        value={edits[field.path] ?? baseDisplay}
        onChange={(event) => { setEdits((old) => ({ ...old, [field.path]: event.target.value })); preview.reset(); }}
        helperText={error ?? (showSources ? sourceText : (isList ? hint : undefined))}
        FormHelperTextProps={{ sx: { whiteSpace: 'pre-line' } }}>
        {options?.map((option) => <MenuItem key={option} value={option}>{option || 'default'}</MenuItem>)}
      </TextField>
      <Box sx={{ pt: 1 }}><InfoTip text={[hint, sourceText].filter(Boolean).join('\n')} /></Box>
    </Stack>;
  };

  const grid = { display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(min(100%, 220px), 1fr))', gap: 1.5 };
  const hasAnyEdit = Object.keys(changes).length > 0 || invalid || activeSecretDraftCount > 0 || Object.keys(historyDrafts).length > 0;
  const restartRequired = data.configuration_state === 'restart_required';
  const stateUnknown = Boolean(data.configuration_state)
    && data.configuration_state !== 'applied'
    && data.configuration_state !== 'restart_required';
  const workerMismatch = data.worker_config?.state === 'mismatch' || data.worker_config?.state === 'different';

  return <Stack gap={1.5}>
    <Stack gap={0.5} direction="row" flexWrap="wrap" alignItems="center" justifyContent="flex-end">
      <ActionIconButton icon="refresh" label="刷新配置" loading={refreshing} onClick={() => { clearAllDrafts(); setVersionChanged(false); reload(); }} />
      <ActionIconButton icon="info" label="诊断详情" to="/settings/diagnostics" />
      <ActionIconButton
        icon="source"
        label="显示配置来源"
        tooltip={showSources ? '隐藏配置来源' : '显示配置来源'}
        active={showSources}
        onClick={() => setShowSources((current) => !current)}
      />
    </Stack>
    {versionChanged && (
      <Alert
        severity="warning"
        action={
          <Button size="small" color="inherit" onClick={() => { clearAllDrafts(); setVersionChanged(false); reload(); }}>
            重新加载最新配置
          </Button>
        }
      >
        检测到部署配置或凭据版本在编辑期间已发生变化，请先重新加载最新配置基线，避免混用旧版本草稿。
      </Alert>
    )}
    {restartRequired && (
      <Alert severity="warning">
        配置或凭据已写入部署目录，需要重启 API / Worker 后生效。可前往 <RouterLink to="/settings/diagnostics">系统诊断</RouterLink> 核对生效摘要。
      </Alert>
    )}
    {stateUnknown && (
      <Alert severity="warning">
        无法确认当前配置同步状态（{data.configuration_state}），请前往 <RouterLink to="/settings/diagnostics">系统诊断</RouterLink> 核对。
      </Alert>
    )}
    {workerMismatch && (
      <Alert severity="warning">
        API 与 Worker 运行配置不一致，请同步重启 Worker 或前往 <RouterLink to="/settings/diagnostics">系统诊断</RouterLink> 核对配置挂载。
      </Alert>
    )}
    {Object.entries(fields).map(([name, entries], index) => {
      const target = section === 'providers' ? 'provider.' + name : name;
      const specs = specsByGroup[name] ?? [];
      const owned = new Set(specs.flatMap((spec) => spec.paths));
      const mainSpecs = specs.filter((spec) => !spec.id.includes('retrieval_override'));
      const retrievalSpecs = specs.filter((spec) => spec.id.includes('retrieval_override'));
      const serviceCreds = credsByService[name] ?? [];
      const basicCreds = serviceCreds.filter((c) => !c.advanced);
      const advancedCreds = serviceCreds.filter((c) => c.advanced);
      const statuses = serviceCreds.length > 0 ? [] : Object.entries(data.secrets ?? {}).filter(([key]) =>
        key.startsWith(section === 'providers' ? `providers.${name}.` : `infrastructure.${name}.`));
      const rest = entries.filter((field) => !owned.has(field.path));
      const basicList = rest.filter((field) => !isAdvanced(field.path));
      const advancedFields = rest.filter((field) => isAdvanced(field.path));
      const retrievalField = entries.find((field) => field.path.endsWith('retrieval_override.base_url'));
      const hasRetrieval = name === 'cloud' && Boolean(retrievalField?.effective);
      const retrievalDraftVal = retrievalSpecs[0] ? (endpointEdits[retrievalSpecs[0].id] ?? String(retrievalField?.yaml ?? retrievalField?.effective ?? '')) : '';
      const hasRetrievalDraftTarget = name === 'cloud' && Boolean(retrievalDraftVal.trim());

      const cardPaths = new Set(entries.map((field) => field.path));
      const cardChanges: Record<string, FieldValue> = {};
      for (const path of cardPaths) {
        if (path in changes) cardChanges[path] = changes[path]!;
      }

      // Target-scoped change sets: keep SiliconFlow main vs SiliconFlow Retrieval cleanly isolated.
      const isCloud = section === 'providers' && name === 'cloud';
      const mainChanges: Record<string, FieldValue> = {};
      const retrievalChanges: Record<string, FieldValue> = {};
      for (const [path, val] of Object.entries(cardChanges)) {
        if (isCloud) {
          if (!path.includes('.retrieval_override.')) mainChanges[path] = val;
          if (!path.endsWith('.cloud.base_url')) retrievalChanges[path] = val;
        } else {
          mainChanges[path] = val;
        }
      }

      const buildProbeCredentials = (probeTarget: string): Record<string, SecretProbeAction> => {
        const allowedTargets = probeTarget === 'provider.cloud.retrieval'
          ? new Set(['provider.cloud.retrieval', 'provider.cloud'])
          : new Set([probeTarget]);
        const payload: Record<string, SecretProbeAction> = {};
        for (const spec of serviceCreds) {
          if (!allowedTargets.has(spec.target)) continue;
          const draft = secretDrafts[spec.logical_name];
          if (!draft || draft.action === 'unchanged') continue;
          if (draft.action === 'replace') {
            payload[spec.logical_name] = { action: 'replace', value: draft.value };
          } else if (draft.action === 'clear') {
            payload[spec.logical_name] = { action: 'clear', confirm_clear: draft.confirmClear };
          }
        }
        return payload;
      };

      const mainProbeCreds = buildProbeCredentials(target);
      const retrievalProbeCreds = (hasRetrieval || hasRetrievalDraftTarget)
        ? buildProbeCredentials(target + '.retrieval')
        : {};
      const mainHasSecretDraft = Object.keys(mainProbeCreds).length > 0;
      const retrievalHasSecretDraft = Object.keys(retrievalProbeCreds).length > 0;
      const mainHasDraft = Object.keys(mainChanges).length > 0 || mainHasSecretDraft;
      const retrievalHasDraft = Object.keys(retrievalChanges).length > 0
        || retrievalHasSecretDraft
        || (!hasRetrieval && hasRetrievalDraftTarget);

      const mainTargetInvalid = entries.some((field) => (!isCloud || !field.path.includes('.retrieval_override.')) && Boolean(fieldErrors[field.path]))
        || mainSpecs.some((spec) => Boolean(endpointErrors[spec.id]))
        || serviceCreds.some((spec) => spec.target === target && Boolean(secretErrors[spec.logical_name]));
      const retrievalTargetInvalid = entries.some((field) => (!isCloud || !field.path.endsWith('.cloud.base_url')) && Boolean(fieldErrors[field.path]))
        || retrievalSpecs.some((spec) => Boolean(endpointErrors[spec.id]))
        || serviceCreds.some((spec) => (spec.target === target + '.retrieval' || spec.target === target) && Boolean(secretErrors[spec.logical_name]));

      const cardHasInvalidInput = entries.some((field) => Boolean(fieldErrors[field.path]))
        || specs.some((spec) => Boolean(endpointErrors[spec.id]))
        || serviceCreds.some((spec) => Boolean(secretErrors[spec.logical_name]));
      const cardHasAnySecretDraft = serviceCreds.some((spec) => (secretDrafts[spec.logical_name]?.action ?? 'unchanged') !== 'unchanged');
      const cardHasUnsavedChanges = Object.keys(cardChanges).length > 0 || cardHasInvalidInput || cardHasAnySecretDraft || Boolean(historyDrafts[name]);
      const hasEffectiveDiff = entries.some((field) => field.yaml !== null && !fieldValueEqual(field.yaml, field.effective));

      // Strictly non-sensitive per-target signatures (NEVER contain raw secret text or password hashes).
      const buildSignature = (
        scopedChanges: Record<string, FieldValue>,
        allowedCredTargets: Set<string>,
      ) => JSON.stringify([
        Object.keys(scopedChanges).sort().map((k) => [k, scopedChanges[k]]),
        serviceCreds
          .filter((spec) => allowedCredTargets.has(spec.target))
          .map((spec) => {
            const draft = secretDrafts[spec.logical_name];
            return [spec.logical_name, draft?.action ?? 'unchanged', draft?.editVersion ?? 0];
          }),
      ]);
      const mainSignature = buildSignature(mainChanges, new Set([target]));
      const retrievalSignature = buildSignature(retrievalChanges, new Set([target + '.retrieval', target]));
      targetSignaturesRef.current[target] = mainSignature;
      if (isCloud) targetSignaturesRef.current[target + '.retrieval'] = retrievalSignature;

      // Milvus plaintext host trust advisory (never mutates trusted_http_hosts silently!)
      let milvusUntrustedHost: string | null = null;
      if (section === 'infrastructure' && name === 'milvus') {
        const uriSpec = specs.find((spec) => spec.id.endsWith('.milvus.uri'));
        const activeUri = uriSpec ? (endpointEdits[uriSpec.id] ?? String(draftBase('infrastructure.milvus.uri') ?? '')) : '';
        const host = extractPlaintextMilvusHost(activeUri);
        if (host && !LOOPBACK_HOSTS.has(host)) {
          const trustField = byPath.get('infrastructure.milvus.trusted_http_hosts');
          const trustEdit = edits['infrastructure.milvus.trusted_http_hosts'];
          let trustList: string[] = [];
          if (trustEdit !== undefined) {
            const parsed = parseTrustedHosts(trustEdit);
            if (parsed.ok) trustList = parsed.hosts;
          } else if (Array.isArray(trustField?.yaml ?? trustField?.effective)) {
            trustList = ((trustField?.yaml ?? trustField?.effective) as string[]).map((h) => h.toLowerCase());
          }
          if (!trustList.includes(host)) milvusUntrustedHost = host;
        }
      }

      const title = sectionGroups[name] ?? name;
      const cardRestore = {
        name,
        title,
        paths: entries.map((field) => field.path),
        specIds: specs.map((spec) => spec.id),
        secretNames: serviceCreds.map((spec) => spec.logical_name),
        probeTargets: isService ? (isCloud ? [target, target + '.retrieval'] : [target]) : [],
        hasEffectiveDiff,
        includesRetrieval: isCloud && (hasRetrieval || hasRetrievalDraftTarget || retrievalSpecs.length > 0),
        hasPreview: Boolean(preview.data),
      };
      const openRestoreDialog = () => setRestoreTarget(cardRestore);
      const historyAction = <ActionIconButton icon="history" label="历史配置"
        onClick={() => setHistoryTarget({ ...cardRestore, dirty: cardHasUnsavedChanges })} />;

      const restoreAction = (
        <ActionIconButton
          icon="restore"
          label="恢复当前配置"
          disabled={!cardHasUnsavedChanges}
          onClick={openRestoreDialog}
        />
      );

      const renderCurrentFeedback = (key: string, labelTitle: string) => {
        const item = currentResults[key];
        if (!item || item.dismissed) return null;
        return <ProbeFeedback key={'current:' + key} title={labelTitle} mode="current" probe={item.probe} error={item.error}
          onClose={() => setCurrentResults((old) => ({ ...old, [key]: { ...old[key], dismissed: true } }))} />;
      };
      const renderDraftFeedback = (key: string, labelTitle: string, activeSig: string) => {
        const item = draftResults[key];
        if (!item || item.dismissed) return null;
        return <ProbeFeedback key={'draft:' + key} title={labelTitle} mode="draft"
          stale={item.signature !== activeSig}
          probe={item.probe} error={item.error}
          onRestore={cardHasUnsavedChanges ? openRestoreDialog : undefined}
          onClose={() => setDraftResults((old) => ({ ...old, [key]: { ...old[key], dismissed: true } }))} />;
      };

      const body = <>
        {statuses.length > 0 && <Stack direction="row" gap={1} flexWrap="wrap">
          {statuses.map(([key, configured]) => <Chip key={key} size="small" variant="outlined" color={configured ? 'success' : 'warning'}
            label={`${key.split('.').slice(2).join('.')} · ${configured ? 'Configured' : 'Missing'}`} />)}
        </Stack>}
        {milvusUntrustedHost && <Alert severity="warning">
          明文主机 <strong>{milvusUntrustedHost}</strong> 尚未加入受信任列表（trusted_http_hosts）。请展开下方「高级配置」显式添加该主机名，或改用 https:// / grpcs://。
        </Alert>}
        <Box sx={grid}>{mainSpecs.map(renderEndpoint)}{basicList.map(renderField)}{basicCreds.map(renderSecret)}</Box>
      </>;

      const advancedCount = advancedFields.length + retrievalSpecs.length + advancedCreds.length;
      const advanced = advancedCount > 0 ? <Accordion disableGutters elevation={0} square
        sx={{ '&::before': { display: 'none' }, bgcolor: 'transparent' }}>
        <AccordionSummary expandIcon={<span aria-hidden>▾</span>} sx={{ px: 0, minHeight: 36 }}>
          <Typography variant="body2" color="text.secondary">高级配置（{advancedCount}）</Typography>
        </AccordionSummary>
        <AccordionDetails sx={{ px: 0 }}><Box sx={grid}>{retrievalSpecs.map(renderEndpoint)}{advancedFields.map(renderField)}{advancedCreds.map(renderSecret)}</Box></AccordionDetails>
      </Accordion> : undefined;

      const primary = mainSpecs[0];
      const address = primary ? primary.compose(Object.fromEntries(primary.paths.map((path) => [path, byPath.get(path)?.effective as Scalar | undefined]))) : undefined;
      const common = { title, purpose: purposes[name], address, basic: body, advanced };
      if (!isService) {
        return <ServiceConfigCard
          key={name}
          {...common}
          state="unknown"
          hideStatus
          defaultExpanded={index === 0}
          actions={readOnly ? undefined :
            <Stack direction="row" alignItems="center" justifyContent="flex-end" sx={{ width: '100%', mt: -1, mb: -0.5 }}>
              {restoreAction}
              {historyAction}
            </Stack>
          }
        />;
      }

      const isTestingMain = testing === 'current:' + target || testing === 'draft:' + target;
      const isTestingRetrieval = testing === 'current:' + target + '.retrieval' || testing === 'draft:' + target + '.retrieval';
      const mainDisabledReason = mainTargetInvalid
        ? '请先修正当前配置或凭据中的非法字段后再测试连接。'
        : undefined;
      const mainTestBtn = <Button size="small" variant="outlined" color={mainHasDraft ? 'secondary' : 'primary'}
        disabled={testing !== null || mainTargetInvalid}
        onClick={() => (
          mainHasDraft
            ? runDraftTest(target, mainChanges, mainProbeCreds, mainSignature, name)
            : runCurrentTest(target)
        )}>
        {isTestingMain ? '测试中…' : '测试连接'}
      </Button>;

      const showRetrievalButton = hasRetrieval || hasRetrievalDraftTarget;
      const retrievalDisabledReason = retrievalTargetInvalid
        ? '请先修正 Retrieval 配置或凭据中的非法字段后再测试连接。'
        : undefined;
      const retrievalTestBtn = <Button size="small" variant="outlined" color={retrievalHasDraft ? 'secondary' : 'primary'}
        disabled={testing !== null || retrievalTargetInvalid}
        onClick={() => (
          retrievalHasDraft
            ? runDraftTest(target + '.retrieval', retrievalChanges, retrievalProbeCreds, retrievalSignature, name)
            : runCurrentTest(target + '.retrieval')
        )}>
        {isTestingRetrieval ? '测试中…' : '测试 Retrieval 连接'}
      </Button>;

      const missingRequiredCred = serviceCreds.length > 0
        ? serviceCreds.some((spec) => spec.required && !spec.configured)
        : statuses.some(([, configured]) => !configured);

      // Persisted current-config probe survives refresh / re-login / API restart; draft probes NEVER overwrite it!
      const effectiveCurrentProbe = currentResults[target]?.probe ?? data.connection_probes?.[target];
      const effectiveRetrievalProbe = hasRetrieval
        ? (currentResults[target + '.retrieval']?.probe ?? data.connection_probes?.[target + '.retrieval'])
        : undefined;
      const effectiveState = connectionState(effectiveCurrentProbe);

      return <ServiceConfigCard key={name} {...common}
        // Card header status ALWAYS reflects the persisted/latest running (effective) connection test, NEVER draft probes!
        state={effectiveState}
        probe={effectiveCurrentProbe}
        extraStatus={hasRetrieval ? (
          <Stack direction="row" alignItems="center" gap={0.25}>
            <Typography variant="caption" color="text.secondary">Retrieval</Typography>
            <ConnectionStatusIcon
              state={connectionState(effectiveRetrievalProbe)}
              probe={effectiveRetrievalProbe}
              targetLabel={`${title} Retrieval`}
              size={18}
            />
          </Stack>
        ) : undefined}
        warning={missingRequiredCred ? '存在未配置的必填凭据' : undefined}
        actions={readOnly ? undefined : <>
          {mainDisabledReason ? <Tooltip arrow title={mainDisabledReason}><span>{mainTestBtn}</span></Tooltip> : mainTestBtn}
          {showRetrievalButton && (
            retrievalDisabledReason
              ? <Tooltip arrow title={retrievalDisabledReason}><span>{retrievalTestBtn}</span></Tooltip>
              : retrievalTestBtn
          )}
          {restoreAction}
          {historyAction}
          {effectiveState === 'retest_required' && !currentResults[target] && !mainHasDraft && (
            <Typography variant="caption" color="warning.main">
              该服务连接配置或凭据已变更，上次测试结果已失效，请重新点击「测试连接」。
            </Typography>
          )}
          {(mainHasDraft || retrievalHasDraft) && <Typography variant="caption" color="text.secondary">
            当前存在未保存修改：点击测试将验证候选配置（尚未应用），不会覆盖当前生效连接状态。
          </Typography>}
        </>}
        feedback={<>
          {renderCurrentFeedback(target, title)}
          {hasRetrieval && renderCurrentFeedback(target + '.retrieval', title + ' Retrieval')}
          {renderDraftFeedback(target, title, mainSignature)}
          {renderDraftFeedback(target + '.retrieval', title + ' Retrieval', retrievalSignature)}
        </>} />;
    })}
    {!readOnly && hasAnyEdit && <Stack direction="row" gap={1} alignItems="center" flexWrap="wrap">
      <Button variant="contained"
        disabled={invalid || preview.isPending || (Object.keys(changes).length === 0 && Object.keys(secretPlanChanges).length === 0)}
        onClick={() => preview.mutate({ changes, secretChanges: secretPlanChanges })}>
        校验并预览差异
      </Button>
      <Button onClick={clearAllDrafts}>清空全部草稿</Button>
      <Chip size="small" color="warning" variant="outlined" label="有未保存的修改" />
    </Stack>}
    {!readOnly && historyTarget && <ConfigHistoryDialog section={section} card={historyTarget.name} title={historyTarget.title}
      revision={data.revision} secretRevision={data.secret_revision} label={label} dirty={historyTarget.dirty}
      onClose={() => setHistoryTarget(null)} onRestore={(detail) => executeCardRestore(historyTarget, detail)}
      onConflict={() => { setHistoryTarget(null); setVersionChanged(true); }} />}
    {restoreTarget && (
      <ConfirmDialog
        title={`恢复「${restoreTarget.title}」当前配置`}
        confirm="确认恢复"
        onClose={() => setRestoreTarget(null)}
        onConfirm={() => executeCardRestore(restoreTarget)}
        detail={
          <Stack gap={1}>
            <Typography variant="body2">
              将放弃「{restoreTarget.title}」卡片中的全部未保存修改（含基础配置、高级配置、Endpoint
              {restoreTarget.secretNames.length > 0 ? ' 及临时输入的凭据与待应用凭据操作' : ''}），恢复至当前编辑会话加载的配置基线。
            </Typography>
            {restoreTarget.includesRetrieval && (
              <Typography variant="caption" color="text.secondary">
                恢复范围包含 SiliconFlow 主连接与独立 Retrieval 配置及凭据草稿，不会影响 Local 或 DeepSeek 的草稿。
              </Typography>
            )}
            <Typography variant="caption" color="text.secondary">
              仅恢复当前表单草稿：不影响其他服务卡片的未保存修改，不写入 YAML、数据库或宿主机 Secret，不重启服务，也不会删除持久化连接测试记录。
            </Typography>
            {restartRequired && (
              <Alert severity="warning">
                部署目录已有已写入但尚未重启生效的配置：本次恢复将回到最新加载的部署 YAML 基线（而非重启前的运行内存值）；如需同步生效值请重启 API / Worker。
              </Alert>
            )}
            {!restartRequired && restoreTarget.hasEffectiveDiff && (
              <Alert severity="info">
                部分字段的当前生效值受环境变量覆盖而与 YAML 基线不同：恢复操作会将表单重置为已加载的 YAML 基线，不会修改进程环境变量。
              </Alert>
            )}
            {restoreTarget.hasPreview && (
              <Alert severity="info">
                恢复后将同时清除当前已生成但尚未应用的配置预览，防止混用旧草稿 Patch。
              </Alert>
            )}
            {versionChanged && (
              <Alert severity="warning">
                检测到部署配置版本已变更：建议在恢复后点击顶部「刷新配置」加载最新配置基线，避免混用旧版本。
              </Alert>
            )}
          </Stack>
        }
      />
    )}
    {preview.isError && <ErrorState error={preview.error} />}
    {!readOnly && preview.data && <Panel title="已校验 · 等待宿主机应用配置" tools={
      <Button variant="outlined" onClick={() => downloadCandidate(preview.data.candidate)}>下载配置 Patch</Button>}>
      <Stack className="panel-body" gap={1}>
        <Stack direction="row" gap={1} alignItems="center" flexWrap="wrap">
          <Chip size="small" color="warning" label="等待宿主机应用配置" />
          <Chip size="small" variant="outlined" label={`目标环境：${data.profile}`} />
          <Typography variant="body2">生效需要重启 {preview.data.restart.join('、') || '—'}。容器配置与凭据目录为只读挂载，请在宿主机执行受控应用脚本并重启服务后复查生效值。</Typography>
        </Stack>
        {preview.data.requires_endpoint_confirmation && <Alert severity="warning">连接或凭据变更需要宿主机授权（--confirm-endpoint）。</Alert>}
        {preview.data.requires_data_compatibility_review && <Alert severity="warning">切换数据源前需核对历史数据和索引兼容性（--confirm-data-compatibility）。</Alert>}
        {preview.data.apply_plan && <Alert severity="info">
          <Typography variant="body2" fontWeight={600}>宿主机受控应用命令（Patch 文件不含任何明文凭据）</Typography>
          <Box component="pre" sx={{ m: 0, mt: 0.5, whiteSpace: 'pre-wrap', wordBreak: 'break-all', fontSize: 12 }}>
            {preview.data.apply_plan.command_hint}
          </Box>
          {preview.data.apply_plan.secret_delivery && (
            <Typography variant="caption" display="block" sx={{ mt: 0.5 }}>
              凭据注入方式：{preview.data.apply_plan.secret_delivery}
            </Typography>
          )}
        </Alert>}
      </Stack>
      {preview.data.diff.length > 0 && (
        <DataTable headers={['字段', 'YAML 原值', 'YAML 草稿', '当前生效', '重启后生效', '生效来源']} rows={preview.data.diff.map((row) => ({
          id: row.path, cells: [row.path, formatFieldValue(row.yaml_before), formatFieldValue(row.yaml_after),
            formatFieldValue(row.effective_before), formatFieldValue(row.effective_after), row.effective_source],
        }))} />
      )}
      {(preview.data.secret_diff?.length ?? 0) > 0 && (
        <Box sx={{ mt: 1 }}>
          <Typography variant="subtitle2" sx={{ px: 2, pt: 1 }}>凭据变更摘要（已脱敏，不含明文或长度）</Typography>
          <DataTable
            headers={['凭据项', '凭据引用', '当前状态', '目标操作', '来源类型']}
            rows={(preview.data.secret_diff ?? []).map((row) => ({
              id: row.logical_name,
              cells: [row.label, row.secret_ref, row.configured_before ? '已配置' : '未配置', row.status_label, row.source_kind],
            }))}
          />
        </Box>
      )}
    </Panel>}
  </Stack>;
}

type DiagnosticsSecretStatus = {
  logical_name: string; service: string; label: string; secret_ref: string;
  configured: boolean; source_kind: string; required: boolean;
};

type DiagnosticsData = {
  mode: string; profile: string; schema_version?: string;
  configuration_state?: string; restart_required?: boolean; config_drift?: boolean;
  sources: string[]; shared_config_digest: string;
  database: { status: string; name?: string; role?: string; revision?: string };
  worker_config: { state: string; shared_digest?: string; last_seen?: string };
  connections: Record<string, Probe>;
  secret_statuses?: DiagnosticsSecretStatus[];
  environment_overrides: string[]; warnings: string[];
};

export function Diagnostics() {
  const user = useAuth();
  const canManage = canManageSystem(user);
  const bootstrap = useBootstrapStatus(canManage);
  const managed = bootstrap.data?.source === 'bootstrap';
  const query = useQuery({ queryKey: ['settings', 'diagnostics', user.employee_id], enabled: canManage && bootstrap.data?.source === 'deployment',
    queryFn: ({ signal }) => api<DiagnosticsData>('/settings/diagnostics', { signal }) });
  const auditQuery = useQuery({ queryKey: ['settings', 'audit', user.employee_id], enabled: canManage,
    queryFn: ({ signal }) => api<{ items: AuditItem[] }>('/settings/audit?limit=30', { signal }) });
  if (!canManage) return <Alert severity="info">系统诊断仅限 SUPER_ADMIN。请前往个人设置修改自身密码。</Alert>;
  const values = managed ? undefined : query.data;
  const deployStateText = values?.configuration_state === 'applied'
    ? '已同步（运行配置与部署配置一致）'
    : values?.configuration_state === 'restart_required'
      ? '配置已写入，需要重启生效'
      : values?.configuration_state ?? '未知';
  return <Stack gap={2}>
    <PageHeader title="系统诊断" actions={<ModelAdminBar />} />
    {bootstrap.isError && <Alert severity="error">无法读取数据库状态</Alert>}
    <>{managed ? <SystemDiagnostics database={bootstrap.data?.database_ready ? '已连接' : '未就绪'} revision={bootstrap.data?.source === 'bootstrap' ? bootstrap.data.revision : undefined} /> : <QueryStatus query={query} />}{values && <Panel title="运行配置与环境状态" tools={
      <ActionIconButton icon="refresh" label="刷新诊断" loading={query.isFetching || auditQuery.isFetching}
        onClick={() => { void query.refetch(); void auditQuery.refetch(); }} />
    }>
      <Stack className="panel-body" gap={1}>
        <Typography>运行环境与 Profile · {values.mode} / {values.profile}{values.schema_version ? `（Schema ${values.schema_version}）` : ''}</Typography>
        <Typography>部署配置状态 · {deployStateText} · 配置漂移：{values.config_drift ? '是' : '否'} · 需要重启：{values.restart_required ? '是' : '否'}</Typography>
        <Typography className="wrap">API Shared Config Digest · {values.shared_config_digest}</Typography>
        <Typography className="wrap">Worker · {values.worker_config.state} {values.worker_config.shared_digest} {formatDate(values.worker_config.last_seen)}</Typography>
        <Typography>PostgreSQL · {values.database.status} {values.database.name} {values.database.role} {values.database.revision}</Typography>
        <Typography className="wrap">配置来源 · {values.sources.join('、')}</Typography>
        <Typography className="wrap">环境覆盖 · {values.environment_overrides.join('、') || '无'}</Typography>
        {values.warnings.map((warning) => <Alert key={warning} severity="warning">{warning}</Alert>)}
      </Stack>
      <DataTable
        headers={['连接目标', '测试状态', '适用于当前配置', '耗时', '错误码 / 说明', '最近测试时间']}
        rows={Object.entries(values.connections).map(([name, probe]) => ({
          id: name,
          cells: [
            name,
            <Stack direction="row" gap={0.75} alignItems="center">
              <ConnectionStatusIcon state={connectionState(probe)} probe={probe} targetLabel={name} size={18} />
              <span>{probeStateLabel(probe)}</span>
            </Stack>,
            probe.valid_for_current === false ? '否（配置已变更）' : '是',
            probe.latency_ms !== undefined && probe.latency_ms !== null ? `${probe.latency_ms} ms` : '—',
            probe.error ?? '—',
            formatProbeTime(probe.checked_at) ?? '—',
          ],
        }))}
        empty="暂无持久化连接测试记录"
      />
    </Panel>}
    {(values?.secret_statuses?.length ?? 0) > 0 && <Panel title="凭据配置状态（非敏感）">
      <DataTable
        headers={['服务', '凭据项', '凭据引用', '状态', '来源类型']}
        rows={(values?.secret_statuses ?? []).map((sec) => ({
          id: sec.logical_name,
          cells: [sec.service, sec.label, sec.secret_ref, sec.configured ? '已配置' : (sec.required ? '未配置（必填）' : '未配置（可选）'), sec.source_kind],
        }))}
      />
    </Panel>}
    {auditQuery.isError && <Alert severity="error">无法读取配置操作记录</Alert>}
    {auditQuery.data && <AuditLog items={auditQuery.data.items} />}</>
  </Stack>;
}
