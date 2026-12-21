import { useQuery } from '@tanstack/react-query';
import { Link as RouterLink } from 'react-router-dom';
import { Alert, Box, Button, Chip, Divider, Paper, Stack, Tooltip, Typography } from '@mui/material';
import { api } from '../../api/client';
import { ActionIconButton, ErrorState, Icon, type IconName } from '../../components/ui';
import { InfoTip, formatProbeTime } from './ServiceConfigCard';

export type WorkerInstanceInfo = {
  worker_id: string;
  role: string;
  activity: string;
  heartbeat_at: string;
  fresh: boolean;
  config_matched: boolean;
};

export type WorkerRuntimeStatusData = {
  checked_at: string;
  worker: {
    status: 'healthy' | 'abnormal' | 'unknown';
    reason: string;
    basis: string;
    basis_label: string;
    last_heartbeat_at: string | null;
    heartbeat_ttl_seconds: number;
    instance_count: number | null;
    instances: WorkerInstanceInfo[];
    config_consistency: 'matched' | 'mismatch' | 'stale' | 'unknown';
    api_shared_digest: string;
    worker_shared_digest: string | null;
  };
  tasks: {
    available: boolean;
    scope: string;
    scope_label: string;
    failed_scope_note: string;
    waiting_claim: number | null;
    running: number | null;
    waiting_retry: number | null;
    failed: number | null;
    expired_lease: number | null;
    secondary_queues?: Record<string, { queued: number; running: number; failed: number }>;
  };
};

const WORKER_STATUS_VISUAL: Record<
  WorkerRuntimeStatusData['worker']['status'],
  { icon: IconName; color: string; label: string }
> = {
  healthy: { icon: 'checkCircle', color: 'success.main', label: '运行正常' },
  abnormal: { icon: 'errorCircle', color: 'error.main', label: '运行异常' },
  unknown: { icon: 'helpCircle', color: 'warning.main', label: '状态未知' },
};

const REASON_LABELS: Record<string, string> = {
  active_heartbeat: '收到有效 Worker 实例级心跳',
  config_heartbeat_fresh: '收到有效 Worker 配置表心跳（兼容模式）',
  heartbeat_expired: 'Worker 心跳已过期，进程可能已异常退出或卡死',
  worker_stopped: 'Worker 已按计划停止，当前无活跃实例',
  no_heartbeat_record: '尚未收到 Worker 实例级心跳记录',
  db_unavailable: '数据库不可访问',
};

const CONSISTENCY_LABELS: Record<string, string> = {
  matched: '与 API 配置一致',
  mismatch: '与 API 配置不一致',
  stale: '心跳过期，无法确认当前配置一致性',
  unknown: '未知',
};

/** Compute factual relative time from real Worker heartbeat timestamp vs server snapshot time. */
export function formatRelativeHeartbeat(heartbeatAt?: string | null, referenceAt?: string | null): string {
  if (!heartbeatAt) return '尚无记录';
  const hbMs = Date.parse(heartbeatAt);
  if (Number.isNaN(hbMs)) return '尚无记录';
  const refParsed = referenceAt ? Date.parse(referenceAt) : Number.NaN;
  const refMs = Number.isNaN(refParsed) ? Date.now() : refParsed;
  const diffSec = Math.max(0, Math.round((refMs - hbMs) / 1000));
  if (diffSec < 60) return `${diffSec} 秒前`;
  const diffMin = Math.floor(diffSec / 60);
  if (diffMin < 60) return `${diffMin} 分钟前`;
  const diffHours = Math.floor(diffMin / 60);
  if (diffHours < 24) return `${diffHours} 小时前`;
  return `${Math.floor(diffHours / 24)} 天前`;
}

export function buildWorkerTooltipLines(data: WorkerRuntimeStatusData): string[] {
  const { worker } = data;
  const visual = WORKER_STATUS_VISUAL[worker.status];
  const lines: string[] = [
    `运行状态：${visual.label}（${REASON_LABELS[worker.reason] ?? worker.reason}）`,
    `判断依据：${worker.basis_label}`,
    `完整心跳时间：${formatProbeTime(worker.last_heartbeat_at) ?? '尚无记录'}`,
    `状态更新时间：${formatProbeTime(data.checked_at) ?? '—'}`,
    `心跳有效期：${worker.heartbeat_ttl_seconds} 秒`,
    `活跃实例数：${worker.instance_count === null ? '未知' : `${worker.instance_count} 个`}`,
    `配置一致性：${CONSISTENCY_LABELS[worker.config_consistency] ?? worker.config_consistency}`,
  ];
  if (worker.instances.length > 0) {
    const ids = worker.instances
      .map((item) => `${item.worker_id}（${item.role} / ${item.activity}）`)
      .join('、');
    lines.push(`Worker 实例：${ids}`);
  }
  return lines;
}

export function buildTaskScopeTooltip(tasks: WorkerRuntimeStatusData['tasks']): string {
  if (tasks.scope === 'v5_document_update_jobs') {
    return '统计全部文档任务。处理中仅含租约有效的任务。' + tasks.failed_scope_note;
  }
  const lines = [
    `统计范围：${tasks.scope_label}`,
    '待处理：状态为 queued、未超重试上限且已到可领取时间的任务（与等待重试严格互斥）。',
    '处理中：状态为 running 且租约未过期；过期未回收租约单独提示，不计入正常处理中。',
    '等待重试：状态为 queued 且等待下一次重试时间（next_retry_at > now）。',
    `最终失败：${tasks.failed_scope_note}`,
  ];
  const sec = tasks.secondary_queues ?? {};
  if (sec.vector_index_jobs) {
    lines.push(
      `向量索引队列（独立统计）：排队 ${sec.vector_index_jobs.queued} · 处理中 ${sec.vector_index_jobs.running} · 失败 ${sec.vector_index_jobs.failed}`,
    );
  }
  if (sec.embedding_rebuilds) {
    lines.push(
      `知识库重建队列（独立统计）：排队 ${sec.embedding_rebuilds.queued} · 处理中 ${sec.embedding_rebuilds.running} · 失败 ${sec.embedding_rebuilds.failed}`,
    );
  }
  return lines.join('\n');
}

/**
 * Compact, read-only Worker runtime status & document processing task overview.
 * Uses an independent TanStack Query so polling / manual refresh NEVER resets
 * or interferes with unsaved Worker parameter drafts in SettingsEditor.
 */
export function WorkerRuntimeOverview({ actor }: { actor?: string | null }) {
  const query = useQuery({
    queryKey: ['settings', 'worker-status', actor ?? ''],
    queryFn: ({ signal }) => api<WorkerRuntimeStatusData>('/settings/worker-status', { signal }),
    refetchInterval: 20_000,
    refetchIntervalInBackground: false,
    retry: false,
  });

  const data = query.data;
  const status = data?.worker.status ?? 'unknown';
  const visual = WORKER_STATUS_VISUAL[status];
  const tooltipLines = data ? buildWorkerTooltipLines(data) : ['正在读取 Worker 运行状态…'];
  const tasks = data?.tasks;
  const expiredLeaseCount = tasks?.expired_lease ?? 0;

  const instanceSummary = data
    ? (data.worker.instance_count === null ? '实例数未知' : `${data.worker.instance_count} 个实例`)
    : null;
  const heartbeatRelative = data
    ? formatRelativeHeartbeat(data.worker.last_heartbeat_at, data.checked_at)
    : null;
  const summaryLine = data
    ? `${visual.label} · ${instanceSummary} · 最近心跳 ${heartbeatRelative}`
    : '正在读取运行状态…';

  const statItems = [
    { key: 'waiting_claim', label: '待处理', value: tasks?.waiting_claim, color: 'text.primary' },
    { key: 'running', label: '处理中', value: tasks?.running, color: 'primary.main' },
    { key: 'waiting_retry', label: '等待重试', value: tasks?.waiting_retry, color: 'warning.main' },
    { key: 'failed', label: '最终失败', value: tasks?.failed, color: (tasks?.failed ?? 0) > 0 ? 'error.main' : 'text.primary' },
  ];

  return (
    <Paper variant="outlined" sx={{ p: 2 }} data-testid="worker-runtime-overview">
      <Stack gap={1.5}>
        {/* 1. Worker 运行状态 */}
        <Stack direction="row" alignItems="center" justifyContent="space-between" gap={1.5} flexWrap="wrap">
          <Stack direction="row" alignItems="center" gap={1.25} minWidth={0}>
            <Tooltip
              arrow
              placement="right"
              enterTouchDelay={0}
              leaveTouchDelay={4000}
              title={
                <Stack gap={0.25} sx={{ py: 0.25 }}>
                  {tooltipLines.map((line, index) => (
                    <Typography key={index} variant="caption" component="div" sx={{ color: 'inherit', lineHeight: 1.45 }}>
                      {line}
                    </Typography>
                  ))}
                </Stack>
              }
            >
              <Box
                component="span"
                role="img"
                tabIndex={0}
                aria-label={`Worker 运行状态：${visual.label}`}
                data-worker-status={status}
                data-worker-icon={visual.icon}
                sx={{
                  display: 'inline-flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  p: 0.4,
                  borderRadius: '50%',
                  color: visual.color,
                  cursor: 'help',
                  outline: 'none',
                  flexShrink: 0,
                  '&:hover': { bgcolor: 'action.hover' },
                  '&:focus-visible': { boxShadow: (theme) => `0 0 0 2px ${theme.palette.primary.main}` },
                }}
              >
                <Icon name={visual.icon} size={21} />
              </Box>
            </Tooltip>
            <Box minWidth={0}>
              <Typography variant="subtitle1" fontWeight={650} sx={{ lineHeight: 1.3 }}>
                Worker 运行状态
              </Typography>
              <Typography variant="body2" color="text.secondary" data-testid="worker-status-summary">
                {summaryLine}
              </Typography>
            </Box>
          </Stack>
          <Stack direction="row" alignItems="center" gap={0.5} flexShrink={0}>
            <ActionIconButton
              icon="refresh"
              label="刷新 Worker 状态"
              loading={query.isFetching}
              onClick={() => { void query.refetch(); }}
            />
            <Button
              size="small"
              component={RouterLink}
              to="/tasks"
              endIcon={<Icon name="arrow" size={14} />}
            >
              任务中心
            </Button>
          </Stack>
        </Stack>

        {query.isError && <ErrorState error={query.error} retry={() => void query.refetch()} stale={Boolean(data)} />}

        {data?.worker.status === 'abnormal' && (
          <Alert severity="error">
            {REASON_LABELS[data.worker.reason] ?? 'Worker 运行异常'}（判断依据：{data.worker.basis_label}）。
          </Alert>
        )}

        {data?.worker.config_consistency === 'mismatch' && (
          <Alert severity="warning">
            API 与 Worker 运行配置不一致，请同步重启 Worker 或前往 <RouterLink to="/settings/diagnostics">系统诊断</RouterLink> 核对。
          </Alert>
        )}

        <Divider />

        {/* 2. 文档处理任务 */}
        <Stack gap={1}>
          <Stack direction="row" alignItems="center" gap={0.5} flexWrap="wrap">
            <Typography variant="body2" fontWeight={650}>文档处理任务</Typography>
            {tasks && <InfoTip text={buildTaskScopeTooltip(tasks)} />}
            {expiredLeaseCount > 0 && (
              <Tooltip
                arrow
                title="处于 running 状态但租约已过期的任务，未计入正常「处理中」数量，等待 Worker 安全回收与重试。"
              >
                <Chip
                  size="small"
                  color="warning"
                  variant="outlined"
                  label={`租约过期未回收 ${expiredLeaseCount}`}
                  sx={{ ml: 'auto' }}
                />
              </Tooltip>
            )}
          </Stack>

          <Box
            sx={{
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fit, minmax(110px, 1fr))',
              gap: 1.25,
            }}
          >
            {statItems.map((item) => (
              <Box
                key={item.key}
                data-worker-stat={item.key}
                sx={{
                  px: 1.5,
                  py: 1,
                  border: '1px solid',
                  borderColor: 'divider',
                  borderRadius: 1,
                }}
              >
                <Typography variant="caption" color="text.secondary" display="block">
                  {item.label}
                </Typography>
                <Typography variant="h6" fontWeight={700} sx={{ color: item.color, lineHeight: 1.3 }}>
                  {item.value === null || item.value === undefined ? '—' : item.value}
                </Typography>
              </Box>
            ))}
          </Box>
        </Stack>
        {query.isLoading && <Typography>正在读取运行状态…</Typography>}
        {tasks && !tasks.available && <Alert severity="warning">暂时无法读取任务统计，请稍后刷新。</Alert>}
        <Divider />
        <Box component="details" sx={{ overflowWrap: 'anywhere' }}>
          <Typography component="summary" variant="subtitle2" sx={{ cursor: 'pointer' }}>执行参数与实例信息（只读）</Typography>
          <Stack gap={1} mt={1.5} color="text.secondary" typography="body2">
            <div>每个实例串行处理 1 个任务，每 3 秒上报心跳。心跳有效期为 {data?.worker.heartbeat_ttl_seconds ?? '—'} 秒。</div>
            <div>任务租约由部署设置，启动时限定在 30 至 600 秒。每隔租期的三分之一续租。租期和空闲轮询间隔调整后需重启执行进程。</div>
            <div>失败后可在任务中心手动重试，直接进入待处理队列。当前没有延时重试队列或统一的任务总超时。</div>
            {data?.worker.instances.map(item => <div key={item.worker_id}>{item.worker_id} · {item.fresh ? '心跳正常' : '心跳已过期'} · {formatProbeTime(item.heartbeat_at)}</div>)}
            {data && !data.worker.instances.length && <div>暂无实例心跳记录</div>}
          </Stack>
        </Box>
      </Stack>
    </Paper>
  );
}
