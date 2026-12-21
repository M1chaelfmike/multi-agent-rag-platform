import { useQueries, useQuery } from '@tanstack/react-query';
import { Box, Button, Paper, Stack, Typography } from '@mui/material';
import { Link } from 'react-router-dom';
import { knowledgeBasesApi } from '../../api/knowledgeBases';
import { documentsApi } from '../../api/documents';
import { processingRunsApi } from '../../api/processingRuns';
import { api, ApiError, request } from '../../api/client';
import { DataTable, Icon, PageHeader, Panel, QueryStatus, StatusChip, formatDate } from '../../components/ui';
import { scope, useRuns } from '../../hooks/useQueries';
import { canManageSystem, useAuth } from '../../hooks/useAuth';

export function Overview() {
  const user = useAuth();
  if (canManageSystem(user)) return <SystemOverview />;
  return <>
    <PageHeader title="概览" />
    <Stack direction="row" gap={2} flexWrap="wrap">
      <Button component={Link} to="/knowledge-bases" variant="contained">打开知识库</Button>
      <Button component={Link} to="/retrieval" variant="outlined">检索实验台</Button>
      {user.role === 'ADMIN' && <Button component={Link} to="/tasks" variant="outlined">任务中心</Button>}
    </Stack>
  </>;
}

function SystemOverview() {
  const health = useQuery({ queryKey: ['health'], queryFn: ({ signal }) => request<{ status: string; processing_execution_mode?: string }>('/health', { signal }) });
  const operations = useQuery({
    queryKey: ['studio', 'operations'], refetchInterval: 15000,
    queryFn: ({ signal }) => api<{
      status_counts: Record<string, Record<string, number>>;
      active_worker_leases: number; latest_active_heartbeat: string | null;
      repeat_attempts: number; manual_retry_requests: number; latest_pdf_completion: string | null;
    }>('/studio/operations', { signal }),
  });
  const counts = useQueries({ queries: [
    { queryKey: [...scope.kb, 'count'], queryFn: ({ signal }: { signal: AbortSignal }) => knowledgeBasesApi.list({ limit: 1 }, signal).then((page) => page.total) },
    { queryKey: [...scope.documents, 'count'], queryFn: ({ signal }: { signal: AbortSignal }) => documentsApi.list(undefined, { limit: 1 }, signal).then((page) => page.total) },
    { queryKey: ['studio', 'indexed-count'], queryFn: ({ signal }: { signal: AbortSignal }) => api<{ indexed_documents: number }>('/studio/indexed-count', { signal }).then((data) => data.indexed_documents) },
    ...(['running', 'failed'] as const).map((status) => ({
      queryKey: [...scope.runs, 'count', status], queryFn: ({ signal }: { signal: AbortSignal }) => processingRunsApi.list({ limit: 1, status }, signal).then((page) => page.total),
      refetchInterval: 15000,
    })),
  ] });
  const runs = useRuns({ limit: 6 });
  const statusCounts = operations.data?.status_counts;
  const countStatus = (table: string, status: string) => statusCounts?.[table] ? statusCounts[table][status] ?? 0 : '—';
  const metrics = [
    { label: '知识库', icon: 'library', tone: '' }, { label: '已登记文档', icon: 'document', tone: '' },
    { label: '已索引文档', icon: 'index', tone: 'green' }, { label: '运行中的 PDF 任务', icon: 'clock', tone: 'amber' },
    { label: '失败的 PDF 任务', icon: 'warning', tone: 'rose' },
  ] as const;
  return <>
    <PageHeader title="概览" description="查看文档处理和索引状态，或进入知识库继续工作。"
      actions={<Button component={Link} to="/knowledge-bases" variant="contained" startIcon={<Icon name="library" size={17} />}>打开知识库</Button>} />
    <Stack gap={2.5}>
      <Box className="grid-metrics">{metrics.map((metric, index) => {
        const count = counts[index];
        return <Paper key={metric.label} variant="outlined" className="metric">
          <Stack gap={1.2}><Box className={'metric-icon ' + metric.tone}><Icon name={metric.icon} size={17} /></Box>
            <Typography color="text.secondary" variant="body2">{metric.label}</Typography>
            <Typography variant="h4" component="p" className="mono">{count.data ?? '—'}</Typography>
            {count.isError && <Typography variant="caption" color="text.secondary">{count.data === undefined ? '当前不可用' : '数据可能过期'}</Typography>}
          </Stack>
        </Paper>;
      })}</Box>
      <Box className="grid-two">
        <Panel title="最近的 PDF 处理" tools={<Button component={Link} to="/tasks" endIcon={<Icon name="arrow" size={16} />}>任务中心</Button>}>
          <QueryStatus query={runs} />
          {runs.data && <DataTable headers={['文档', '状态', '提交时间']} rows={runs.data.items.map((run) => ({
            id: run.id, cells: [<Link to={'/tasks?run=' + run.id} className="wrap">{run.document_title ?? run.document_id}</Link>, <StatusChip value={run.status} />, formatDate(run.created_at)],
          }))} empty="暂无处理任务" />}
        </Panel>
        <Stack gap={2}>
          <Panel title="服务状态"><Stack className="panel-body" gap={1.4}>
            <QueryStatus query={health} />
            {health.data && <><Stack direction="row" justifyContent="space-between"><Typography>FastAPI</Typography><StatusChip value={health.data.status} /></Stack>
              {health.data.processing_execution_mode && <Stack direction="row" justifyContent="space-between"><Typography>处理模式</Typography><Typography color="text.secondary">{health.data.processing_execution_mode}</Typography></Stack>}</>}
          </Stack></Panel>
          {!(operations.error instanceof ApiError && operations.error.status === 404) && <Panel title="任务运行摘要">
            <Stack className="panel-body" gap={1}>
              <QueryStatus query={operations} />
              {operations.data && <>
                <Typography>待处理 PDF {countStatus('processing_runs', 'queued')} · 已完成 {countStatus('processing_runs', 'completed')}</Typography>
                <Typography>待建索引 {countStatus('vector_index_jobs', 'queued')} · 索引失败 {countStatus('vector_index_jobs', 'failed')}</Typography>
                <Typography>重复执行 {operations.data.repeat_attempts} · 手动重试 {operations.data.manual_retry_requests}</Typography>
                <Typography variant="caption" color="text.secondary">最近 PDF 完成 {formatDate(operations.data.latest_pdf_completion)}</Typography>
                <Typography variant="caption" color="text.secondary">活动 Worker 租约 {operations.data.active_worker_leases} · 心跳 {formatDate(operations.data.latest_active_heartbeat)}</Typography>
              </>}
            </Stack>
          </Panel>}
          <Panel title="检索实验台"><Stack alignItems="flex-start" className="panel-body" gap={1.5}>
            <Typography color="text.secondary" variant="body2">查询知识库索引，检查命中来源并比较重排序结果。</Typography>
            <Button component={Link} to="/retrieval" endIcon={<Icon name="arrow" size={16} />} variant="outlined">开始检索</Button>
          </Stack></Panel>
        </Stack>
      </Box>
    </Stack>
  </>;
}
