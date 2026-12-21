import { useMutation, useQueryClient } from '@tanstack/react-query';
import { Button, Paper, Stack, Typography } from '@mui/material';
import { Link } from 'react-router-dom';
import { processingRunsApi } from '../../api/processingRuns';
import { vectorIndexesApi } from '../../api/vectorIndexes';
import type { AutoIndexRequest } from '../../api/types';
import { modelLabel } from '../../components/ModelSelector';
import { ErrorState, StatusChip } from '../../components/ui';
import { scope } from '../../hooks/useQueries';

const reasons: Record<string, string> = {
  KB_EMBEDDING_NOT_BOUND: '等待设置知识库 Embedding。',
  KB_EMBEDDING_REBUILD_IN_PROGRESS: '等待整库索引重建完成。',
  INDEX_OTHER_MODEL_JOB_PENDING: '等待该文档已有的索引任务完成。',
  INDEX_MEMBERSHIP_CHANGED: '文档已从该知识库移除。',
  PROCESSING_NOT_COMPLETED: '等待 PDF 处理成功。',
  ALREADY_INDEXED: '复用该知识库已有的有效索引。',
  INDEX_NOT_ACTIVE: '当前没有有效的索引。',
  MODEL_DISABLED: '绑定的 Embedding 模型已停用（已停止自动重试，重新启用模型后可手动重试）。',
  PROVIDER_DISABLED: '所属 Provider 已禁用（已停止自动重试，启用后可手动重试）。',
  PROVIDER_NOT_CONFIGURED: '所属 Provider 缺少配置或凭据（已停止自动重试）。',
};

export function AutoIndexStatus({ requests, kbId }: { requests?: AutoIndexRequest[]; kbId?: string }) {
  const visible = requests?.filter((request) => !kbId || request.kb_id === kbId) ?? [];
  return visible.map((request) => <AutoIndexRow key={request.kb_id} request={request} />);
}

function AutoIndexRow({ request }: { request: AutoIndexRequest }) {
  const client = useQueryClient();
  const retry = useMutation({
    mutationFn: () => processingRunsApi.retryAutoIndex(request.run_id, request.kb_id),
    onSuccess: () => client.invalidateQueries({ queryKey: scope.runs }),
  });
  return <Paper variant="outlined" sx={{ p: 1.5, mb: 1.5 }}>
    <Stack gap={0.75}>
      <Stack direction="row" flexWrap="wrap" gap={1} alignItems="center">
        <Typography fontWeight={650}>自动索引</Typography>
        <StatusChip value={request.status} />
        <Typography variant="body2">ChunkBuild {request.chunk_build_status === 'completed' ? '已完成' : '待构建'}</Typography>
        {request.retrieval_ready && <Typography variant="body2" color="success.main">可检索</Typography>}
      </Stack>
      {request.config && <Typography variant="caption" className="wrap">{modelLabel(request.config)}</Typography>}
      {request.reason && <Typography variant="caption" className="wrap">{reasons[request.reason] ?? request.reason}</Typography>}
      <Stack direction="row" gap={1}>
        {request.job_id && <Button size="small" component={Link} to={'/tasks?type=index&kb=' + request.kb_id + '&job=' + request.job_id}>查看索引任务</Button>}
        {request.can_retry && <Button size="small" onClick={() => retry.mutate()} disabled={retry.isPending}>重试自动索引</Button>}
      </Stack>
      {retry.isError && <ErrorState error={retry.error} />}
    </Stack>
  </Paper>;
}

export function RetryIndexJob({ jobId, kbId }: { jobId: string; kbId: string }) {
  const client = useQueryClient();
  const retry = useMutation({
    mutationFn: () => vectorIndexesApi.retry(jobId),
    onSuccess: () => {
      void client.invalidateQueries({ queryKey: scope.jobs(kbId) });
      void client.invalidateQueries({ queryKey: scope.runs });
    },
  });
  return <Stack gap={0.5} alignItems="flex-start">
    <Button size="small" onClick={() => retry.mutate()} disabled={retry.isPending || retry.isSuccess}>重试索引</Button>
    {retry.isSuccess && (retry.data.job
      ? <Button size="small" component={Link} to={'/tasks?type=index&kb=' + kbId + '&job=' + retry.data.job.id}>查看重试任务</Button>
      : <Typography variant="caption">已有有效索引</Typography>)}
    {retry.isError && <ErrorState error={retry.error} />}
  </Stack>;
}
