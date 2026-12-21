import { useMutation, useQueryClient } from '@tanstack/react-query';
import { Alert, Box, Button, Stack, Typography } from '@mui/material';
import { processingRunsApi } from '../../api/processingRuns';
import type { ProcessingRun } from '../../api/types';
import { modelLabel } from '../../components/ModelSelector';
import { CopyableId, ErrorState, TaskStatus, formatDate } from '../../components/ui';
import { scope } from '../../hooks/useQueries';
import { AutoIndexStatus } from '../indexing/AutoIndexStatus';

const stages = [
  ['mineru', 'MinerU 解析'], ['extract_and_recover', '提取与恢复'], ['minio', '存储资产'],
  ['markdown_assets', '合成资产'], ['vlm_captions', 'VLM 图片描述'], ['table_descriptions', '表格描述'],
  ['finalize', '最终 Markdown'], ['quality_check', '质量检查'],
];
export const stageLabel = (stage?: string | null) => stages.find(([id]) => id === stage)?.[1] ?? stage;
export function Timeline({ steps, status, current }: { steps: string[]; status: string; current: number }) {
  return <Box component="ol" sx={{ display: 'grid', gap: 0.8, pl: 2.5, my: 0 }}>
    {steps.map((step, index) => {
      const completed = status === 'completed' || index < current;
      return <Typography key={step} component="li" color={completed ? 'success.main' : index === current ? 'primary.main' : 'text.secondary'} fontWeight={index === current ? 700 : 500}>
        {step}{completed ? ' · 已完成' : index === current ? ' · 当前阶段' : ''}
      </Typography>;
    })}
  </Box>;
}
export function RunDetails({ run }: { run: ProcessingRun }) {
  const client = useQueryClient();
  const retry = useMutation({
    mutationFn: () => processingRunsApi.retry(run.id),
    onSuccess: () => {
      void client.invalidateQueries({ queryKey: scope.runs });
      void client.invalidateQueries({ queryKey: scope.documents });
    },
  });
  return <Stack gap={1.5}>
    <TaskStatus status={run.status} phase={stageLabel(run.current_stage)} updated={run.updated_at ?? run.finished_at} />
    <CopyableId key={run.id} value={run.id} />
    <Typography className="wrap">VLM · {run.model_config ? modelLabel(run.model_config) : '无模型快照'}</Typography>
    {run.model_config?.caption_language && <Typography>图片解读语言 · {{
      auto: '跟随原文', en: '英文', zh: '简体中文',
    }[run.model_config.caption_language]}</Typography>}
    <Typography>尝试 {run.attempt_count}/{run.max_attempts} · 质量 {run.quality_status ?? '—'}</Typography>
    <Typography variant="body2" color="text.secondary">创建 {formatDate(run.created_at)} · 开始 {formatDate(run.started_at)} · 完成 {formatDate(run.finished_at)}</Typography>
    {run.next_retry_at && <Typography variant="body2">下次自动重试 {formatDate(run.next_retry_at)}</Typography>}
    <Timeline steps={stages.map((stage) => stage[1])} status={run.status} current={stages.findIndex(([key]) => key === run.current_stage)} />
    {run.stage_timings_ms && Object.keys(run.stage_timings_ms).length > 0 &&
      <Typography variant="caption" color="text.secondary">{Object.entries(run.stage_timings_ms)
        .map(([stage, duration]) => stageLabel(stage) + ' ' + duration + ' ms').join(' · ')}</Typography>}
    {run.image_progress && <Typography variant="caption" color="text.secondary">
      图片进度 {run.image_progress.completed_images ?? '—'}/{run.image_progress.total_images ?? '—'} · 失败图片 {run.image_progress.failed_images ?? '—'}
    </Typography>}
    {run.can_retry && <Typography variant="caption" color="text.secondary">支持按后端 checkpoint 恢复，保留同一处理记录。</Typography>}
    {run.error_message && <Alert severity="error" sx={{ whiteSpace: 'pre-wrap', overflowWrap: 'anywhere' }}>{run.error_message}</Alert>}
    <AutoIndexStatus requests={run.auto_index} />
    {retry.isError && <ErrorState error={retry.error} />}
    {retry.isSuccess && <Alert severity="success">已提交断点重试。</Alert>}
    {run.can_retry && <Button variant="contained" onClick={() => retry.mutate()} disabled={retry.isPending} sx={{ alignSelf: 'flex-start' }}>断点重试</Button>}
  </Stack>;
}
