import { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { Button, Stack, Typography } from '@mui/material';
import { api } from '../../api/client';
import { QueryStatus } from '../../components/ui';

interface DeletionPlan {
  memberships: number; upload_occurrences: number; active_runs: number; artifacts: number;
  chunk_builds: number; linked_indexes: number; active_index_jobs: number;
  logical_retirement_blockers: string[];
}

export function DocumentDeletionPlan({ id }: { id: string }) {
  const [open, setOpen] = useState(false);
  const plan = useQuery({
    queryKey: ['documents', 'deletion-plan', id], enabled: open,
    queryFn: ({ signal }) => api<DeletionPlan>('/studio/documents/' + encodeURIComponent(id) + '/deletion-plan', { signal }),
  });
  return <Stack alignItems="flex-start" gap={1.2}>
    <Button size="small" onClick={() => setOpen((value) => !value)}>{open ? '收起删除预检' : '查看删除预检'}</Button>
    {open && <QueryStatus query={plan} />}
    {open && plan.data && <Stack gap={0.5}>
      <Typography variant="body2">关联知识库 {plan.data.memberships} · 可检索索引 {plan.data.linked_indexes}</Typography>
      <Typography variant="body2">处理中的 PDF {plan.data.active_runs} · 进行中的索引 {plan.data.active_index_jobs}</Typography>
      <Typography variant="body2">上传记录 {plan.data.upload_occurrences} · 产物 {plan.data.artifacts} · ChunkBuild {plan.data.chunk_builds}</Typography>
      <Typography variant="caption" color="text.secondary">{plan.data.logical_retirement_blockers.length
        ? '仍有引用或运行任务，需要先解除关联并等待任务结束。'
        : '当前没有活动引用。物理清理需要单独确认。'}</Typography>
    </Stack>}
  </Stack>;
}
