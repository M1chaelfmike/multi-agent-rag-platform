import { useMemo, useState } from 'react';
import { Box, Button, IconButton, Stack, SvgIcon, Tooltip, Typography } from '@mui/material';
import { Link } from 'react-router-dom';
import type { HistoryEvent } from '../../api/documentManagement';
import { formatActor, formatDuration } from '../../api/taskCenter';
import { formatResourceTime } from '../../components/ResourceList';
import { errorText, resultLines, failure, historyTasks, operation, stageName } from '../processing/history';
import { EventLog, StageTable, StatusChip } from '../processing/StageTable';

export function DocumentHistoryTimeline({ events, canOpenTaskCenter }: {
  events: HistoryEvent[];
  canOpenTaskCenter: boolean;
}) {
  const tasks = useMemo(() => historyTasks(events), [events]);
  const [open, setOpen] = useState<Record<string, boolean>>({});
  return <Box data-testid="document-history-timeline" sx={{ minWidth: 0, overflowWrap: 'anywhere' }}>
    {tasks.map(({ job, groups, unmatched, skipped, parentNumber }, i) => {
      const id = job.event_id;
      const expanded = open[id] ?? i === 0;
      const title = operation(job);
      const name = formatActor(job);
      const revision = job.revision ?? job.detail.revision;
      const target = job.target_stage ?? job.detail.target_stage;
      const label = (expanded ? '收起' : '展开') + title + (job.run_number ? ' #' + job.run_number : '');
      const last = groups.at(-1);
      const failed = last?.rows.slice().reverse().find(row => row.state === 'failed');
      const errorCode = failed?.error_code ?? last?.events.find(e => e.kind === 'run.failed')?.error_code ?? job.error_code;
      return <Box key={id} data-testid="history-timeline-item" sx={{
        position: 'relative', pl: { xs: 2, sm: 3 }, pb: 2.5, ml: 0.75,
        '&:not(:last-child)::before': { content: '""', position: 'absolute', top: 18, bottom: -18,
          left: 0, borderLeft: '1px solid', borderColor: 'divider' },
        '&::after': { content: '""', position: 'absolute', top: 13, left: -5, width: 11, height: 11,
          borderRadius: '50%', bgcolor: expanded ? 'primary.main' : 'text.disabled' },
      }}>
        <Stack direction="row" gap={0.75} alignItems="center" flexWrap="wrap">
          <Typography fontWeight={700} variant="subtitle2">{title}</Typography>
          {typeof revision === 'number' && <Typography variant="caption" color="text.secondary">V{revision}</Typography>}
          {job.run_number != null && <Typography variant="caption" color="text.secondary">#{job.run_number}</Typography>}
          <StatusChip state={job.state} />
          {groups.length > 1 && <Typography variant="caption" color="text.secondary">重试 {groups.length - 1} 次</Typography>}
          <Stack direction="row" ml="auto">
            {canOpenTaskCenter && job.job_id && <Button component={Link} size="small"
              to={'/tasks?run=' + encodeURIComponent(job.job_id)}>查看任务</Button>}
            <Tooltip title={label}><IconButton size="small" aria-label={label} aria-expanded={expanded}
              onClick={() => setOpen(prev => ({ ...prev, [id]: !expanded }))}>
              <SvgIcon sx={{ transform: expanded ? 'rotate(180deg)' : undefined }}>
                <path d="M7.4 8.6 12 13.2l4.6-4.6L18 10l-6 6-6-6z" />
              </SvgIcon>
            </IconButton></Tooltip>
          </Stack>
        </Stack>
        <Stack direction="row" flexWrap="wrap" columnGap={2} rowGap={0.5} color="text.secondary" fontSize={13}>
          <Tooltip title={name}><Box component="span" sx={{ maxWidth: '100%', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>发起人：{name}</Box></Tooltip>
          {typeof target === 'string' && <span>目标阶段：{stageName(target)}</span>}
          {job.duration_ms != null && <span>耗时：{formatDuration(job.duration_ms)}</span>}
          <span>{formatResourceTime(job.created_at)}</span>
        </Stack>
        {job.state === 'failed' && <Typography variant="body2" color="error.main" mt={0.5}>
          {failed && stageName(failed.stage) + ' · '}{failure(errorCode)}
        </Typography>}
        {expanded && <Stack gap={1} mt={1.25}>
          {parentNumber && <Typography variant="caption">关联上游任务 #{parentNumber}</Typography>}
          {!!skipped.length && <Typography variant="caption" color="text.secondary">
            已跳过：{skipped.map(stageName).join('、')}
          </Typography>}
          {groups.map(({ retry, rows, events: log }, index) => <Box key={retry?.event_id ?? 'first'}>
            {groups.length > 1 && <Typography variant="body2" fontWeight={600} mb={0.75}>
              {retry ? '第 ' + index + ' 次重试 · ' + formatResourceTime(retry.created_at) + ' · ' + formatActor(retry) : '首次执行'}
            </Typography>}
            <StageTable rows={rows} />
            {!rows.length && job.kind === 'processing_job' && <Typography variant="body2" color="text.secondary">暂无阶段尝试记录</Typography>}
            {job.kind === 'processing_job' ? <EventLog events={log} /> : (
              <Typography variant="body2" color="text.secondary">
                {job.executor_label && '执行方：' + job.executor_label}
                {job.stage && job.stage !== 'UPLOAD' && ' · ' + stageName(job.stage)}
                {job.attempt_number && ' · 第 ' + job.attempt_number + ' 次尝试'}
                {resultLines(job, true).map((line, n) => <Box component="span" display="block" key={n}>{line}</Box>)}
                {errorText(job) && <Box component="span" display="block">{errorText(job)}</Box>}
              </Typography>
            )}
          </Box>)}
          {!!unmatched.length && <><Typography variant="caption">未关联执行批次的尝试</Typography><StageTable rows={unmatched} /></>}
        </Stack>}
      </Box>;
    })}
  </Box>;
}
