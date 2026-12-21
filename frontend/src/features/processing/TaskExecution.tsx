import { useState } from 'react';
import { Box, Button, Stack, Table, TableBody, TableCell, TableHead, TableRow, Typography } from '@mui/material';
import type { HistoryEvent } from '../../api/documentManagement';
import { formatDuration, type RunAttempt, type RunDetailResponse, type TaskEvent } from '../../api/taskCenter';
import { formatResourceTime } from '../../components/ResourceList';
import { errorText, failure, historyTasks, stageName } from './history';
import { EventLog, StatusChip } from './StageTable';

export function taskName(stage: string) {
  if (stage === 'UPLOAD') return '文件上传';
  if (stage === 'MARKDOWN') return '文档解析';
  if (stage === 'CHUNK') return '文档切分';
  if (stage === 'VECTOR_INDEX') return '向量索引';
  return stageName(stage);
}

// The two run endpoints return the full ledger without pagination.
// (job_id, stage) is unique. The run API exposes this key instead of stage_row_id.
export function executionLedger(data: RunDetailResponse, attempts: RunAttempt[], events: TaskEvent[]) {
  const { run, source_version_id, document_id } = data;
  const job: HistoryEvent = {
    event_id: 'job:' + run.run_id, kind: 'processing_job', job_id: run.run_id,
    source_version_id, created_at: run.created_at, state: run.state, parent_id: null, detail: {},
    attempts: attempts.filter(a => a.run_id === run.run_id).map(a => ({
      ...a, stage_row_id: a.run_id + ':' + a.stage, attempt_row_id: a.attempt_id,
    })),
  };
  const ledger = events.filter(e => e.run_id === run.run_id && e.source_version_id === source_version_id
    && e.document_id === document_id).map(e => ({
      ...e, ...e.initiator, job_id: e.run_id, kind: e.event_type, parent_id: null,
    }));
  const [task] = historyTasks([job, ...ledger]);
  const rows = [...task.unmatched, ...task.groups.flatMap(g => g.rows)]
    .sort((a, b) => b.attempt_number - a.attempt_number);
  return { rows, log: task.groups.flatMap(g => g.events), retries: task.groups.length - 1 };
}

function Diagnosis({ message }: { message: string }) {
  const [feedback, setFeedback] = useState('复制错误信息');
  return <Box component="details" sx={{ bgcolor: 'rgba(211,47,47,0.05)', p: 1, mt: 1, borderRadius: 1,
    '& summary': { cursor: 'pointer', color: 'error.main' } }}>
    <summary>错误详情</summary>
    <Box sx={{ fontFamily: 'monospace', overflowWrap: 'anywhere' }}>{message}</Box>
    <Button size="small" onClick={async () => {
      try {
        await navigator.clipboard.writeText(message);
        setFeedback('已复制');
      } catch {
        setFeedback('复制失败，请手动复制');
      }
    }}>{feedback}</Button>
  </Box>;
}

export function TaskExecution({ data, attempts, events }: {
  data: RunDetailResponse; attempts: RunAttempt[]; events: TaskEvent[];
}) {
  const { rows, retries, log } = executionLedger(data, attempts, events);
  const stages = new Set(rows.map(r => r.stage));
  const ordered = [...new Set([...data.run.stages.map(s => s.stage), ...stages])];
  return <Stack gap={2.5}>
    {retries > 0 && <Typography variant="body2">本次处理共重试{retries}次</Typography>}
    {!rows.length && <Typography color="text.secondary">暂无阶段执行记录</Typography>}
    {ordered.map(stage => {
      const group = rows.filter(r => r.stage === stage);
      if (!group.length) return null;
      const segment = data.run.stages.find(s => s.stage === stage);
      return <Box key={stage}>
        <Stack direction="row" gap={1} mb={1} alignItems="center">
          <Typography fontWeight={650}>{taskName(stage)}</Typography>
          <StatusChip state={segment?.detail?.skipped ? 'skipped' : segment?.state ?? group[0].state} />
        </Stack>
        <Table size="small" aria-label={taskName(stage)} sx={{ '& td, & th': { p: 1, fontSize: 13 },
          '& th': { bgcolor: 'action.hover' } }}>
          <TableHead><TableRow>{['执行记录', '状态', '耗时', '开始时间'].map(h =>
            <TableCell key={h}>{h}</TableCell>)}</TableRow></TableHead>
          {group.map(row => {
            const diagnostics = [row, ...row.events].flatMap(item => errorText(item).split(' · '));
            const message = [...new Set(diagnostics.filter(Boolean))].join(' · ');
            const skipped = row.events.some(e => e.kind === 'stage.succeeded' && e.detail.skipped === true)
              || (row === group[0] && segment?.detail?.skipped === true);
            return <TableBody key={row.attempt_row_id}>
              <TableRow>
                <TableCell>{row.attempt_number === 1 ? '首次执行' : '第' + row.attempt_number + '次执行'}</TableCell>
                <TableCell><StatusChip state={skipped ? 'skipped' : row.state} /></TableCell>
                <TableCell>{formatDuration(row.duration_ms)}</TableCell>
                <TableCell>{formatResourceTime(row.started_at ?? '')}</TableCell>
              </TableRow>
              {(message || !!row.events.length) && <TableRow><TableCell colSpan={4}>
                {message && <Diagnosis message={message} />}
                <EventLog compact events={row.events} />
              </TableCell></TableRow>}
            </TableBody>;
          })}
        </Table>
      </Box>;
    })}
    {log.filter(e => e.error_code || e.error_message).map(e =>
      <Diagnosis key={e.event_id} message={errorText(e) || failure(e.error_code)} />)}
    <EventLog compact events={log} />
  </Stack>;
}
