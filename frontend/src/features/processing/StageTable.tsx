import { Box, Chip, Stack, Table, TableBody, TableCell, TableHead, TableRow, Tooltip, Typography, type ChipProps } from '@mui/material';
import type { HistoryEvent } from '../../api/documentManagement';
import { formatActor, formatDuration } from '../../api/taskCenter';
import { formatResourceTime } from '../../components/ResourceList';
import { errorText, failure, operation, resultLines, structureSummary, stageName, type AttemptRow } from './history';

export const states: Record<string, [string, ChipProps['color']]> = {
  pre_completed: ['已完成', 'success'], uninvolved: ['未执行', 'default'],
  pending: ['等待中', 'default'], queued: ['排队中', 'warning'], running: ['执行中', 'primary'],
  succeeded: ['已完成', 'success'], completed: ['已完成', 'success'], uploaded: ['已上传', 'success'],
  reused: ['已复用', 'info'], skipped: ['已跳过', 'default'], failed: ['失败', 'error'],
  partial: ['部分完成', 'warning'], cancelled: ['已取消', 'default'], cancelling: ['取消中', 'warning'],
  published: ['已发布', 'success'], ready: ['已就绪', 'success'],
};

export function StatusChip({ state }: { state: string }) {
  const [label, color] = states[state] ?? [state || '未知状态', 'default'];
  return <Chip size="small" label={label} color={color} variant="outlined"
    sx={{ height: 'auto', minHeight: 22, '& .MuiChip-label': { whiteSpace: 'normal', px: 0.75 } }} />;
}

export function EventLog({ events, compact }: { events: HistoryEvent[]; compact?: boolean }) {
  if (!events.length) return null;
  return <Box component="details" sx={{ fontSize: 12, color: 'text.secondary',
    '& summary': { cursor: 'pointer', color: 'primary.main', py: 0.35 } }}>
    <summary>{compact ? '相关事件' : events.some(e => e.error_code || e.error_message) ? '错误及记录' : '执行记录'}（{events.length}）</summary>
    {events.map(e => <Box key={e.event_id} sx={{ my: 0.75 }}>
      {formatResourceTime(e.created_at)} · {compact ? operation(e).replaceAll('Embedding', '向量').replaceAll('Milvus', '向量入库').replaceAll('ChunkBuild', '分块') : operation(e)} · {states[e.state]?.[0] ?? e.state}
      {!compact && e.stage && ' · ' + stageName(e.stage)}
      {!compact && e.attempt_number && ' · 第 ' + e.attempt_number + ' 次尝试'}
      {e.duration_ms != null && ' · ' + formatDuration(e.duration_ms)}
      <div>发起人：{formatActor(e)}{!compact && e.executor_label && ' · 执行方：' + e.executor_label}</div>
      {compact && e.stage === 'MARKDOWN' && <div>{structureSummary(e.detail.structure)}</div>}
      {!compact && resultLines(e, true).map((line, i) => <div key={i}>{line}</div>)}
      {!compact && errorText(e) && <Box color="error.main">{errorText(e)}</Box>}
    </Box>)}
  </Box>;
}

function AttemptTime({ row }: { row: AttemptRow }) {
  if (!row.started_at) return null;
  const start = formatResourceTime(row.started_at);
  const end = row.finished_at && formatResourceTime(row.finished_at);
  const range = end ? start + ' 至 ' + end : start;
  const sameDay = end && end.slice(0, 10) === start.slice(0, 10);
  return <Tooltip title={range}>
    <Typography variant="caption" color="text.secondary" tabIndex={0}>
      {sameDay ? start.slice(11) + ' – ' + end.slice(11) : range}
    </Typography>
  </Tooltip>;
}

function Result({ row }: { row: AttemptRow }) {
  const terminal = row.events.find(e => ['stage.succeeded', 'stage.failed', 'stage.reused'].includes(e.kind));
  const lines = terminal ? resultLines(terminal) : [];
  const skipped = terminal?.detail.skipped === true;
  const fallback = row.state === 'failed' ? failure(row.error_code)
    : row.state === 'reused' ? '沿用历史产物' : row.state === 'succeeded' ? '处理完成' : '—';
  return <>
    {skipped && !lines.length && '已跳过'}
    {row.state === 'failed' && !!lines.length && <div>{failure(row.error_code)}</div>}
    {lines.length ? lines.map((line, i) => <div key={i}>{line}</div>) : !skipped && fallback}
    {row.error_code && !row.events.some(e => e.error_code === row.error_code) &&
      <details><summary>错误详情</summary>{errorText(row)}</details>}
    <EventLog events={row.events} />
  </>;
}

export function StageTable({ rows = [], children }: { rows?: AttemptRow[]; children?: React.ReactNode }) {
  if (!children && !rows.length) return null;
  return <Table size="small" aria-label="阶段详情" sx={{
    tableLayout: 'fixed', '& th, & td': { verticalAlign: 'top', px: { xs: 0.5, sm: 1.25 }, py: 1, fontSize: 13 },
    '& th': { bgcolor: 'action.hover', fontWeight: 650 },
  }}>
    <TableHead><TableRow>
      <TableCell width="26%">{children ? '阶段' : '处理阶段'}</TableCell><TableCell width="17%">状态</TableCell>
      <TableCell>处理结果</TableCell><TableCell width="16%" align="right">耗时</TableCell>
    </TableRow></TableHead>
    <TableBody>{children ?? rows.map(row => <TableRow key={row.attempt_row_id}>
      <TableCell>
        <Stack>
          {stageName(row.stage)}
          {row.attempt_number > 1 && <Typography variant="caption">第 {row.attempt_number} 次尝试</Typography>}
          <AttemptTime row={row} />
        </Stack>
      </TableCell>
      <TableCell><StatusChip state={row.events.some(e => e.detail.skipped === true && e.kind === 'stage.succeeded') ? 'skipped' : row.state} /></TableCell>
      <TableCell><Result row={row} /></TableCell>
      <TableCell align="right">{formatDuration(row.duration_ms)}</TableCell>
    </TableRow>)}</TableBody>
  </Table>;
}
