import { Fragment, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { Box, Button, Divider, Drawer, Stack, Tab, TableCell, TableRow, Tabs, Tooltip, Typography } from '@mui/material';
import { Link } from 'react-router-dom';
import { formatActor, formatDuration, groupTaskStages, taskCenterApi, toTaskStage,
  type DisplayStageSegment, type StageSegment, type TaskRunSummary } from '../../api/taskCenter';
import { formatResourceTime } from '../../components/ResourceList';
import { ActionIconButton, QueryStatus } from '../../components/ui';
import { failure, resultLines, structureSummary } from './history';
import { StageTable, states, StatusChip } from './StageTable';
import { TaskExecution, taskName } from './TaskExecution';
import { TaskProducts } from './TaskProducts';

export function runSource(run: TaskRunSummary) {
  return (run.run_kind === 'reprocess' ? '重新处理自第' : '继承自第') + run.parent_run_number + '次处理';
}

type Segment = DisplayStageSegment | StageSegment;

function stateOf(s: Segment) {
  return s.detail?.skipped === true ? 'skipped' : s.state;
}

function source(s: Segment) {
  return s.reused_from_run_number ? '来自第' + s.reused_from_run_number + '次处理' : '';
}

function duration(s: Segment) {
  return s.is_pre_stage ? '—' : formatDuration(s.duration_ms);
}

function description(s: Segment) {
  return [taskName(s.stage), states[stateOf(s)]?.[0], duration(s), source(s)].filter(Boolean).join(' · ');
}

export function SixStageBar({ segments }: { segments: DisplayStageSegment[] }) {
  return <Stack direction="row" gap={0.75} sx={{ flex: 1, minWidth: 365 }}>
    {segments.map(s => {
      const state = stateOf(s);
      const [label, color] = states[state] ?? ['未知', 'default'];
      const stripe = state === 'reused';
      return <Tooltip key={s.stage} title={<>{[s, ...s.substages ?? []].map(part =>
        <div key={part.stage}>{description(part)}</div>)}</>}>
        <Box tabIndex={0} data-testid={'stage-seg-' + s.stage} data-state={state}
          sx={{ flex: 1, textAlign: 'center', fontSize: 12, color: 'text.secondary' }}>
          {taskName(s.stage)}
          <Box sx={{ height: 6, borderRadius: 1, my: 0.5,
            backgroundImage: stripe ? 'repeating-linear-gradient(120deg,#8297ac 0 4px,#cbd7e3 4px 8px)' : undefined,
            bgcolor: color === 'default' ? (state === 'skipped' ? 'grey.500' : 'grey.200') : color + '.main' }} />
          {label}
        </Box>
      </Tooltip>;
    })}
  </Stack>;
}

function result(s: Segment) {
  if (s.is_pre_stage) return '前置上传';
  if (s.state === 'failed') return failure(s.error_code);
  if (s.state === 'reused') return [source(s), structureSummary(s.detail?.structure)].filter(Boolean).join(' · ') || '—';
  if (s.stage === 'VECTOR_INDEX') {
    const total = s.substages?.filter(part => part.state !== 'uninvolved').length;
    return total ? total + ' 个子阶段' : '—';
  }
  const { captioned_images, reason, chunk_counts, markdown_kind } = s.detail ?? {};
  const counts = Object.values(chunk_counts ?? {});
  if (counts.length && counts.every(n => typeof n === 'number')) {
    return counts.length + ' 种策略，共 ' + counts.reduce((a, b) => a + b, 0) + ' 个分块';
  }
  const lines = resultLines({ event_id: '', created_at: '', parent_id: null, kind: 'stage', stage: s.stage,
    state: s.state, detail: { captioned_images, reason, structure: s.detail?.structure, markdown_kind: markdown_kind === 'mineru' ? 'MinerU' : undefined,
      artifact_count: s.artifact_count || undefined } });
  return lines.join(' · ') || '—';
}

function Overview({ segments }: { segments: DisplayStageSegment[] }) {
  const [expanded, setExpanded] = useState(false);
  function row(s: Segment, child = false) {
    const toggle = 'substages' in s && !!s.substages?.length;
    return <TableRow key={s.stage} sx={{ bgcolor: child ? 'action.hover' : undefined }}>
      <TableCell>{toggle ? <Button size="small" sx={{ p: 0 }} aria-expanded={expanded}
        onClick={() => setExpanded(!expanded)}>向量索引 {expanded ? '▴' : '▾'}</Button>
        : <Box pl={child ? 1 : 0}>{taskName(s.stage)}</Box>}</TableCell>
      <TableCell><StatusChip state={stateOf(s)} /></TableCell>
      <TableCell>{result(s)}</TableCell>
      <TableCell align="right">{duration(s)}</TableCell>
    </TableRow>;
  }
  return <StageTable>{segments.filter(s => s.state !== 'uninvolved').map(s =>
    <Fragment key={s.stage}>{row(s)}
      {expanded && s.substages?.filter(p => p.state !== 'uninvolved').map(p => row(p, true))}
    </Fragment>)}</StageTable>;
}

interface TaskDetailDrawerProps {
  runId: string | null;
  onClose: () => void;
  onAction: (action: 'retry' | 'cancel' | 'continue' | 'reprocess', run: TaskRunSummary) => void;
}

export function TaskDetailDrawer({ runId, onClose, onAction }: TaskDetailDrawerProps) {
  const [tab, setTab] = useState(0);

  const detail = useQuery({
    queryKey: ['v5-task-run-detail', runId],
    queryFn: ({ signal }) => taskCenterApi.runDetail(runId!, signal),
    enabled: Boolean(runId),
    refetchInterval: (q) => {
      const st = q.state.data?.run.state;
      return st === 'queued' || st === 'running' ? 4000 : false;
    },
  });

  const polling = ['queued', 'running'].includes(detail.data?.run.state ?? '') ? 4000 : false;
  const events = useQuery({
    queryKey: ['v5-task-run-events', runId, detail.data?.run.state, detail.data?.run.attempt_count],
    queryFn: ({ signal }) => taskCenterApi.runEvents(runId!, signal),
    refetchInterval: polling,
    enabled: detail.isSuccess && tab === 1,
  });

  const attempts = useQuery({
    queryKey: ['v5-task-run-attempts', runId, detail.data?.run.state, detail.data?.run.attempt_count],
    queryFn: ({ signal }) => taskCenterApi.runAttempts(runId!, signal),
    refetchInterval: polling,
    enabled: detail.isSuccess && tab === 1,
  });

  const artifacts = useQuery({
    queryKey: ['v5-task-run-artifacts', runId, detail.data?.run.state, detail.data?.run.attempt_count],
    queryFn: ({ signal }) => taskCenterApi.runArtifacts(runId!, signal),
    refetchInterval: polling,
    enabled: detail.isSuccess && tab === 2 && detail.data?.run.run_kind !== 'document_ai',
  });

  const data = detail.data;
  const run = data?.run;
  const aiRun = run?.run_kind === 'document_ai';
  const displayStages = run ? groupTaskStages(run.stages) : [];
  const docLink = data
    ? `/documents/${data.document_id}${data.context_kb_id ? `?kb_id=${data.context_kb_id}` : ''}`
    : '#';

  const fields = data && run ? [
    ['文档版本', data.source_version_label], ['保密级别', data.confidential ? '保密' : '非保密'],
    ['目标阶段', taskName(toTaskStage(run.target_stage))], ['发起人', formatActor(run.initiator)],
    ['开始时间', formatResourceTime(run.started_at ?? '')], ['任务耗时', formatDuration(run.duration_ms)],
    ...(run.parent_run_number ? [['处理来源', runSource(run)]] : []),
    ...(run.state === 'running' && taskName(toTaskStage(run.current_stage)) !== taskName(toTaskStage(run.target_stage))
      ? [['当前阶段', taskName(toTaskStage(run.current_stage))]] : []),
  ] : [];
  return <Drawer anchor="right" open={Boolean(runId)} onClose={onClose}
    slotProps={{ paper: { sx: { width: 'min(620px, 100%)', overflowWrap: 'anywhere' } } }}>
    <Stack direction="row" alignItems="center" gap={1} px={2.5} pt={2}>
      <Typography variant="h6">任务详情{run && ' · 第' + run.run_number + '次处理'}</Typography>
      {run && <StatusChip state={run.state} />}
      <Box ml="auto"><ActionIconButton icon="close" label="关闭" onClick={onClose} /></Box>
    </Stack>
    <QueryStatus query={detail} />
    {data && run && <>
      <Typography mx={2.5} mt={0.5} color="text.secondary" variant="body2" title={data.document_name}
        sx={{ display: '-webkit-box', WebkitLineClamp: 2, WebkitBoxOrient: 'vertical', overflow: 'hidden' }}>
        {data.document_name}</Typography>
      <Tabs value={tab} onChange={(_, value) => setTab(value)} sx={{ px: 1, mt: 1 }}>
        {['任务概览', '执行记录', '处理产物'].map(label => <Tab key={label} label={label} />)}
      </Tabs>
      <Divider />
      <Box key={tab} sx={{ flex: 1, overflow: 'auto', p: { xs: 1.25, sm: 2.5 } }}>
        {tab === 0 && <>
          <Box sx={{ display: 'grid', gridTemplateColumns: 'repeat(2,minmax(0,1fr))', gap: 1.5, mb: 3 }}>
            {fields.map(([label, value]) => <Box key={label}>
              <Typography variant="caption" color="text.secondary">{label}</Typography>
              <Typography variant="body2" fontWeight={550}>{value}</Typography>
            </Box>)}
          </Box>
          {run.refresh && <Stack gap={0.75} mb={2} data-testid="embedding-refresh-summary">
            <Typography variant="body2" fontWeight={650}>Embedding 增量更新</Typography>
            <Typography variant="body2">
              已完成 {run.refresh.completed_builds} / {run.refresh.total_builds} 个切分构建 · 待补齐 {run.refresh.pending_builds} 个 · 复用 {run.refresh.reused_builds} 个
            </Typography>
            {run.refresh.builds.map((build, i) => <Stack key={build.build_id ?? i} direction="row" alignItems="center" gap={1}>
              <Typography variant="body2" color="text.secondary">{build.label}</Typography>
              <StatusChip state={build.state} />
            </Stack>)}
          </Stack>}
          {run.cancellation_requested && <Typography color="warning.main" mb={2}>已请求取消，等待当前步骤结束</Typography>}
          <Typography fontWeight={650} mb={1}>任务阶段</Typography>
          <Overview segments={displayStages} />
        </>}
        {tab === 1 && <>
          <QueryStatus query={attempts} /><QueryStatus query={events} />
          {attempts.isSuccess && events.isSuccess &&
            <TaskExecution data={data} attempts={attempts.data} events={events.data} />}
        </>}
        {tab === 2 && aiRun && <Typography>AI 信息按文档版本保存。请在文档详情查看当前版本的标题、描述和关键词。</Typography>}
        {tab === 2 && !aiRun && <>
          <QueryStatus query={artifacts} />
          {artifacts.isSuccess && <TaskProducts run={run} items={artifacts.data} />}
        </>}
      </Box>
      <Divider />
      <Stack direction="row" flexWrap="wrap" gap={1} justifyContent="flex-end" p={2}>
        <Button component={Link} to={docLink} sx={{ mr: 'auto' }}>查看文档</Button>
        {data.can_cancel && <Button color="error" onClick={() => onAction('cancel', run)}>取消任务</Button>}
        {!aiRun && data.can_retry && <Button onClick={() => onAction('retry', run)}>重试</Button>}
        {!aiRun && data.can_continue && <Button onClick={() => onAction('continue', run)}>继续处理</Button>}
        {!aiRun && data.can_reprocess && <Button variant="contained" onClick={() => onAction('reprocess', run)}>重新处理</Button>}
      </Stack>
    </>}
  </Drawer>;
}
