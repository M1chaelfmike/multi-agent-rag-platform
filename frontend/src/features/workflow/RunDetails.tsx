import { NodeBusiness, pages } from './NodeBusiness';
import { DocumentTitle } from '../documents/DocumentTitle';
import { business, businessIds, project, substeps, type BusinessId } from './businessGraph';
import { AnswerMarkdown } from './AnswerMarkdown';
import { useRef, useState } from 'react';
import {
  Alert, Box, Button, Chip, Dialog, DialogActions, DialogContent, DialogTitle, Divider,
  Drawer, MenuItem, Paper, Stack, TextField, Typography,
} from '@mui/material';
import { agentLabels, describeError, labels, nodes, statuses, usage, type Evidence, type NodeId, type RunView } from './view';

type Inspect = { run: RunView; onEvidence: (id: string) => void };
const prose = { whiteSpace: 'pre-wrap', overflowWrap: 'anywhere' };

export function NodeDetailDialog({ run, initial, onClose, onEvidence, six }: {
  six?: boolean;
  run?: RunView; onEvidence: (id: string) => void;
  initial: NodeId; onClose: () => void;
}) {
  const scroll = useRef<HTMLDivElement>(null);
  const [group, select] = useState(initial);
  const [part, setPart] = useState<NodeId>();
  const ids: NodeId[] = six ? businessIds : nodes;
  const parts: readonly NodeId[] = six ? business[group as BusinessId].keys : [group];
  const node = part ?? (six ? project(group as BusinessId, run).current : group);
  const [index, setIndex] = useState<number>();
  const rounds = run?.steps[node] ?? [];
  const current = index ?? rounds.length - 1;
  const step = rounds[current];
  const position = ids.indexOf(group);
  function go(id: NodeId) {
    if (scroll.current) scroll.current.scrollTop = 0;
    select(id);
    setPart(undefined);
    setIndex(undefined);
  }
  return <Dialog open fullWidth maxWidth="md" onClose={onClose}>
    <DialogTitle>节点详情</DialogTitle>
    <DialogContent ref={scroll} dividers sx={{ minWidth: 0, overscrollBehavior: 'contain' }}>
      <Stack gap={2} sx={{ ...prose, '& .MuiAlert-message': { minWidth: 0 }, '& pre': { fontSize: '0.875rem' } }}>
        <Stack direction="row" gap={2} pt={1} sx={{ position: 'sticky', top: -1, bgcolor: 'background.paper', zIndex: 1, pb: 1 }}>
          <TextField select fullWidth label="节点" value={group} onChange={event => go(event.target.value as NodeId)}>
            {ids.map(id => <MenuItem key={id} value={id}>{six ? business[id as BusinessId].title : labels[id]}</MenuItem>)}
          </TextField>
          {parts.length > 1 && <TextField select fullWidth label="子步骤" value={node} onChange={event => {
            setIndex(undefined);
            setPart(event.target.value as NodeId);
            if (scroll.current) scroll.current.scrollTop = 0;
          }}>
            {parts.map(id => <MenuItem key={id} value={id}>{substeps[id]} · {statuses[run?.steps[id]?.at(-1)?.status ?? 'pending']}</MenuItem>)}
          </TextField>}
          {!!rounds.length && <TextField select label="执行轮次" value={current} sx={{ minWidth: 140 }}
            onChange={event => {
              if (scroll.current) scroll.current.scrollTop = 0;
              setIndex(Number(event.target.value));
            }}>
            {rounds.map((_, i) => <MenuItem key={i} value={i}>第 {rounds[i].number ?? i + 1} 轮</MenuItem>)}
          </TextField>}
        </Stack>
        {!step ? <Typography>暂无执行记录</Typography> : <Stack key={node + current} gap={1.5} sx={{ minWidth: 0, '& summary': { cursor: 'pointer', color: 'primary.main' } }}>
          <Typography>{[statuses[step.status], step.progress, step.model, usage(step)].filter(Boolean).join(' · ')}</Typography>
          {step.error && <Alert severity={step.status === 'failed' ? 'error' : step.status === 'degraded' ? 'warning' : 'info'}>{describeError(step.error)}</Alert>}
          {run && <NodeBusiness step={step} run={run} onEvidence={onEvidence} />}
          {!step.detail && step.issues?.map((issue, i) => <Alert key={i} severity="warning">{issue}</Alert>)}
          {([['Input · 输入', step.input], ['Output · 输出', step.output],
            ['生效配置', step.configuration], ['业务 Prompt', step.prompt], ['脱敏 JSON', step.safeJson]] as const)
            .map(([label, body]) => body != null && <details key={label} open={!step.detail && !label.includes('JSON')}>
              <summary>{label}</summary>
              <Box component="pre" sx={{ ...prose, my: 1, maxHeight: '36vh', overflow: 'auto', p: 1.5, borderRadius: 1, bgcolor: 'background.default' }}>{body}</Box>
            </details>)}
          {step.candidates?.map((item, i) => {
            const evidence = run?.evidence.find(e => e.id === item.evidenceId);
            return <Paper variant="outlined" key={i} sx={{ p: 1.5 }}>
              <Typography>{item.source} · 原始 #{item.rank} / {item.score ?? '—'} · 融合 #{item.fusionRank ?? '—'} / {item.fusionScore ?? '—'} · 重排 #{item.rerankRank ?? '—'} / {item.rerankScore ?? '—'}</Typography>
              {evidence && <Button onClick={() => onEvidence(evidence.id)}>{evidence.document} · 查看证据</Button>}
            </Paper>;
          })}
        </Stack>}
      </Stack>
    </DialogContent>
    <DialogActions>
      <Button disabled={!position} onClick={() => go(ids[position - 1])}>上一节点</Button>
      <Button disabled={position === ids.length - 1} onClick={() => go(ids[position + 1])}>下一节点</Button>
      <Button onClick={onClose}>关闭</Button>
    </DialogActions>
  </Dialog>;
}

export function EvidenceDrawer({ evidence, onClose, onLocate }: {
  evidence: Evidence; onClose: () => void; onLocate?: (id: string) => void;
}) {
  const [located, setLocated] = useState(false);
  return <Drawer anchor="right" open onClose={onClose} sx={{ zIndex: theme => theme.zIndex.modal + 1 }}
    slotProps={{ paper: { 'aria-label': '证据详情', sx: { width: 'min(620px,100vw)', overscrollBehavior: 'contain' } } }}>
    <Stack p={3} gap={2} sx={prose}>
      <Stack direction="row" alignItems="center" justifyContent="space-between">
        <Typography variant="h6">证据详情 {evidence.citation && '[' + evidence.citation + ']'}</Typography><Button onClick={onClose}>关闭证据</Button>
      </Stack>
      <DocumentTitle title={evidence.document} original={evidence.originalName} />
      {!!evidence.kbNames?.length && <Typography>知识库 · {evidence.kbNames.join('、')}</Typography>}
      {evidence.kbIds && <Typography variant="body2">知识库 ID · {evidence.kbIds.join('、') || '未提供'}</Typography>}
      {evidence.chunks && <Typography>{pages(evidence)} · {evidence.truncated == null ? '截断状态未提供' : evidence.truncated ? '已截断' : '未截断'}</Typography>}
      {evidence.location && <Typography>{evidence.location}</Typography>}
      <Divider />
      {evidence.chunks?.length ? <>
        <Button variant="outlined" onClick={() => setLocated(!located)}>{located ? '返回纳入片段' : '定位原文'}</Button>
        <Typography variant="caption" color="text.secondary">
          {located ? '同版本原文 · 高亮实际纳入的部分' : '实际纳入的片段'} · Unicode 码点从 0 开始，包含起点，不含终点
        </Typography>
        {evidence.chunks.map(chunk => {
          const points = Array.from(chunk.text);
          const ranges = [...chunk.ranges ?? []].sort((a, b) => a.start - b.start);
          const boundaries = [...new Set([0, points.length, ...ranges.flatMap(r => [r.start, r.end])])].sort((a, b) => a - b);
          return <Paper key={chunk.id} variant="outlined" sx={{ p: 2, borderColor: chunk.hit ? 'primary.main' : 'divider' }}>
            <Typography fontWeight={700}>{chunk.hit ? '命中 · ' : '扩展 · '}{chunk.label}</Typography>
            {chunk.notes?.map(note => <Typography key={note} variant="body2" color="text.secondary"
              sx={{ whiteSpace: 'pre-wrap', overflowWrap: 'anywhere' }}>{note}</Typography>)}
            <Typography variant="body2" color="text.secondary">{chunk.id} · {chunk.pages?.length ? '页 ' + chunk.pages.join('、') : '页码未提供'}</Typography>
            <Typography variant="body2" my={1}>{ranges.length ? ranges.map(r => '[' + r.start + ', ' + r.end + ')').join('、') : '历史记录未提供纳入范围'}</Typography>
            <Typography component="div" sx={{ maxHeight: '35vh', overflowY: 'auto' }}>
              {located ? boundaries.slice(1).map((end, i) => {
                const start = boundaries[i];
                const text = points.slice(start, end).join('');
                return ranges.some(r => r.start <= start && r.end >= end)
                  ? <Box key={start} component="mark" sx={{ bgcolor: 'primary.light' }}>{text}</Box> : text;
              }) : ranges.map(r => points.slice(r.start, r.end).join('')).join('\n')}
            </Typography>
          </Paper>;
        })}
      </> : <Typography>{evidence.excerpt || '证据原文不可用'}</Typography>}
      <Typography variant="body2" color="text.secondary">{evidence.trace}</Typography>
      {onLocate && evidence.canLocate && <Button variant="outlined" onClick={() => onLocate(evidence.id)}>定位原文</Button>}
    </Stack>
  </Drawer>;
}

export function AnswerPanel({ run, onEvidence }: Inspect) {
  if (run.finalizing) return <Paper variant="outlined" sx={{ p: 2.5 }}>
    <Stack direction="row" alignItems="center" gap={1.5} flexWrap="wrap">
      <Typography variant="h6">执行结果</Typography>
      <Typography role="status" variant="body2" color="text.secondary">正在载入执行记录和证据…</Typography>
    </Stack>
  </Paper>;
  // A run can still deliver partial results after a branch fails or dispatch stops.
  const executions = [
    ...nodes.flatMap(key => (run.steps[key] ?? []).map(step => ({ step, name: substeps[key] ?? labels[key] }))),
    ...(run.agentSteps ?? []).map(step => ({ step, name: agentLabels[step.role] + ' · ' + step.meta.task_id })),
  ];
  const retrying = executions.filter(({ step }) => step.status === 'running' && step.progress?.startsWith('正在重试'));
  const failures = executions.filter(({ step }) => step.status === 'failed' && step.error);
  const diagnostics = executions.flatMap(({ name, step }) => {
    const out = step.detail?.outputs;
    if (!out || typeof out !== 'object' || Array.isArray(out) || !Array.isArray(out.rejected_outputs)) return [];
    return out.rejected_outputs.flatMap(item => {
      if (!item || typeof item !== 'object' || Array.isArray(item) || typeof item.code !== 'string') return [];
      return [{ name, message: describeError(item.code), detail: item, failed: step.status === 'failed' }];
    });
  });
  const lastFailure = diagnostics.filter(d => d.failed).at(-1);
  const interruptions = new Set<string>();
  for (const { status, error, role, report } of run.agentSteps ?? []) {
    if (status === 'failed' && error && error !== run.error) interruptions.add(describeError(error));
    if (role === 'orchestrator' && report?.action === 'FINISH' && report.reason && report.gaps?.includes(report.reason)) {
      interruptions.add(report.reason);
    }
  }
  const insufficient = run.source === 'INSUFFICIENT_EVIDENCE' && !run.error && !interruptions.size;
  return <Paper variant="outlined" sx={{ p: 2.5, minWidth: 0, ...prose }}>
    <Stack gap={1.5}>
      <Stack direction="row" alignItems="center" flexWrap="wrap" gap={1}>
        <Typography variant="h6">执行结果</Typography>
        <Chip size="small" label={statuses[run.status]} />
        {run.source && (run.source !== 'INSUFFICIENT_EVIDENCE' || insufficient) && <Chip variant="outlined" size="small" label={run.source} />}
        <Typography variant="body2" color="text.secondary">{usage(run)}</Typography>
      </Stack>
      {run.source === 'LLM_FALLBACK' && !run.answer?.startsWith('未找到充分资料') && <Alert severity="warning">未找到充分资料，回答来自模型知识。</Alert>}
      {[...interruptions].map(reason => <Alert key={reason} severity="warning">执行受限 · {reason}</Alert>)}
      {insufficient && <Alert severity="warning">证据不足</Alert>}
      {run.answerStatus === 'partial' && <Alert severity="info">部分回答 · 仅覆盖当前证据支持的内容</Alert>}
      {run.notice && <Alert severity="info"><AnswerMarkdown text={run.notice} evidence={run.evidence} onEvidence={onEvidence} /></Alert>}
      {run.status === 'cancelled' && <Alert severity="info">本次执行提前结束，未交付回答。</Alert>}
      {retrying.map(({ step, name }) => <Typography key={step.execution} role="status" color="primary">
        {name} · {step.progress}
      </Typography>)}
      {run.error && <Alert severity="error">
        {failures.map(({ name }) => name).join('、')}{failures.length > 0 && ' · '}{describeError(run.error)}
        {lastFailure && ' · ' + lastFailure.message}
      </Alert>}
      {diagnostics.length > 0 && <details>
        <summary style={{ cursor: 'pointer' }}>结构化输出诊断 · {diagnostics.length} 次未通过</summary>
        {diagnostics.map(({ name, message, detail }, i) => <Box key={i} mt={1}>
          <Typography variant="body2">{name} · {message}</Typography>
          <Box component="pre" sx={prose}>{JSON.stringify(detail, null, 2)}</Box>
        </Box>)}
      </details>}
      {!!run.unavailableRefs?.length && <Alert severity="warning">证据原文不可用 · {run.unavailableRefs.map(ref => '[' + ref + ']').join(' ')}</Alert>}
      {run.steps.rejected?.some(r => r.status === 'failed') && <Alert severity="warning">校验未通过，未交付。</Alert>}
      {run.verification && <Typography>{run.verification}</Typography>}
      {run.steps.verification?.map((round, index) => round.issues?.length ? <details key={index} open={!run.answer}>
        <summary style={{ cursor: 'pointer' }}>第 {round.number ?? index + 1} 轮 · {round.issues.length} 项校验问题</summary>
        {round.issues.map((issue, i) => <Alert key={i} severity="warning">{issue}</Alert>)}
      </details> : null)}
      {run.draft && <Box>
        <Typography fontWeight={700}>{run.status === 'running' || run.status === 'retry' ? '待校验草稿' : '草稿'}</Typography>
        <Box color="text.secondary" mt={1}>
          <AnswerMarkdown text={run.draft} evidence={run.evidence} onEvidence={onEvidence} />
        </Box>
      </Box>}
      {run.answer && <Box>
        <Typography fontWeight={700} mb={1}>正式回答</Typography>
        <AnswerMarkdown text={run.answer} evidence={run.evidence} onEvidence={onEvidence} />
      </Box>}
    </Stack>
  </Paper>;
}
