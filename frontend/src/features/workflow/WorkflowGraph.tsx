import { Box, ButtonBase, Paper, Stack, Typography } from '@mui/material';
import { useId } from 'react';
import { business, businessIds, owner, project, type BusinessId } from './businessGraph';
import { labels, nodes, statuses, type NodeId, type Round, type RunView, type Settings, type Status } from './view';

// Grid centers and SVG share the same coordinate space. Columns stretch with the viewport.
const positions: Record<NodeId, [number, number]> = {
  clarify: [100, 48], unsupported: [500, 48],
  intent: [100, 166], route: [300, 166], rewrite: [500, 166], retrieval: [700, 166], rerank: [900, 166],
  system: [100, 294], direct: [300, 294], evaluation: [500, 294], context: [700, 294],
  final: [100, 422], verification: [300, 422], generation: [500, 422], insufficient: [700, 422],
  rejected: [300, 550],
};
const edges: [NodeId, NodeId, string][] = [
  ['intent', 'route', 'M182 166H218'], ['route', 'rewrite', 'M382 166H418'],
  ['route', 'clarify', 'M284 128V48H182'], ['route', 'unsupported', 'M316 128V48H418'],
  ['route', 'system', 'M266 204V230H100V256'], ['route', 'direct', 'M300 204V256'],
  ['rewrite', 'retrieval', 'M582 166H618'], ['retrieval', 'rerank', 'M782 166H818'],
  ['rerank', 'context', 'M900 204V294H782'], ['context', 'evaluation', 'M618 294H582'],
  ['evaluation', 'direct', 'M418 294H382'], ['evaluation', 'generation', 'M500 332V384'],
  ['evaluation', 'insufficient', 'M548 332V358H700V384'],
  ['system', 'final', 'M100 332V384'], ['direct', 'final', 'M300 332V358H146V384'],
  ['system', 'clarify', 'M18 294H8V48H18'], ['system', 'rewrite', 'M182 294H200V244H500V204'],
  ['generation', 'verification', 'M418 422H382'], ['verification', 'final', 'M218 422H182'],
  ['verification', 'rejected', 'M300 460V512'],
  ['verification', 'generation', 'M350 460V492H500V460'],
];
const colors: Record<Status, string> = {
  queued: '#667085', cancelling: '#a15e14', completed: '#17764e', running: '#1565c0', pending: '#667085', failed: '#b53448',
  skipped: '#667085', disabled: '#667085', cancelled: '#5b6377', retry: '#1565c0', degraded: '#a15e14',
};
export function WorkflowNode({ id, step, onOpen, ended }: { id: NodeId; ended?: boolean; step: Round; onOpen: (id: NodeId) => void }) {
  const [x, y] = positions[id];
  const { status, model, duration } = step;
  const color = colors[status];
  const quiet = ['pending', 'disabled', 'skipped'].includes(status);
  return <ButtonBase onClick={() => onOpen(id)} sx={{
    gridColumn: (x + 100) / 200, gridRow: y === 48 ? 1 : 2 + (y - 166) / 128,
    width: '82%', height: 'calc(var(--workflow-height, 608px) / 8)', minWidth: 0, justifySelf: 'center', borderRadius: 1.4,
    bgcolor: quiet ? '#fafbfc' : 'background.paper', border: 1,
    borderColor: quiet ? '#d5dae5' : color, borderStyle: status === 'skipped' ? 'dashed' : 'solid',
    '&:hover, &:focus-visible': { boxShadow: '0 0 0 3px #e4e2ff', borderColor: 'primary.main' },
  }}>
    <Stack minWidth={0} maxWidth="100%" px={1} gap={0.25} sx={{ '& .MuiTypography-root': { lineHeight: 1.35 } }}>
      <Typography noWrap title={labels[id]} fontWeight={700} variant="body2">{labels[id]}{step.number && step.number > 1 ? ` · 第 ${step.number} 轮` : ''}</Typography>
      <Stack direction="row" justifyContent="center" alignItems="center" gap={0.7} color={color}>
        {status === 'disabled' ? <span aria-hidden>⊘</span> :
          <Box width={7} height={7} borderRadius="50%" bgcolor="currentColor" />}
        <Typography noWrap title={step.detail?.elapsed_ms != null ? step.detail.elapsed_ms + ' ms' : duration} variant="caption">{ended && status === 'pending' ? '未执行' : statuses[status]} {status !== 'skipped' && status !== 'disabled' && duration}</Typography>
      </Stack>
      {model && <Typography noWrap variant="caption" color="text.secondary" title={model}>{model}</Typography>}
    </Stack>
  </ButtonBase>;
}

type GraphProps = { run?: RunView; settings: Settings; onOpen: (id: NodeId) => void };

// The six business nodes are a projection. Execution IDs, rounds and billing stay on the original records.
const paths: [BusinessId, BusinessId, string][] = [
  ['intent', 'rewrite', 'M226 78H274'], ['rewrite', 'retrieval', 'M476 78H524'],
  ['retrieval', 'context', 'M726 78H774'], ['context', 'generation', 'M875 125V211'],
  ['generation', 'verification', 'M774 258H726'], ['verification', 'generation', 'M625 305V341H875V305'],
  ['intent', 'system', 'M96 125V211'], ['intent', 'direct', 'M153 125V170H375V211'],
  ['system', 'rewrite', 'M24 258H10V10H375V31'],
  ['generation', 'direct', 'M946 305V365H375V305'], ['verification', 'direct', 'M524 258H476'],
];
const layout: BusinessId[] = ['intent', 'rewrite', 'retrieval', 'context', 'system', 'direct', 'verification', 'generation'];
function SixNodes({ run, settings, onOpen }: GraphProps) {
  const prefix = useId().replaceAll(':', '');
  const ended = run && ['completed', 'failed', 'cancelled'].includes(run.status);
  return <Paper variant="outlined" sx={{ overflowX: 'auto', bgcolor: '#fff' }}>
    <Box sx={{ position: 'relative', minWidth: 940, height: 380,
      '@keyframes workflowFlow': { to: { strokeDashoffset: -14 } } }}>
      <svg aria-hidden width="100%" height="100%" viewBox="0 0 1000 380" preserveAspectRatio="none"
        style={{ position: 'absolute', pointerEvents: 'none' }}>
        {paths.map(([from, to, d], i) => {
          const state = run?.links.filter(link => owner(link.from) === from && owner(link.to) === to).at(-1)?.status;
          if ((from === 'system' || (to === 'direct' && from !== 'intent')) && !state) return null;
          if (from === 'intent' && (to === 'rewrite' || to === 'direct') && !state &&
            run?.links.some(link => link.to === to && owner(link.from) !== 'intent')) return null;
          const moving = state === 'running' || state === 'retry';
          const color = state ? colors[state] : '#b6c2d4';
          const marker = prefix + i;
          return <g key={marker}>
            <defs><marker id={marker} markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto" markerUnits="userSpaceOnUse">
              <path d="M0 0L8 4L0 8Z" fill={color} /></marker></defs>
            <Box component="path" d={d} stroke={color} strokeWidth={state ? 2.4 : 1.6} strokeLinejoin="round"
              markerEnd={'url(#' + marker + ')'} fill="none" strokeDasharray={moving ? '9 5' : undefined}
              sx={{ '@media (prefers-reduced-motion: no-preference)': { animation: moving ? 'workflowFlow .7s linear infinite' : undefined } }} />
          </g>;
        })}
      </svg>
      {businessIds.map(id => {
        const { step, hint } = project(id, run, settings);
        const { status } = step;
        const pos = layout.indexOf(id);
        const color = colors[status];
        const quiet = ['pending', 'skipped', 'disabled'].includes(status);
        return <ButtonBase key={id} onClick={() => onOpen(id)} sx={{
          position: 'absolute', width: '20.2%', left: (pos % 4 * 25 + 2.4) + '%', top: pos < 4 ? 31 : 211,
          height: 94, borderRadius: 1.6, border: 1, borderColor: quiet ? '#d4dce8' : color,
          borderStyle: status === 'skipped' ? 'dashed' : 'solid', bgcolor: quiet ? '#f8fafc' : '#fff',
          '&:hover, &:focus-visible': { boxShadow: '0 0 0 3px #e4eaff', borderColor: 'primary.main' },
        }}>
          <Stack minWidth={0} px={1.2} gap={0.35} alignItems="center" width="100%">
            <Typography noWrap fontWeight={700} variant="body2">{business[id].title}{(step.number ?? 1) > 1 && ' · 第 ' + step.number + ' 轮'}</Typography>
            <Typography variant="caption" color={color} fontWeight={600}>{status === 'disabled' ? '⊘ ' : '● '}
              {ended && status === 'pending' ? '未执行' : statuses[status]} {!quiet && step.duration}</Typography>
            <Typography noWrap maxWidth="100%" variant="caption" color="text.secondary" title={hint}>
              {[hint, step.model].filter(Boolean).join(' · ') || (pos === 4 ? '只读工具' : pos === 5 ? '直接回答' : '查看执行详情')}
            </Typography>
          </Stack>
        </ButtonBase>;
      })}
      <Typography variant="caption" color="text.secondary" sx={{ position: 'absolute', left: '75%', transform: 'translateX(-50%)', top: 330, bgcolor: 'white', px: 1 }}>
        自动修正 · 06 → 05
      </Typography>
    </Box>
  </Paper>;
}

export function WorkflowGraph({ run, settings, onOpen, six }: GraphProps & { six?: boolean }) {
  const prefix = useId().replaceAll(':', '');
  if (six) return <SixNodes run={run} settings={settings} onOpen={onOpen} />;
  return <Paper variant="outlined" sx={{ overflowX: 'auto' }}>
    <Box sx={{ display: 'grid', position: 'relative', minWidth: 940, alignItems: 'center',
      '--workflow-height': 'clamp(520px, 68vh, 608px)', height: 'var(--workflow-height)',
      gridTemplateColumns: 'repeat(5, minmax(0, 1fr))', gridTemplateRows: '96fr 140fr 116fr 140fr 116fr',
      '@keyframes workflowFlow': { to: { strokeDashoffset: -14 } },
    }}>
      <svg aria-hidden="true" width="100%" height="100%" viewBox="0 0 1000 608" preserveAspectRatio="none"
        style={{ position: 'absolute', pointerEvents: 'none' }}>
        {edges.map(([from, to, d], index) => {
          const state = run?.links.find(link => link.from === from && link.to === to)?.status;
          if (run?.links.some(edge => edge.from === 'system' && edge.to === 'rewrite') &&
            from === 'route' && (to === 'direct' || to === 'rewrite')) return null;
          if (from === 'system' && to !== 'final' && !state) return null;
          const moving = state === 'running' || state === 'retry';
          const color = state ? colors[state] : '#bbc3d3';
          const marker = prefix + '-' + index;
          return <g key={marker}>
            <defs><marker id={marker} markerWidth="7" markerHeight="7" refX="6" refY="3.5"
              orient="auto" markerUnits="userSpaceOnUse"><path d="M0 0L7 3.5L0 7Z" fill={color} /></marker></defs>
            <Box component="path" d={d} fill="none" stroke={color} strokeLinejoin="round"
              strokeWidth={state ? 2.4 : 1.5} markerEnd={'url(#' + marker + ')'}
              strokeDasharray={moving ? '9 5' : state === 'skipped' ? '4 4' : undefined}
              sx={{ '@media (prefers-reduced-motion: no-preference)': {
                animation: moving ? 'workflowFlow .7s linear infinite' : undefined,
              } }} />
          </g>;
        })}
      </svg>
      <Stack sx={{ gridRow: 1, gridColumn: '4 / 6', px: 3 }} gap={0.5}>
        <Typography variant="body2" fontWeight={700}>执行路径</Typography>
        <Typography variant="caption" color="text.secondary">点击节点查看输入、输出与每轮调用详情</Typography>
      </Stack>
      {nodes.map(id => {
        const disabled = !run && ((id === 'rewrite' && settings.rewrite_mode === 'disabled') || (id === 'rerank' && !settings.rerank.enabled));
        const ended = run && ['completed', 'failed', 'cancelled'].includes(run.status);
        const inactiveEnd = ended && (id === 'rejected' || id === 'final');
        return <WorkflowNode key={id} id={id} ended={ended} onOpen={onOpen}
          step={run?.steps[id]?.at(-1) ?? { status: disabled ? 'disabled' : inactiveEnd ? 'skipped' : 'pending' }} />;
      })}
      <Typography variant="caption" color="text.secondary" sx={{ position: 'absolute', top: '81.9%', left: '40%' }}>
        自动修正 · 08 → 07
      </Typography>
    </Box>
  </Paper>;
}
