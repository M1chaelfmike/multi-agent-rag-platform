import { Fragment, useState } from 'react';
import { Box, ButtonBase, Paper, Stack, Typography } from '@mui/material';
import { agentLayers, incoming, nodeCaption, nodeTitle, type AgentNode } from './agentGraph';
import { AgentNodeDialog } from './AgentNodeDialog';
import { agentDuties, agentLabels, agentRoles, statuses, type RunView } from './view';

const tone = (node: AgentNode) => {
  switch (node.status) {
    case 'running': return '#1565c0';
    case 'completed': return '#17764e';
    case 'degraded': return '#a15e14';
    case 'failed': return '#b53448';
    default: return '#667085';
  }
};
const focus = { '&:focus-visible': { outline: '3px solid', outlineColor: 'primary.main', outlineOffset: 2 } };
type Open = { onOpen: (id: string) => void };

function Introduction() {
  return <Paper variant="outlined" sx={{ p: 3 }}>
    <Typography variant="h6">多智能体协作</Typography>
    <Typography variant="body2" color="text.secondary" mt={0.5}>输入问题后，主控会根据实际需要选择工具和角色。运行时可查看计划、任务和证据。</Typography>
    <Box sx={{ display: 'grid', gridTemplateColumns: { xs: '1fr', md: 'repeat(3, 1fr)' }, gap: 3, mt: 3 }}>
      {agentRoles.map(role => <Stack key={role} gap={0.75} sx={{ borderTop: 1, borderColor: 'divider', pt: 2 }}>
        <Typography fontWeight={700}>{agentLabels[role]}</Typography>
        <Typography variant="body2" color="text.secondary">{agentDuties[role]}</Typography>
      </Stack>)}
    </Box>
  </Paper>;
}

function Plan({ decisions, onOpen }: { decisions: AgentNode[] } & Open) {
  return <Box data-testid="agent-plan" sx={{ p: 2.5, minWidth: 0, overflowWrap: 'anywhere',
    borderRight: { md: 1 }, borderBottom: { xs: 1, md: 0 }, borderColor: { xs: 'divider', md: 'divider' } }}>
    <Typography variant="h6" mb={1.5}>本次计划</Typography>
    {!decisions.length && <Typography variant="body2" color="text.secondary">尚未生成计划</Typography>}
    <Stack gap={1} sx={{ maxHeight: { xs: 240, md: 'none' }, overflowY: { xs: 'auto', md: 'visible' } }}>
      {decisions.map((node, index) => {
        const report = node.step?.report;
        if (!report) return null;
        const prior = decisions[index - 1]?.step?.report?.plan;
        const changed = report.plan?.length && report.plan.join('\n') !== prior?.join('\n');
        return <ButtonBase key={node.task_id} onClick={() => onOpen(node.task_id)}
          sx={{ ...focus, textAlign: 'left', alignItems: 'stretch', justifyContent: 'start', py: 0.5, borderRadius: 1,
            '&:hover': { bgcolor: 'background.default' } }}>
          <Box sx={{ position: 'relative', mr: 1.5, flexShrink: 0 }}>
            <Box component="span" sx={{ display: 'grid', placeItems: 'center', color: 'primary.dark',
              bgcolor: 'primary.light', borderRadius: 1, fontWeight: 700, fontSize: 12, px: 0.8, height: 22 }}>V{node.version}</Box>
            {index < decisions.length - 1 && <Box sx={{ position: 'absolute', top: 26, bottom: -12, left: '50%', borderLeft: 1, borderColor: 'divider' }} />}
          </Box>
          <Stack flex={1} minWidth={0} gap={0.5}>
            <Typography fontWeight={700} variant="body2">{nodeCaption(node)}</Typography>
            {report.reason && <Typography variant="body2" sx={{ color: index ? 'warning.main' : 'text.secondary' }}>
              {index ? '调整原因' : '计划依据'} · {report.reason}
            </Typography>}
            {!!changed && report.plan?.map((line, i) => <Typography key={i} color="text.secondary" variant="body2">{i + 1}. {line}</Typography>)}
            {report.tasks?.map(task => <Typography key={task.task_id} variant="body2" color="text.secondary">
              {task.task_id} · {task.goal}
            </Typography>)}
            {report.action === 'CALL_TOOL' && !changed && !report.reason && report.summary &&
              <Typography variant="body2" color="text.secondary">{report.summary}</Typography>}
            {report.action === 'FINISH' && !!report.refs?.length &&
              <Typography variant="body2" color="text.secondary">引用 {report.refs.length} 条证据</Typography>}
          </Stack>
        </ButtonBase>;
      })}
    </Stack>
  </Box>;
}

// Each connector occupies only the space between two rows, with the same fractional
// column centers as the buttons. Deep data dependencies are listed in the dialog.
function Connectors({ before, after }: { before: AgentNode[]; after: AgentNode[] }) {
  return <svg aria-hidden="true" viewBox="0 0 1000 30" preserveAspectRatio="none" width="100%" height="30" style={{ display: 'block' }}>
    {after.flatMap((to, index) => before.map((from, source) => {
      if (!incoming(to).includes(from.task_id)) return null;
      const x = 1000 * (source + 0.5) / before.length;
      const y = 1000 * (index + 0.5) / after.length;
      const color = tone(before.length > 1 ? from : to);
      const bend = Math.sign(y - x) * 12;
      const d = x === y ? 'M' + x + ',0 V25' : [
        'M', x, 0, 'V', 6, 'Q', x, 14, x + bend, 14, 'H', y - bend, 'Q', y, 14, y, 22, 'V', 25,
      ].join(' ');
      return <g key={from.task_id + '-' + to.task_id} data-from={from.task_id} data-to={to.task_id}>
        <path d={d} fill="none" stroke={color} strokeWidth={1.6} strokeDasharray={to.step ? undefined : '4 3'} vectorEffect="non-scaling-stroke" />
        <path d={'M' + y + ',30 l-6,-6 h12 Z'} fill={color} />
      </g>;
    }))}
  </svg>;
}

function TaskButton({ node, onOpen }: { node: AgentNode } & Open) {
  const color = tone(node);
  const caption = nodeCaption(node);
  return <ButtonBase data-testid={'agent-node-' + node.task_id} data-status={node.status}
    aria-label={nodeTitle(node) + ' · ' + statuses[node.status] + ' · ' + caption}
    onClick={() => onOpen(node.task_id)} title={[nodeTitle(node), node.goal, caption].filter(Boolean).join(' · ')}
    sx={{ ...focus, minWidth: 0, width: '100%', maxWidth: 430, justifySelf: 'center',
      border: 1, borderStyle: node.step ? 'solid' : 'dashed', borderColor: color, borderRadius: 1.25,
      bgcolor: node.step ? '#fff' : '#f8f9fc', '&:hover': { bgcolor: '#f7f8fb', boxShadow: '0 2px 8px #1d275315' } }}>
    <Stack px={1.5} py={1.1} gap={0.4} width="100%" minWidth={0} textAlign="left">
      <Stack direction="row" alignItems="center" gap={0.75}>
        <Typography noWrap variant="body2" fontWeight={700}>{agentLabels[node.role]}</Typography>
        <Typography fontSize="0.8rem" color="text.secondary" fontFamily="monospace">{node.task_id}</Typography>
        <Box ml="auto" bgcolor={color} width={7} height={7} borderRadius="50%" flexShrink={0} />
        <Typography variant="caption" color={color} fontWeight={650} whiteSpace="nowrap">{statuses[node.status]}</Typography>
      </Stack>
      <Stack direction="row" gap={0.75} justifyContent="space-between">
        <Typography variant="body2" color="text.secondary" noWrap title={caption}>{caption}</Typography>
        <Typography variant="caption" color="text.secondary" whiteSpace="nowrap">{node.step?.duration}</Typography>
      </Stack>
    </Stack>
  </ButtonBase>;
}

export function AgentFlow({ run, onEvidence }: { run?: RunView; onEvidence: (id: string) => void }) {
  const [selected, select] = useState<string>();
  if (!run) return <Introduction />;
  const layers = agentLayers(run);
  const nodes = layers.flat();
  const decisions = nodes.filter(n => n.role === 'orchestrator' && n.step?.report);
  const width = Math.max(1, ...layers.map(batch => batch.length));
  return <Paper variant="outlined" sx={{ minWidth: 0, display: 'grid', bgcolor: '#fff',
    gridTemplateColumns: { xs: 'minmax(0,1fr)', md: 'minmax(230px, 30%) minmax(0,1fr)' } }}>
    <Plan decisions={decisions} onOpen={select} />
    <Box data-testid="agent-graph" sx={{ minWidth: 0, p: 2.5 }}>
      <Stack direction="row" flexWrap="wrap" alignItems="baseline" justifyContent="space-between" gap={1} mb={2}>
        <Typography variant="h6">执行流程</Typography>
        <Typography variant="body2" color="text.secondary">点击节点查看输入、工具和证据</Typography>
      </Stack>
      {!nodes.length && <Typography variant="body2" color="text.secondary">尚无节点执行记录</Typography>}
      <Box sx={{ overflowX: 'auto', p: 0.75 }}>
        <Box sx={{ minWidth: width > 1 ? width * 228 : 0 }}>
          {layers.map((batch, index) => <Fragment key={batch[0].task_id}>
            {index > 0 && <Connectors before={layers[index - 1]} after={batch} />}
            <Box sx={{ display: 'grid', gridTemplateColumns: 'repeat(' + batch.length + ', minmax(0, 1fr))',
              '& > button': { width: batch.length > 1 ? 'calc(100% - 16px)' : '100%' } }}>
              {batch.map(node => <TaskButton key={node.task_id} node={node} onOpen={select} />)}
            </Box>
          </Fragment>)}
        </Box>
      </Box>
    </Box>
    {selected && <AgentNodeDialog nodes={nodes} run={run} selected={selected}
      onSelect={select} onClose={() => select(undefined)} onEvidence={onEvidence} />}
  </Paper>;
}
