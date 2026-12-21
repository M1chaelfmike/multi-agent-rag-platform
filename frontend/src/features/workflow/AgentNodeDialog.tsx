import { useRef, useState } from 'react';
import {
  Alert, Box, Button, Chip, Dialog, DialogActions, DialogContent, DialogTitle, Divider, MenuItem,
  Paper, Stack, TextField, Typography,
} from '@mui/material';
import type { AgentTool } from '../../api/workflows';
import { decision, incoming, nodeTitle, toolName, type AgentNode } from './agentGraph';
import { AnswerMarkdown } from './AnswerMarkdown';
import { DocumentMatches, Facts, ModelCalls, pages } from './NodeBusiness';
import { scopeLabel } from './SourcePicker';
import { agentDuties, describeError, statuses, usage, type RunView } from './view';

const pre = { whiteSpace: 'pre-wrap', overflowWrap: 'anywhere', my: 0, fontSize: '0.85rem',
  p: 1.5, maxHeight: '32vh', overflow: 'auto', bgcolor: 'background.default', borderRadius: 1 };

function ToolCall({ tool, index }: { tool: AgentTool; index: number }) {
  const [expanded, toggle] = useState(false);
  const label = toolName(tool.name);
  const result = tool.output && typeof tool.output === 'object' && !Array.isArray(tool.output) ? tool.output : null;
  return <Paper variant="outlined">
    <Button fullWidth aria-expanded={expanded} onClick={() => toggle(!expanded)}
      sx={{ px: 1.5, justifyContent: 'space-between', textAlign: 'left', gap: 2, overflowWrap: 'anywhere' }}>
      {index + 1}. {label}{label !== tool.name && ' · ' + tool.name}
      <Box component="span" flexShrink={0}>{expanded ? '收起' : '展开'}</Box>
    </Button>
    {expanded && <Stack px={1.5} pb={1.5} gap={0.75}>
      <Typography variant="body2" fontWeight={700}>工具输入</Typography>
      <Box component="pre" sx={pre}>{JSON.stringify(tool.input, null, 2)}</Box>
      <Typography variant="body2" fontWeight={700}>工具返回</Typography>
      {tool.name === 'select_documents' && <>
        <Facts data={{ 依据: result?.basis }} />
        <DocumentMatches documents={result?.documents} />
      </>}
      <Box component="pre" sx={pre}>{JSON.stringify(tool.output, null, 2)}</Box>
    </Stack>}
  </Paper>;
}

interface Props {
  nodes: AgentNode[];
  run: RunView;
  selected: string;
  onSelect: (id: string) => void;
  onClose: () => void;
  onEvidence: (id: string) => void;
}

export function AgentNodeDialog({ nodes, run, selected, onSelect, onClose, onEvidence }: Props) {
  const scroll = useRef<HTMLDivElement>(null);
  const position = nodes.findIndex(n => n.task_id === selected);
  if (position < 0) return null;
  const node = nodes[position];
  const { step, role } = node;
  const report = step?.report;
  const binding = run.snapshot?.bindings[role];
  const config = run.snapshot?.config.nodes[role];
  const downstream = nodes.filter(item => incoming(item).includes(selected));
  const delivered = run.status === 'completed' && !run.finalizing && role === 'orchestrator' && position === nodes.length - 1;
  const answer = delivered ? run.answer ?? run.notice : undefined;
  const terminal = report?.action === 'FINISH' || report?.action === 'CLARIFY';
  const action = decision(node);
  function go(id: string) {
    if (scroll.current) scroll.current.scrollTop = 0;
    onSelect(id);
  }
  function links(label: string, items: AgentNode[], fallback: string) {
    return <Stack direction="row" gap={0.5} flexWrap="wrap" alignItems="center">
      <Typography variant="body2" color="text.secondary">{label}</Typography>
      {items.length ? items.map(item => <Button key={item.task_id} size="small" onClick={() => go(item.task_id)}>
        {nodeTitle(item)}
      </Button>) : <Typography variant="body2">{fallback}</Typography>}
    </Stack>;
  }
  function references(refs: number[]) {
    return <Stack gap={0.5} alignItems="flex-start">
      {refs.map(ref => {
        const evidence = run.evidence.find(item => item.citation === ref);
        return evidence ? <Button key={ref} title={'查看证据 [' + ref + ']'} variant="outlined" size="small"
          onClick={() => onEvidence(evidence.id)} sx={{ textAlign: 'left', overflowWrap: 'anywhere', maxWidth: '100%' }}>
          [{ref}] {evidence.document} · {pages(evidence)}
        </Button> : <Typography key={ref} color="text.secondary" variant="body2">
          [{ref}] {run.unavailableRefs?.includes(ref) ? '证据原文不可用' : '暂无可查看的原文'}
        </Typography>;
      })}
    </Stack>;
  }
  return <Dialog open fullWidth maxWidth="md" onClose={onClose}>
    <DialogTitle>节点详情</DialogTitle>
    <DialogContent ref={scroll} dividers sx={{ minWidth: 0, overscrollBehavior: 'contain' }}>
      <Stack key={selected} gap={1.5} sx={{ overflowWrap: 'anywhere', '& .MuiAlert-message': { minWidth: 0 } }}>
        <Stack direction="row" alignItems="center" gap={1.5} sx={{ position: 'sticky', top: -1,
          bgcolor: 'background.paper', zIndex: 1, py: 1 }}>
          <TextField select fullWidth label="执行实例" value={selected} onChange={e => go(e.target.value)}>
            {nodes.map(n => <MenuItem key={n.task_id} value={n.task_id}>{nodeTitle(n)} · V{n.version}</MenuItem>)}
          </TextField>
          <Chip size="small" label={statuses[node.status]} color={node.status === 'failed' ? 'error' :
            node.status === 'completed' ? 'success' : node.status === 'running' ? 'info' : 'default'} />
        </Stack>
        {step?.error && <Alert severity={node.status === 'failed' ? 'error' : 'warning'}>{describeError(step.error)}</Alert>}
        {!step && <Alert severity="info">{node.status === 'cancelled' ? '计划已取消，未执行此任务。' : '尚未执行此任务。'}</Alert>}
        <Typography variant="body2" color="text.secondary">{agentDuties[role]}</Typography>
        {links('上游', nodes.filter(n => incoming(node).includes(n.task_id)), '用户提问')}
        <Typography variant="h6">输入与目标</Typography>
        <Facts data={{ 原问: run.question, 目标: node.goal, 限定文档: node.documents.length ? node.documents : undefined }} />
        {role === 'orchestrator' && <>
          <Facts data={{ 资料范围: scopeLabel(run.snapshot?.source_scope) ?? (report?.source_scope ? '自动选择' : undefined) }} />
          <DocumentMatches documents={report?.documents} />
          {report?.coverage?.map(row => <Paper variant="outlined" key={row.id} sx={{ p: 1 }}>
            <Facts data={{ 文档: row.name, 派发任务: row.tasks, 取得证据: row.evidence,
              最终引用: delivered ? row.citations : undefined, 证据缺口: delivered ? row.missing : undefined }} />
          </Paper>)}
        </>}
        {!!node.refs.length && references(node.refs)}
        {!!report?.tools?.length && <Stack gap={0.75}>
          <Typography variant="h6">工具调用 · {report.tools.length}</Typography>
          {report.tools.map((tool, i) => <ToolCall key={i} tool={tool} index={i} />)}
        </Stack>}
        <Divider />
        <Typography variant="h6">输出{action && ' · ' + action}</Typography>
        {report ? <>
          {answer ? <AnswerMarkdown text={answer} evidence={run.evidence} onEvidence={onEvidence} />
            : terminal ? <Typography color="text.secondary">回答尚未交付。</Typography>
              : report.summary && <Typography whiteSpace="pre-wrap">{report.summary}</Typography>}
          {!!report.plan?.length && <Facts data={{ 计划: report.plan }} />}
          {report.reason && <Typography>决策依据 · {report.reason}</Typography>}
          {report.gaps?.filter(gap => gap !== step?.error && gap !== report.reason && gap !== report.summary)
            .map((gap, i) => <Alert severity="warning" key={i}>{describeError(gap)}</Alert>)}
          {!!report.refs?.length && references(report.refs)}
        </> : <Typography variant="body2" color="text.secondary">暂无输出记录</Typography>}
        {links('交给', downstream, delivered ? '最终结果' : '暂无后续节点')}
        {step && <>
          <Divider />
          <Typography variant="h6">模型与用量</Typography>
          <Typography variant="body2" color="text.secondary">
            {[step.progress, binding?.model && '绑定模型 ' + binding.model, usage(step)].filter(Boolean).join(' · ')}
          </Typography>
          {step.detail && <ModelCalls item={step.detail} />}
          <details>
            <summary style={{ cursor: 'pointer' }}>执行标识与配置快照</summary>
            <Stack gap={1} mt={1}>
              <Facts data={{ 任务: selected, 执行: step.execution, 实例序号: step.number,
                实际尝试: step.detail?.usage.attempts, 技术重试: step.detail?.usage.retry_count }} />
              {config && <Box component="pre" sx={pre}>{JSON.stringify({
                prompt_id: run.snapshot?.prompt_ids[role], ...config, parameters: binding?.parameters,
              }, null, 2)}</Box>}
            </Stack>
          </details>
        </>}
      </Stack>
    </DialogContent>
    <DialogActions>
      <Button disabled={position === 0} onClick={() => go(nodes[position - 1].task_id)}>上一节点</Button>
      <Button disabled={position === nodes.length - 1} onClick={() => go(nodes[position + 1].task_id)}>下一节点</Button>
      <Button onClick={onClose}>关闭</Button>
    </DialogActions>
  </Dialog>;
}
