import { useState } from 'react';
import {
  Button, Chip, MenuItem, Paper, Stack, TextField, ToggleButton,
  ToggleButtonGroup, Typography,
} from '@mui/material';
import { modeNames, type WorkbenchMode } from './config';
import { AgentFlow } from './AgentFlow';
import { WorkflowSettings } from './WorkflowSettings';
import { WorkflowGraph } from './WorkflowGraph';
import { SourcePicker, scopeLabel, type Selection } from './SourcePicker';
import { AnswerPanel, EvidenceDrawer, NodeDetailDialog } from './RunDetails';
import { agentRoles, statuses, type FieldIssue, type Catalog, type NodeId, type RunSummary, type RunView, type SchemeDraft, type SchemeSummary } from './view';

export interface SchemeManagerProps {
  schemes: SchemeSummary[];
  draft: SchemeDraft;
  onChange: (draft: SchemeDraft) => void;
  onMode: (mode: WorkbenchMode) => void;
  onSave: (draft: SchemeDraft) => void;
  locked?: boolean;
}
const row = { direction: 'row', gap: 1, flexWrap: 'wrap', alignItems: 'center' } as const;
export function SchemeManager({ schemes, draft, onSave, locked }: SchemeManagerProps) {
  const selected = schemes.find(item => item.id === draft.id);
  return <Stack {...row}>
    <Button disabled={locked} variant="outlined" onClick={() => onSave(draft)}>保存</Button>
    <Typography color="text.secondary" variant="caption">
      {selected ? selected.updatedBy + ' 修改于 ' + selected.updatedAt : '保存后对所有工作台管理员生效'}
    </Typography>
  </Stack>;
}

export interface HistoryProps {
  history: RunSummary[];
  onHistory: (id?: string) => void;
  historyId?: string;
  historyUnavailable?: boolean;
}
export function RunHistory({ history, onHistory, historyId }: HistoryProps) {
  return <TextField select label="执行记录" value={historyId ?? ''} sx={{ width: 'min(100%, 340px)' }}
    onChange={event => onHistory(event.target.value || undefined)}
    slotProps={{ select: { displayEmpty: true }, inputLabel: { shrink: true } }}>
    <MenuItem value="">当前工作台</MenuItem>
    {history.map(item => <MenuItem sx={{ whiteSpace: 'normal', overflowWrap: 'anywhere', maxWidth: '90vw' }}
      key={item.id} data-testid={'history-' + item.id} value={item.id}>
      {[item.started, item.graphVersion === 's8.2' && item.scheme !== modeNames.agents && modeNames.agents, statuses[item.status], item.question, item.scheme].filter(Boolean).join(' · ')}
    </MenuItem>)}
  </TextField>;
}

export interface WorkbenchProps extends SchemeManagerProps, HistoryProps {
  selection?: Selection;
  onSelection?: (value: Selection) => void;
  onAccessError?: (reason: unknown) => void;
  catalog: Catalog;
  question: string;
  onQuestion: (question: string) => void;
  onRun: (question: string, draft: SchemeDraft) => void;
  onStop: () => void;
  onValidate?: () => void;
  issues?: FieldIssue[];
  stopping?: boolean;
  running: boolean;
  run?: RunView;
  onLocate?: (runId: string, evidenceId: string) => void;
}

function Execution({ run, draft, onLocate, catalog }: Pick<WorkbenchProps, 'run' | 'draft' | 'onLocate' | 'catalog'>) {
  const six = (run?.graphVersion ?? catalog.graph_version) === 's8.1-f';
  const agents = run ? run.graphVersion === 's8.2' : draft.settings.mode === 'agents';
  const [node, setNode] = useState<NodeId>();
  const [evidenceId, setEvidence] = useState<string>();
  const evidence = run?.evidence.find(item => item.id === evidenceId);
  return <>
    {(run || !agents) && <Typography variant="body2" color="text.secondary" title={run?.question} sx={{ overflowWrap: 'anywhere', maxHeight: '5em', overflowY: 'auto' }}>
      {run ? [run.scheme, run.started, run.question].filter(Boolean).join(' · ') : '执行预览 · 输入问题后运行，查看各节点的执行状态'}
    </Typography>}
    {run?.snapshot?.source_scope && <Typography variant="body2" sx={{ overflowWrap: 'anywhere' }}>
      执行时资料范围 · {scopeLabel(run.snapshot.source_scope)}
    </Typography>}
    {agents ? <AgentFlow run={run} onEvidence={setEvidence} />
      : <WorkflowGraph six={six} settings={draft.settings} run={run} onOpen={setNode} />}
    {node && <NodeDetailDialog six={six} run={run} initial={node} onClose={() => setNode(undefined)} onEvidence={setEvidence} />}
    {run && <>
      <AnswerPanel run={run} onEvidence={setEvidence} />
      {evidence && <EvidenceDrawer evidence={evidence} onClose={() => setEvidence(undefined)}
        onLocate={onLocate && (id => onLocate(run.id, id))} />}
    </>}
  </>;
}

export function WorkflowWorkbench(props: WorkbenchProps) {
  const [editing, setEditing] = useState(false);
  const [target, setTarget] = useState<FieldIssue>();
  const { draft, question, running, historyId, run, locked } = props;
  const busy = running || locked;
  const empty = props.selection && props.selection.kind !== 'auto' && !props.selection.items.length;
  const agents = draft.settings.mode === 'agents';
  const supported = agentRoles.every(key => props.catalog.prompt_ids[key]);
  // A completed run keeps its frozen configuration. Do not show its output as the other mode's preview.
  const visible = historyId || (run?.graphVersion === 's8.2') === agents ? run : undefined;
  return <Stack gap={1.5} minWidth={0} sx={{ maxWidth: 1500, width: '100%', mx: 'auto' }}>
    <Stack {...row} justifyContent="space-between">
      <Stack {...row} gap={2}>
        <Typography variant="h4">智能工作台</Typography>
        {historyId ? run && <Chip size="small" label={run.graphVersion === 's8.2' ? modeNames.agents : modeNames.workflow} />
          : supported && <ToggleButtonGroup size="small" exclusive aria-label="执行模式" disabled={busy}
            value={draft.settings.mode ?? 'workflow'}
            onChange={(_, mode) => {
              if (mode) props.onMode(mode);
            }}
            sx={{ '& button': { textTransform: 'none', px: 2, fontWeight: 650 },
              '& button.Mui-selected': { color: 'primary.dark', bgcolor: 'primary.light' } }}>
            <ToggleButton value="workflow">{modeNames.workflow}</ToggleButton>
            <ToggleButton value="agents">{modeNames.agents}</ToggleButton>
          </ToggleButtonGroup>}
      </Stack>
      <RunHistory history={props.history} historyId={historyId} onHistory={props.onHistory} />
    </Stack>
    {!historyId && <Paper variant="outlined" sx={{ p: 2 }}>
      <Stack gap={1.5}>
        <Stack {...row} justifyContent="space-between" alignItems="flex-start">
          <SchemeManager {...props} locked={busy} />
          <Stack {...row}>
            {props.onValidate && <Button disabled={busy || empty} onClick={props.onValidate}>配置预检</Button>}
            <Button variant="outlined" disabled={busy} onClick={() => { setTarget(undefined); setEditing(true); }}>{agents ? 'Agent 设置' : '工作流设置'}</Button>
            <Typography variant="body2" color="text.secondary">
              {draft.settings.retrieval.mode} · TopK {draft.settings.retrieval.top_k}{!agents && ' · ' + draft.settings.strategy}
            </Typography>
          </Stack>
        </Stack>
        {props.selection && props.onSelection && <SourcePicker value={props.selection}
          disabled={!!busy} onChange={props.onSelection} onAccessError={props.onAccessError} />}
        <Stack {...row}>
          <TextField multiline maxRows={6} sx={{ flex: '1 1 320px' }} label="输入问题" disabled={busy}
            value={question} onChange={event => props.onQuestion(event.target.value)} />
          <Button variant="contained" disabled={busy || empty || !question.trim()} onClick={() => props.onRun(question, draft)}>运行</Button>
          <Button variant="outlined" color="error" disabled={!running || props.stopping} onClick={props.onStop}>停止</Button>
        </Stack>
      </Stack>
      {props.issues?.map((issue, i) => <Button key={i} color="error" disabled={busy} onClick={() => { setTarget(issue); setEditing(true); }}>
        定位字段 {issue.field} · {issue.code}
      </Button>)}
      {editing && !busy && <WorkflowSettings issues={target ? [target, ...(props.issues ?? []).filter(item => item !== target)] : props.issues} scheme={draft} catalog={props.catalog}
        onClose={() => setEditing(false)} onApply={settings => {
          props.onChange({ ...draft, settings });
          setEditing(false);
        }} />}
    </Paper>}
    {historyId && run?.id !== historyId ? (props.historyUnavailable ? null : <Typography role="status">等待历史记录</Typography>) :
      <Execution key={visible?.id} catalog={props.catalog} draft={draft} run={visible} onLocate={props.onLocate} />}
  </Stack>;
}
