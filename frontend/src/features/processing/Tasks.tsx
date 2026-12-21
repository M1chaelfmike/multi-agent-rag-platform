import { chunking } from '../../api/chunking';
import { Fragment, useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import {
  Alert,
  Box,
  Button,
  Chip,
  Checkbox,
  FormControlLabel,
  Dialog,
  DialogActions,
  DialogContent,
  DialogTitle,
  IconButton,
  InputAdornment,
  MenuItem,
  Paper,
  Stack,
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableRow,
  TextField,
  Tooltip,
  Typography,
} from '@mui/material';
import { Link, Navigate } from 'react-router-dom';
import {
  ALL_STAGES,
  ALL_TASK_STAGES,
  EXECUTABLE_TASK_STAGE_LIST,
  TASK_SLIDER_LABELS,
  fromExecutableTaskStage,
  fromTaskStage,
  formatActor,
  groupTaskStages,
  reprocessStartStage,
  taskCenterApi,
  toTaskStage,
  type ChainStatus,
  type ExecutableStage,
  type ExecutableTaskStage,
  type ProcessingChainSummary,
  type TaskRunSummary,
} from '../../api/taskCenter';
import {
  ActionIconButton,
  EmptyState,
  PageHeader,
  Pagination,
  Panel,
  QueryStatus,
  Icon,
} from '../../components/ui';
import { useAuth } from '../../hooks/useAuth';
import { useUrlState } from '../../hooks/useUrlState';
import { UploadTargetStageSlider } from '../documents/UploadTargetStageSlider';
import { formatResourceTime } from '../../components/ResourceList';
import { taskName } from './TaskExecution';
import { states } from './StageTable';
import { runSource, SixStageBar, TaskDetailDrawer } from './TaskDetailDrawer';

function chainStage(chain: ProcessingChainSummary) {
  const target = taskName(toTaskStage(chain.target_stage));
  const current = taskName(toTaskStage(chain.current_stage));
  if (chain.status === 'pending_start') return '目标：' + target;
  if (chain.status === 'running' && current !== target) return current + ' → ' + target;
  return chain.status === 'queued' ? target : current;
}

const STATUS_META: Record<
  ChainStatus,
  { label: string; color: 'default' | 'primary' | 'secondary' | 'error' | 'info' | 'success' | 'warning' }
> = {
  pending_start: { label: '待启动', color: 'info' },
  queued: { label: '排队中', color: 'warning' },
  running: { label: '执行中', color: 'primary' },
  failed: { label: '已失败', color: 'error' },
  succeeded: { label: '已完成', color: 'success' },
  cancelled: { label: '已取消', color: 'default' },
  uploaded: { label: '已上传', color: 'default' },
};

const STAT_CARDS: Array<{ key: keyof { pending_start: number; queued: number; running: number; failed: number; succeeded: number }; label: string; accent: string }> = [
  { key: 'pending_start', label: '待启动', accent: '#0284C7' },
  { key: 'queued', label: '排队中', accent: '#D97706' },
  { key: 'running', label: '执行中', accent: '#4F46E5' },
  { key: 'failed', label: '已失败', accent: '#DC2626' },
  { key: 'succeeded', label: '已完成', accent: '#059669' },
];

type PendingAction =
  | { type: 'start'; chain: ProcessingChainSummary }
  | { type: 'retry'; runId: string; label?: string }
  | { type: 'cancel'; runId: string; label?: string }
  | { type: 'continue'; runId: string; label?: string; currentTarget?: ExecutableStage }
  | { type: 'reprocess'; runId: string; label?: string; currentTarget?: ExecutableStage };

const sliderLabels = { ...TASK_SLIDER_LABELS, MARKDOWN: taskName('MARKDOWN'), CHUNK: taskName('CHUNK') };
const TASK_SLIDER_STAGES = EXECUTABLE_TASK_STAGE_LIST.map(fromTaskStage);

function completedTaskStage(stage: ExecutableStage): ExecutableTaskStage {
  if (stage === 'EMBEDDING' || stage === 'MILVUS') return 'CHUNK';
  return toTaskStage(stage) as ExecutableTaskStage;
}

function pipelineTarget(run: TaskRunSummary) {
  return run.target_stage === 'DOCUMENT_AI' ? undefined : run.target_stage;
}

export function Tasks() {
  const auth = useAuth();
  if (auth.role === 'USER') return <Navigate to="/" replace />;
  return <TasksContent />;
}

function TasksContent() {
  const client = useQueryClient();
  const { params, page, update } = useUrlState();
  const [expanded, setExpanded] = useState<Record<string, boolean>>({});
  const [pendingAction, setPendingAction] = useState<PendingAction | null>(null);
  const [images, setImages] = useState<boolean>();
  const [actionTarget, setActionTarget] = useState<ExecutableTaskStage>('VECTOR_INDEX');
  const showChunkers = pendingAction && !['cancel', 'retry'].includes(pendingAction.type)
    && ['CHUNK', 'VECTOR_INDEX'].includes(actionTarget);
  const choices = useQuery({ queryKey: ['chunking-strategies'], enabled: !!showChunkers,
    queryFn: ({ signal }) => chunking.candidates(signal) });
  const native = choices.data?.length === 1 && choices.data[0].strategy_id === 'cdp_native'
    && 'target_tokens' in choices.data[0].config_fields ? choices.data[0] : undefined;
  const [actionStart, setActionStart] = useState<ExecutableTaskStage>('MARKDOWN');
  const [actionError, setActionError] = useState<string | null>(null);

  const q = params.get('q') ?? '';
  const status = params.get('status') ?? '';
  const stage = params.get('stage') ?? '';
  const initiator = params.get('initiator') ?? '';
  const runId = params.get('run');
  const current = page();
  const size = 20;

  const chains = useQuery({
    queryKey: ['v5-task-chains', q, status, stage, initiator, current, size],
    queryFn: ({ signal }) =>
      taskCenterApi.listChains(
        {
          q: q || undefined,
          status: status || undefined,
          stage: stage || undefined,
          initiator: initiator || undefined,
          limit: size,
          offset: (current - 1) * size,
        },
        signal,
      ),
    refetchInterval: (query) => {
      const s = query.state.data?.stats;
      const aiActive = query.state.data?.items.some(chain => ['queued', 'running'].includes(chain.latest_ai_run?.state ?? ''));
      return aiActive || (s && (s.queued > 0 || s.running > 0)) ? 4000 : false;
    },
  });

  const maxOpenStage = chains.data?.maximum_open_stage ?? 'UPLOAD';
  const maxOpenIdx = ALL_STAGES.indexOf(maxOpenStage);
  const availableExecutableStages = EXECUTABLE_TASK_STAGE_LIST.filter(
    (st) => ALL_STAGES.indexOf(fromTaskStage(st)) <= maxOpenIdx,
  );
  const highestAvailableTaskStage =
    availableExecutableStages[availableExecutableStages.length - 1] ?? 'MARKDOWN';
  const maxUnlockedSliderStage = fromTaskStage(highestAvailableTaskStage);
  const completedTarget = pendingAction && 'currentTarget' in pendingAction && pendingAction.currentTarget
    ? completedTaskStage(pendingAction.currentTarget)
    : undefined;

  const invalidateAll = async () => {
    await client.invalidateQueries({ queryKey: ['v5-task-chains'] });
    await client.invalidateQueries({ queryKey: ['v5-task-chain-detail'] });
    await client.invalidateQueries({ queryKey: ['v5-task-run-detail'] });
    await client.invalidateQueries({ queryKey: ['v5-task-run-events'] });
    await client.invalidateQueries({ queryKey: ['v5-task-run-attempts'] });
    await client.invalidateQueries({ queryKey: ['v5-task-run-artifacts'] });
  };

  const mutation = useMutation({
    mutationFn: async (act: PendingAction) => {
      if (act.type === 'start') {
        return taskCenterApi.startRun({
          document_id: act.chain.document_id,
          source_version_id: act.chain.source_version_id,
          target_stage: fromExecutableTaskStage(actionTarget), ...(showChunkers && images !== undefined ? { analyze_images: images } : {}),
        });
      }
      if (act.type === 'retry') return taskCenterApi.retryRun(act.runId);
      if (act.type === 'cancel') return taskCenterApi.cancelRun(act.runId);
      if (act.type === 'continue') {
        return taskCenterApi.continueRun(act.runId, {
          target_stage: fromExecutableTaskStage(actionTarget), ...(showChunkers && images !== undefined ? { analyze_images: images } : {}),
        });
      }
      return taskCenterApi.reprocessRun(act.runId, {
        start_stage: reprocessStartStage(actionStart),
        target_stage: fromExecutableTaskStage(actionTarget), ...(showChunkers && images !== undefined ? { analyze_images: images } : {}),
      });
    },
    onSuccess: async () => {
      setPendingAction(null);
      setActionError(null);
      await invalidateAll();
    },
    onError: (err: unknown) => {
      setActionError(err instanceof Error ? err.message : '操作失败，请稍后重试');
    },
  });

  const openActionDialog = (act: PendingAction) => {
    setActionError(null);
    const highestOpen = highestAvailableTaskStage;
    if (act.type === 'start') {
      const mapped = toTaskStage(act.chain.upload_target_stage);
      const preferred = mapped !== 'UPLOAD'
        && availableExecutableStages.includes(mapped as ExecutableTaskStage)
        ? mapped as ExecutableTaskStage
        : highestOpen;
      setActionTarget(preferred);
    } else if (act.type === 'continue') {
      setActionTarget(act.currentTarget ? completedTaskStage(act.currentTarget) : 'MARKDOWN');
    } else if (act.type === 'reprocess') {
      setActionStart('MARKDOWN');
      setActionTarget(act.currentTarget ? completedTaskStage(act.currentTarget) : highestOpen);
    }
    const policy = chains.data?.processing_defaults;
    setImages(policy?.analyze_images);
    if (policy && policy.target_stage !== 'UPLOAD') {
      const target = toTaskStage(policy.target_stage) as ExecutableTaskStage;
      if (availableExecutableStages.includes(target) && (act.type !== 'continue' || !act.currentTarget ||
        EXECUTABLE_TASK_STAGE_LIST.indexOf(target) > EXECUTABLE_TASK_STAGE_LIST.indexOf(completedTaskStage(act.currentTarget)))) {
        setActionTarget(target);
      }
    }
    setPendingAction(act);
  };

  const items = chains.data?.items ?? [];
  const stats = chains.data?.stats ?? {
    pending_start: 0,
    queued: 0,
    running: 0,
    failed: 0,
    succeeded: 0,
  };

  const toggleExpand = (key: string) =>
    setExpanded((prev) => ({ ...prev, [key]: !prev[key] }));

  const expandAll = () => {
    const next: Record<string, boolean> = {};
    for (const item of items) next[item.chain_key] = true;
    setExpanded(next);
  };

  const collapseAll = () => setExpanded({});

  const resetFilters = () =>
    update({ q: null, status: null, stage: null, initiator: null, page: null });

  return (
    <Stack gap={2}>
      <PageHeader
        title="任务中心"
      />

      {/* 5 compact chain-level stat cards */}
      <Box
        sx={{
          display: 'grid',
          gridTemplateColumns: { xs: 'repeat(2, 1fr)', sm: 'repeat(5, 1fr)' },
          gap: 1.5,
        }}
      >
        {STAT_CARDS.map((card) => {
          const active = status === card.key;
          return (
            <Paper component="button" type="button" aria-pressed={active} title="按文档及源版本统计，每个版本计一次"
              key={card.key}
              variant="outlined"
              data-testid={`stat-card-${card.key}`}
              onClick={() => update({ status: active ? null : card.key, page: null })}
              sx={{
                p: 1.75,
                cursor: 'pointer',
                borderRadius: 1,
                borderColor: active ? 'primary.main' : 'divider',
                textAlign: 'left',
                bgcolor: active ? 'action.selected' : 'background.paper',
                transition: 'border-color 0.15s ease',
                '&:hover': { borderColor: card.accent },
              }}
            >
              <Typography variant="caption" color="text.secondary" fontWeight={600} fontSize={13}>
                {card.label}
              </Typography>
              <Typography variant="h5" fontWeight={800} sx={{ color: card.accent, mt: 0.25 }}>
                {stats[card.key]}
              </Typography>
            </Paper>
          );
        })}
      </Box>

      <Panel
        title="任务列表"
        tools={
          <Stack direction="row" gap={1} alignItems="center">
            <ActionIconButton icon="chevron" label="全部展开" tooltip="全部展开" onClick={expandAll} sx={{ transform: 'rotate(90deg)' }} />
            <ActionIconButton icon="chevron" label="全部折叠" tooltip="全部折叠" onClick={collapseAll} sx={{ transform: 'rotate(-90deg)' }} />
          </Stack>
        }
      >
        <Stack
          className="panel-body"
          direction={{ xs: 'column', md: 'row' }}
          gap={1.5}
          alignItems={{ md: 'center' }}
          flexWrap="wrap"
        >
          <TextField
            size="small"
            placeholder="搜索文档名称"
            slotProps={{ htmlInput: { 'aria-label': '搜索文档名称' }, input: { startAdornment: <InputAdornment position="start"><Icon name="search" /></InputAdornment> } }}
            value={q}
            onChange={(e) => update({ q: e.target.value || null, page: null })}
            sx={{ minWidth: 220, flex: 1 }}
          />
          <TextField
            size="small"
            label="发起人"
            value={initiator}
            onChange={(e) => update({ initiator: e.target.value || null, page: null })}
            sx={{ minWidth: 150 }}
          />
          <TextField
            select
            size="small"
            label="任务状态"
            value={status}
            onChange={(e) => update({ status: e.target.value || null, page: null })}
            sx={{ minWidth: 140 }}
          >
            <MenuItem value="">全部状态</MenuItem>
            <MenuItem value="pending_start">待启动</MenuItem>
            <MenuItem value="queued">排队中</MenuItem>
            <MenuItem value="running">执行中</MenuItem>
            <MenuItem value="failed">已失败</MenuItem>
            <MenuItem value="succeeded">已完成</MenuItem>
            <MenuItem value="cancelled">已取消</MenuItem>
            <MenuItem value="uploaded">已上传</MenuItem>
          </TextField>
          <TextField
            select
            size="small"
            label="处理阶段"
            value={stage}
            onChange={(e) => update({ stage: e.target.value || null, page: null })}
            sx={{ minWidth: 140 }}
          >
            <MenuItem value="">全部阶段</MenuItem>
            <MenuItem value="DOCUMENT_AI">文档 AI 信息</MenuItem>
            {ALL_TASK_STAGES.map((st) => (
              <MenuItem key={st} value={st}>
                {taskName(st)}
              </MenuItem>
            ))}
          </TextField>
          <Stack direction="row">
            <ActionIconButton icon="close" label="重置筛选" tooltip="重置筛选" onClick={resetFilters} />
            <ActionIconButton icon="refresh" label="刷新任务列表" tooltip="刷新" loading={chains.isFetching}
              onClick={() => void invalidateAll()} />
          </Stack>
        </Stack>

        <QueryStatus query={chains} />

        {!chains.isLoading && items.length === 0 ? (
          <EmptyState title="暂无匹配的任务" detail="可调整筛选条件或上传新文档后在此启动处理。" />
        ) : (
          <TableContainer>
            <Table size="small" aria-label="任务列表">
              <TableHead>
                <TableRow>
                  {['文档', '处理次数', '处理阶段', '状态', '发起人'].map(label =>
                    <TableCell key={label} align={label === '处理次数' ? 'center' : 'left'}>{label}</TableCell>)}
                  <TableCell>更新时间</TableCell>
                  <TableCell align="right">操作</TableCell>
                </TableRow>
              </TableHead>
              <TableBody>
                {items.map((chain) => {
                  const isOpen = Boolean(expanded[chain.chain_key]);
                  const meta = STATUS_META[chain.status];
                  const docHref = `/documents/${chain.document_id}${chain.context_kb_id ? `?kb_id=${chain.context_kb_id}` : ''}`;
                  return (
                    <Fragment key={chain.chain_key}>
                      <TableRow hover data-testid={`chain-row-${chain.chain_key}`}>
                        <TableCell>
                          <Stack direction="row" alignItems="center" gap={1}>
                            <Tooltip title={isOpen ? '折叠处理记录' : '展开处理记录'}>
                              <IconButton size="small" aria-expanded={isOpen} onClick={() => toggleExpand(chain.chain_key)}
                                sx={{ transform: isOpen ? 'rotate(90deg)' : undefined }}>
                                <Icon name="chevron" size={16} />
                              </IconButton>
                            </Tooltip>
                            <Box sx={{ minWidth: 130, maxWidth: 310 }}>
                              <Tooltip title={chain.document_name}>
                                <Link to={docHref} style={{ fontWeight: 600, display: '-webkit-box', WebkitLineClamp: 2,
                                  WebkitBoxOrient: 'vertical', overflow: 'hidden', overflowWrap: 'anywhere' }}>{chain.document_name}</Link>
                              </Tooltip>
                              <Typography variant="caption" color="text.secondary">
                                {chain.extension.toUpperCase()} · {chain.source_version_label}{chain.confidential && ' · 保密'}
                              </Typography>
                            </Box>
                          </Stack>
                        </TableCell>
                        <TableCell align="center">{chain.run_count}</TableCell>
                        <TableCell>{chainStage(chain)}</TableCell>
                        <TableCell>
                          <Chip size="small" label={meta.label} color={meta.color} variant="outlined" />
                          {chain.latest_ai_run && chain.latest_ai_run.run_id !== chain.latest_run?.run_id &&
                            <Button size="small" sx={{ display: 'block', whiteSpace: 'nowrap' }}
                              onClick={() => update({ run: chain.latest_ai_run!.run_id })}>
                              AI 信息 · {states[chain.latest_ai_run.state]?.[0] ?? '查看详情'}
                            </Button>}
                        </TableCell>
                        <TableCell>{formatActor(chain.latest_initiator)}</TableCell>
                        <TableCell sx={{ whiteSpace: 'nowrap' }}>{formatResourceTime(chain.updated_at)}</TableCell>
                        <TableCell align="right">
                          <Stack direction="row" gap={0.5} justifyContent="flex-end">
                            {chain.can_start && (
                              <Button
                                size="small"
                                variant="contained"
                                onClick={() => openActionDialog({ type: 'start', chain })}
                              >
                                启动
                              </Button>
                            )}
                            {chain.can_cancel && chain.latest_run && (
                              <Button
                                size="small"
                                variant="outlined"
                                color="error"
                                onClick={() =>
                                  openActionDialog({
                                    type: 'cancel',
                                    runId: chain.latest_run!.run_id,
                                    label: '第' + chain.latest_run!.run_number + '次处理',
                                  })
                                }
                              >
                                取消
                              </Button>
                            )}
                            {chain.can_retry && chain.latest_run && chain.latest_run.run_kind !== 'document_ai' && (
                              <Button
                                size="small"
                                variant="contained"
                                color="warning"
                                onClick={() =>
                                  openActionDialog({
                                    type: 'retry',
                                    runId: chain.latest_run!.run_id,
                                    label: '第' + chain.latest_run!.run_number + '次处理',
                                  })
                                }
                              >
                                重试
                              </Button>
                            )}
                            {chain.can_continue && chain.latest_run && chain.latest_run.run_kind !== 'document_ai' && (
                              <Button
                                size="small"
                                variant="outlined"
                                onClick={() =>
                                  openActionDialog({
                                    type: 'continue',
                                    runId: chain.latest_run!.run_id,
                                    label: '第' + chain.latest_run!.run_number + '次处理',
                                    currentTarget: pipelineTarget(chain.latest_run!),
                                  })
                                }
                              >
                                继续处理
                              </Button>
                            )}
                            {chain.latest_run && (
                              <Button
                                size="small"
                                variant="text"
                                onClick={() => update({ run: chain.latest_run!.run_id })}
                              >
                                详情
                              </Button>
                            )}
                          </Stack>
                        </TableCell>
                      </TableRow>
                      {isOpen && (
                        <TableRow sx={{ bgcolor: '#F8FAFC' }}>
                          <TableCell colSpan={7} sx={{ py: 1.5, pl: 6, pr: 2 }}>
                            <ChainRunsExpansion
                              documentId={chain.document_id}
                              sourceVersionId={chain.source_version_id}
                              onSelectRun={(id) => update({ run: id })}
                              onReprocess={(run) =>
                                openActionDialog({
                                  type: 'reprocess',
                                  runId: run.run_id,
                                  label: '第' + run.run_number + '次处理',
                                  currentTarget: pipelineTarget(run),
                                })
                              }
                            />
                          </TableCell>
                        </TableRow>
                      )}
                    </Fragment>
                  );
                })}
              </TableBody>
            </Table>
          </TableContainer>
        )}

        {chains.data && chains.data.total > size && (
          <Pagination
            page={current}
            size={size}
            total={chains.data.total}
            onChange={(value) => update({ page: value })}
          />
        )}
      </Panel>

      <TaskDetailDrawer
        runId={runId}
        onClose={() => update({ run: null })}
        key={runId}
        onAction={(type, run) => openActionDialog({
          type, runId: run.run_id, label: '第' + run.run_number + '次处理', currentTarget: pipelineTarget(run),
        })}
      />

      {/* Confirmation dialog for all state-mutating actions */}
      <Dialog
        open={Boolean(pendingAction)}
        onClose={() => !mutation.isPending && setPendingAction(null)}
        maxWidth={pendingAction?.type === 'start' || pendingAction?.type === 'continue' || pendingAction?.type === 'reprocess' ? 'md' : 'xs'}
        fullWidth
      >
        <DialogTitle>
          {pendingAction?.type === 'start' && '确认启动处理任务'}
          {pendingAction?.type === 'retry' && '确认重试失败阶段'}
          {pendingAction?.type === 'cancel' && '确认取消处理任务'}
          {pendingAction?.type === 'continue' && '确认继续处理'}
          {pendingAction?.type === 'reprocess' && '确认重处理'}
        </DialogTitle>
        <DialogContent>
          <Stack gap={1.5} pt={0.5}>
            {actionError && <Alert severity="error">{actionError}</Alert>}
            {pendingAction?.type === 'start' && (
              <>
                <Typography variant="body2">
                  将为文档「<strong>{pendingAction.chain.document_name}</strong>」（
                  {pendingAction.chain.source_version_label}）创建新的处理任务。原始上传声明（
                  {taskName(toTaskStage(pendingAction.chain.upload_target_stage))}）不会被修改。
                </Typography>
                <Box sx={{ pt: 1 }}>
                  <UploadTargetStageSlider
                    stages={TASK_SLIDER_STAGES}
                    maximumOpenStage={maxUnlockedSliderStage}
                    minimumStage="MARKDOWN"
                    value={fromTaskStage(actionTarget)}
                    stageLabels={sliderLabels}
                    onChange={(stage) => {
                      const mapped = toTaskStage(stage);
                      if (mapped === 'UPLOAD') return;
                      setActionError(null);
                      setActionTarget(mapped as ExecutableTaskStage);
                    }}
                    onLockedAttempt={(msg) => setActionError(msg)}
                  />
                </Box>
              </>
            )}
            {pendingAction?.type === 'retry' && (
              <Typography variant="body2">
                确认重试 {pendingAction.label ?? '当前任务'}？
                <strong>保留本次处理，仅重新执行失败阶段</strong>
                ，保留原失败记录并复用已验证有效的上游产物。
              </Typography>
            )}
            {pendingAction?.type === 'cancel' && (
              <Typography variant="body2">
                确认取消 {pendingAction.label ?? '当前任务'}？排队中的任务将立即取消；执行中的任务将在当前安全检查点停止，不会切换正式索引指针。
              </Typography>
            )}
            {pendingAction?.type === 'continue' && (
              <>
                <Typography variant="body2">
                  确认从 {pendingAction.label ?? '当前任务'} 继续处理？
                  <strong>将创建新任务并复用有效历史产物</strong>，从首个未满足阶段继续执行。
                </Typography>
                <Box sx={{ pt: 1 }}>
                  <UploadTargetStageSlider
                    stages={TASK_SLIDER_STAGES}
                    maximumOpenStage={maxUnlockedSliderStage}
                    minimumStage={completedTarget ? fromTaskStage(completedTarget) : 'MARKDOWN'}
                    value={fromTaskStage(actionTarget)}
                    stageLabels={sliderLabels}
                    onChange={(stage) => {
                      const mapped = toTaskStage(stage);
                      if (mapped === 'UPLOAD') return;
                      setActionError(null);
                      setActionTarget(mapped as ExecutableTaskStage);
                    }}
                    onLockedAttempt={(msg) => setActionError(msg)}
                  />
                  {completedTarget && actionTarget === completedTarget && (
                    <Typography variant="caption" color="text.secondary" display="block" mt={1}>
                      当前已完成至 {taskName(completedTarget)}，请向右拖动选择要继续推进的目标阶段。
                    </Typography>
                  )}
                </Box>
              </>
            )}
            {pendingAction?.type === 'reprocess' && (
              <>
                <Typography variant="body2">
                  将基于 {pendingAction.label ?? '当前任务'} 创建新的处理任务。仅重新生成指定范围产物，<strong>不覆盖历史产物</strong>，也不提前切换生效版本。
                </Typography>
                <Box sx={{ pt: 0.5 }}>
                  <Typography variant="caption" color="text.secondary" fontWeight={600} display="block" mb={0.5}>
                    起始阶段：{taskName(actionStart)}
                  </Typography>
                  <UploadTargetStageSlider
                    stages={TASK_SLIDER_STAGES}
                    maximumOpenStage={maxUnlockedSliderStage}
                    value={fromTaskStage(actionStart)}
                    stageLabels={sliderLabels}
                    onChange={(stage) => {
                      const mapped = toTaskStage(stage);
                      if (mapped === 'UPLOAD') return;
                      const nextStart = mapped as ExecutableTaskStage;
                      setActionError(null);
                      setActionStart(nextStart);
                      if (
                        EXECUTABLE_TASK_STAGE_LIST.indexOf(nextStart)
                        > EXECUTABLE_TASK_STAGE_LIST.indexOf(actionTarget)
                      ) {
                        setActionTarget(nextStart);
                      }
                    }}
                    onLockedAttempt={(msg) => setActionError(msg)}
                  />
                </Box>
                <Box sx={{ pt: 0.5 }}>
                  <Typography variant="caption" color="text.secondary" fontWeight={600} display="block" mb={0.5}>
                    目标阶段：{taskName(actionTarget)}
                  </Typography>
                  <UploadTargetStageSlider
                    stages={TASK_SLIDER_STAGES}
                    maximumOpenStage={maxUnlockedSliderStage}
                    minimumStage={fromTaskStage(actionStart)}
                    value={fromTaskStage(actionTarget)}
                    stageLabels={sliderLabels}
                    onChange={(stage) => {
                      const mapped = toTaskStage(stage);
                      if (
                        mapped === 'UPLOAD'
                        || EXECUTABLE_TASK_STAGE_LIST.indexOf(mapped as ExecutableTaskStage)
                          < EXECUTABLE_TASK_STAGE_LIST.indexOf(actionStart)
                      ) {
                        setActionError(`目标阶段不能早于起始阶段（${taskName(actionStart)}）。`);
                        return;
                      }
                      setActionError(null);
                      setActionTarget(mapped as ExecutableTaskStage);
                    }}
                    onLockedAttempt={(msg) => setActionError(msg)}
                  />
                </Box>
              </>
            )}
            {showChunkers && <Stack gap={1}>
              <FormControlLabel label="本次分析图片" control={<Checkbox checked={images ?? true}
                onChange={e => setImages(e.target.checked)} />} />
              {choices.isError && <QueryStatus query={choices} />}
              {native && <Typography variant="caption" color="text.secondary">
                使用 {native.display_name}，每份文档只构建一套切分结果。参数在任务受理时确定。
              </Typography>}
            </Stack>}
          </Stack>
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setPendingAction(null)} disabled={mutation.isPending}>
            取消
          </Button>
          <Button
            variant="contained"
            color={pendingAction?.type === 'cancel' ? 'error' : 'primary'}
            disabled={
              mutation.isPending
              || (!!showChunkers && !native)
              || !pendingAction
              || (
                pendingAction.type === 'continue'
                && Boolean(completedTarget)
                && actionTarget === completedTarget
              )
            }
            onClick={() => pendingAction && mutation.mutate(pendingAction)}
          >
            {mutation.isPending ? '提交中…' : '确认执行'}
          </Button>
        </DialogActions>
      </Dialog>
    </Stack>
  );
}

function ChainRunsExpansion({
  documentId,
  sourceVersionId,
  onSelectRun,
  onReprocess,
}: {
  documentId: string;
  sourceVersionId: string;
  onSelectRun: (runId: string) => void;
  onReprocess: (run: TaskRunSummary) => void;
}) {
  const detail = useQuery({
    queryKey: ['v5-task-chain-detail', documentId, sourceVersionId],
    queryFn: ({ signal }) => taskCenterApi.chainDetail(documentId, sourceVersionId, signal),
    refetchInterval: query => query.state.data?.runs.some(run => ['running', 'queued'].includes(run.state)) ? 4000 : false,
  });

  if (detail.isLoading) {
    return (
      <Typography variant="caption" color="text.secondary">
        正在加载历史任务…
      </Typography>
    );
  }
  if (detail.isError) {
    return <QueryStatus query={detail} />;
  }
  const runs = detail.data?.runs ?? [];
  if (runs.length === 0) {
    return (
      <Typography variant="caption" color="text.secondary">
        暂无处理记录（原始文件已完成前置上传）。
      </Typography>
    );
  }

  return (
    <Stack gap={0.75} data-testid="chain-runs-list">
      {runs.map((run) => (
        <Stack
          key={run.run_id}
          direction={{ xs: 'column', md: 'row' }}
          alignItems={{ md: 'center' }}
          justifyContent="space-between"
          gap={1.5}
          sx={{
            py: 0.75,
            px: 1,
            borderBottom: '1px solid #E2E8F0',
            '&:last-of-type': { borderBottom: 'none' },
          }}
        >
          <Box minWidth={155}>
            <Stack direction="row" gap={1} alignItems="center">
              <Typography variant="body2" fontWeight={650}>第{run.run_number}次处理</Typography>
              {run.is_latest && <Chip size="small" label="最新" color="primary" variant="outlined" />}
            </Stack>
            <Typography variant="caption" color="text.secondary">
              {run.refresh ? '向量更新' : '目标：' + taskName(toTaskStage(run.target_stage))}
              {run.parent_run_number && <Box component="span" display="block">{runSource(run)}</Box>}
            </Typography>
          </Box>

          <SixStageBar segments={groupTaskStages(run.stages)} />

          <Stack direction="row" gap={0.5} justifyContent="flex-end" sx={{ minWidth: 140 }}>
            <Button size="small" variant="text" onClick={() => onSelectRun(run.run_id)}>
              详情
            </Button>
            {run.run_kind !== 'document_ai' && detail.data?.chain.can_reprocess && (
              <Button size="small" variant="text" onClick={() => onReprocess(run)}>
                重新处理
              </Button>
            )}
          </Stack>
        </Stack>
      ))}
    </Stack>
  );
}
