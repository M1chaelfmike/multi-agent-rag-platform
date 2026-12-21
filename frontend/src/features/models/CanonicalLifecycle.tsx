import { useRef, useState } from 'react';
import { Alert, Button, Checkbox, Dialog, DialogActions, DialogContent, DialogTitle, FormControlLabel, Stack, Typography } from '@mui/material';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { ApiError } from '../../api/client';
import { canonicalModelsApi } from '../../api/canonicalModels';
import type { CanonicalDisableImpact, CanonicalManagedModel } from '../../api/canonicalModelTypes';
import { ActionIconButton, ErrorState, QueryStatus } from '../../components/ui';
import { scope } from '../../hooks/useQueries';
import { registryActionSx } from './canonicalRegistryActions';
import { lifecycleActions, validImpact, type BusinessAction } from './canonicalBusinessActions';

const labels: Record<BusinessAction, string> = { enabled: '启用模型', hidden: '隐藏模型', disabled: '停用模型' };
const counts: Record<string, string> = { documents: '文档', embedding_builds: '向量构建', index_versions: '索引版本', profiles: '模型配置', workflows: '工作流', bound_knowledge_bases: '绑定知识库', active_vector_indexes: '活动向量索引', processing_runs_total: '历史任务总数', active_processing_runs: '活动处理任务', failed_processing_runs: '失败任务', completed_processing_runs: '完成任务', queued_index_jobs: '等待索引任务', running_index_jobs: '运行索引任务', active_index_jobs: '活动索引任务', active_rebuild_jobs: '活动重建任务', pending_auto_index_requests: '等待自动索引', other_dependent_tasks: '其他依赖任务', agent_node_profiles: 'Workflow 绑定', potential_chat_vision_profiles: '可能受影响的 Chat Workflow' };
export function CanonicalLifecycleButtons({ model, onAction }: { model: CanonicalManagedModel; onAction: (action: BusinessAction) => void }) {
  const actions = lifecycleActions(model);
  const power = model.configured_enabled ? 'disabled' : 'enabled';
  const visibility = model.visible ? 'hidden' : 'enabled';
  return <>
    <ActionIconButton icon="powerSettingsNew" label={labels[power]} sx={registryActionSx} color={model.configured_enabled ? 'success' : 'default'}
      tooltip={model.configured_enabled ? '已启用，停用模型' : '已停用，启用模型（需基础能力验证通过）'}
      disabled={!actions.includes(power)} onClick={() => onAction(power)} />
    <ActionIconButton icon={model.visible ? 'visibility' : 'visibilityOff'} label={model.visible ? '隐藏模型' : '恢复显示'} sx={registryActionSx}
      disabled={!model.configured_enabled || !actions.includes(visibility)} onClick={() => onAction(visibility)} />
  </>;
}
export function CanonicalLifecycleDialog({ model, action, onClose }: { model: CanonicalManagedModel; action: BusinessAction; onClose: () => void }) {
  const client = useQueryClient();
  const destructive = action === 'disabled';
  const id = model.id ?? '';
  const impactKey = [...scope.canonicalModels, 'impact', id, action] as const;
  const query = useQuery<CanonicalDisableImpact>({ queryKey: impactKey, refetchOnWindowFocus: false, refetchOnReconnect: false, enabled: destructive && Boolean(id), retry: false, gcTime: 0, queryFn: ({ signal }) => canonicalModelsApi.disableImpact(id, signal) });
  const [changed, setChanged] = useState(false);
  const [confirmed, setConfirmed] = useState<string | null>(null);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [blocked, setBlocked] = useState(false);
  const busy = useRef(false);
  const impact = query.data;
  const authorized = !(query.error instanceof ApiError && [401, 403].includes(query.error.status));
  const valid = authorized && !query.isError && !query.isFetching && validImpact(impact, id, action);
  const canSubmit = Boolean(id && model.row_version != null && lifecycleActions(model).includes(action) && !blocked && !pending && (destructive ? valid && impact && confirmed === impact.impact_digest : true));
  const refresh = async () => { await Promise.all([scope.models, scope.providers, scope.retrievalDefaults, scope.kb, ['embedding']].map((queryKey) => client.invalidateQueries({ queryKey }))); };
  const submit = async () => {
    if (busy.current || !canSubmit || model.row_version == null) return;
    busy.current = true; setPending(true); setError(null); setConfirmed(null);
    try {
      if (action === 'disabled' && validImpact(impact, id, action)) await canonicalModelsApi.setLifecycle(id, { row_version: impact.row_version, state: 'disabled', confirm_disable: true, expected_impact_digest: impact.impact_digest });
      else if (action === 'enabled' || action === 'hidden') await canonicalModelsApi.setLifecycle(id, { row_version: model.row_version, state: action });
      else throw new Error('尚未完成影响预检。');
      await refresh(); onClose();
    } catch (err) {
      setError(err);
      if (err instanceof ApiError && [401, 403].includes(err.status)) { client.removeQueries({ queryKey: scope.canonicalModels }); void client.invalidateQueries({ queryKey: scope.adminSession }); onClose(); }
      else if (err instanceof ApiError && err.status === 409 && err.detail && typeof err.detail === 'object' && 'impact' in err.detail && validImpact(err.detail.impact, id, action)) { client.setQueryData(impactKey, err.detail.impact); setChanged(true); }
      else { setBlocked(true); await refresh(); }
    } finally { busy.current = false; setPending(false); }
  };
  return <Dialog open onClose={() => { if (!busy.current) onClose(); }} fullWidth maxWidth="sm">
    <DialogTitle>{labels[action]} · {model.display_name}</DialogTitle>
    <DialogContent><Stack gap={1.25} pt={0.5}>
      <Alert severity={destructive ? 'warning' : 'info'}>{action === 'disabled' ? '停用整个模型将阻止新任务及已有绑定调用；历史数据保留。' : action === 'hidden' ? '隐藏模型仅禁止新选择，有效的已有绑定仍可执行。' : '启用不会自动验证模型或恢复已移除、失效的 Vision。'}</Alert>
      {destructive && <QueryStatus query={query} />}
      {destructive && valid && impact && <>
        {model.model_type === 'embedding' && <Alert severity="warning">停用后已有向量索引的查询可能失败，不会自动切换到其他模型。</Alert>}
        {!!impact.global_default_slots?.length && <Alert severity="warning">请先调整默认绑定，或确认接受停用后相关业务不可用。</Alert>}
        {changed && <Alert severity="warning">影响范围已变化，请重新核对并确认。</Alert>}
        <Typography variant="caption">影响预检版本：{impact.row_version}</Typography>
        <ImpactCounts impact={impact} />
        {impact.bound_knowledge_bases.length > 0 && <Typography variant="caption" className="wrap">受影响知识库：{impact.bound_knowledge_bases.map((kb) => kb.name).join('、')}{impact.counts.bound_knowledge_bases > impact.bound_knowledge_bases.length ? ' 等' : ''}</Typography>}
        <Typography variant="body2">默认业务槽位：{impact.global_default_slots?.join('、') || '无'}</Typography>
        <Typography variant="body2">阻止能力：{impact.blocked_capabilities.join('、') || '无'}</Typography>
        <Typography variant="body2">保留能力：{impact.preserved_capabilities.join('、') || '无'}</Typography>
        {impact.warnings.map((warning, index) => <Typography key={index} variant="caption">{warning}</Typography>)}
        <FormControlLabel label="我已核对当前影响范围并确认操作" control={<Checkbox checked={confirmed === impact.impact_digest} disabled={pending || blocked} onChange={(_, checked) => setConfirmed(checked ? impact.impact_digest : null)} />} />
      </>}
      {destructive && !query.isPending && !query.isFetching && !query.isError && !valid && <Alert severity="error">影响预检响应无效，禁止提交。</Alert>}
      {error != null && <ErrorState error={error} />}
      {blocked && <Alert severity="warning">请关闭窗口并按最新模型状态重新操作，不会自动提交。</Alert>}
    </Stack></DialogContent>
    <DialogActions><Button disabled={pending} onClick={onClose}>取消</Button><Button disabled={!canSubmit} color={destructive ? 'error' : 'primary'} variant="contained" onClick={() => void submit()}>确认{labels[action]}</Button></DialogActions>
  </Dialog>;
}

export function ImpactCounts({ impact }: { impact: CanonicalDisableImpact }) {
  const values: Record<string, number> = { ...impact.counts, ...impact.references };
  if (values.profiles != null) delete values.agent_node_profiles;
  return <Stack data-testid="canonical-impact-counts" gap={0.5}>{Object.entries(values).map(([key, count]) => <Typography key={key} variant="body2">{counts[key] ?? key}：{count}</Typography>)}</Stack>;
}
