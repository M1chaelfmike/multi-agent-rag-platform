import { useRef, useState } from 'react';
import { Alert, Button, Checkbox, Dialog, DialogActions, DialogContent, DialogTitle, FormControlLabel, Stack, Typography } from '@mui/material';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { canonicalModelsApi } from '../../api/canonicalModels';
import { ApiError } from '../../api/client';
import type { CanonicalManagedModel } from '../../api/canonicalModelTypes';
import { ErrorState, QueryStatus } from '../../components/ui';
import { scope } from '../../hooks/useQueries';

const labels: Record<string, string> = {
  documents: '文档', embedding_builds: '向量构建', index_versions: '索引版本', processing_runs_total: '历史任务',
  historical_index_jobs: '历史索引任务', historical_rebuilds: '历史重建任务', profiles: '模型配置', workflows: '工作流',
  bound_knowledge_bases: '绑定知识库', active_vector_indexes: '活动向量索引', active_processing_runs: '活动处理任务',
  active_index_jobs: '活动索引任务', active_rebuild_jobs: '活动重建任务', pending_auto_index_requests: '待处理自动索引',
  other_dependent_tasks: '其他依赖任务', agent_node_profiles: 'Workflow 绑定', default_bindings: '默认模型绑定',
};
export function CanonicalDeleteDialog({model, onClose}: { model: CanonicalManagedModel; onClose: () => void }) {
  const client = useQueryClient();
  const id = model.id ?? '';
  const query = useQuery({queryKey: [...scope.canonicalModels, 'delete-impact', id], queryFn: ({signal}) => canonicalModelsApi.deleteImpact(id, signal), enabled: Boolean(id), retry: false, gcTime: 0, refetchOnWindowFocus: false, refetchOnReconnect: false});
  const impact = query.data;
  const valid = Boolean(impact && impact.model_id === id && Number.isSafeInteger(impact.row_version) && impact.row_version > 0 && /^[0-9a-f]{64}$/.test(impact.impact_digest) && impact.blockers && typeof impact.blockers === 'object' && typeof impact.can_delete === 'boolean');
  const [confirmed, setConfirmed] = useState<string | null>(null);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const busy = useRef(false);
  const allowed = Boolean(valid && impact && !query.isFetching && !query.isError && impact.can_delete && Object.keys(impact.blockers).length === 0 && confirmed === impact.impact_digest && !pending && error == null);
  const refresh = async () => { await Promise.all([scope.models, scope.providers, scope.retrievalDefaults, scope.kb, ['embedding']].map(queryKey => client.invalidateQueries({queryKey}))); };
  const submit = async () => {
    if (!allowed || !impact || busy.current) return;
    busy.current = true; setPending(true); setConfirmed(null);
    try {
      const result = await canonicalModelsApi.deleteModel(id, {row_version: impact.row_version, confirm_delete: true, expected_impact_digest: impact.impact_digest});
      if (result.deleted !== true || result.model_id !== id) throw new Error('删除结果无法确认，请刷新目录。');
      await refresh(); onClose();
    } catch (err) {
      setError(err);
      if (err instanceof ApiError && [401,403].includes(err.status)) { client.removeQueries({queryKey: scope.canonicalModels}); void client.invalidateQueries({queryKey: scope.adminSession}); onClose(); }
      else await refresh();
    } finally { busy.current = false; setPending(false); }
  };
  return <Dialog open fullWidth maxWidth="xs" onClose={() => {if (!busy.current) onClose();}}>
    <DialogTitle>删除模型 · {model.display_name}</DialogTitle>
    <DialogContent><Stack gap={1.25} pt={0.5}>
      <Alert severity="warning">从模型中心删除注册记录。历史验证和审计记录归档，实际模型文件不受影响。重新添加需重新验证。</Alert>
      <QueryStatus query={query}/>
      {valid && impact && <>
        {impact.includes_vision && <Typography variant="body2">同时删除该模型的内部 Vision 注册记录。</Typography>}
        {!impact.can_delete ? <Alert severity="error">请先解除以下引用或等待任务结束：{Object.entries(impact.blockers).map(([key,count]) => `${labels[key] ?? key}：${count}`).join('、')}</Alert> : <FormControlLabel label="确认删除该模型" control={<Checkbox checked={confirmed === impact.impact_digest} disabled={pending || error != null} onChange={(_, checked) => setConfirmed(checked ? impact.impact_digest : null)}/>}/>}
      </>}
      {!query.isFetching && !query.isError && !valid && <Alert severity="error">未取得有效删除预检，禁止删除。</Alert>}
      {error != null && <ErrorState error={error}/>}
    </Stack></DialogContent>
    <DialogActions><Button disabled={pending} onClick={onClose}>取消</Button><Button color="error" variant="contained" disabled={!allowed} onClick={() => void submit()}>确认删除</Button></DialogActions>
  </Dialog>;
}
