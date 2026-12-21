import { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { Button, Chip, Dialog, DialogActions, DialogContent, DialogTitle, MenuItem, Stack, TextField, Typography } from '@mui/material';
import { canonicalModelsApi } from '../../api/canonicalModels';
import type { CanonicalManagedModel } from '../../api/canonicalModelTypes';
import { DataTable, QueryStatus, formatDate } from '../../components/ui';
import { scope, useCanonicalModels } from '../../hooks/useQueries';
import { auditSources, canonicalRowKey } from './canonicalRegistryView';

const eventLabels: Record<string, string> = {
  registered: '新增草稿', updated: '更新配置', default_changed: '变更默认',
  verify_started: '开始验证', verify_succeeded: '验证通过', verify_failed: '验证失败',
  verify_unavailable: '服务暂不可用', verify_interrupted: '验证中断', kb_reranker_changed: '知识库 Reranker 变更',
};
export function CanonicalAuditDialog({ model, onClose }: { model: CanonicalManagedModel; onClose: () => void }) {
  const sources = auditSources(model);
  const [selected, setSelected] = useState(sources[0]?.id ?? '');
  const source = sources.find(({ id }) => id === selected);
  const query = useQuery({ queryKey: [...scope.canonicalModels, 'audit', selected],
    queryFn: ({ signal }) => canonicalModelsApi.auditEvents(selected, signal), enabled: Boolean(source), retry: false, gcTime: 0 });
  // Never render previous audit data after a failed or unauthorized refresh.
  const data = !query.isError && source ? query.data : undefined;
  return <Dialog open onClose={onClose} fullWidth maxWidth="md">
    <DialogTitle>审计事件 · {model.display_name}</DialogTitle>
    <DialogContent><Stack gap={1.5} pt={0.5}>
      <Typography variant="body2" color="text.secondary" className="wrap">{model.provider_id} / {model.api_model_name} · 只读历史记录，每个来源最近 50 条。历史 Caption 证据保留，不代表当前能力可用。</Typography>
      <Stack direction="row" gap={1} flexWrap="wrap" role="group" aria-label="审计来源">
        {sources.map((entry) => <Button key={entry.id} size="small" variant={selected === entry.id ? 'contained' : 'outlined'} onClick={() => setSelected(entry.id)}>{entry.label}</Button>)}
        <Button size="small" disabled={!source || query.isFetching} onClick={() => void query.refetch()}>刷新审计</Button>
      </Stack>
      {source && <Typography variant="caption" className="wrap">来源记录 ID：{source.id}</Typography>}
      {source && <QueryStatus query={{ ...query, data }} />}
      {data && <DataTable headers={['时间', '事件', '操作者', '请求 ID', '详情']} empty="暂无审计事件" rows={data.events.map((event) => ({ id: event.id, cells: [
        formatDate(event.created_at), <Chip size="small" label={Object.prototype.hasOwnProperty.call(eventLabels, event.event_type) ? eventLabels[event.event_type] : event.event_type} />,
        event.actor, <Typography component="span" variant="caption" className="wrap">{event.request_id}</Typography>,
        <Typography variant="caption" component="pre" sx={{ m: 0, whiteSpace: 'pre-wrap', overflowWrap: 'anywhere' }}>{Object.keys(event.details ?? {}).length ? JSON.stringify(event.details) : '—'}</Typography>,
      ] }))} />}
    </Stack></DialogContent>
    <DialogActions><Button onClick={onClose}>关闭</Button></DialogActions>
  </Dialog>;
}

// Mounted only in the authenticated observation section. Use canonical identities
// for discovery, but query the selected historical source ID on demand.
export function CanonicalAuditPicker() {
  const registry = useCanonicalModels(true);
  const [selected, setSelected] = useState('');
  const models = (registry.data?.models ?? []).filter((model) => auditSources(model).length > 0);
  const model = models.find((entry) => canonicalRowKey(entry) === selected);
  return <Stack gap={1}>
    <TextField select label="读取模型审计事件" size="small" value={model ? selected : ''} disabled={!registry.data || registry.isError} onChange={(event) => setSelected(event.target.value)}>
      <MenuItem value="">选择模型</MenuItem>
      {models.map((entry) => <MenuItem key={canonicalRowKey(entry)} value={canonicalRowKey(entry)}>{entry.display_name} · {entry.model_type === 'chat' ? 'Chat / Vision 历史' : entry.model_type === 'embedding' ? 'Embedding' : 'Reranker'} ({entry.provider_id} / {entry.identity_id})</MenuItem>)}
    </TextField>
    <QueryStatus query={registry} />
    {model && !registry.isError && <CanonicalAuditDialog key={selected} model={model} onClose={() => setSelected('')} />}
  </Stack>;
}
