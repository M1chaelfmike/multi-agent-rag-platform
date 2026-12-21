import { useRef, useState } from 'react';
import { Alert, Button, Chip, Dialog, DialogActions, DialogContent, DialogTitle, Table, TableBody, TableCell, TableContainer, TableHead, TableRow, MenuItem, Stack, TextField, Typography } from '@mui/material';
import { useQueryClient } from '@tanstack/react-query';
import { canonicalModelsApi } from '../../api/canonicalModels';
import { ApiError } from '../../api/client';
import type { CanonicalDefaultCandidate, CanonicalDefaultsResponse } from '../../api/canonicalModelTypes';
import { ErrorState, PageHeader, Panel, QueryStatus } from '../../components/ui';
import { scope, useAdminSession, useCanonicalDefaults, useProviders } from '../../hooks/useQueries';
import { clearSelection, singleDefaultSelection } from './canonicalBusinessActions';

type Slot = keyof CanonicalDefaultsResponse['candidates'];
const labels: Record<Slot, string> = { chat: '文本对话 Chat', vlm_caption: '图片分析 Vision', embedding: '文本向量化 Embedding', reranker: '文本重排 Reranker' };
function current(data: CanonicalDefaultsResponse, slot: Slot) {
  return slot === 'embedding' || slot === 'reranker' ? data.knowledge_base[slot] : data[slot];
}
const statusLabels: Record<string, string> = { available: '可用', warning: '需处理', unavailable: '不可用' };
function candidateOptions(items: CanonicalDefaultCandidate[]) {
  return items.map((item) => <MenuItem key={item.model_id} value={item.model_id}>{item.provider_id} / {item.display_name} ({item.api_model_name})</MenuItem>);
}
function bindingLabel(binding: CanonicalDefaultsResponse['chat'] | CanonicalDefaultsResponse['knowledge_base']['embedding']) {
  if (!binding?.model) return '未配置';
  return `${binding.model.display_name || binding.model.model} · ${binding.model.provider}${binding.canonical_selection_code ? `（${binding.canonical_selection_code}）` : ''}`;
}
function DefaultDialog({ data, slot, onClose }: { data: CanonicalDefaultsResponse; slot: Slot; onClose: () => void }) {
  const client = useQueryClient();
  const [selected, setSelected] = useState('');
  const [error, setError] = useState<unknown>(null);
  const [pending, setPending] = useState(false);
  const [blocked, setBlocked] = useState(false);
  const busy = useRef(false);
  const clearing = selected === clearSelection;
  const ready = Boolean(selected);
  const submit = async () => {
    if (busy.current || blocked || !ready) return;
    busy.current = true; setPending(true); setError(null);
    try {
      const model_id = singleDefaultSelection(data.candidates[slot], selected);
      const { row_version } = data;
      if (slot === 'embedding') await canonicalModelsApi.setKnowledgeBaseDefault({ row_version, embedding_model_id: model_id });
      else if (slot === 'reranker') await canonicalModelsApi.setKnowledgeBaseDefault({ row_version, reranker_model_id: model_id });
      else if (slot === 'chat') await canonicalModelsApi.setChatDefault({ row_version, model_id });
      else await canonicalModelsApi.setCaptionDefault({ row_version, model_id });
      await Promise.all([scope.models, scope.retrievalDefaults, scope.kb].map((queryKey) => client.invalidateQueries({ queryKey })));
      onClose();
    } catch (err) {
      setError(err);
      if (err instanceof ApiError && [401, 403].includes(err.status)) { client.removeQueries({ queryKey: scope.canonicalModels }); void client.invalidateQueries({ queryKey: scope.adminSession }); onClose(); }
      else { setBlocked(true); await client.invalidateQueries({ queryKey: scope.models }); }
    } finally { busy.current = false; setPending(false); }
  };
  return <Dialog open fullWidth maxWidth="sm" onClose={() => { if (!busy.current) onClose(); }}>
    <DialogTitle>编辑{labels[slot]}</DialogTitle>
    <DialogContent><Stack gap={1.5} pt={0.5}>
      <Alert severity="info">请选择当前可用的候选模型。已有绑定不会自动替换或清空；保存只影响后续默认选择，不改写历史任务。</Alert>
      <Typography variant="body2">当前绑定：{bindingLabel(current(data, slot))}</Typography>
      {slot === 'embedding' && <Alert severity="info">已有文档与索引仍使用原计算身份，不会自动重新向量化、重建或切换。</Alert>}
      {slot === 'reranker' && <Alert severity="info">可选择其他服务商，也可清空并使用无重排检索。</Alert>}
      <TextField select label={labels[slot]} value={selected} disabled={pending || blocked} onChange={(event) => setSelected(event.target.value)}>
        <MenuItem value="" disabled>请选择</MenuItem><MenuItem value={clearSelection}>明确清空默认绑定</MenuItem>{candidateOptions(data.candidates[slot])}
      </TextField>
      {clearing && <Alert severity="warning">确认保存将清空此默认配置，不会自动选择替代模型。</Alert>}
      {error != null && <ErrorState error={error} />}
      {blocked && <Alert severity="warning">请关闭窗口，核对最新配置后重新选择。不会自动提交。</Alert>}
    </Stack></DialogContent>
    <DialogActions><Button disabled={pending} onClick={onClose}>取消</Button><Button variant="contained" disabled={!ready || pending || blocked} onClick={() => void submit()}>{clearing ? '确认清空' : '保存'}</Button></DialogActions>
  </Dialog>;
}
function DefaultsContent() {
  const query = useCanonicalDefaults(true);
  const [editing, setEditing] = useState<{slot: Slot; data: CanonicalDefaultsResponse} | null>(null);
  const providers = useProviders();
  const data = query.isError ? undefined : query.data;
  return <Panel title="系统全局默认模型" tools={<Button size="small" disabled={query.isFetching} onClick={() => void query.refetch()}>刷新默认模型</Button>}>
    <QueryStatus query={query} />
    {data && <TableContainer><Table><TableHead><TableRow>{['业务用途','当前模型','服务商','状态','操作'].map(label => <TableCell key={label}>{label}</TableCell>)}</TableRow></TableHead>
      <TableBody>{(Object.keys(labels) as Slot[]).map(slot => {
        const value = current(data, slot);
        const model = value?.model;
        const provider = providers.data?.providers.find(item => item.id === model?.provider);
        return <TableRow key={slot} data-testid={`canonical-default-${slot}`}>
          <TableCell sx={{ whiteSpace: 'nowrap' }}>{labels[slot]}</TableCell>
          <TableCell className="wrap"><Typography fontWeight={600}>{model?.display_name || model?.model || '未配置'}</Typography>
            <Typography variant="caption" color="text.secondary">{value?.reason}{value?.canonical_selection_code && ' · 当前绑定保留，不可作为新选择'}</Typography></TableCell>
          <TableCell>{provider?.display_name || model?.provider || '—'}</TableCell>
          <TableCell><Chip size="small" label={model && value ? statusLabels[value.status] : '未配置'} color={!model ? 'default' : value?.status === 'available' ? 'success' : 'warning'} /></TableCell>
          <TableCell><Button size="small" aria-label={`编辑${labels[slot]}`} disabled={query.isFetching} onClick={() => setEditing({ slot, data })}>编辑</Button></TableCell>
        </TableRow>;
      })}</TableBody></Table></TableContainer>}
    {data && editing && <DefaultDialog data={editing.data} slot={editing.slot} onClose={() => setEditing(null)} />}
  </Panel>;
}
export function CanonicalDefaults() {
  const admin = useAdminSession();
  return <Stack gap={2}><PageHeader title="默认模型" /><QueryStatus query={admin} />
    {!admin.isError && admin.data?.authenticated ? <DefaultsContent /> : !admin.isPending && !admin.isError && <Alert severity="info">请先解锁管理会话，查看统一默认模型配置。</Alert>}
  </Stack>;
}
