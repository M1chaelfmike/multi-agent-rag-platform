import { useState } from 'react';
import { Alert, Box, Button, Chip, Drawer, Stack, Tab, Table, TableBody, TableCell, TableContainer, TableHead, TableRow, Tabs, Typography } from '@mui/material';
import { useQuery } from '@tanstack/react-query';
import { canonicalModelsApi } from '../../api/canonicalModels';
import type { CanonicalManagedModel } from '../../api/canonicalModelTypes';
import type { ProviderInfo } from '../../api/types';
import { QueryStatus } from '../../components/ui';
import { scope } from '../../hooks/useQueries';
import type { RegistryAction } from './CanonicalModelActions';
import { verifyCapabilities } from './canonicalRegistryActions';
import { capabilityEntries, capabilityNames, evidencePresentation, modelKind } from './canonicalRegistryView';
import { ImpactCounts } from './CanonicalLifecycle';

function Usage({ id }: { id: string }) {
  const query = useQuery({ queryKey: [...scope.canonicalModels, 'usage', id], retry: false, gcTime: 0,
    queryFn: ({ signal }) => canonicalModelsApi.disableImpact(id, signal) });
  return <Stack gap={2}><QueryStatus query={query} />
    {!query.isError && query.data && <>
      <Typography>默认业务用途 · {query.data.global_default_slots?.join('、') || '无'}</Typography>
      <ImpactCounts impact={query.data} />
    </>}
  </Stack>;
}

function SafeError({ message }: { message: string }) {
  const [result, setResult] = useState('');
  const copy = async () => {
    try { await navigator.clipboard.writeText(message); setResult('已复制'); }
    catch { setResult('请手动复制'); }
  };
  return <Alert severity="error" className="wrap" action={<Button color="inherit" onClick={() => void copy()}>{result || '复制'}</Button>}>{message}</Alert>;
}

export function ModelDetails({ model, provider, tab, writable, onTab, onClose, onAction }: {
  model: CanonicalManagedModel; provider?: ProviderInfo; tab: number; writable: boolean;
  onTab: (next: number) => void; onClose: () => void; onAction: (action: RegistryAction) => void;
}) {
  const config = model.configuration;
  const entries = capabilityEntries(model);
  const checked = entries.flatMap(({ evidence }) => evidence.checked_at ? [evidence.checked_at] : []).sort().pop();
  const allowed = writable && provider?.enabled ? verifyCapabilities(model) : [];
  const fields = {
    模型名称: model.display_name, 服务商: provider?.display_name ?? model.provider_id, 模型ID: model.api_model_name,
    模型类型: modelKind(model), 模型版本: config.model_revision ?? '未提供', 向量维度: config.dimension,
    距离度量: config.embedding_metric, 向量空间: config.vector_contract, 上下文长度: config.context_tokens,
    最大输出: config.max_output_tokens, 启用状态: model.configured_enabled ? '已启用' : '已停用',
    可见性: model.visible ? '可见' : '已隐藏', 已有绑定: model.usable_for_existing ? '可用' : '不可用',
    最近验证: checked ? new Date(checked).toLocaleString() : '暂无',
  };
  return <Drawer open anchor="right" onClose={onClose} slotProps={{ paper: { sx: { width: 600, maxWidth: '100vw' } } }}>
    <Stack gap={2} p={{ xs: 1.5, sm: 3 }}>
      <Stack direction="row" alignItems="center" justifyContent="space-between">
        <Typography variant="h6" className="wrap">{model.display_name}</Typography><Button onClick={onClose}>关闭</Button>
      </Stack>
      <Tabs value={tab} onChange={(_, value) => onTab(value)} variant="fullWidth"><Tab label="基本信息" /><Tab label="能力验证" /><Tab label="使用情况" /></Tabs>
      {(model.provider_error || !provider?.enabled) && <Alert severity="warning">服务商不可用，请检查服务实例。</Alert>}
      {!!model.migration_issues.length && <Alert severity="warning">历史身份需人工处理</Alert>}
      {tab === 0 && <Box component="dl" sx={{ m: 0, display: 'grid', gridTemplateColumns: '104px minmax(0,1fr)', rowGap: 2 }}>
        {Object.entries(fields).flatMap(([label, value]) => value == null ? [] : [
          <Typography component="dt" key={label} color="text.secondary">{label}</Typography>,
          <Typography component="dd" key={label + '-value'} className="wrap">{value}</Typography>,
        ])}
      </Box>}
      {tab === 1 && <>
        <Alert severity="info">单项验证会调用模型，云端可能收费。每项结果独立记录。</Alert>
        <TableContainer><Table size="small" sx={{ '& td, & th': { px: 0.75 } }}>
          <TableHead><TableRow>{['能力','验证状态','最近验证','操作'].map(label => <TableCell key={label}>{label}</TableCell>)}</TableRow></TableHead>
          <TableBody>{entries.map(({ capability, evidence }) => {
            const state = evidencePresentation(evidence);
            return <TableRow key={capability}>
              <TableCell>{capabilityNames[capability]}</TableCell>
              <TableCell><Chip size="small" label={state.label} color={state.color} /></TableCell>
              <TableCell>{evidence.checked_at ? new Date(evidence.checked_at).toLocaleString() : '—'}</TableCell>
              <TableCell><Button size="small" sx={{ minWidth: 40 }} aria-label={'验证' + capabilityNames[capability]} disabled={!allowed.includes(capability)} onClick={() => onAction({ kind: 'verify', model, capability })}>验证</Button></TableCell>
            </TableRow>;
          })}</TableBody>
        </Table></TableContainer>
        {entries.map(({ capability, evidence }) => evidence.status === 'failed' && 'error' in evidence && typeof evidence.error === 'string' && evidence.error &&
          <SafeError key={capability} message={capabilityNames[capability] + ' · ' + evidence.error} />)}
      </>}
      {tab === 2 && (model.id ? <Usage id={model.id} /> : <Alert severity="info">历史身份尚未关联模型。</Alert>)}
    </Stack>
  </Drawer>;
}
