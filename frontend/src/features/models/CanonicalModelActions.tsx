import { useRef, useState } from 'react';
import { Alert, Autocomplete, Button, Checkbox, CircularProgress, Dialog, DialogActions, DialogContent, DialogTitle, FormControlLabel, MenuItem, Stack, TextField, Typography } from '@mui/material';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { canonicalModelsApi } from '../../api/canonicalModels';
import { ApiError } from '../../api/client';
import type { CanonicalCapability, CanonicalChatFeature, CanonicalManagedModel, CanonicalModelEditInput, CanonicalModelType, CanonicalVerifyResponse } from '../../api/canonicalModelTypes';
import type { ProviderInfo } from '../../api/types';
import { ActionIconButton, ErrorState } from '../../components/ui';
import { scope } from '../../hooks/useQueries';
import { createRequestId } from './ModelVerifyButton';
import { canonicalCapabilityLabels, capabilityNames, evidencePresentation } from './canonicalRegistryView';
import { configFields, configPatch, draftFeatures, draftInput, probeRequestCount, supportedModelTypes, verifyCapabilities, registryActionSx, type ConfigField } from './canonicalRegistryActions';

const fieldLabels: Record<ConfigField, string> = {
  context_tokens: '上下文长度', model_revision: '模型版本', vector_contract: '向量空间',
  embedding_metric: '距离度量', max_output_tokens: '最大输出', reasoning_efforts: '推理强度',
  generation_parameters: '支持的生成参数',
};
export type RegistryAction = { kind: 'create'; providerId?: string } | { kind: 'edit' | 'add'; model: CanonicalManagedModel } | { kind: 'verify'; model: CanonicalManagedModel; capability: CanonicalCapability };
export function CanonicalRowActions({ model, onAction, disabled }: { model: CanonicalManagedModel; onAction: (action: RegistryAction) => void; disabled: boolean }) {
  return <>
    <ActionIconButton icon="addCircleOutline" label="添加能力" sx={registryActionSx} disabled={disabled || !model.addable_features.length}
      tooltip={model.addable_features.length ? '添加能力' : '暂无可添加的能力'} onClick={() => onAction({ kind: 'add', model })} />
    <ActionIconButton icon="edit" label="编辑模型" sx={registryActionSx} disabled={disabled} onClick={() => onAction({ kind: 'edit', model })} />
  </>;
}

export function CanonicalActionDialog({ action, providers, onClose, onVerifyPending }: { action: RegistryAction; providers: ProviderInfo[]; onClose: () => void; onVerifyPending?: (pending: boolean) => void }) {
  const client = useQueryClient();
  const model = action.kind === 'create' ? undefined : action.model;
  const eligible = providers.filter((provider) => supportedModelTypes(provider).length > 0);
  const initialProvider = eligible.find((item) => action.kind === 'create' && item.id === action.providerId) ?? eligible[0];
  const [providerId, setProviderId] = useState(initialProvider?.id ?? '');
  const provider = eligible.find((entry) => entry.id === providerId);
  const catalog = useQuery({
    queryKey: [...scope.canonicalModels, 'catalog', providerId],
    queryFn: ({ signal }) => canonicalModelsApi.catalog(providerId, signal),
    enabled: false, retry: false, gcTime: 0,
  });
  const [type, setType] = useState<CanonicalModelType>(supportedModelTypes(initialProvider)[0] ?? 'chat');
  const [name, setName] = useState(model?.display_name ?? '');
  const [apiName, setApiName] = useState('');
  const [dimension, setDimension] = useState('');
  const [metric, setMetric] = useState<'cosine' | 'l2' | 'ip'>('cosine');
  const [features, setFeatures] = useState<CanonicalChatFeature[]>([]);
  const [feature, setFeature] = useState<CanonicalChatFeature | ''>(model?.addable_features[0] ?? '');
  const capability = action.kind === 'verify' ? action.capability : model?.model_type ?? 'chat';
  const [editScope, setEditScope] = useState<'name' | 'config' | 'visionConfig'>('name');
  const vision = editScope === 'visionConfig';
  const fields = model ? configFields(model, vision) : [];
  const configuration = vision && model?.model_type === 'chat' ? model.features.vision.configuration : model?.configuration;
  const [field, setField] = useState<ConfigField>(fields[0] ?? 'context_tokens');
  const formatValue = (value: unknown) => Array.isArray(value) && !value.length ? '[]' : String(value ?? '');
  const [raw, setRaw] = useState(formatValue(configuration?.[fields[0]]));
  const [error, setError] = useState<unknown>(null);
  const [pending, setPending] = useState(false);
  const [result, setResult] = useState<CanonicalVerifyResponse | null>(null);
  const [requestId, setRequestId] = useState<string | null>(null);
  const requestRef = useRef<string | null>(null);
  const busy = useRef(false);
  const titles = { create: '注册模型', edit: '编辑模型', add: '添加能力', verify: `验证 ${canonicalCapabilityLabels[capability]}` };
  const configurableEmbedding = action.kind === 'create' && type === 'embedding'
    && ['dashscope', 'cloud', 'siliconflow'].includes(providerId);
  const dimensionRequired = action.kind === 'create' && type === 'embedding'
    && ['cloud', 'siliconflow'].includes(providerId);
  const dimensionValid = (!dimensionRequired && !dimension.trim()) || (/^[1-9][0-9]*$/.test(dimension.trim()) && Number(dimension) <= 65536);
  const canSubmit = action.kind === 'create'
    ? Boolean(provider && name.trim() && apiName.trim() && dimensionValid)
    : Boolean(model?.id && model.row_version != null);
  const submit = async () => {
    if (busy.current || !canSubmit || (result && !['verifying', 'uncertain'].includes(result.attempt.status))) return;
    busy.current = true;
    setPending(true);
    if (action.kind === 'verify') onVerifyPending?.(true);
    setError(null);
    let sent = false;
    try {
      if (action.kind === 'create' && provider) {
        const payload = draftInput(provider, type, name, apiName, features);
        if (payload.model_type === 'embedding' && configurableEmbedding) {
          if (dimension.trim() && (!/^[1-9][0-9]*$/.test(dimension.trim()) || Number(dimension) > 65536)) {
            throw new Error('请输入有效的向量维度');
          }
          if (dimension.trim()) payload.dimension = Number(dimension);
          payload.model_metadata = { ...(payload.model_metadata ?? {}), embedding_metric: metric };
        }
        sent = true;
        await canonicalModelsApi.create(payload);
      } else if (model?.id && model.row_version != null) {
        const row_version = model.row_version;
        if (action.kind === 'verify') {
          if (!verifyCapabilities(model).includes(capability)) throw new Error('当前能力不可验证。');
          const id = requestRef.current ?? createRequestId();
          requestRef.current = id;
          setRequestId(id);
          sent = true;
          const response = await canonicalModelsApi.verify(model.id, { capability, request_id: id });
          setResult(response);
        } else {
          let payload: CanonicalModelEditInput;
          if (action.kind === 'edit' && editScope === 'name') {
            if (!name.trim() || name.trim().length > 200) throw new Error('请输入有效名称。');
            payload = { row_version, display_name: name.trim() };
          } else if (action.kind === 'add') {
            if (!feature || !model.addable_features.includes(feature)) throw new Error('请选择可添加的能力。');
            payload = { row_version, add_feature: feature };
          } else {
            if (!fields.includes(field)) throw new Error('请选择可编辑的配置。');
            const patch = configPatch(field, raw);
            payload = vision ? { row_version, vision_metadata: patch } : { row_version, model_metadata: patch };
          }
          sent = true;
          await canonicalModelsApi.edit(model.id, payload);
        }
      }
      if (sent) await client.invalidateQueries({ queryKey: scope.models });
      if (action.kind !== 'verify') onClose();
    } catch (err) {
      setError(err);
      if (err instanceof ApiError && [401, 403].includes(err.status)) {
        client.removeQueries({ queryKey: scope.canonicalModels });
        void client.invalidateQueries({ queryKey: scope.adminSession });
        onClose();
      } else if (sent) await client.invalidateQueries({ queryKey: scope.models });
    } finally { busy.current = false; setPending(false); if (action.kind === 'verify') onVerifyPending?.(false); }
  };
  const close = () => {
    if (busy.current) return;
    if (requestRef.current && (!result || ['verifying', 'uncertain'].includes(result.attempt.status)) && !window.confirm('验证结果可能尚未确定。关闭后本次 Request ID 不再保留，重新验证可能收费。确定关闭？')) return;
    onClose();
  };
  return <Dialog open onClose={close} fullWidth maxWidth="sm">
    <DialogTitle>{titles[action.kind]}{model ? ` · ${model.display_name}` : ''}</DialogTitle>
    <Stack component="form" onSubmit={(event) => { event.preventDefault(); void submit(); }}>
      <DialogContent><Stack gap={1.5}>
        {action.kind === 'create' && <>
          <Alert severity="info">仅注册草稿，不会自动验证或调用模型。</Alert>
          <Stack direction="row" alignItems="center" gap={1}>
            <TextField select fullWidth label="服务商及服务实例" value={providerId} disabled={pending} onChange={event => {
              const next = eligible.find(item => item.id === event.target.value);
              setDimension(''); setApiName(''); setName(''); setProviderId(event.target.value);
              setType(supportedModelTypes(next)[0] ?? 'chat'); setFeatures([]); setMetric('cosine');
            }}>{eligible.map(item => <MenuItem key={item.id} value={item.id}>{item.display_name}</MenuItem>)}</TextField>
            <Button type="button" variant="outlined" sx={{ flexShrink: 0 }} disabled={!provider || pending || catalog.isFetching}
              onClick={() => void catalog.refetch()}>{catalog.isFetching ? '获取中…' : '获取目录'}</Button>
          </Stack>
          {catalog.isError && <Alert severity="warning">获取目录失败，请检查服务商配置或手动输入模型 ID。</Alert>}
          {catalog.isSuccess && !catalog.data.length && <Alert severity="info">服务商未返回模型，请手动输入模型 ID。</Alert>}
          <TextField select label="模型类型" value={type} disabled={pending} onChange={(event) => { setDimension(''); setType(event.target.value as CanonicalModelType); setFeatures([]); }}>{supportedModelTypes(provider).map((entry) => <MenuItem key={entry} value={entry}>{entry === 'chat' ? '生成模型' : canonicalCapabilityLabels[entry]}</MenuItem>)}</TextField>
          <Autocomplete key={providerId} freeSolo forcePopupIcon={catalog.isSuccess && catalog.data.length > 0}
            options={catalog.isSuccess ? catalog.data : []} disabled={pending} inputValue={apiName}
            onInputChange={(_, value, reason) => {
              if (reason === 'selectOption' && (!name.trim() || name === apiName)) setName(value);
              setDimension(''); setApiName(value);
            }}
            renderInput={params => <TextField {...params} label="API Model ID" required
              helperText={catalog.isSuccess && catalog.data.length ? `目录共 ${catalog.data.length} 个模型，可搜索选择或手动输入。目录记录不代表能力验证通过。` : '可手动输入，或点击“获取目录”后从服务商返回的模型中选择。'} />} />
          <TextField label="显示名称" value={name} disabled={pending} onChange={event => setName(event.target.value)} required />
          {configurableEmbedding && (
            <TextField label="向量维度 (dimensions)" value={dimension} disabled={pending}
              onChange={(event) => setDimension(event.target.value)}
              required={dimensionRequired} helperText={dimensionRequired ? '请填写实际向量维度，注册后不可原地更改' : '留空使用模型默认值，注册后不可原地更改'} />
          )}
          {configurableEmbedding && (
            <TextField select label="距离度量" value={metric} disabled={pending}
              onChange={(event) => setMetric(event.target.value as 'cosine' | 'l2' | 'ip')}>
              <MenuItem value="cosine">cosine</MenuItem>
              <MenuItem value="l2">l2</MenuItem>
              <MenuItem value="ip">ip</MenuItem>
            </TextField>
          )}
          {type === 'chat' && <Stack><Typography variant="caption" color="text.secondary">声明附加能力，注册后可逐项验证</Typography><Stack direction="row" flexWrap="wrap">{draftFeatures(provider).map((entry) => <FormControlLabel key={entry} label={capabilityNames[entry]} control={<Checkbox checked={features.includes(entry)} disabled={pending} onChange={(_, checked) => setFeatures((previous) => checked ? [...previous, entry] : previous.filter((item) => item !== entry))} />} />)}</Stack></Stack>}
        </>}
        {action.kind === 'edit' && model && <>
          <TextField label="API Model ID" value={model.api_model_name} slotProps={{ input: { readOnly: true } }} />
          <TextField select label="编辑内容" value={editScope} disabled={pending} onChange={(event) => {
            const next = event.target.value as typeof editScope;
            const nextFields = configFields(model, next === 'visionConfig');
            const nextField = nextFields[0] ?? 'context_tokens';
            const nextConfig = next === 'visionConfig' && model.model_type === 'chat' ? model.features.vision.configuration : model.configuration;
            setEditScope(next); setField(nextField); setRaw(formatValue(nextConfig?.[nextField]));
          }}>
            <MenuItem value="name">显示名称</MenuItem><MenuItem value="config">模型配置</MenuItem>
            {configFields(model, true).length > 0 && <MenuItem value="visionConfig">Vision 配置</MenuItem>}
          </TextField>
        </>}
        {action.kind === 'edit' && editScope === 'name' && <TextField label="显示名称" value={name} disabled={pending} onChange={(event) => setName(event.target.value)} required />}
        {(action.kind === 'edit' && editScope !== 'name') && <>
          <Alert severity="info">每次修改一个配置字段。清空输入将提交 null；修改可能导致相关验证失效。</Alert>
          <TextField select label="配置字段" value={field} disabled={pending} onChange={(event) => { const next = event.target.value as ConfigField; setField(next); setRaw(formatValue(configuration?.[next])); }}>{fields.map((entry) => <MenuItem key={entry} value={entry}>{fieldLabels[entry]}</MenuItem>)}</TextField>
          <TextField label="配置值" value={raw} disabled={pending} onChange={(event) => setRaw(event.target.value)} helperText="列表使用英文逗号分隔，[] 表示空列表。" />
        </>}
        {action.kind === 'add' && <><Alert severity="info">添加或恢复能力声明不会自动发起验证。</Alert><TextField select label="扩展能力" value={feature} disabled={pending} onChange={(event) => setFeature(event.target.value as CanonicalChatFeature)}>{model?.addable_features.map((entry) => <MenuItem key={entry} value={entry}>{capabilityNames[entry]}</MenuItem>)}</TextField></>}
        {action.kind === 'verify' && model && <>
          <Alert severity="warning">首次确认将发出 {probeRequestCount(capability)} 次模型探针请求（失败可能提前结束），云端可能收费。各能力独立验证，不代表组合能力已通过。</Alert>
          {pending && <Stack direction="row" gap={1} alignItems="center"><CircularProgress size={16} /><Typography variant="body2">正在验证 {canonicalCapabilityLabels[capability]}…</Typography></Stack>}
          {result && <Alert severity={result.attempt.status === 'verified' ? 'success' : 'warning'}>{evidencePresentation({ status: result.attempt.status, source_registry_id: result.source_registry_id }).label}{result.attempt.error ? `：${result.attempt.error}` : ''}</Alert>}
          {result?.attempt.error && <Button size="small" onClick={() => void navigator.clipboard?.writeText(result.attempt.error ?? '').catch(() => setError(new Error('复制失败，请手动复制。')))}>复制错误信息</Button>}
          {requestId && (!result || ['verifying', 'uncertain'].includes(result.attempt.status)) && <Alert severity="info">可显式重放同一验证请求，不会自动创建新验证。</Alert>}
        </>}
        {error != null && <ErrorState error={error} />}
      </Stack></DialogContent>
      <DialogActions><Button onClick={close} disabled={pending}>{requestId ? '关闭' : '取消'}</Button><Button type="submit" variant="contained" disabled={pending || !canSubmit || Boolean(result && !['verifying', 'uncertain'].includes(result.attempt.status))}>{pending ? action.kind === 'verify' ? '正在验证…' : '处理中…' : action.kind === 'verify' ? requestId ? '重放原请求' : '确认验证' : '保存'}</Button></DialogActions>
    </Stack>
  </Dialog>;
}
