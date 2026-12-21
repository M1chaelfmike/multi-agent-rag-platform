import { useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Link, useParams, useSearchParams } from 'react-router-dom';
import {
  Alert, Button, Checkbox, Chip, Drawer, FormControlLabel, MenuItem, Stack, TextField, Typography,
} from '@mui/material';
import { api, pathWith } from '../../api/client';
import type { ModelFeature, RegisteredModel } from '../../api/types';
import { ActionIconButton, DataTable, ErrorState, PageHeader, Panel, QueryStatus } from '../../components/ui';
import { useAdminSession, useModels, useProviders } from '../../hooks/useQueries';
import { ModelAdminBar } from '../models/ModelAdminBar';
import { capabilityLabels, featureLabels } from '../models/Models';

type Effort = 'low' | 'high' | 'max';
type Options = {
  temperature?: number; max_tokens?: number; timeout_seconds?: number; thinking?: 'enabled' | 'disabled';
  reasoning_effort?: Effort; streaming: boolean; response_format: { type: 'text' | 'json_object' | 'json_schema'; schema?: object };
};
type ProfileInput = {
  graph_key: string; graph_version: string; profile_key: string; node_key: string; binding_key: string;
  profile_name: string; capability: 'chat' | 'vlm_caption';
  model_id?: string; default_provider_id?: string; required_features: ModelFeature[]; generation_options: Options;
  lifecycle: 'draft' | 'active' | 'disabled'; row_version?: number;
};
type Readiness = { ready: boolean; reason?: string | null; provider_id?: string; model_id?: string };
type Profile = ProfileInput & { id: string; config_version: number; readiness: Readiness; executable: boolean };
type Slot = { binding_key: string; capability: ProfileInput['capability']; required_features: ModelFeature[] };
type Workflow = { graph_key: string; graph_version: string; title: string; description: string;
  kind: 'registered' | 'test' | 'legacy'; nodes: { node_key: string; description: string; model_slots: Slot[] }[] };
const features = Object.keys(featureLabels) as ModelFeature[];
const endpoint = '/agent/model-profiles';

export function NodeModelProfiles() {
  const admin = useAdminSession();
  const active = Boolean(admin.data?.authenticated);
  const { graphKey, graphVersion } = useParams();
  const manifests = useQuery({ queryKey: ['agent', 'workflows', admin.data?.actor], enabled: active,
    queryFn: ({ signal }) => api<{ workflows: Workflow[] }>('/agent/workflows', { signal }) });
  const workflows = manifests.data?.workflows ?? [];
  const selected = workflows.find((item) => item.graph_key === graphKey && item.graph_version === graphVersion);
  return <Stack gap={2}>
    <PageHeader title={selected?.title ?? '工作流模型配置'} actions={<ModelAdminBar session={admin.data} />} />
    {!active ? <Alert severity="info">请解锁管理操作以查看 Workflow 配置。</Alert> : <>
      <QueryStatus query={manifests} />
      {selected ? <WorkflowDetail key={JSON.stringify([graphKey, graphVersion])} workflow={selected} actor={admin.data?.actor} />
        : graphKey && manifests.isSuccess ? <Alert severity="warning">该 Workflow 版本未注册。<Button component={Link} to="/agent/workflows">返回工作流模型配置</Button></Alert>
        : !graphKey && manifests.isSuccess && <DataTable headers={['Workflow', '版本', '类别', '描述']} rows={workflows.map((item) => ({
          id: JSON.stringify([item.graph_key, item.graph_version]), cells: [
            <Link to={`/agent/workflows/${encodeURIComponent(item.graph_key)}/${encodeURIComponent(item.graph_version)}`}>{item.title}</Link>,
            item.graph_version, item.kind === 'test' ? '测试清单' : item.kind === 'legacy' ? '历史配置' : '代码注册', item.description,
          ],
        }))} empty="暂无已注册的 Workflow。清单由 Workflow 的 Python 代码注册。" />}
    </>}
  </Stack>;
}

function WorkflowDetail({ workflow, actor }: { workflow: Workflow; actor?: string | null }) {
  const models = useModels(true);
  const [params, setParams] = useSearchParams();
  const profileKey = workflow.kind === 'legacy' ? 'default' : (params.get('profile') ?? 'default');
  const [schemeEdit, setSchemeEdit] = useState({ key: profileKey, value: profileKey });
  const scheme = schemeEdit.key === profileKey ? schemeEdit.value : profileKey;
  const [editing, setEditing] = useState<{ initial?: Profile; draft: ProfileInput; required: ModelFeature[] }>();
  const profiles = useQuery({ queryKey: ['agent', 'model-profiles', actor, workflow.graph_key, workflow.graph_version, profileKey],
    queryFn: ({ signal }) => api<{ profiles: Profile[] }>(pathWith(endpoint, {
      graph_key: workflow.graph_key, graph_version: workflow.graph_version, profile_key: profileKey,
    }), { signal }) });
  const rows = profiles.data?.profiles ?? [];
  const catalog = models.data?.models ?? [];
  const modelById = (id?: string) => catalog.find((model) => model.id === id);
  return <Stack gap={2}>
      <Stack direction="row" gap={1} alignItems="center"><Button component={Link} to="/agent/workflows">全部工作流模型配置</Button>
        <Chip label={workflow.graph_version} size="small" />
        {workflow.kind !== 'registered' && <Chip label={workflow.kind === 'test' ? '测试清单' : '历史配置'} size="small" />}
      </Stack>
      {workflow.description && <Typography>{workflow.description}</Typography>}
      <QueryStatus query={profiles} />
      <Panel title="Model Configuration">
        <Stack className="panel-body" direction="row" gap={1} component="form" onSubmit={(event) => {
          event.preventDefault(); setEditing(undefined); setParams({ profile: scheme });
        }}>
          <TextField label="Profile Key" size="small" value={scheme} disabled={workflow.kind === 'legacy'}
            onChange={(event) => setSchemeEdit({ key: profileKey, value: event.target.value })} />
          <Button type="submit" disabled={workflow.kind === 'legacy' || !/^[a-zA-Z0-9_.:-]{1,100}$/.test(scheme)}>打开方案</Button>
          <Chip label={profileKey} size="small" />
        </Stack>
        <DataTable headers={['Node Key', 'Binding', '模型 / Provider', 'Required Features', 'Thinking / Effort', '状态', '']}
          rows={workflow.nodes.flatMap((node) => {
            const description = <Stack><Typography variant="body2">{node.node_key}</Typography>
              <Typography variant="caption">{node.description}</Typography></Stack>;
            if (!node.model_slots.length) return [{ id: node.node_key, cells: [description, '无需模型', '—', '—', '—', '—', null] }];
            return node.model_slots.map((slot) => {
              const profile = rows.find((row) => row.node_key === node.node_key && row.binding_key === slot.binding_key);
              const model = modelById(profile?.model_id || profile?.readiness.model_id);
              const required = [...new Set([...slot.required_features, ...(profile?.required_features ?? [])])];
              return { id: JSON.stringify([node.node_key, slot.binding_key]), cells: [
                description, `${slot.binding_key} · ${capabilityLabels[slot.capability]}`,
                model ? `${model.display_name ?? model.model} / ${model.provider}` : profile?.default_provider_id ?? '—',
                required.map((name) => featureLabels[name]).join('、') || '—',
                profile ? `${profile.generation_options.thinking ?? 'Provider default'} / ${profile.generation_options.reasoning_effort ?? '—'}` : '—',
                <Stack alignItems="flex-start"><Chip size="small" color={profile?.executable ? 'success' : 'default'}
                  label={profile?.executable ? '配置就绪' : profile?.lifecycle ?? '未配置'} />
                  <Typography variant="caption">{profile?.readiness.reason}</Typography></Stack>,
                <ActionIconButton
                  icon="edit"
                  label={profile ? '编辑节点配置' : '配置节点'}
                  disabled={!profiles.isSuccess}
                  onClick={() => setEditing({
                    initial: profile, required: slot.required_features, draft: {
                      graph_key: workflow.graph_key, graph_version: workflow.graph_version, profile_key: profileKey,
                      node_key: node.node_key, binding_key: slot.binding_key, profile_name: node.node_key,
                      capability: slot.capability, required_features: required,
                      generation_options: { streaming: false, response_format: { type: 'text' } }, lifecycle: 'draft',
                    },
                  })}
                />,
              ] };
            });
          })} empty="该清单尚未声明节点。" />
      </Panel>
      {editing?.draft.profile_key === profileKey && <ProfileEditor key={JSON.stringify([profileKey, editing.draft.node_key, editing.draft.binding_key])}
        initial={editing.initial} defaults={editing.draft} required={editing.required}
        models={catalog} onClose={() => setEditing(undefined)} />}
  </Stack>;
}

function ProfileEditor({ initial, defaults, required, models, onClose }: {
  initial?: Profile; defaults: ProfileInput; required: ModelFeature[]; models: RegisteredModel[]; onClose: () => void;
}) {
  const client = useQueryClient();
  const providers = useProviders();
  const [draft, setDraft] = useState<ProfileInput>(() => initial ? {
    ...defaults, profile_name: initial.profile_name, model_id: initial.model_id,
    default_provider_id: initial.default_provider_id,
    generation_options: initial.generation_options, lifecycle: initial.lifecycle, row_version: initial.row_version,
  } : defaults);
  const [method, setMethod] = useState(initial?.default_provider_id ? 'default' : 'explicit');
  const [schemaText, setSchemaText] = useState(() => JSON.stringify(initial?.generation_options.response_format.schema ?? {}, null, 2));
  const options = draft.generation_options;
  const selected = models.find((model) => model.id === draft.model_id || (!draft.model_id &&
    model.provider === draft.default_provider_id && model.purpose === draft.capability && model.is_default));
  const reasoningAllowed = selected?.model_metadata?.features?.reasoning !== 'unsupported' && Boolean(selected);
  const efforts = selected?.model_metadata?.reasoning_efforts ?? [];
  let schema: object | undefined;
  if (options.response_format.type === 'json_schema') {
    try {
      const value: unknown = JSON.parse(schemaText);
      if (value && typeof value === 'object' && !Array.isArray(value)) schema = value;
    } catch { /* input may be incomplete */ }
  }
  const validation = useMutation({ mutationFn: (body: ProfileInput) => api<Readiness>(endpoint + '/validate', { method: 'POST', body }) });
  const save = useMutation({ mutationFn: (body: ProfileInput) => api<Profile>(initial ? `${endpoint}/${initial.id}` : endpoint,
    { method: initial ? 'PUT' : 'POST', body }), onSuccess: () => {
    void client.invalidateQueries({ queryKey: ['agent', 'model-profiles'] });
    onClose();
  } });
  const update = (changes: Partial<ProfileInput>) => { setDraft({ ...draft, ...changes }); validation.reset(); };
  const editOptions = (changes: Partial<Options>) => update({ generation_options: { ...options, ...changes } });
  const body = (lifecycle: ProfileInput['lifecycle']) => ({
    ...draft, lifecycle, generation_options: { ...options, response_format: { type: options.response_format.type, ...(schema ? { schema } : {}) } },
  });
  const valid = Boolean(draft.graph_key.trim() && draft.node_key.trim() && draft.profile_name.trim()) &&
    (options.response_format.type !== 'json_schema' || Boolean(schema));
  const busy = validation.isPending || save.isPending;
  const numberFields = [
    ['temperature', 'Temperature', '0.1'], ['max_tokens', 'Max Tokens', '1'], ['timeout_seconds', 'Timeout (s)', '0.1'],
  ] as const;
  return <Drawer anchor="right" open onClose={busy ? undefined : onClose}>
    <Stack sx={{ width: 'min(520px, 100vw)', p: 2.5 }} gap={1.6}>
      <Stack direction="row" alignItems="center" justifyContent="space-between" gap={1}>
        <Typography variant="h6">{initial ? '编辑节点配置' : '新增节点配置'}</Typography>
        <ActionIconButton icon="close" label="关闭节点配置" disabled={busy} onClick={onClose} />
      </Stack>
      {initial && <Typography variant="body2" color="text.secondary">行版本 {initial.row_version} · 配置版本 {initial.config_version}</Typography>}
      <Typography variant="body2">{draft.graph_key} / {draft.graph_version} / {draft.profile_key}</Typography>
      <Typography variant="body2">{draft.node_key} / {draft.binding_key} · {capabilityLabels[draft.capability]}</Typography>
      <TextField label="Profile Name" value={draft.profile_name} onChange={(event) => update({ profile_name: event.target.value })} />
      <TextField select label="绑定方式" value={method} onChange={(event) => {
        setMethod(event.target.value); update({ model_id: undefined, default_provider_id: undefined });
      }}>
        <MenuItem value="explicit">指定 Registry 模型</MenuItem><MenuItem value="default">运行开始时解析 Provider 默认值</MenuItem>
      </TextField>
      {method === 'explicit' ? <TextField select label="模型" value={draft.model_id ?? ''}
        onChange={(event) => update({ model_id: event.target.value || undefined })}>
        <MenuItem value="">未配置</MenuItem>
        {models.filter((model) => model.id && (model.id === draft.model_id ||
          (model.purpose === draft.capability && model.visible !== false))).map((model) =>
          <MenuItem key={model.id} value={model.id}>{model.display_name ?? model.model} / {model.provider}
            {model.visible === false ? ' · Hidden' : ''}{model.selectable ? '' : ` · ${model.verification_status ?? '不可用'}`}</MenuItem>)}
      </TextField> : <TextField select label="默认 Provider" value={draft.default_provider_id ?? ''}
        onChange={(event) => update({ default_provider_id: event.target.value || undefined })}>
        <MenuItem value="">未配置</MenuItem>{providers.data?.providers.filter((provider) => provider.capabilities.includes(draft.capability))
          .map((provider) => <MenuItem key={provider.id} value={provider.id}>{provider.display_name}</MenuItem>)}
      </TextField>}
      <Typography variant="body2" fontWeight={650}>Required Features</Typography>
      <Stack direction="row" flexWrap="wrap">
        {features.map((name) => <FormControlLabel key={name} label={`${featureLabels[name]} · ${selected?.model_metadata?.features?.[name] ?? 'unknown'}`}
          control={<Checkbox disabled={required.includes(name)} checked={draft.required_features.includes(name)} onChange={(_, checked) => update({
            required_features: checked ? [...draft.required_features, name] : draft.required_features.filter((item) => item !== name),
          })} />} />)}
      </Stack>
      {(reasoningAllowed || options.thinking) && <TextField select label="Thinking Mode" value={options.thinking ?? ''}
        onChange={(event) => editOptions({ thinking: (event.target.value || undefined) as Options['thinking'], reasoning_effort: undefined })}>
        <MenuItem value="">Provider default</MenuItem><MenuItem value="disabled">Off</MenuItem><MenuItem value="enabled">On</MenuItem>
      </TextField>}
      {reasoningAllowed && options.thinking !== 'disabled' && efforts.length > 0 && <TextField select label="Reasoning Effort"
        value={options.reasoning_effort ?? ''} onChange={(event) => editOptions({ reasoning_effort: (event.target.value || undefined) as Effort | undefined })}>
        <MenuItem value="">Provider default</MenuItem>{efforts.map((effort) => <MenuItem key={effort} value={effort}>{effort}</MenuItem>)}
      </TextField>}
      <Stack direction="row" gap={1} flexWrap="wrap">
        {numberFields.map(([key, label, step]) => <TextField key={key} label={label} size="small" type="number"
          value={options[key] ?? ''} slotProps={{ htmlInput: { step } }} sx={{ width: 140 }}
          onChange={(event) => editOptions({ [key]: event.target.value === '' ? undefined : Number(event.target.value) })} />)}
      </Stack>
      <TextField select label="Response Format" value={options.response_format.type} onChange={(event) => editOptions({
        response_format: { type: event.target.value as Options['response_format']['type'] },
      })}>
        <MenuItem value="text">Text</MenuItem><MenuItem value="json_object">JSON Object</MenuItem>
        <MenuItem value="json_schema">JSON Schema（本地校验）</MenuItem>
      </TextField>
      {options.response_format.type === 'json_schema' && <TextField label="JSON Schema" multiline minRows={3} value={schemaText}
        error={!schema} onChange={(event) => { setSchemaText(event.target.value); validation.reset(); }} />}
      <FormControlLabel label="Streaming" control={<Checkbox checked={options.streaming}
        onChange={(_, streaming) => editOptions({ streaming })} />} />
      {validation.data && <Alert severity={validation.data.ready ? 'success' : 'warning'}>
        {validation.data.ready ? '配置校验通过' : validation.data.reason}
      </Alert>}
      {validation.isError && <ErrorState error={validation.error} />}{save.isError && <ErrorState error={save.error} />}
      <Stack direction="row" gap={1} flexWrap="wrap">
        <Button disabled={!valid || busy} onClick={() => save.mutate(body('draft'))}>保存草稿</Button>
        <Button variant="outlined" disabled={!valid || busy} onClick={() => validation.mutate(body(draft.lifecycle))}>校验配置</Button>
        <Button variant="contained" disabled={!valid || busy} onClick={() => save.mutate(body('active'))}>保存并启用</Button>
        {initial?.lifecycle === 'active' && <Button color="warning" disabled={busy} onClick={() => save.mutate(body('disabled'))}>停用</Button>}
      </Stack>
    </Stack>
  </Drawer>;
}
