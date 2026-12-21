import { ServiceSummary, configState, InfoGrid } from './ServiceSummary';
import { useState } from 'react';
import { useQueryClient } from '@tanstack/react-query';
import { Alert, Box, Button, Chip, FormControlLabel, MenuItem, Stack, Switch, TextField, Typography } from '@mui/material';
import { api, ApiError } from '../../api/client';
import { ConfirmDialog } from '../../components/ui';
import { DynamicHistory } from './DynamicHistory';
import { Link } from 'react-router-dom';
import { actionRow, fieldGrid, LastCheck, sameFields, useFresh, type Check } from './ConfigurationFeedback';

export type Infrastructure = 'minio' | 'milvus' | 'mineru';
type Value = string | number | boolean | null;
type Fields = Record<string, Value>;
type Action = 'KEEP' | 'REPLACE' | 'CLEAR';
export type Saved = { revision: number; schema_version: number; settings?: Fields; credentials: Record<string, 'configured' | 'unset'> };
type Probe = { proof?: string; revision?: number; missing?: string[]; model_count?: number };
type Impact = { required: boolean; blocked?: boolean; counts?: Record<string, number>; impact_digest?: string; model_reverification_required?: boolean };


const specs = {
  minio: { label: 'MinIO', fields: { originals_bucket: '原始文档存储桶', artifacts_bucket: '处理产物存储桶', assets_bucket: '图片资源存储桶' },
    numeric: { timeout_seconds: ['请求超时（秒）', 15] }, credentials: { access_key: 'Access Key', secret_key: 'Secret Key' } },
  milvus: { label: 'Milvus', fields: { database: '业务数据库' }, numeric: { timeout_seconds: ['请求超时（秒）', 15] }, credentials: { token: 'Token' } },
  mineru: { label: 'MinerU', fields: {}, numeric: { timeout_seconds: ['请求超时（秒）', 90], poll_interval_seconds: ['轮询间隔（秒）', 3],
    task_timeout_seconds: ['任务超时（秒）', 900] }, credentials: {} },
} as const;


const providerSpec = { fields: {}, numeric: { timeout_seconds: ['请求超时（秒）', 90] }, credentials: { api_key: 'API Key' } } as const;
const errors: Record<string, string> = {
  CONFIGURATION_REVISION_CONFLICT: '此配置已由其他管理员更新，请刷新后重试。',
  CONFIGURATION_CREDENTIAL_SCOPE_CHANGED: '目标地址已变更，请提供适用于新地址的凭据或清除旧凭据。',
  CONFIGURATION_CREDENTIAL_UNSET: '请填写所需凭据。',
  CONFIGURATION_INVALID: '请核对地址、资源名称与超时参数。',
  INFRASTRUCTURE_MINERU_VLM_UNAVAILABLE: 'VLM 服务未返回可用的模型列表。',
  INFRASTRUCTURE_TARGET_DENIED: '此服务地址及端口未获得部署授权。',
  INFRASTRUCTURE_ADDRESS_DENIED: '解析出的地址不在受信任的部署网络内。',
  INFRASTRUCTURE_BUCKET_NOT_OWNED: '请选择此部署获准使用的三个业务桶。',
  INFRASTRUCTURE_DATABASE_NOT_OWNED: '请选择此部署获准使用的 Milvus 业务数据库。',
  INFRASTRUCTURE_CONNECTION_FAILED: '服务不可用，请检查服务和网络。',
  INFRASTRUCTURE_TARGET_UNREACHABLE: '无法解析或连接目标服务。',
  INFRASTRUCTURE_TLS_FAILED: 'TLS 校验失败，请检查目标证书和信任链。',
  INFRASTRUCTURE_AUTH_OR_PERMISSION_FAILED: '认证失败或缺少所需权限。',
  INFRASTRUCTURE_RETEST_REQUIRED: '连接测试已失效，请重新测试当前草稿。',
  INFRASTRUCTURE_PROVISION_BUSY: '正在初始化专属资源，请稍后重新测试。',
  INFRASTRUCTURE_RESOURCE_MISSING: '资源已变化，请重新测试并核对资源。',
  INFRASTRUCTURE_STORAGE_BUSY: '正在有业务操作使用存储，请稍后重试切换。',
  INFRASTRUCTURE_STORAGE_IN_USE: '目标存储已有业务数据或待处理任务，无法直接切换。',
  CONFIGURATION_INPUT_INVALID: '请检查地址及超时参数。',
  PROVIDER_CREDENTIAL_INVALID: '请检查当前服务商 的 API Key。',
  PROVIDER_ENDPOINT_INVALID: '请填写有效的 Base URL。',
  PROVIDER_TARGET_DENIED: '部署未授权此 Endpoint。',
  PROVIDER_DNS_FAILED: 'DNS 解析失败。',
  PROVIDER_DNS_NOT_AUTHORIZED: 'DNS 返回了禁止连接的地址。请检查网络和 Fake-IP 配置。',
  PROVIDER_NETWORK_UNREACHABLE: '目标服务无法连接。',
  PROVIDER_TLS_FAILED: 'TLS 校验失败，请检查证书和主机名。',
  PROVIDER_AUTH_FAILED: 'API Key 认证失败。',
  PROVIDER_PERMISSION_DENIED: 'API Key 没有模型列表读取权限。',
  PROVIDER_TIMEOUT: '连接超时。',
  PROVIDER_RATE_LIMITED: '上游限流，请稍后再试。',
  PROVIDER_MODELS_ROUTE_MISSING: 'Endpoint 的模型列表接口不存在。',
  PROVIDER_REDIRECT_DENIED: '目标返回重定向，连接已拒绝。',
  PROVIDER_UPSTREAM_FAILED: '上游服务返回异常。',
  PROVIDER_MODELS_RESPONSE_INVALID: '上游模型列表格式无效。',
  PROVIDER_CHANGE_BUSY: '有进行中的业务操作，请稍后重新检查。',
  PROVIDER_ENDPOINT_IN_USE: '仍有关联索引或任务，无法直接更换 Endpoint。',
  PROVIDER_IMPACT_CONFIRMATION_REQUIRED: '影响范围已变化，请重新检查并确认。',
};

const impactLabels: Record<string, string> = {
  models: '模型', bound_knowledge_bases: '知识库绑定', active_vector_indexes: '向量索引',
  active_processing_runs: '处理任务', active_index_jobs: '索引任务', active_rebuild_jobs: '重建任务',
  pending_auto_index_requests: '自动索引请求', global_default_slots: '全局默认绑定', workflow_bindings: '工作流绑定',
};


function readable(failure: unknown) {
  if (failure instanceof ApiError) {
    const detail = failure.detail;
    const code = typeof detail === 'string' ? detail : detail && typeof detail === 'object' && 'code' in detail ? String(detail.code) : '';
    const counts = detail && typeof detail === 'object' && 'affected' in detail && detail.affected && typeof detail.affected === 'object'
      ? Object.entries(detail.affected).filter(([, value]) => Number(value) > 0).map(([key, value]) => `${key} ${value}`).join('，') : '';
    return `${errors[code] ?? '请求未完成，请核对配置及管理会话（HTTP ' + failure.status + '）。'}${counts ? ` ${counts}` : ''}`;
  }
  return '服务请求失败，请检查网络并重试。';
}


type Props = {
  providerId?: string; modelCount?: number;
  name: Infrastructure | 'provider'; title: string; path: string; id: string; saved: Saved;
  reload: () => Promise<void>; readOnly?: boolean;
};

export function DynamicService(props: Props) {
  const [success, setSuccess] = useState<number>();
  return <Editor {...props} success={success === props.saved.revision} onSaved={setSuccess} />;
}

function Editor({ providerId, modelCount, name, title, path, id, saved, reload, readOnly = false, success, onSaved }: Props & {
  success: boolean; onSaved: (revision?: number) => void;
}) {
  const [editing, setEditing] = useState(false);
  const provider = name === 'provider';
  const spec = provider ? providerSpec : specs[name];
  const client = useQueryClient();
  const initial: Fields = { endpoint: '', enabled: false,
    ...Object.fromEntries(Object.keys(spec.fields).map(key => [key, ''])),
    ...Object.fromEntries(Object.entries(spec.numeric).map(([key, [, value]]) => [key, value])),
    ...(name === 'mineru' ? { backend: 'pipeline', vlm_server_url: '' } : {}), ...saved.settings };
  const [edit, setEdit] = useState<{ revision: number; settings: Fields }>();
  const settings = edit?.settings ?? initial;
  const [credentials, setCredentials] = useState<Record<string, { action: Action; value: string }>>({});
  const [source, setSource] = useState<number>();
  const [impact, setImpact] = useState<Impact>();
  const [busy, setBusy] = useState<'test' | 'current' | 'save' | 'initialize' | 'reload'>();
  const [confirm, setConfirm] = useState(false);
  const [error, setError] = useState('');
  const [conflict, setConflict] = useState(false);
  const [created, setCreated] = useState(false);
  const [tested, setTested] = useState<Check & Probe>();
  const [current, setCurrent] = useState<Check>();
  const revision = edit?.revision ?? saved.revision;
  const outdated = conflict || revision !== saved.revision;
  const dirty = !!source || !sameFields(settings, initial) || Object.values(credentials).some(c => c.action !== 'KEEP');
  const vlm = name === 'mineru' && settings.backend === 'vlm-http-client';
  const invalid = !String(settings.endpoint ?? '').trim() || (vlm && !String(settings.vlm_server_url ?? '').trim())
    || Object.values(credentials).some(c => c.action === 'REPLACE' && !c.value.trim())
    || (provider && !(Number(settings.timeout_seconds) >= 1 && Number(settings.timeout_seconds) <= 300));
  const fresh = useFresh(tested) && tested?.revision === saved.revision && !outdated;
  const ready = fresh && tested?.proof && !tested.missing?.length;
  const needsTest = !provider && !!settings.enabled && !ready;
  const canCreate = (name === 'minio' || name === 'milvus') && fresh && !!tested?.proof && !!tested.missing?.length;
  const locked = readOnly || !!busy || !!source;
  const affected = Object.entries(impact?.counts ?? {}).filter(([, count]) => count > 0)
    .map(([key, count]) => `${impactLabels[key] ?? key} ${count}`).join('，');

  function reset(values?: Fields, version?: number) {
    setEdit(values ? { settings: values, revision: saved.revision } : undefined);
    setEditing(!!values);
    setSource(version);
    setCredentials({});
    setTested(undefined);
    setError('');
    setImpact(undefined);
    setCreated(false);
    onSaved();
  }

  function change(patch: Fields) {
    setEdit({ revision, settings: { ...settings, ...patch } });
    setTested(old => old && { ...old, stale: true, proof: undefined });
    setImpact(undefined);
    setError('');
    setCreated(false);
    onSaved();
  }

  async function run(action: NonNullable<typeof busy>, digest?: string) {
    if (busy) return;
    setBusy(action);
    setError('');
    setCreated(false);
    onSaved();
    const draft = { expected_revision: revision, settings: Object.fromEntries(Object.entries(settings).map(([key, value]) =>
      [key, key === 'endpoint' || key === 'vlm_server_url' ? String(value ?? '').trim() || null : value === '' ? null : value])),
      credentials: Object.fromEntries(Object.entries(credentials).map(([slot, item]) => [slot,
        item.action === 'REPLACE' ? item : { action: item.action }])) };
    const started = Date.now();
    try {
      if (action === 'reload') {
        await reload();
        reset();
        setConflict(false);
        setCurrent(undefined);
      } else if (action === 'save') {
        if (provider && !digest) {
          const result = await api<Impact>(path + '/impact', { body: draft });
          if (result.required || result.blocked) { setImpact(result); return; }
        }
        const result = await api<Saved>(path + (source ? '/restore' : ''), {
          method: source ? 'POST' : 'PUT', timeout: 60000,
          body: { ...draft, source_revision: source, ...(provider ? { impact_digest: digest } : { proof: tested?.proof }) },
        });
        reset();
        setCurrent(undefined);
        try {
          await reload();
          onSaved(result.revision);
        } catch {
          setConflict(true);
          setError('保存已提交，但读取最新配置失败。');
        }
        if (provider) void client.invalidateQueries({ predicate: entry => entry.queryKey[0] !== 'provider-runtime'
          && entry.queryKey.some(key => typeof key === 'string' && /provider|model|retrieval/.test(key)) });
      } else if (action === 'initialize' && canCreate) {
        await api(path + '/initialize-resources', { body: { ...draft, proof: tested?.proof }, timeout: 100000 });
        setTested(undefined);
        setCreated(true);
      } else if (action === 'test' || action === 'current') {
        const isDraft = action === 'test';
        const result = await api<Probe>(path + (isDraft ? '/test' : '/test-current'),
          { method: 'POST', body: isDraft ? draft : undefined, timeout: 60000 });
        const note = result.missing?.length ? '缺少资源 · ' + result.missing.join('，')
          : provider ? `返回 ${result.model_count} 个模型。模型能力需独立验证。`
          : name === 'mineru' ? ((isDraft ? vlm : saved.settings?.backend === 'vlm-http-client') ? 'VLM 模型列表可读。' : '') + '文档解析能力尚未验证。'
          : '已验证读取权限，未验证写入。';
        const check = { ...result, revision: isDraft ? revision : result.revision ?? -1, at: Date.now(),
          expires: started + 300000, note };
        if (isDraft) setTested(check);
        else {
          setCurrent(check);
          if (result.revision !== saved.revision) setConflict(true);
        }
      }
    } catch (failure) {
      const message = readable(failure);
      if (failure instanceof ApiError && failure.status === 409 && failure.message === 'CONFIGURATION_REVISION_CONFLICT') {
        setConflict(true);
        setTested(undefined);
        setCurrent(undefined);
      } else if (action === 'test' || action === 'current') {
        const check = { revision, at: Date.now(), failed: true, note: message };
        if (action === 'test') setTested(check);
        else setCurrent(check);
      } else {
        if (action === 'save' || action === 'initialize') setTested(undefined);
        setError((action === 'save' ? '保存失败。' : '') + message);
      }
    } finally {
      setBusy(undefined);
    }
  }

  const input = (key: string, label: string, numeric = false) => <TextField key={key} label={label} disabled={locked}
    type={numeric ? 'number' : 'text'} value={settings[key] ?? ''} onChange={event =>
      change({ [key]: numeric ? Number(event.target.value) : event.target.value })} />;

  const viewing = !editing;
  const count = modelCount ?? '—';
  const content = <Stack gap={1.5}>
    {viewing ? <InfoGrid values={{
      '配置版本': saved.revision ? 'r' + saved.revision : '未配置',
      '服务地址': saved.settings?.endpoint,
      ...(provider ? { '已注册模型': count } : {}),
      ...Object.fromEntries(Object.entries(spec.fields).map(([key, label]) => [label, saved.settings?.[key]])),
      ...(name === 'mineru' ? { 解析后端: saved.settings?.backend, ...(vlm ? { 'VLM 服务地址': saved.settings?.vlm_server_url } : {}) } : {}),
      ...Object.fromEntries(Object.entries(spec.numeric).map(([key, [label]]) => [label, saved.settings?.[key]])),
      ...Object.fromEntries(Object.entries(spec.credentials).map(([key, label]) => [label, saved.credentials[key] === 'configured' ? '已配置' : '未配置'])),
    }} /> : <>
      {input('endpoint', provider ? 'Endpoint' : '服务地址')}
      {id === 'provider.dashscope' && <details>
        <summary style={{ cursor: 'pointer' }}>百炼地址与密钥要求</summary>
        <Typography variant="body2" color="text.secondary">
        默认北京共享地址。生产建议填写 https://{'{WorkspaceId}.{region}'}.maas.aliyuncs.com/compatible-mode/v1。
        默认共享地址和 trial 无法启用，文本重排请使用北京业务空间。请使用同地域普通 API Key，不支持 Token Plan 或 Coding Plan。启用需通过 /api/v1/models 测试。
        </Typography></details>}
      <Box sx={fieldGrid}>
        {Object.entries(spec.fields).map(([key, label]) => input(key, label))}
        {name === 'mineru' && <TextField select label="解析后端" value={settings.backend} disabled={locked}
          onChange={event => change({ backend: event.target.value, vlm_server_url: event.target.value === 'pipeline' ? '' : settings.vlm_server_url })}>
          <MenuItem value="pipeline">pipeline</MenuItem>
          <MenuItem value="vlm-http-client">vlm-http-client</MenuItem>
        </TextField>}
        {vlm && <TextField required label="VLM 服务地址" value={settings.vlm_server_url ?? ''} disabled={locked}
          onChange={event => change({ vlm_server_url: event.target.value })} />}
        {Object.entries(spec.numeric).map(([key, [label]]) => input(key, label, true))}
        {Object.entries(spec.credentials).map(([slot, label]) => {
          const credential = credentials[slot] ?? { action: 'KEEP', value: '' };
          function update(action: Action, value = '') {
            setCredentials(old => ({ ...old, [slot]: { action, value } }));
            change({});
          }
          if (readOnly) return <Stack gap={0.5} key={slot}>
            <Typography variant="body2">{label}</Typography>
            <Typography variant="body2" color="text.secondary">
              凭据状态：{saved.credentials[slot] === 'configured' ? '已配置（内容已遮蔽）' : '未配置'}
            </Typography>
          </Stack>;
          return <Stack gap={1} key={slot}>
            <TextField select label={label + ' 操作'} value={credential.action} disabled={!!busy}
              helperText={saved.credentials[slot] === 'configured' ? '凭据已设置' : '凭据未设置'}
              onChange={event => update(event.target.value as Action)}>
              <MenuItem value="KEEP">保留</MenuItem><MenuItem value="REPLACE">替换</MenuItem><MenuItem value="CLEAR">清除</MenuItem>
            </TextField>
            {credential.action === 'REPLACE' && <TextField label={'新 ' + label} type="password" autoComplete="new-password"
              value={credential.value} disabled={!!busy} onChange={event => update('REPLACE', event.target.value)} />}
          </Stack>;
        })}
      </Box>
      <Stack direction="row" alignItems="center" gap={1} flexWrap="wrap">
        {readOnly ? <Chip size="small" variant="outlined"
          label={settings.enabled ? (provider ? '服务商已启用' : '服务已启用') : (provider ? '服务商已停用' : '服务已停用')} />
          : <FormControlLabel label={provider ? '启用服务商' : '启用此服务'} control={<Switch checked={!!settings.enabled}
            disabled={locked} onChange={(_, enabled) => change({ enabled })} />} />}
        {dirty && <Typography variant="body2" color="warning.main">未保存修改 · 草稿{settings.enabled ? '启用' : '停用'}</Typography>}
      </Stack>
    </>}
    {success && !dirty && <Typography role="status" variant="body2" color="success.main">保存成功</Typography>}
    {source && <Alert severity="info">已载入历史草稿，请核对当前凭据后保存。</Alert>}
    {!!saved.revision && <LastCheck check={current} running={busy === 'current'} revision={saved.revision} />}
    {!viewing && (editing || dirty || tested || busy === 'test' || !saved.revision) && <LastCheck draft check={tested} running={busy === 'test'} revision={saved.revision} />}
    {created && <Alert severity="success">资源已初始化，请重新测试草稿。</Alert>}
    {error && <Alert severity="error">{error}</Alert>}
    {outdated && <Alert severity="warning" action={<Button color="inherit" disabled={!!busy} onClick={() => void run('reload')}>重新加载</Button>}>
      配置已更新。重新加载将放弃当前草稿并读取最新配置。</Alert>}
    {impact?.blocked && <Alert severity="warning">现有索引或任务阻止切换 Endpoint。{affected}</Alert>}
    {dirty && !outdated && (invalid || needsTest) && <Typography variant="caption" color="text.secondary">
      {invalid ? '请补齐服务地址、超时和待替换的凭据。' : '启用前请先通过草稿测试，结果有效期为 5 分钟。'}</Typography>}
    {!readOnly && <Stack direction="row" sx={actionRow}>
      {viewing && <Button variant="contained" disabled={!!busy || outdated} onClick={() => setEditing(true)}>编辑</Button>}
      {!viewing && <Button variant="outlined" loading={busy === 'test'} disabled={!!busy || invalid || outdated} onClick={() => void run('test')}>测试草稿</Button>}
      {viewing && providerId && <Button component={Link} to={`/models/registry?provider=${providerId}`}>查看对应模型</Button>}
      {viewing && <Button variant="outlined" loading={busy === 'current'} disabled={!!busy || !saved.revision || outdated}
        onClick={() => void run('current')}>测试连接</Button>}
      {canCreate && <Button loading={busy === 'initialize'} disabled={!!busy} onClick={() => setConfirm(true)}>初始化专属资源</Button>}
      {!viewing && <>
        <Button variant="contained" loading={busy === 'save'} loadingPosition="start" disabled={!!busy || !dirty || invalid || needsTest || outdated}
          onClick={() => void run('save')}>{busy === 'save' ? '正在保存' : '保存'}</Button>
        <Button disabled={!!busy} onClick={() => reset()}>取消</Button>
      </>}
      <Box sx={{ ml: 'auto' }}>
        <DynamicHistory<Fields> id={id} title={title} revision={saved.revision} disabled={dirty || !!busy || outdated} restore={reset} />
      </Box>
    </Stack>}
    {confirm && <ConfirmDialog title="初始化专属资源" detail={canCreate ? '创建尚不存在的资源 · ' + tested?.missing?.join('，') : '测试已失效，请重新测试。'}
      confirm="确认创建" onClose={() => setConfirm(false)} onConfirm={() => { setConfirm(false); if (canCreate) void run('initialize'); }} />}
    {impact?.required && !impact.blocked && <ConfirmDialog title="确认服务商配置变更"
      detail={(affected || '当前没有业务绑定。') + (impact.model_reverification_required ? ' 更换 Endpoint 后需重新验证关联模型。' : ' 已有绑定会保留，后续请求执行新的启停状态。')}
      confirm="确认保存" onClose={() => setImpact(undefined)} onConfirm={() => { setImpact(undefined); void run('save', impact.impact_digest); }} />}
  </Stack>;
  return <ServiceSummary name={name} providerId={providerId} providerTitle={provider ? title : undefined}
    providerDescription={provider ? `${providerId === 'local' ? '本地' : '云端'} · 已注册模型 ${count}` : undefined} state={configState(saved)} editing={editing}
    check={current} running={busy === 'current'} revision={saved.revision}>{content}</ServiceSummary>;
}
