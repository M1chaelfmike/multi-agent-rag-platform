import { useState } from 'react';
import { useMutation, useQueries, useQuery } from '@tanstack/react-query';
import { Alert, Button, Chip, Drawer, Stack, Tooltip, Typography } from '@mui/material';
import { api, ApiError } from '../../api/client';
import { accountName } from '../../api/accountName';
import { formatResourceTime } from '../../components/ResourceList';
import { ActionIconButton, DataTable, Panel } from '../../components/ui';
import { configState, InfoGrid } from './ServiceSummary';
import type { Saved } from './DynamicService';

const names = new Map(Object.entries({
  database: 'PostgreSQL', minio: 'MinIO', milvus: 'Milvus', mineru: 'MinerU',
  infrastructure: '基础设施', processing: '文档处理', providers: '模型服务', worker: '任务执行',
  local: 'Local LlamaSwap', cloud: 'SiliconFlow', siliconflow: 'SiliconFlow', deepseek: 'DeepSeek', dashscope: '阿里云百炼',
}));
const operations = new Map(Object.entries({
  draft_probe: '测试草稿', current_probe: '测试连接', preview: '预览配置',
  apply_started: '开始应用配置', apply_succeeded: '配置应用成功', apply_failed: '配置应用失败',
  rollback_succeeded: '配置回滚成功', manual_recovery_required: '需要手动恢复',
  resource_initialize_started: '开始初始化资源', resource_initialize_finished: '资源初始化完成',
}));
const states = new Map(Object.entries({
  applying: '应用中', restart_required: '等待重启', failed: '失败', rolled_back: '已回滚',
  manual_recovery_required: '需要手动恢复', validated_unapplied: '已验证，未应用',
  unchanged: '保留', replace: '替换', clear: '清除', available: '可用', unavailable: '不可用', warning: '需关注',
}));
function serviceName(id: string) {
  const target = id.match(/^provider\.([\w-]+)\.retrieval$/);
  if (target && names.has(target[1])) return names.get(target[1]) + ' · 检索';
  return names.get(id.replace(/^(infrastructure|providers?)\./, '')) ?? identifier(id);
}
function identifier(value?: string | null) {
  return value && /^[\w.:-]{1,100}$/.test(value) ? value : '—';
}
export type AuditItem = {
  id: string; timestamp: string; actor: string; service: string;
  credential_fields: string[]; actions: Record<string, string>;
  operation: string; config_revision: string; success: boolean;
  error_code: string | null; apply_state: string | null;
};

export function AuditLog({ items }: { items: AuditItem[] }) {
  const [detail, select] = useState<AuditItem>();
  return <Panel title="配置操作记录">
    <DataTable headers={['时间', '操作人', '服务', '操作内容', '结果', '详情']} empty="暂无操作记录"
      rows={items.map(item => ({ id: item.id, cells: [
        formatResourceTime(item.timestamp), accountName(item.actor),
        serviceName(item.service),
        operations.get(item.operation) ?? identifier(item.operation),
        <Chip size="small" variant="outlined" color={item.success ? 'success' : 'error'} label={item.success ? '成功' : '失败'} />,
        <Button onClick={() => select(item)}>详情</Button>,
      ] }))} />
    <Drawer anchor="right" open={!!detail} onClose={() => select(undefined)}>
      {detail && <Stack gap={2} sx={{ p: 3, width: 'min(480px, 100vw)', overflowWrap: 'anywhere' }}>
        <Stack direction="row" alignItems="center" justifyContent="space-between">
          <Typography variant="h6">操作详情</Typography><ActionIconButton icon="close" label="关闭" onClick={() => select(undefined)} />
        </Stack>
        <InfoGrid values={{
          时间: formatResourceTime(detail.timestamp), 操作人: detail.actor, 服务标识: identifier(detail.service),
          事件标识: identifier(detail.operation), 配置版本: identifier(detail.config_revision), 应用状态: states.get(detail.apply_state ?? '') ?? identifier(detail.apply_state),
          凭据字段: detail.credential_fields.map(identifier).join('、') || '无', 错误码: identifier(detail.error_code),
          凭据操作: Object.entries(detail.actions ?? {}).map(([key, action]) => identifier(key) + ' · ' + (states.get(action) ?? identifier(action))).join('、') || '无',
          记录编号: identifier(detail.id),
        }} />
      </Stack>}
    </Drawer>
  </Panel>;
}

type Result = { connected: boolean; revision?: number; code?: string };
type Readiness = { services: Record<string, Result>; default_models: Record<string, string>; dependencies_ready: Record<string, boolean> };
const labels = new Map(Object.entries({ worker: 'Worker 心跳', upload: '上传', parse: '解析', caption: '图片解读', index: '索引', vector_search: '向量检索' }));
const infra = ['minio', 'milvus', 'mineru'];

export function SystemDiagnostics({ database, revision }: { database: string; revision?: string | null }) {
  const configs = useQueries({ queries: infra.map(name => ({ queryKey: ['infrastructure-runtime', name],
    queryFn: ({ signal }: { signal: AbortSignal }) => api<Saved>('/settings/infrastructure-runtime/' + name, { signal }) })) });
  const providers = useQuery({ queryKey: ['provider-runtime'], queryFn: ({ signal }) =>
    api<{ providers: (Saved & { id: string; display_name: string })[] }>('/settings/provider-runtime', { signal }) });
  const [results, setResults] = useState<Record<string, Result & { at: string }>>({});
  const check = useMutation({ mutationFn: () => api<Readiness>('/settings/dynamic-config/check-readiness', { method: 'POST', timeout: 60000 }),
    onSuccess: data => {
      const at = new Date().toISOString();
      setResults(old => ({ ...old, ...Object.fromEntries(Object.entries(data.services).map(([id, value]) => [id, { ...value, at }])) }));
    } });
  const single = useMutation({ mutationFn: async (id: string) => {
    const db = id === 'database';
    const path = db ? '/settings/connections/database' : '/settings/' + (infra.includes(id) ? 'infrastructure' : 'provider') + '-runtime/' + id + '/test-current';
    try {
      const data = await api<{ status?: string; missing?: string[]; revision?: number }>(path, { method: 'POST', timeout: 60000 });
      return { connected: db ? data.status === 'ok' : !data.missing?.length, revision: data.revision,
        code: data.missing?.length ? 'INFRASTRUCTURE_RESOURCE_MISSING' : undefined };
    } catch (error) {
      const code = error instanceof ApiError && typeof error.detail === 'string' && /^(INFRASTRUCTURE|CONFIGURATION|PROVIDER)_[A-Z_]+$/.test(error.detail)
        ? error.detail : 'CHECK_FAILED';
      return { connected: false, code };

    }
  }, onSuccess: (result, id) => setResults(old => ({ ...old, [id]: { ...result, at: new Date().toISOString() } })) });
  const busy = check.isPending || single.isPending;
  const list = new Map<string, Saved | undefined>(infra.map((name, i) => [name, configs[i].data]));
  providers.data?.providers.forEach(item => list.set(item.id, item));
  const ids = new Set(['database', ...list.keys(), ...Object.keys(results)]);
  const outdated = check.data && Object.entries(check.data.services).some(([id, result]) =>
    result.revision != null && result.revision !== list.get(id)?.revision);
  return <>
    <Panel title="服务诊断" tools={<Tooltip title="存储检查不验证写入，MinerU 不执行解析，Provider 仅读取模型列表。">
      <Typography tabIndex={0} variant="caption">检查范围</Typography></Tooltip>}>
      <DataTable headers={['服务', '配置状态', '最近诊断结果', '检查时间', '操作']} rows={[...ids].map(id => {
        const saved = list.get(id);
        const result = results[id];
        const stale = result?.revision != null && saved?.revision !== result.revision;
        const unavailable = ['INFRASTRUCTURE_CONNECTION_FAILED', 'INFRASTRUCTURE_TARGET_UNREACHABLE', 'PROVIDER_NETWORK_UNREACHABLE'].includes(result?.code ?? '');
        const version = id === 'database' ? revision : saved?.revision ? 'r' + saved.revision : '';
        return { id, cells: [names.get(id) ?? identifier(id),
          [id === 'database' ? database : configState(saved), version].filter(Boolean).join(' · '),
          <Stack alignItems="start"><Chip size="small" variant="outlined"
            color={!result || stale ? 'default' : result.connected ? 'success' : 'error'}
            label={!result ? '尚未测试' : stale ? '结果已过期' : result.connected ? '检查通过' : unavailable ? '服务不可用' : '检查未通过'} />
            {result?.code && !stale && <Typography variant="caption" sx={{ overflowWrap: 'anywhere' }}>{identifier(result.code)}</Typography>}</Stack>,
          result ? formatResourceTime(result.at) : '—',
          <Button disabled={busy || (id !== 'database' && !saved?.revision)} loading={single.isPending && single.variables === id}
            onClick={() => single.mutate(id)}>测试连接</Button>] };
      })} />
      {providers.isError && <Alert severity="warning">无法读取模型服务配置</Alert>}
    </Panel>
    <Panel title="默认流程依赖" tools={<Button disabled={busy} loading={check.isPending} onClick={() => check.mutate()}>检查依赖</Button>}>
      <Stack className="panel-body" gap={1}>
        <Typography variant="body2" color="text.secondary">检查服务连接、Worker 与默认模型状态，实际业务结果以任务为准。</Typography>
        {check.isError && <Alert severity="error">检查失败，请确认数据库和管理员状态。</Alert>}
        {outdated && <Alert severity="warning">服务配置已更改，请重新检查依赖。</Alert>}
        {check.data && !outdated && <>
          <Typography variant="caption">检查时间 · {formatResourceTime(new Date(check.submittedAt).toISOString())}</Typography>
          <Stack direction="row" gap={1} flexWrap="wrap">
            {Object.entries(check.data.dependencies_ready).map(([name, ready]) => <Chip key={name} size="small" color={ready ? 'success' : 'warning'}
              label={(labels.get(name) ?? identifier(name)) + (ready ? ' · 就绪' : ' · 等待依赖')} />)}
          </Stack>
          <Typography variant="body2">默认模型 · VLM {states.get(check.data.default_models.vlm_caption) ?? identifier(check.data.default_models.vlm_caption)} · Embedding / Reranker {states.get(check.data.default_models.knowledge_base) ?? identifier(check.data.default_models.knowledge_base)}</Typography>
        </>}
      </Stack>
    </Panel>
  </>;
}
