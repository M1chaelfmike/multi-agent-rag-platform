import { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { Box, Button, Divider, Drawer, MenuItem, Pagination, Stack, TextField, Typography } from '@mui/material';
import { api } from '../../api/client';
import { ActionIconButton, DataTable, formatDate, Panel, QueryStatus, StatusChip } from '../../components/ui';

type Tokens = { input_tokens: number | null; output_tokens: number | null; total_tokens: number | null };
type Metrics = Tokens & { requests: number; successes: number; average_ms: number | null;
  input_known: number; output_known: number; total_known: number };
type Model = { provider_id: string; provider_name: string; model_id: string; model_name: string;
  purpose: string; verification: boolean };
type Attempt = Tokens & Model & { attempt_id: string; logical_id: string; batch_id: string; called_at: string;
  actor_id: string; job_id: string; resource_id: string; agent_node_id: string; latency_ms: number | null;
  success: boolean; estimated: boolean; retry_count: number; error_code: string };
type Stats = { summary: Metrics & { logical_requests: number; groups: number };
  usage: (Model & Metrics)[]; items: Attempt[] };
const purposes: Record<string, string> = { chat: 'Chat', vlm_caption: '图片描述', embedding_build: '向量构建',
  query_embedding: '查询向量化', reranker: '重排', embedding: 'Embedding' };
const display = (n: number | null) => n == null ? '未知' : n.toLocaleString();
const duration = (n: number | null) => n == null ? '未知' : display(n) + ' ms';
const rate = (s: Metrics) => s.requests ? (s.successes * 100 / s.requests).toFixed(1) + '%' : '—';
const purpose = (m: Model) => (m.verification ? '验证 · ' : '') + (purposes[m.purpose] ?? m.purpose);
const identity = (m: Model) => <Box>{m.model_name || m.model_id || '未知'}
  <Typography variant="body2" color="text.secondary">{m.provider_name || m.provider_id}</Typography></Box>;
const status = (c: Attempt) => <StatusChip value={c.success ? 'succeeded' : 'failed'} />;
const size = 20;
function day(offset: number) {
  const date = new Date();
  date.setDate(date.getDate() + offset);
  return new Date(date.getTime() - date.getTimezoneOffset() * 60000).toISOString().slice(0, 10);
}
function initial() {
  return { start: day(-6), end: day(0), provider: '', model: '', purpose: '', verification: '', success: '' };
}
function parameters(filters: ReturnType<typeof initial>) {
  const params = new URLSearchParams();
  for (const [key, value] of Object.entries(filters)) if (value.trim()) params.set(key, value.trim());
  const end = new Date(filters.end + 'T00:00');
  end.setDate(end.getDate() + 1);
  params.set('start', new Date(filters.start + 'T00:00').toISOString());
  params.set('end', end.toISOString());
  return params.toString();
}

function Details({ call, close }: { call: Attempt; close: () => void }) {
  const values = {
    时间: formatDate(call.called_at), 调用人: call.actor_id, 服务商: call.provider_name, 服务商ID: call.provider_id,
    模型: call.model_name, 模型ID: call.model_id, 用途: purpose(call), 耗时: duration(call.latency_ms),
    '输入 / 输出 / 总 Token': [call.input_tokens, call.output_tokens, call.total_tokens].map(display).join(' / ')
      + (call.estimated ? '（估算）' : ''),
    重试次数: call.retry_count, 错误码: call.error_code, 逻辑请求: call.logical_id, 批次: call.batch_id,
    实际尝试: call.attempt_id, 任务: call.job_id, 资源: call.resource_id, Agent节点: call.agent_node_id,
  };
  return <Drawer anchor="right" open onClose={close} slotProps={{ paper: { sx: { width: 'min(460px, 100vw)', p: 3 } } }}>
    <Stack direction="row" alignItems="center" gap={1} mb={2}>
      <Typography variant="h6" flex={1}>调用详情</Typography>{status(call)}
      <Button onClick={close}>关闭</Button>
    </Stack>
    <Divider />
    <Box component="dl" sx={{ display: 'grid', gridTemplateColumns: 'auto 1fr', gap: 1.5, fontSize: 14 }}>
      {Object.entries(values).map(([label, value]) => <Box key={label} sx={{ display: 'contents' }}>
        <Box component="dt" color="text.secondary">{label}</Box>
        <Box component="dd" sx={{ m: 0, overflowWrap: 'anywhere' }}>{value ?? '—'}</Box>
      </Box>)}
    </Box>
  </Drawer>;
}

export function ModelObservations({ actor }: { actor?: string | null }) {
  const [form, setForm] = useState(initial);
  const [filters, setFilters] = useState(() => parameters(form));
  const [page, setPage] = useState(1);
  const [usagePage, setUsagePage] = useState(1);
  const [selected, select] = useState<string>();
  const query = useQuery({
    queryKey: ['model-calls', actor, filters, page, usagePage], gcTime: 0, retry: false,
    queryFn: ({ signal }) => api<Stats>('/model-calls?' + filters + '&page=' + page + '&usage_page=' + usagePage + '&size=' + size, { signal }),
  });
  const data = query.isError ? undefined : query.data;
  const s = data?.summary;
  const detail = data?.items.find(c => c.attempt_id === selected);
  const field = (key: keyof typeof form) => ({ value: form[key],
    onChange: (e: React.ChangeEvent<HTMLInputElement>) => setForm({ ...form, [key]: e.target.value }) });
  const menus = [
    ['purpose', '业务用途', purposes], ['verification', '调用类型', { false: '业务', true: '验证' }],
    ['success', '调用状态', { true: '成功', false: '失败' }],
  ] as const;
  const pager = (total: number, value: number, change: (n: number) => void) => total > size &&
    <Pagination sx={{ p: 1.5 }} page={value} count={Math.min(5000, Math.ceil(total / size))}
      onChange={(_, n) => change(n)} />;
  return <>
    <Box component="form" sx={{ display: 'flex', flexWrap: 'wrap', gap: 1.25, mt: 1, '& .MuiTextField-root': { flex: '1 1 106px' } }}
      onSubmit={e => { e.preventDefault(); setFilters(parameters(form)); setPage(1); setUsagePage(1); select(undefined); }}>
      <TextField required size="small" type="date" label="开始日期" {...field('start')} />
      <TextField required size="small" type="date" label="结束日期" {...field('end')} />
      <TextField size="small" label="服务商" placeholder="名称或 ID" {...field('provider')} />
      <TextField size="small" label="模型" placeholder="名称或 ID" {...field('model')} />
      {menus.map(([key, label, options]) => <TextField key={key} select size="small" label={label} {...field(key)}>
        <MenuItem value="">全部</MenuItem>
        {Object.entries(options).map(([value, name]) => <MenuItem key={value} value={value}>{name}</MenuItem>)}
      </TextField>)}
      <Button type="submit" variant="contained" disabled={form.end < form.start}>查询</Button>
      <ActionIconButton icon="refresh" label="刷新调用记录" loading={query.isFetching} onClick={() => void query.refetch()} />
    </Box>
    <QueryStatus query={query} />
    {data && s && <>
      <Box sx={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(145px, 1fr))', gap: 1.5 }}>
        {[
          ['请求次数', display(s.requests), '逻辑请求 ' + display(s.logical_requests)],
          ['成功率', rate(s), '成功 ' + display(s.successes) + ' 次'], ['平均耗时', duration(s.average_ms), '按已知耗时'],
          ['输入 Token', display(s.input_tokens), '覆盖 ' + s.input_known + ' / ' + s.requests],
          ['输出 Token', display(s.output_tokens), '覆盖 ' + s.output_known + ' / ' + s.requests],
        ].map(([label, value, note]) => <Panel key={label}><Stack className="panel-body" gap={0.5}>
          <Typography variant="body2">{label}</Typography><Typography variant="h5">{value}</Typography>
          <Typography variant="caption" color="text.secondary">{note}</Typography>
        </Stack></Panel>)}
      </Box>
      <Typography color="text.secondary" variant="caption">按服务商实际调用次数统计，含重试。Token 汇总仅计已上报的实测值，总量覆盖 {s.total_known} / {s.requests} 次。</Typography>
      <Panel title="模型使用统计">
        <DataTable headers={['模型', '用途', '请求次数', '成功率', '平均耗时', 'Token']} empty="所选范围暂无统计"
          rows={data.usage.map(m => ({ id: JSON.stringify([m.provider_id, m.model_id, m.model_name, m.purpose, m.verification]),
            cells: [identity(m), purpose(m), display(m.requests), rate(m), duration(m.average_ms), display(m.total_tokens)] }))} />
        {pager(s.groups, usagePage, setUsagePage)}
      </Panel>
      <Panel title="调用记录">
        <DataTable headers={['时间', '调用人', '模型', '用途', '耗时', 'Token', '状态', '操作']} empty="所选范围暂无调用记录"
          rows={data.items.map(c => ({ id: c.attempt_id, cells: [formatDate(c.called_at), c.actor_id || '—',
            identity(c), purpose(c), duration(c.latency_ms), display(c.total_tokens) + (c.estimated ? '（估算）' : ''),
            status(c), <Button size="small" onClick={() => select(c.attempt_id)}>详情</Button>] }))} />
        {pager(s.requests, page, setPage)}
      </Panel>
      {detail && <Details call={detail} close={() => select(undefined)} />}
    </>}
  </>;
}
