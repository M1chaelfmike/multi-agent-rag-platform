import { useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Alert, Button, Checkbox, FormControlLabel, MenuItem, Paper, Stack, TextField, Typography } from '@mui/material';
import { api, ApiError } from '../../api/client';
import type { RetrievalDefaults, RetrievalMode } from '../../api/v5Retrieval';
import { ConfirmDialog, formatDate, PageHeader, QueryStatus } from '../../components/ui';
import { modeNames, parameterError, ParameterFields } from '../retrieval/RetrievalControls';

const path = '/settings/retrieval-defaults';
const key = ['settings', 'retrieval-defaults'];
const modes = Object.keys(modeNames) as RetrievalMode[];
type Policy = { revision: number; settings: RetrievalDefaults };
type Event = { revision: number; actor: string; changed_at: string; restored_from?: number; changes: Record<string, unknown> };

export function RetrievalSettings() {
  const client = useQueryClient();
  const [draft, setDraft] = useState<Policy>();
  const [history, showHistory] = useState(false);
  const [restore, setRestore] = useState<{ source_revision: number; expected_revision: number }>();
  const current = useQuery({ queryKey: key, queryFn: ({ signal }) => api<Policy>(path, { signal }), retry: false });
  const events = useQuery({ queryKey: [...key, 'history'], enabled: history,
    queryFn: ({ signal }) => api<Event[]>(path + '/history', { signal }), retry: false });
  const save = useMutation({
    mutationFn: (input: NonNullable<typeof restore> | Policy) => 'source_revision' in input
      ? api<Policy>(path + '/restore', { method: 'POST', body: input })
      : api<Policy>(path, { method: 'PUT', body: { expected_revision: input.revision, settings: input.settings } }),
    onSuccess: data => {
      client.setQueryData(key, data);
      setDraft(undefined);
      setRestore(undefined);
      for (const queryKey of [[...key, 'history'], ['v5-document-retrieval-options'], ['v5-retrieval-console-options']]) {
        void client.invalidateQueries({ queryKey });
      }
    },
    onError: error => {
      setRestore(undefined);
      if (error instanceof ApiError && error.status === 409) void current.refetch();
    },
  });
  if (!current.isSuccess) return <QueryStatus query={current} />;
  const data = draft ?? current.data;
  const settings = data.settings;
  const conflict = data.revision !== current.data.revision || (save.error instanceof ApiError && save.error.status === 409);
  const locked = !draft || save.isPending || conflict;
  const patch = (v: Partial<RetrievalDefaults>) => setDraft({ ...data, settings: { ...settings, ...v } });
  const invalid = parameterError(settings, settings.modes);
  return <Stack gap={2}>
    <PageHeader title="检索设置" />
    <Paper variant="outlined" sx={{ p: 2.5 }}>
      <Stack gap={2}>
        <Stack direction="row" alignItems="center" flexWrap="wrap" gap={1}>
          <Typography variant="subtitle1" fontWeight={650} flex={1}>默认检索参数 · R{data.revision}</Typography>
          {draft ? <>
            <Button disabled={save.isPending} onClick={() => { setDraft(undefined); save.reset(); }}>取消</Button>
            <Button variant="contained" disabled={locked || invalid || (data.revision > 0 &&
              JSON.stringify(data.settings) === JSON.stringify(current.data.settings))} onClick={() => save.mutate(data)}>保存</Button>
          </> : <>
            <Button onClick={() => showHistory(!history)}>{history ? '收起历史' : '配置历史'}</Button>
            <Button variant="outlined" disabled={save.isPending} onClick={() => { save.reset(); setDraft(current.data); }}>编辑</Button>
          </>}
        </Stack>
        {conflict && <Alert severity="warning">配置版本已变化。{draft ? '请取消草稿，再核对最新参数。' : '请核对最新参数。'}</Alert>}
        {save.isError && !conflict && <Alert severity="error">保存失败，请检查检索参数和访问权限。</Alert>}
        {save.isSuccess && <Alert severity="success">已保存为 R{current.data.revision}。</Alert>}
        <Typography variant="body2">勾选业务用户可用的检索模式。关闭当前默认模式前，请先选择另一个默认模式。</Typography>
        <Stack direction="row" flexWrap="wrap">
          {modes.map(mode => <FormControlLabel key={mode} label={modeNames[mode]} control={<Checkbox
            checked={settings.modes.includes(mode)} disabled={locked || settings.default_mode === mode}
            onChange={e => patch({ modes: e.target.checked ? [...settings.modes, mode] : settings.modes.filter(m => m !== mode) })} />} />)}
        </Stack>
        <Stack direction={{ xs: 'column', sm: 'row' }} gap={2}>
          <TextField select label="默认检索模式" fullWidth size="small" disabled={locked} value={settings.default_mode}
            onChange={e => patch({ default_mode: e.target.value as RetrievalMode })}>
            {settings.modes.map(mode => <MenuItem key={mode} value={mode}>{modeNames[mode]}</MenuItem>)}
          </TextField>
          <TextField select label="默认重排" fullWidth size="small" disabled={locked} value={String(settings.rerank)}
            onChange={e => patch({ rerank: e.target.value === 'null' ? null : e.target.value === 'true' })}>
            <MenuItem value="null">有可用模型时启用</MenuItem>
            <MenuItem value="true">启用</MenuItem><MenuItem value="false">关闭</MenuItem>
          </TextField>
        </Stack>
        <ParameterFields settings values={settings} modes={settings.modes} disabled={locked} onChange={patch} />
        <Typography variant="body2" color="text.secondary">TopN 不得超过任一开放模式的 TopK。混合检索按融合 TopK 截断，单次最多重排 50 个候选。</Typography>
      </Stack>
    </Paper>
    {history && !draft && <Paper variant="outlined" sx={{ p: 2, overflowWrap: 'anywhere' }}>
      <QueryStatus query={events} />
      {events.isSuccess && !events.data.length && '暂无配置历史'}
      {events.isSuccess && events.data.map(item => <Stack key={item.revision} direction="row" gap={1} py={1} alignItems="center">
        <Stack flex={1} minWidth={0}>
          <Typography variant="body2">R{item.revision} · {formatDate(item.changed_at)} · {item.actor}
            {item.restored_from && ' · 恢复自 R' + item.restored_from}</Typography>
          <Typography variant="caption">{Object.keys(item.changes).join('、')}</Typography>
        </Stack>
        <Button disabled={item.revision === data.revision || save.isPending}
          onClick={() => setRestore({ expected_revision: data.revision, source_revision: item.revision })}>恢复</Button>
      </Stack>)}
    </Paper>}
    {restore && <ConfirmDialog title={'恢复检索设置 R' + restore.source_revision + '？'}
      detail="恢复全部模式和参数并生成新版本，后续查询将使用新的默认设置。"
      pending={save.isPending} onClose={() => setRestore(undefined)} onConfirm={() => save.mutate(restore)} />}
  </Stack>;
}
