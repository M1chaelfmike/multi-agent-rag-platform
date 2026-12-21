import { useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import {
  Alert, Box, Button, Chip, Divider, Drawer, Paper, Stack, Table, TableBody,
  TableCell, TableContainer, TableHead, TableRow, Tooltip, Typography,
} from '@mui/material';
import { ApiError } from '../../api/client';
import { chunking, type Algorithm, type Configuration, type Event, type Settings, type Values } from '../../api/chunking';
import { builtins, ChunkParameters, fieldLabel, invalid } from '../../components/ChunkParameters';
import { ActionIconButton, ConfirmDialog, formatDate, Icon, PageHeader, QueryStatus } from '../../components/ui';

const key = ['settings', 'chunking-policy'];
function changes(event: Event, names: Record<string, string>) {
  const lines: string[] = [];
  const { default_strategy: primary, strategies } = event.changes;
  if (primary) lines.push(`默认策略 ${names[primary.before] ?? primary.before} → ${names[primary.after] ?? primary.after}`);
  if (strategies) for (const [id, next] of Object.entries(strategies.after)) {
    const previous = strategies.before[id];
    const name = names[id] ?? id;
    if (next.enabled !== previous?.enabled) lines.push(name + (next.enabled ? ' 已启用' : ' 已禁用'));
    for (const [field, value] of Object.entries(next.params)) {
      const old = previous?.params[field];
      if (old !== value) lines.push(`${name} · ${fieldLabel(field)} ${old ?? '—'} → ${value}`);
    }
  }
  return lines;
}

type Update = { base: Configuration; settings: Settings } | { base: Configuration; restore: number };
type Edit = { item: Algorithm; base: Configuration; values: Values };

export function ChunkingSettings() {
  const client = useQueryClient();
  const query = useQuery({ queryKey: key, queryFn: ({ signal }) => chunking.read(signal) });
  const [edit, setEdit] = useState<Edit>();
  const [historyOpen, setHistoryOpen] = useState(false);
  const [confirm, setConfirm] = useState<{ title: string; detail: string; action: () => void }>();
  const [error, setError] = useState('');
  const history = useQuery({ queryKey: [...key, 'history'], enabled: historyOpen,
    queryFn: ({ signal }) => chunking.history(signal) });
  const save = useMutation({
    mutationFn: (update: Update) => 'restore' in update
      ? chunking.restore(update.base.revision, update.restore)
      : chunking.save(update.base.revision, update.settings),
    onSuccess: async result => {
      client.setQueryData(key, result);
      setConfirm(undefined);
      setEdit(undefined);
      setHistoryOpen(false);
      setError('');
      await Promise.all(['chunking-strategies', 'v5-doc-configurations', 's78-document-configurations',
        'v5-task-chains', 'v5-documents'].map(name => client.invalidateQueries({ queryKey: [name] })));
      await client.invalidateQueries({ queryKey: [...key, 'history'] });
    },
    onError: async reason => {
      setConfirm(undefined);
      const conflict = reason instanceof ApiError && reason.status === 409;
      setError(conflict ? '配置已被其他管理员更新。请核对最新配置后重新编辑。'
        : '保存失败，请检查 Token 参数和配置版本。');
      if (conflict) setEdit(undefined);
      await query.refetch();
    },
  });
  const data = query.data;
  const pending = save.isPending;
  if (!data) return <QueryStatus query={query} />;
  const { registry, settings, revision } = data;
  const nativeOnly = registry.length === 1 && registry[0].strategy_id === 'cdp_native'
    && 'target_tokens' in registry[0].config_fields;
  if (!nativeOnly) return <Alert severity="error">切分配置与 CDP Native V2 不兼容，请刷新或检查服务版本。</Alert>;
  const noticeV2 = '新任务使用 CDP Native V2。旧版字符参数不会换算为 Token，历史构建保留原版本。旧任务请重新处理。';
  const missingDefault = !registry.find(item => item.strategy_id === settings.default_strategy)?.available;
  const names = Object.fromEntries(registry.map(item => [item.strategy_id, item.display_name]));
  const dirty = edit && Object.entries(edit.values).some(([k, v]) =>
    edit.base.settings.strategies[edit.item.strategy_id].params[k] !== v);
  const close = () => {
    if (pending) return;
    if (dirty) setConfirm({ title: '放弃未保存的参数？', detail: '关闭后将丢弃本次编辑。',
      action: () => { setEdit(undefined); setConfirm(undefined); setError(''); } });
    else { setEdit(undefined); setError(''); }
  };
  const failure = error && <Alert severity="error" onClose={() => setError('')}>{error}</Alert>;
  return <Stack gap={2}>
    <PageHeader title="文档切分" actions={<Button startIcon={<Icon name="history" />}
      onClick={() => { setError(''); setHistoryOpen(true); }}>配置历史</Button>} />
    {!edit && !historyOpen && failure}
    <Alert severity="info">{noticeV2}</Alert>
    {missingDefault && <Alert severity="warning">切分暂不可用，请检查离线分词器。</Alert>}
    <TableContainer component={Paper} variant="outlined">
      <Table aria-label="文档切分策略" sx={{ minWidth: 620 }}>
        <TableHead><TableRow>{['切分策略', '算法版本', '默认策略', '启用状态', '操作'].map((label, i) =>
          <TableCell key={label} align={i < 2 ? 'left' : 'center'}>{label}</TableCell>)}</TableRow></TableHead>
        <TableBody>{registry.map(item => {
          const { strategy_id: id, display_name: name, available } = item;
          const policy = settings.strategies[id];
          return <TableRow key={id} hover>
            <TableCell><Typography fontWeight={600} variant="body2">{name}</Typography>
              {!available && <Typography variant="caption" color="warning.main">暂不可用 · {item.unavailable_reason}</Typography>}
            </TableCell>
            <TableCell><Tooltip title={item.strategy_revision}><Chip size="small" variant="outlined" label={item.strategy_revision} /></Tooltip></TableCell>
            <TableCell align="center">固定</TableCell>
            <TableCell align="center">{available ? '已启用' : '不可用'}</TableCell>
            <TableCell align="center"><ActionIconButton icon="settingsOutlined" label={name + ' 参数设置'}
              disabled={pending} onClick={() => { setError(''); setEdit({ item, base: data, values: policy.params }); }} /></TableCell>
          </TableRow>;
        })}</TableBody>
      </Table>
    </TableContainer>
    <Typography variant="caption" color="text.secondary">配置版本 R{revision} · 仅强制切分窗口时重叠，自然边界不重叠。</Typography>

    <Drawer anchor="right" open={!!edit} onClose={close} slotProps={{ paper: { sx: { width: 'min(528px, 100vw)' } } }}>
      {edit && <>
        <Stack gap={1.5} p={3}>
          <Stack direction="row" alignItems="center" gap={1}>
            <Typography variant="h6">{edit.item.display_name}</Typography>
            <Chip size="small" label={edit.item.strategy_revision} />
          </Stack>
          <Typography color="text.secondary" variant="body2">{edit.item.description}</Typography>
          <Typography variant="caption">版本固定 · 配置 R{edit.base.revision}</Typography>
        </Stack>
        <Divider />
        <Stack p={3} gap={2.5} flex={1} sx={{ overflowY: 'auto' }}>
          {failure}
          <Box>
            <Typography variant="subtitle2">离线分词器</Typography>
            <Typography variant="body2" sx={{ overflowWrap: 'anywhere' }}>{edit.item.identity.tokenizer}</Typography>
            <Typography variant="caption" color="text.secondary">按最终检索文本计量。仅强制窗口使用重叠，自然边界不重叠。</Typography>
          </Box>
          {!edit.item.available && <Alert severity="warning">暂不可用 · {edit.item.unavailable_reason}</Alert>}
          <Typography variant="subtitle2">系统默认参数</Typography>
          <ChunkParameters fields={edit.item.config_fields} values={edit.values}
            disabled={pending} onChange={values => setEdit({ ...edit, values })} />
          {dirty && <Typography color="warning.main" variant="body2">有未保存的更改</Typography>}
        </Stack>
        <Divider />
        <Stack direction="row" gap={1} p={2}>
          <Button disabled={pending} onClick={() => setEdit({ ...edit, values: builtins(edit.item.config_fields) })}>恢复默认参数</Button>
          <Box flex={1} />
          <Button disabled={pending} onClick={close}>取消</Button>
          <Button variant="contained" loading={pending} disabled={!dirty || invalid(edit.item.config_fields, edit.values)} onClick={() => {
            const current = edit.base.settings;
            const id = edit.item.strategy_id;
            save.mutate({ base: edit.base, settings: { ...current, strategies: {
              ...current.strategies, [id]: { ...current.strategies[id], params: edit.values },
            } } });
          }}>保存</Button>
        </Stack>
      </>}
    </Drawer>

    <Drawer anchor="right" open={historyOpen} onClose={() => setHistoryOpen(false)}
      slotProps={{ paper: { sx: { width: 'min(540px, 100vw)', p: 3 } } }}>
      <Stack gap={2}>
        <Stack direction="row" justifyContent="space-between">
          <Typography variant="h6">配置历史</Typography><Button onClick={() => setHistoryOpen(false)}>关闭</Button>
        </Stack>
        {failure}
        <QueryStatus query={history} />
        {history.data?.length === 0 && <Typography>尚无配置变更</Typography>}
        {history.data?.map(event => <Stack key={event.revision} gap={1}>
          <Divider />
          <Stack direction="row" justifyContent="space-between" alignItems="center">
            <Typography variant="subtitle2">R{event.revision} · {event.actor} · {formatDate(event.changed_at)}</Typography>
            <Button disabled={event.revision === revision || pending} onClick={() =>
              setConfirm({ title: `恢复配置 R${event.revision}？`, detail: '恢复兼容的 Token 参数并生成新版本。旧版字符配置无法直接恢复。',
                action: () => save.mutate({ base: data, restore: event.revision }) })}>恢复</Button>
          </Stack>
          {event.restored_from && <Typography variant="caption">恢复自 R{event.restored_from}</Typography>}
          {changes(event, names).map(line => <Typography variant="body2" key={line}>{line}</Typography>)}
        </Stack>)}
      </Stack>
    </Drawer>
    {confirm && <ConfirmDialog title={confirm.title} detail={confirm.detail} pending={pending}
      onClose={() => setConfirm(undefined)} onConfirm={confirm.action} />}
  </Stack>;
}
