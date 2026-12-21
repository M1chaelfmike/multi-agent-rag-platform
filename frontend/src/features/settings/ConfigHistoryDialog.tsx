import { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { Alert, Button, Chip, Dialog, DialogActions, DialogContent, DialogTitle, List, ListItemButton,
  ListItemText, Stack, Typography } from '@mui/material';
import { api, ApiError } from '../../api/client';
import { DataTable, QueryStatus, formatDate } from '../../components/ui';

type Value = string | number | boolean | string[];
type Version = {
  id: string; created_at: string; state: string; kind: string; revision: string; current: boolean;
  restorable: boolean; changed_paths: string[]; credential_changed: boolean;
  confirmed_at?: string | null; actor?: string | null;
};
export type HistoryDetail = Version & {
  diff: { path: string; current: Value; historical: Value; effective: Value | null; overridden: boolean }[];
  changes: Record<string, Value>;
  historical: Record<string, Value>;
  credentials: { logical_name: string; label: string; target: string; allow_clear: boolean; state: string }[];
  probes: Record<string, { status: string; checked_at: string }>;
};

const states: Record<string, string> = {
  confirmed: '已确认生效', restart_required: '已写入，等待生效核验', unknown: '生效状态未知',
  rolled_back: '应用失败，已回滚', failed: '应用失败', manual_recovery_required: '应用失败，需人工恢复',
};
const kinds: Record<string, string> = { baseline: '初始化基线', restore: '历史恢复', apply: '配置变更' };
const valueText = (value: Value | null) => value == null ? '—' : Array.isArray(value) ? value.join('、') : String(value);

export function ConfigHistoryDialog({ section, card, title, revision, secretRevision, dirty, label, onClose, onRestore, onConflict }: {
  section: string; card: string; title: string; revision: string; secretRevision?: string;
  dirty: boolean; label: (path: string) => string;
  onClose: () => void; onRestore: (detail: HistoryDetail) => void; onConflict: () => void;
}) {
  const [version, setVersion] = useState<string>();
  const [overwrite, setOverwrite] = useState(false);
  const [restoring, setRestoring] = useState(false);
  const path = `/settings/history/${encodeURIComponent(section)}/${encodeURIComponent(card)}`;
  const versions = useQuery({ queryKey: ['settingsHistory', section, card], retry: false, staleTime: 0,
    queryFn: ({ signal }) => api<{ items: Version[] }>(path, { signal }) });
  const detail = useQuery({ queryKey: ['settingsHistory', section, card, version, revision, secretRevision],
    enabled: Boolean(version), retry: false, staleTime: 0,
    queryFn: ({ signal }) => {
      const query = new URLSearchParams({ revision });
      if (secretRevision) query.set('secret_revision', secretRevision);
      return api<HistoryDetail>(`${path}/${version}?${query}`, { signal });
    } });
  const conflict = detail.error instanceof ApiError && detail.error.status === 409;
  const selected = detail.data;
  const ready = selected?.restorable && (Object.keys(selected.changes).length > 0 || selected.credentials.length > 0);

  return <Dialog open maxWidth="md" fullWidth onClose={restoring ? undefined : onClose}>
    <DialogTitle>{title} · 历史配置（Legacy 部署）</DialogTitle>
    <DialogContent dividers>
      <Stack gap={1.5}>
        {versions.error instanceof ApiError && versions.error.status === 503
          ? <Alert severity="warning">历史记录暂不可用，请核对宿主机发布的历史清单。</Alert>
          : <QueryStatus query={versions} />}
        {versions.data?.items.length === 0 && <Typography color="text.secondary">此区块暂无历史配置。</Typography>}
        {!!versions.data?.items.length && <List dense disablePadding aria-label="历史版本" sx={{ maxHeight: 230, overflow: 'auto' }}>
          {versions.data.items.map((item) => <ListItemButton key={item.id} selected={item.id === version} disabled={restoring}
            onClick={() => { setOverwrite(false); setVersion(item.id); }}>
            <ListItemText primary={`${kinds[item.kind] ?? item.kind} · ${item.id.slice(0, 8)} · ${formatDate(item.created_at)}`}
              secondary={[
                states[item.state] ?? item.state, item.restorable ? '可恢复' : '暂不可恢复',
                ...item.changed_paths.slice(0, 3).map(label), item.credential_changed ? '凭据已变更' : '',
              ].filter(Boolean).join(' · ')} />
            {item.current && <Chip size="small" label="当前部署版本" />}
          </ListItemButton>)}
        </List>}
        {version && (conflict ? <Alert severity="warning" action={<Button onClick={onConflict}>重新加载</Button>}>
          配置版本已变化。重新加载后可计算最新差异。
        </Alert> : <QueryStatus query={detail} />)}
        {selected && !conflict && <Stack gap={1}>
          <Typography variant="caption" color="text.secondary">
            部署版本 {selected.revision.slice(0, 12)} · 操作者 {selected.actor ?? '未知'}
            {selected.confirmed_at && ` · 生效核验 ${formatDate(selected.confirmed_at)}`}
          </Typography>
          {selected.diff.length ? <DataTable headers={['字段', '当前部署配置', '历史配置', '环境变量覆盖']}
            rows={selected.diff.map((row) => ({ id: row.path, cells: [label(row.path), valueText(row.current),
              valueText(row.historical), row.overridden ? `生效值 ${valueText(row.effective)} · 保留覆盖` : '—'] }))} />
            : <Typography variant="body2" color="text.secondary">此版本与当前部署配置没有字段差异。</Typography>}
          {selected.credentials.length > 0 && <Alert severity="warning">
            {selected.credentials.some((credential) => credential.state === 'changed') && '历史与当前凭据版本有变化。'}
            恢复后请使用现有凭据输入框处理 {selected.credentials.map(({ label }) => label).join('、')}。
            完成凭据处理后可测试连接并预览 Patch。
          </Alert>}
          {Object.entries(selected.probes).map(([target, probe]) => <Typography key={target} variant="caption">
            {target} · {probe.status === 'ok' ? '曾通过连接测试' : '曾记录连接异常'} · {formatDate(probe.checked_at)}
          </Typography>)}
          {overwrite && <Alert severity="warning">将覆盖此卡片的未保存草稿。其他卡片的草稿继续保留。</Alert>}
        </Stack>}
      </Stack>
    </DialogContent>
    <DialogActions>
      <Button onClick={onClose} disabled={restoring}>关闭</Button>
      <Button variant="contained" disabled={!ready || detail.isFetching || conflict || restoring} onClick={async () => {
        if (!selected) return;
        if (dirty && !overwrite) setOverwrite(true);
        else {
          setRestoring(true);
          try {
            const latest = await detail.refetch();
            if (!latest.isError && latest.data?.restorable) onRestore(latest.data);
          } finally {
            setRestoring(false);
          }
        }
      }}>{overwrite ? '确认覆盖并恢复' : '恢复为候选配置'}</Button>
    </DialogActions>
  </Dialog>;
}
