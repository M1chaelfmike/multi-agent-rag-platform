import { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { Alert, Button, Dialog, DialogActions, DialogContent, DialogTitle, Stack, TextField, Typography } from '@mui/material';
import { api } from '../../api/client';
import { formatResourceTime } from '../../components/ResourceList';
import { QueryStatus } from '../../components/ui';

type Event<T> = {
  revision: number; schema_version: number; actor: string; changed_at: string; restored_from: number | null;
  settings: T; credential_actions: Record<string, string>;
  changes: Record<string, { before: unknown; after: unknown }>;
};

export function DynamicHistory<T>({ id, title, revision, disabled, restore }: {
  id: string; title: string; revision: number; disabled: boolean; restore: (settings: T, source: number) => void;
}) {
  const [open, setOpen] = useState(false);
  const [filter, setFilter] = useState('');
  const valid = !filter || /^[1-9]\d*$/.test(filter);
  const events = useQuery({
    queryKey: ['dynamic-history', id, revision, filter], enabled: open && valid, retry: false, staleTime: 0,
    queryFn: ({ signal }) => api<Event<T>[]>(`/settings/dynamic-config/${id}/history${filter ? '?revision=' + filter : ''}`, { signal }),
  });

  return <>
    <Button disabled={disabled || !revision} onClick={() => { setFilter(''); setOpen(true); }}>配置历史</Button>
    <Dialog open={open} fullWidth maxWidth="sm" onClose={() => setOpen(false)}>
      <DialogTitle>{title} · 动态配置历史</DialogTitle>
      <DialogContent dividers>
        <Stack gap={1.5}>
          <Alert severity="info">仅恢复普通字段。请核对当前凭据，重新测试启用的配置。保存将创建新版本。</Alert>
          <TextField label="按版本号查询" placeholder="留空显示最近 100 个版本" size="small" value={filter}
            error={!valid} onChange={(event) => setFilter(event.target.value)} />
          {valid && <QueryStatus query={events} />}
          {events.data?.length === 0 && <Typography>没有该版本。</Typography>}
          {events.data?.map((item) => <Stack key={item.revision} gap={0.5} sx={{ borderBottom: 1, borderColor: 'divider', pb: 1 }}>
            <Typography variant="subtitle2">r{item.revision} · {formatResourceTime(item.changed_at)} · {item.actor}
              {item.restored_from && ` · 恢复自 r${item.restored_from}`}</Typography>
            {Object.entries(item.changes).map(([key, value]) => <Typography key={key} variant="body2" sx={{ overflowWrap: 'anywhere' }}>
              {key} · {String(value.before ?? '—')} → {String(value.after ?? '—')}
            </Typography>)}
            <Typography variant="caption">凭据操作 · {Object.entries(item.credential_actions).map(([k, v]) => k + ' ' + v).join('，') || '无'}</Typography>
            {item.schema_version !== 2 ? <Typography variant="caption">早期配置只供查阅，请按当前表单补齐参数。</Typography>
              : item.revision !== revision && <Button size="small" sx={{ alignSelf: 'start' }}
                onClick={() => { restore(item.settings, item.revision); setOpen(false); }}>载入 r{item.revision} 为恢复草稿</Button>}
          </Stack>)}
        </Stack>
      </DialogContent>
      <DialogActions><Button onClick={() => setOpen(false)}>关闭</Button></DialogActions>
    </Dialog>
  </>;
}
