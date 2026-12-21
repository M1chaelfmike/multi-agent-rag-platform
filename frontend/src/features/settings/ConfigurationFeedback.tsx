import { formatResourceTime } from '../../components/ResourceList';
import { useEffect, useState, type ReactNode } from 'react';
import { Stack, Typography } from '@mui/material';

export const fieldGrid = { display: 'grid', gap: 1.5, gridTemplateColumns: { xs: 'minmax(0,1fr)', sm: 'repeat(2,minmax(0,1fr))' } };
export const actionRow = { flexWrap: 'wrap', alignItems: 'center', gap: 1, '& .MuiButton-root': { minHeight: 34 } } as const;

export function sameFields(a: Record<string, unknown>, b: Record<string, unknown>) {
  function normalized(key: string, value: unknown) {
    const text = String(value ?? '').trim();
    if (key === 'endpoint' || key === 'vlm_server_url') return text.replace(/\/$/, '');
    if (key.endsWith('_seconds') && text) return String(Number(text));
    return String(value ?? '');
  }
  return [...new Set([...Object.keys(a), ...Object.keys(b)])].every(k => normalized(k, a[k]) === normalized(k, b[k]));
}

export type Check = { at: number; revision: number | string; failed?: boolean; missing?: string[]; stale?: boolean; note?: string; expires?: number };
export function useFresh(check?: Check) {
  const [expired, expire] = useState<Check>();
  useEffect(() => {
    if (!check || check.stale) return;
    const timer = setTimeout(() => expire(check), Math.max(0, (check.expires ?? check.at + 300000) - Date.now()));
    return () => clearTimeout(timer);
  }, [check]);
  return !!check && check !== expired && !check.stale;
}

export function LastCheck({ check, running, revision, draft, children }: {
  check?: Check; running: boolean; revision: Check['revision']; draft?: boolean; children?: ReactNode;
}) {
  const fresh = useFresh(check) && check?.revision === revision;
  const incomplete = !!check?.missing?.length;
  const status = running ? '测试中…' : !check ? '未测试' : !fresh ? '测试结果已失效'
    : incomplete ? '资源缺失' : check.failed ? '连接失败' : '连接正常';
  return <Stack direction="row" gap={0.75} flexWrap="wrap" alignItems="baseline" role="status" sx={{ overflowWrap: 'anywhere' }}>
    <Typography variant="body2" color="text.secondary">{draft ? '草稿测试' : '当前配置最近测试'}</Typography>
    <Typography variant="body2" color={running || !fresh ? 'text.secondary' : incomplete ? 'warning.main' : check?.failed ? 'error.main' : 'success.main'}>{status}</Typography>
    {check && !running && <Typography variant="caption" color="text.secondary">{formatResourceTime(new Date(check.at).toISOString())}</Typography>}
    {!running && fresh && <Typography variant="body2" color={check?.failed ? 'error.main' : 'text.secondary'}>{check?.note}{children}</Typography>}
  </Stack>;
}
