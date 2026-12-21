import { useState, type MouseEvent, type ReactNode } from 'react';
import { Link } from 'react-router-dom';
import {
  Alert, Box, Button, Chip, CircularProgress, Dialog, DialogActions, DialogContent, DialogTitle, IconButton,
  Pagination as MuiPagination, Paper, Stack, SvgIcon, Table, TableBody, TableCell, TableContainer, TableHead,
  TableRow, Tooltip, Typography, type IconButtonProps, type SxProps, type Theme,
} from '@mui/material';

const icons = {
  settingsOutlined: 'M10 2h4l.6 2.6 2 .9 2.4-1.3 2 3.5-1.9 1.9.2 2.4 2.4 1.5-1.4 3.8-2.7-.2-1.7 1.6-.1 2.7-4 .6-1-2.5-2.2-.7-2.3 1.5-2.5-3.1 1.5-2.3-.5-2.3L2 11.5l.7-4 2.8-.2L7 5.6 7.3 3z M15.5 12a3.5 3.5 0 1 1-7 0 3.5 3.5 0 1 1 7 0',
  studio: 'M3 7l9-4 9 4-9 4-9-4zm0 5l9 4 9-4M3 17l9 4 9-4',
  overview: 'M3 3h7v7H3zm11 0h7v7h-7zM3 14h7v7H3zm11 0h7v7h-7z',
  library: 'M3 6h7l2 2h9v12H3zM3 6V4h8l2 2h7',
  globe: 'M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18Zm0 0c2.8 2.5 4.2 5.5 4.2 9S14.8 18.5 12 21m0-18C9.2 5.5 7.8 8.5 7.8 12S9.2 18.5 12 21M3 12h18',
  shieldCheck: 'M12 3l8 3v6c0 5-3.4 8-8 9-4.6-1-8-4-8-9V6l8-3Zm-3 9l2 2 4-4',
  pauseCircle: 'M12 2a10 10 0 1 0 0 20 10 10 0 0 0 0-20ZM9.5 8v8m5-8v8',
  document: 'M6 3h8l5 5v13H6zM14 3v6h5M9 13h7m-7 4h7',
  task: 'M5 5h14v16H5zM9 3h6v4H9zM8 12h8m-8 4h8',
  search: 'M21 21l-5-5m2-5a7 7 0 1 0-14 0 7 7 0 1 0 14 0',
  model: 'M7 7h10v10H7zm2-4v4m6-4v4m-6 10v4m6-4v4M3 9h4m-4 6h4m10-6h4m-4 6h4',
  api: 'M8 7l-5 5 5 5m8-10l5 5-5 5m-3-13l-2 16',
  chevron: 'M9 6l6 6-6 6',
  plus: 'M12 5v14M5 12h14',
  addCircleOutline: 'M12 22a10 10 0 1 0 0-20 10 10 0 0 0 0 20Zm0-14v8m-4-4h8',
  powerSettingsNew: 'M12 2v9m-5.6-6.2a8.5 8.5 0 1 0 11.2 0',
  visibility: 'M2 12s3.5-6.5 10-6.5S22 12 22 12s-3.5 6.5-10 6.5S2 12 2 12Zm13 0a3 3 0 1 1-6 0 3 3 0 0 1 6 0Z',
  visibilityOff: 'm3 3 18 18M9.9 5.7a10 10 0 0 1 2.1-.2c6.5 0 10 6.5 10 6.5a16.2 16.2 0 0 1-3.1 3.7m-2.8 1.9a10.4 10.4 0 0 1-4.1.9C5.5 18.5 2 12 2 12a16 16 0 0 1 4.4-4.7m3.5 2.6a3 3 0 0 0 4.2 4.2',
  upload: 'M12 16V4m-5 5l5-5 5 5M4 16v4h16v-4',
  collapse: 'M4 4h16v16H4zm6 0v16m6-11l-3 3 3 3',
  dots: 'M5 12h.1m6.9 0h.1m6.9 0h.1',
  arrow: 'M4 12h15m-6-6l6 6-6 6',
  copy: 'M8 8h12v12H8zM16 4H4v12',
  warning: 'M12 4l9 16H3zm0 6v4m0 3h.01',
  index: 'M4 6c0-4 16-4 16 0s-16 4-16 0m0 0v12c0 4 16 4 16 0V6M4 12c0 4 16 4 16 0',
  clock: 'M12 12V7m0 5l3 2m6-2a9 9 0 1 1-18 0 9 9 0 1 1 18 0',
  refresh: 'M20 10a8 8 0 1 0-2 8m2-13v5h-5',
  close: 'M6 6l12 12m0-12L6 18',
  lock: 'M7 11V8a5 5 0 0 1 10 0v3M5 11h14v9H5z',
  unlock: 'M7 11V8a5 5 0 0 1 9.5-2M5 11h14v9H5z',
  history: 'M3 12a9 9 0 1 0 3-6.7L3 8m0-4v4h4m5-1v5l3 2',
  trash: 'M3 6h18M9 6V3h6v3M5 6l1 15h12l1-15M10 10v7m4-7v7',
  edit: 'M12 20h9M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4z',
  sparkles: 'M12 3l1.6 4.4L18 9l-4.4 1.6L12 15l-1.6-4.4L6 9l4.4-1.6L12 3Zm6.5 11.5.9 2.1 2.1.9-2.1.9-.9 2.1-.9-2.1-2.1-.9 2.1-.9.9-2.1ZM5.5 15l.7 1.8L8 17.5l-1.8.7L5.5 20l-.7-1.8L3 17.5l1.8-.7.7-1.8Z',
  info: 'M12 16v-4m0-4h.01M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0',
  source: 'M12 3L3 7.5 12 12l9-4.5L12 3zM3 12l9 4.5 9-4.5M3 16.5L12 21l9-4.5',
  checkCircle: 'M9 12l2 2 4-4M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0',
  errorCircle: 'M15 9l-6 6m0-6l6 6M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0',
  helpCircle: 'M9.1 9a3 3 0 0 1 5.8 1c0 2-3 2.5-3 4m0 3h.01M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0',
  retest: 'M20 10a8 8 0 1 0-2 8m2-13v5h-5M12 8v4m0 3h.01',
  restore: 'M9 14L4 9l5-5M4 9h10.5a5.5 5.5 0 0 1 0 11H11',
  users: 'M9 11a4 4 0 1 0 0-8 4 4 0 0 0 0 8Zm-7 9a7 7 0 0 1 14 0M17 11a3 3 0 1 0 0-6m2 15a6 6 0 0 0-3-5',
  logout: 'M10 4H4v16h6m5-12 4 4-4 4m4-4H9',
  key: 'M15 7a4 4 0 1 1-3.5 5.9L4 20.5H2v-2.5l8.6-8.6A4 4 0 0 1 15 7Zm2 2h.01',
};
export type IconName = keyof typeof icons;
export function Icon({ name, size = 20 }: { name: IconName; size?: number }) {
  return <SvgIcon sx={{ fontSize: size }}><path d={icons[name]} fill="none" stroke="currentColor" strokeWidth={name === 'dots' ? 3 : 1.65} strokeLinecap="round" strokeLinejoin="round" /></SvgIcon>;
}

/** Unified IconButton + Tooltip for secondary actions across Studio V2. */
export function ActionIconButton({
  icon,
  label,
  tooltip,
  size = 'small',
  iconSize = 18,
  color = 'default',
  active = false,
  loading = false,
  disabled = false,
  to,
  onClick,
  sx,
}: {
  icon: IconName;
  label: string;
  tooltip?: ReactNode;
  size?: 'small' | 'medium';
  iconSize?: number;
  color?: IconButtonProps['color'];
  active?: boolean;
  loading?: boolean;
  disabled?: boolean;
  to?: string;
  onClick?: (event: MouseEvent<HTMLElement>) => void;
  sx?: SxProps<Theme>;
}) {
  const isDisabled = disabled || loading;
  const effectiveColor = active ? 'primary' : color;
  const content = loading ? <CircularProgress size={Math.max(14, iconSize - 2)} color="inherit" /> : <Icon name={icon} size={iconSize} />;
  const sharedSx: SxProps<Theme> | undefined = active
    ? [{ bgcolor: 'action.selected' }, ...(Array.isArray(sx) ? sx : sx ? [sx] : [])]
    : sx;
  const button = to && !isDisabled ? (
    <IconButton
      component={Link}
      to={to}
      size={size}
      color={effectiveColor}
      aria-label={label}
      sx={sharedSx}
    >
      {content}
    </IconButton>
  ) : (
    <IconButton
      size={size}
      color={effectiveColor}
      disabled={isDisabled}
      aria-label={label}
      aria-busy={loading || undefined}
      aria-pressed={active ? true : undefined}
      onClick={onClick}
      sx={sharedSx}
    >
      {content}
    </IconButton>
  );
  return (
    <Tooltip title={tooltip ?? label} arrow describeChild enterTouchDelay={0}>
      <Box component="span" sx={{ display: 'inline-flex' }}>{button}</Box>
    </Tooltip>
  );
}
export function PageHeader({ title, description, actions, children }: { title: string; description?: string | null; actions?: ReactNode; children?: ReactNode }) {
  return <Box component="header" className="page-header"><Stack direction={{ xs: 'column', sm: 'row' }} justifyContent="space-between" alignItems={{ sm: 'center' }} gap={2}>
    <Box minWidth={0}><Typography variant="h4" component="h1">{title}</Typography>{description && <Typography color="text.secondary" mt={0.75}>{description}</Typography>}</Box>
    {actions && <Box flexShrink={0}>{actions}</Box>}
  </Stack>{children}</Box>;
}
export function Breadcrumb({ items }: { items: { label: string; to?: string }[] }) {
  return <Stack direction="row" alignItems="center" gap={0.85} component="nav" aria-label="面包屑" className="breadcrumbs">
    {items.map((item, index) => <Stack key={index} direction="row" alignItems="center" gap={0.85} minWidth={0}>
      {index > 0 && <Icon name="chevron" size={14} />}{item.to ? <Link to={item.to}>{item.label}</Link> : <Typography noWrap fontSize="inherit" color="text.primary" aria-current="page">{item.label}</Typography>}
    </Stack>)}
  </Stack>;
}
export const statusLabels: Record<string, string> = {
  active: '使用中', archived: '已归档', pending: '待处理', queued: '排队中', running: '运行中', completed: '已完成',
  waiting: '等待条件', awaiting_processing: '等待 PDF 处理', blocked: '已阻塞',
  succeeded: '已完成', ready: '已就绪', failed: '失败', interrupted: '已中断', cancelled: '已取消', healthy: '正常',
  verified: '已验证', verifying: '验证中', uncertain: '结果不确定', unchecked: '待验证', unverified: '待验证', not_verified: '待验证', unavailable: '不可用', available: '可用',
  disabled: '已禁用', deprecated: '已弃用', configured: '已配置', ok: '正常', uploaded: '已上传', stored: '已存储',
  ACTIVE: '启用', DISABLED: '停用', DELETED: '已删除',
};
export function StatusChip({ value }: { value?: string | null }) {
  const tone = ['completed', 'succeeded', 'verified', 'ready', 'available', 'active', 'ACTIVE', 'healthy', 'ok', 'stored', 'configured'].includes(value ?? '') ? 'success'
    : ['failed', 'unavailable', 'interrupted', 'DELETED'].includes(value ?? '') ? 'error'
    : ['queued', 'running', 'pending', 'verifying', 'uncertain'].includes(value ?? '') ? 'warning' : 'default';
  return <Chip className={'status-chip tone-' + tone} size="small" label={value ? statusLabels[value] ?? value : '—'} />;
}
export function DataTable({ headers, rows, empty = '暂无记录' }: { headers: string[]; rows: { id: string; cells: ReactNode[] }[]; empty?: string }) {
  return <TableContainer><Table size="small">
    <TableHead><TableRow>{headers.map((heading, index) => <TableCell key={index} scope="col">{heading}</TableCell>)}</TableRow></TableHead>
    <TableBody>{rows.map((row) => <TableRow key={row.id} hover>{row.cells.map((cell, i) => <TableCell key={i}>{cell}</TableCell>)}</TableRow>)}
      {!rows.length && <TableRow><TableCell colSpan={headers.length}><EmptyState title={empty} /></TableCell></TableRow>}
    </TableBody>
  </Table></TableContainer>;
}
export function EmptyState({ title = '暂无数据', detail, action }: { title?: string; detail?: string; action?: ReactNode }) {
  return <Stack className="empty-state" alignItems="center" textAlign="center" gap={1}>
    <Box className="empty-icon"><Icon name="library" /></Box><Typography fontWeight={650}>{title}</Typography>
    {detail && <Typography color="text.secondary" variant="body2">{detail}</Typography>}{action}
  </Stack>;
}
export function LoadingState() {
  return <Stack className="empty-state" alignItems="center" gap={1.5} role="status"><CircularProgress size={24} /><Typography variant="body2">正在加载…</Typography></Stack>;
}
export function ErrorState({ error, retry, stale }: { error: unknown; retry?: () => void; stale?: boolean }) {
  return <Alert severity={stale ? 'warning' : 'error'} sx={{ whiteSpace: 'pre-line' }} action={retry && <Button size="small" color="inherit" onClick={retry}>重试</Button>}>
    {stale && '数据可能过期。'}{error instanceof Error ? error.message : '无法读取数据。'}
  </Alert>;
}
export function QueryStatus({ query }: { query: { isPending: boolean; isError: boolean; error: unknown; data?: unknown; refetch: () => unknown } }) {
  if (query.isPending && !query.data) return <LoadingState />;
  if (query.isError) return <ErrorState error={query.error} retry={() => void query.refetch()} stale={Boolean(query.data)} />;
  return null;
}
export function ConfirmDialog({ title, detail, confirm = '确认', danger, pending, error, onClose, onConfirm }: {
  title: string; detail: ReactNode; confirm?: string; danger?: boolean; pending?: boolean; error?: unknown; onClose: () => void; onConfirm: () => void;
}) {
  return <Dialog open onClose={pending ? undefined : onClose} fullWidth maxWidth="xs">
    <DialogTitle>{title}</DialogTitle><DialogContent><Stack gap={2}>{detail}{Boolean(error) && <ErrorState error={error} />}</Stack></DialogContent>
    <DialogActions><Button onClick={onClose} disabled={pending}>取消</Button><Button variant="contained" color={danger ? 'error' : 'primary'} onClick={onConfirm} disabled={pending}>{pending ? '正在提交…' : confirm}</Button></DialogActions>
  </Dialog>;
}
export function Pagination({ page, size, total, onChange }: { page: number; size: number; total: number; onChange: (page: number) => void }) {
  const count = Math.max(1, Math.ceil(total / size));
  return <Stack className="table-footer" direction="row" alignItems="center" justifyContent="space-between" gap={1} flexWrap="wrap">
    <Typography variant="caption" color="text.secondary">共 {total} 条</Typography>
    <MuiPagination aria-label="分页" shape="rounded" size="small" count={count} page={page} onChange={(_, next) => onChange(next)} />
  </Stack>;
}
export function TaskStatus({ status, phase, updated }: { status: string; phase?: string | null; updated?: string | null }) {
  return <Stack direction="row" alignItems="center" flexWrap="wrap" gap={1}>
    <StatusChip value={status} />{phase && <Typography variant="body2">{phase}</Typography>}
    {updated && <Typography variant="caption" color="text.secondary">更新于 {formatDate(updated)}</Typography>}
  </Stack>;
}
export function CopyableId({ value }: { value: string }) {
  const [copyState, setCopyState] = useState('');
  return <Stack direction="row" gap={1} alignItems="center" flexWrap="wrap">
    <code className="copy-id">{value}</code>
    <ActionIconButton
      icon="copy"
      iconSize={15}
      label="复制标识"
      tooltip={copyState || '复制标识'}
      onClick={() => {
        if (!navigator.clipboard) { setCopyState('请手动复制'); return; }
        navigator.clipboard.writeText(value).then(() => setCopyState('已复制'), () => setCopyState('无法复制'));
      }}
    />
    {copyState && <Typography component="span" variant="caption" aria-live="polite">{copyState}</Typography>}
  </Stack>;
}
export function Panel({ title, tools, children }: { title?: string; tools?: ReactNode; children: ReactNode }) {
  return <Paper variant="outlined" className="panel">{(title || tools) && <Stack className="panel-head" direction="row" alignItems="center" justifyContent="space-between" gap={1}>
    <Typography component="h2" variant="h6">{title}</Typography>{tools}
  </Stack>}{children}</Paper>;
}
export const formatDate = (value?: string | null) => value ? new Intl.DateTimeFormat('zh-HK', { dateStyle: 'medium', timeStyle: 'short' }).format(new Date(value)) : '—';
export const fileSize = (value: number) => value >= 1048576 ? (value / 1048576).toFixed(1) + ' MB' : (value / 1024).toFixed(1) + ' KB';
