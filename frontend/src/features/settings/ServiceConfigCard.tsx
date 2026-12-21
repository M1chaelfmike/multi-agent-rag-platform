import type { ReactNode } from 'react';
import { Accordion, AccordionDetails, AccordionSummary, Alert, AlertTitle, Box, Button, Chip, Stack, Tooltip, Typography } from '@mui/material';
import { ActionIconButton, Icon, formatDate, type IconName } from '../../components/ui';

export type ProbeResult = {
  status: string;
  mode?: 'current' | 'draft';
  draft?: boolean;
  target?: string;
  service_type?: string;
  probe_state?: 'untested' | 'last_ok' | 'last_failed' | 'retest_required';
  valid_for_current?: boolean;
  stale_reason?: string | null;
  config_version?: string;
  credential_mode?: 'existing' | 'replacement';
  credential_actions?: Record<string, string>;
  error?: string;
  error_message?: string;
  latency_ms?: number;
  details?: Record<string, unknown>;
  checked_at?: string;
};
export type ConnectionState = 'unknown' | 'ok' | 'failed' | 'retest_required';

export function connectionState(probe?: ProbeResult | null): ConnectionState {
  if (!probe) return 'unknown';
  if (probe.probe_state === 'retest_required' || probe.valid_for_current === false) return 'retest_required';
  return probe.status === 'ok' ? 'ok' : 'failed';
}

export function formatProbeTime(value?: string | null): string | undefined {
  if (!value) return undefined;
  const parsed = new Date(value);
  return Number.isNaN(parsed.getTime()) ? value : formatDate(value);
}

const connectionVisual: Record<ConnectionState, {
  icon: IconName;
  color: string;
  shortLabel: string;
  fullStatus: string;
  retestText: string;
}> = {
  ok: {
    icon: 'checkCircle',
    color: 'success.main',
    shortLabel: '上次测试成功',
    fullStatus: '上次测试成功（适用于当前生效配置）',
    retestText: '否',
  },
  failed: {
    icon: 'errorCircle',
    color: 'error.main',
    shortLabel: '上次测试失败',
    fullStatus: '上次测试失败',
    retestText: '是（上次测试未通过）',
  },
  unknown: {
    icon: 'helpCircle',
    color: 'warning.main',
    shortLabel: '未测试',
    fullStatus: '未测试（尚无持久化连接测试记录）',
    retestText: '是（尚未执行连接测试）',
  },
  retest_required: {
    icon: 'retest',
    color: 'warning.main',
    shortLabel: '需要重新测试',
    fullStatus: '配置已变化，需要重新测试',
    retestText: '是（配置或凭据已变更，上次测试结果已失效）',
  },
};

export function buildConnectionTooltipLines(
  state: ConnectionState,
  probe?: ProbeResult | null,
  targetLabel?: string,
): string[] {
  const visual = connectionVisual[state];
  const lines: string[] = [
    targetLabel ? `${targetLabel} · ${visual.fullStatus}` : `状态：${visual.fullStatus}`,
  ];
  const checkedAt = formatProbeTime(probe?.checked_at);
  if (checkedAt) {
    lines.push(`最近测试：${checkedAt}`);
  } else if (state === 'unknown') {
    lines.push('最近测试：尚无记录');
  }
  if (probe?.latency_ms !== undefined && probe.latency_ms !== null) {
    lines.push(`测试耗时：${probe.latency_ms} ms`);
  }
  const errorCode = probe?.error;
  const errorMessage = probe?.error_message;
  if (errorMessage || errorCode) {
    const reason = errorMessage && errorCode && errorMessage !== errorCode
      ? `${errorMessage}（${errorCode}）`
      : (errorMessage ?? errorCode);
    lines.push(`失败原因：${reason}`);
  }
  lines.push(`需要重新测试：${visual.retestText}`);
  return lines;
}

/** Shared status icon + Tooltip for persisted service connection test states. */
export function ConnectionStatusIcon({
  state,
  probe,
  targetLabel,
  size = 20,
}: {
  state: ConnectionState;
  probe?: ProbeResult | null;
  targetLabel?: string;
  size?: number;
}) {
  const visual = connectionVisual[state];
  const lines = buildConnectionTooltipLines(state, probe, targetLabel);
  const ariaLabel = targetLabel ? `${targetLabel} 连接状态：${visual.shortLabel}` : `连接状态：${visual.shortLabel}`;

  return (
    <Tooltip
      arrow
      placement="left"
      enterTouchDelay={0}
      leaveTouchDelay={4000}
      title={
        <Stack gap={0.25} sx={{ py: 0.25 }}>
          {lines.map((line, index) => (
            <Typography key={index} variant="caption" component="div" sx={{ color: 'inherit', lineHeight: 1.45 }}>
              {line}
            </Typography>
          ))}
        </Stack>
      }
    >
      <Box
        component="span"
        role="img"
        tabIndex={0}
        aria-label={ariaLabel}
        data-connection-state={state}
        data-connection-icon={visual.icon}
        onClick={(event) => event.stopPropagation()}
        onKeyDown={(event) => {
          if (event.key === 'Enter' || event.key === ' ') event.stopPropagation();
        }}
        sx={{
          display: 'inline-flex',
          alignItems: 'center',
          justifyContent: 'center',
          p: 0.5,
          borderRadius: '50%',
          color: visual.color,
          cursor: 'help',
          outline: 'none',
          '&:hover': { bgcolor: 'action.hover' },
          '&:focus-visible': { boxShadow: (theme) => `0 0 0 2px ${theme.palette.primary.main}` },
        }}
      >
        <Icon name={visual.icon} size={size} />
      </Box>
    </Tooltip>
  );
}

function formatDetail(value: unknown): string {
  if (value === null || value === undefined || value === '') return '—';
  if (typeof value === 'boolean') return value ? '是' : '否';
  if (Array.isArray(value)) return value.length > 0 ? value.map(String).join(', ') : '—';
  if (typeof value === 'object') {
    const entries = Object.entries(value as Record<string, unknown>);
    if (entries.length === 0) return '—';
    return entries.map(([k, v]) => `${k}: ${typeof v === 'boolean' ? (v ? '存在' : '缺失') : String(v ?? '—')}`).join(' · ');
  }
  return String(value);
}

/** Shared structured feedback for every infrastructure / provider connection test. */
export function ProbeFeedback({ title, probe, error, mode, stale = false, onRestore, onClose }: {
  title: string; probe?: ProbeResult | null; error?: string; mode?: 'current' | 'draft'; stale?: boolean; onRestore?: () => void; onClose: () => void;
}) {
  const effectiveMode = mode ?? (probe?.mode ?? (probe?.draft ? 'draft' : 'current'));
  const isDraft = effectiveMode === 'draft';
  const ok = !error && probe?.status === 'ok';
  const detailEntries: [string, unknown][] = Object.entries(probe?.details ?? {});
  if (probe?.latency_ms !== undefined && probe.latency_ms !== null) {
    detailEntries.push(['耗时', `${probe.latency_ms} ms`]);
  }
  const errorCode = probe?.error;
  const errorMessage = error ?? probe?.error_message;
  const schemaNotReady = ok && probe?.details?.schema_ready === false;
  const severity = stale ? 'warning' : ok ? (schemaNotReady ? 'warning' : 'success') : 'error';
  const modeLabel = isDraft ? '候选连接（尚未应用）' : '当前生效连接';
  const subtitle = stale
    ? '候选配置已变更，以下历史候选测试结果已失效，请重新点击「测试连接」。'
    : isDraft
      ? (ok ? '候选配置已响应，但尚未应用，且不会覆盖当前生效连接的持久化状态。' : '候选配置未能通过连接测试（不影响当前运行配置）。')
      : (ok ? '当前生效连接已响应，以下为返回的服务信息。' : '当前生效连接未能通过测试。');

  return <Alert severity={severity} sx={{ alignItems: 'flex-start' }}
    action={<ActionIconButton icon="close" iconSize={16} label="关闭测试反馈" onClick={onClose} />}>
    <AlertTitle>
      <Stack direction="row" gap={1} alignItems="center" flexWrap="wrap">
        <span>{title}{ok ? ' · 连接成功' : ' · 连接失败'}</span>
        <Chip size="small" variant="outlined" color={isDraft ? 'info' : 'default'} label={modeLabel} />
        {isDraft && probe?.credential_mode === 'replacement' && (
          <Chip size="small" variant="outlined" color="secondary" label="候选凭据" />
        )}
        {stale && <Chip size="small" color="warning" label="结果已失效" />}
      </Stack>
    </AlertTitle>
    <Typography variant="body2">{subtitle}</Typography>
    {detailEntries.length > 0 && <Box component="dl" sx={{ m: 0, mt: 0.5, display: 'grid', gridTemplateColumns: 'max-content 1fr', columnGap: 1.5, rowGap: 0.25 }}>
      {detailEntries.map(([key, value]) => <Box key={key} sx={{ display: 'contents' }}>
        <Typography component="dt" variant="caption" color="text.secondary">{key}</Typography>
        <Typography component="dd" variant="caption" sx={{ m: 0, overflowWrap: 'anywhere' }}>{formatDetail(value)}</Typography>
      </Box>)}
    </Box>}
    {(errorMessage || errorCode) && <Typography variant="body2" sx={{ mt: 0.5, overflowWrap: 'anywhere' }}>
      错误信息：{errorMessage ?? errorCode}{errorMessage && errorCode && errorMessage !== errorCode ? `（${errorCode}）` : ''}
    </Typography>}
    {isDraft && !ok && onRestore && (
      <Box sx={{ mt: 1 }}>
        <Button size="small" variant="outlined" color="inherit" onClick={onRestore}>
          恢复当前配置
        </Button>
      </Box>
    )}
  </Alert>;
}

/** Shared collapsible service card used by Infrastructure, Provider, and Business Settings. */
export function ServiceConfigCard({ title, savedStatus, purpose, address, state, probe, extraStatus, warning, expanded, defaultExpanded = false, hideStatus, onToggle, actions, feedback, basic, advanced }: {
  title: string; savedStatus?: string; purpose?: string; address?: string; state: ConnectionState; probe?: ProbeResult | null; extraStatus?: ReactNode; warning?: string;
  expanded?: boolean; defaultExpanded?: boolean; hideStatus?: boolean; onToggle?: (open: boolean) => void; actions?: ReactNode; feedback?: ReactNode;
  basic: ReactNode; advanced?: ReactNode;
}) {
  return <Accordion disableGutters variant="outlined" sx={savedStatus ? {
      borderRadius: '9px !important', '&::before': { display: 'none' },
      '& .MuiAccordionSummary-root': { minHeight: 48 },
      '& .MuiAccordionDetails-root': { px: 2, pt: 1.5, pb: 2, borderTop: 1, borderColor: 'divider' },
    } : undefined} expanded={expanded} defaultExpanded={defaultExpanded} onChange={(_, open) => onToggle?.(open)}
    slotProps={{ transition: { unmountOnExit: false } }}>
    <AccordionSummary expandIcon={<span aria-hidden>▾</span>}>
      <Stack direction="row" gap={1.5} alignItems="center" sx={{ width: '100%', pr: 1 }}>
        <Box sx={{ minWidth: 0, flex: 1 }}>
          <Typography fontWeight={650}>{title}</Typography>
          {purpose && <Typography variant="body2" color="text.secondary">{purpose}</Typography>}
          {address && <Typography variant="caption" color="text.secondary" sx={{ overflowWrap: 'anywhere' }}>{address}</Typography>}
          {warning && <Typography variant="caption" color="warning.main" display="block">{warning}</Typography>}
        </Box>
        {savedStatus && <Typography variant="body2" color="text.secondary">{savedStatus}</Typography>}
        {!hideStatus && (
          <Stack direction="row" alignItems="center" gap={0.75} flexShrink={0}>
            {extraStatus}
            <ConnectionStatusIcon state={state} probe={probe} targetLabel={title} />
          </Stack>
        )}
      </Stack>
    </AccordionSummary>
    <AccordionDetails>
      <Stack gap={2}>
        {actions && <Stack direction="row" gap={1} flexWrap="wrap" alignItems="center">{actions}</Stack>}
        {feedback}
        {basic}
        {advanced}
      </Stack>
    </AccordionDetails>
  </Accordion>;
}

export function InfoTip({ text }: { text: string }) {
  return <Tooltip title={<span style={{ whiteSpace: 'pre-line' }}>{text}</span>} arrow placement="top" enterTouchDelay={0}>
    <Box
      component="span"
      role="img"
      aria-label="参数说明"
      tabIndex={0}
      sx={{
        display: 'inline-flex',
        alignItems: 'center',
        justifyContent: 'center',
        cursor: 'help',
        color: 'text.secondary',
        p: 0.35,
        borderRadius: '50%',
        outline: 'none',
        '&:hover': { color: 'text.primary', bgcolor: 'action.hover' },
        '&:focus-visible': { boxShadow: (theme) => `0 0 0 2px ${theme.palette.primary.main}` },
      }}
    >
      <Icon name="info" size={16} />
    </Box>
  </Tooltip>;
}
