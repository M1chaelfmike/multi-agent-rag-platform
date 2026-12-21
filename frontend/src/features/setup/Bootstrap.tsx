import { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { Alert, Box, Button, Container, MenuItem, Paper, Stack, TextField, Typography } from '@mui/material';
import { Navigate, Outlet, useLocation } from 'react-router-dom';
import { api, ApiError } from '../../api/client';
import { ConfirmDialog, LoadingState } from '../../components/ui';
import { useAdminSession } from '../../hooks/useQueries';
import { ServiceSummary, InfoGrid } from '../settings/ServiceSummary';
import type { ProbeResult } from '../settings/ServiceConfigCard';
import { LastCheck, type Check, actionRow } from '../settings/ConfigurationFeedback';
import { ModelAdminBar } from '../models/ModelAdminBar';

type Action = 'initialize' | 'migrate' | 'reuse';
type Inspection = { state: string; code?: string; revision?: string; target_revision?: string; action?: Action; proof?: string };
type Status = Inspection & { server_version?: number | null; source: 'bootstrap' | 'deployment'; configured: boolean; database_ready: boolean | null; business_ready: boolean | null };
const actions: Record<Action, { label: string; description: string }> = {
  initialize: { label: '保存并初始化', description: '在已检查的空数据库中执行项目迁移，创建系统所需的表。' },
  migrate: { label: '确认迁移并保存', description: '升级已识别的项目数据库。请先确认已备份目标数据库。' },
  reuse: { label: '继续并复用', description: '保存连接配置并复用兼容的 Schema，保留数据库中的现有数据。' },
};
const errors: Record<string, string> = {
  BOOTSTRAP_INVALID: '已保存的配置文件或密码文件不可读，请在部署端检查文件和权限。',
  BOOTSTRAP_REPLACED: '部署端的连接配置已变更，请按维护流程恢复原配置。',
  BOOTSTRAP_WRITE_FAILED: '配置未保存，请检查持久化目录权限后重新测试。如果 Schema 已就绪，可以直接复用。',
  CREDENTIAL_MASTER_KEY_MISSING: '此数据库已绑定凭据主密钥。请从备份恢复对应密钥后再继续。',
  CREDENTIAL_MASTER_KEY_MISMATCH: '持久卷中的凭据主密钥与此数据库不匹配。',
  CREDENTIAL_MASTER_KEY_INVALID: '凭据主密钥文件或权限无效，请检查部署目录。',
  CREDENTIAL_KEY_VERSION_UNSUPPORTED: '此数据库要求当前版本不支持的凭据密钥版本。',
  DATABASE_AUTH_FAILED: 'PostgreSQL 用户名或密码错误。',
  DATABASE_CONNECTION_FAILED: '无法连接 PostgreSQL，请检查网络、主机和端口。',
  DATABASE_INITIALIZATION_FAILED: '初始化未完成。请检查数据库状态后重新测试。',
  DATABASE_MIGRATION_PERMISSION_REQUIRED: '该用户没有创建或迁移 Schema 所需的权限。',
  DATABASE_NEWER_REVISION: '数据库版本高于当前应用支持的版本。',
  DATABASE_NOT_FOUND: '目标数据库不存在，请先由数据库管理员创建。',
  DATABASE_RETEST_REQUIRED: '连接测试已过期，或目标状态已变化。请重新测试。',
  DATABASE_RUNTIME_PERMISSION_REQUIRED: '该用户没有运行项目所需的表或序列权限。',
  DATABASE_SCHEMA_MISMATCH: '项目表结构不完整，或与记录的版本不一致。',
  DATABASE_SCHEMA_PERMISSION_REQUIRED: '该用户没有检查目标 Schema 的权限。',
  DATABASE_TARGET_DENIED: '该主机、端口或解析地址不在部署端允许的数据库范围内。',
  DATABASE_TARGET_UNSAFE: '请选择可写的业务数据库和非超级用户角色。',
  DATABASE_TLS_FAILED: 'TLS 连接失败，请检查 SSL Mode 和服务端证书。',
  DATABASE_UNKNOWN_REVISION: '应用无法识别目标数据库的版本。',
  DATABASE_UNKNOWN_SCHEMA: '目标 Schema 包含无法识别的对象，初始化已阻止。',
  DATABASE_VERSION_UNSUPPORTED: '目标 PostgreSQL 版本低于项目要求。',
  INITIALIZING: '已有初始化正在执行。',
  SETUP_INPUT_INVALID: '请检查连接字段的格式和长度。',
  SETUP_LOCKED: '首次安装已完成，连接配置已锁定。',
  SETUP_RATE_LIMITED: '请求过于频繁，请稍后重试。',
};

function errorText(error: unknown) {
  if (error instanceof ApiError && typeof error.detail === 'string') return errors[error.detail] ?? error.message;
  return error instanceof Error ? error.message : '服务请求失败。';
}

export function useBootstrapStatus(diagnostics = false) {
  return useQuery({ queryKey: diagnostics ? ['settings', 'database-status'] : ['bootstrap-status'], refetchInterval: 3000, retry: false,
    queryFn: async ({ signal }) => {
      try {
        return await api<Status>(diagnostics ? '/settings/database-status' : '/setup/status', { signal });
      } catch (error) {
        if (error instanceof ApiError && error.status === 404) {
          return { state: 'DATABASE_READY', source: 'deployment', configured: true, database_ready: null, business_ready: true } as const;
        }
        throw error;
      }
    } });
}

export function BootstrapGate() {
  const status = useBootstrapStatus();
  const setupPage = useLocation().pathname === '/setup';
  if (status.isPending) return <LoadingState />;
  if (status.isError) return <SetupFrame><Alert severity="error" action={
    <Button color="inherit" onClick={() => { void status.refetch(); }}>重试</Button>
  }>{errorText(status.error)}</Alert></SetupFrame>;
  if (status.data.database_ready === false) {
    return setupPage ? <SetupFrame><SetupState status={status.data} refresh={() => { void status.refetch(); }} /></SetupFrame>
      : <Navigate to="/setup" replace />;
  }
  return setupPage ? <Navigate to="/" replace /> : <Outlet />;
}

function SetupFrame({ children }: { children: React.ReactNode }) {
  return <Container maxWidth="sm" sx={{ py: { xs: 3, sm: 6 } }}>
    <Paper variant="outlined" sx={{ p: { xs: 2, sm: 3 } }}>
      <Stack gap={2}>
        <Typography component="h1" variant="h5">PostgreSQL 首次设置</Typography>
        {children}
      </Stack>
    </Paper>
  </Container>;
}

function SetupState({ status, refresh }: { status: Status; refresh: () => void }) {
  const admin = useAdminSession();
  const readyToEdit = status.state === 'SETUP_REQUIRED';
  return <>
    <ModelAdminBar session={admin.data} bootstrap />
    {admin.isError && <Alert severity="error">{errorText(admin.error)}</Alert>}
    {admin.data?.authenticated && (readyToEdit || status.state === 'INITIALIZING') &&
      <SetupForm refresh={refresh} initializing={status.state === 'INITIALIZING'} />}
    {readyToEdit && !admin.data?.authenticated && <Alert severity="info">解锁管理会话后配置 PostgreSQL。</Alert>}
    {status.state === 'INITIALIZING' && <Alert severity="info">正在完成数据库初始化…</Alert>}
    {status.configured && <Alert severity="error" action={<Button color="inherit" onClick={refresh}>重试检查</Button>}>
      {errors[status.code ?? ''] ?? '已配置的数据库暂未就绪。'} 已保存的连接配置保留。
    </Alert>}
  </>;
}

function SetupForm({ refresh, initializing }: { refresh: () => void; initializing: boolean }) {
  const [draft, setDraft] = useState({ host: '', port: '5432', database: '', username: '', ssl_mode: 'require' });
  const [password, setPassword] = useState('');
  const [result, setResult] = useState<Inspection>();
  const [error, setError] = useState<string>();
  const [operation, setBusy] = useState<'test' | 'initialize'>();
  const busy = operation ?? (initializing ? 'initialize' : undefined);
  const [confirm, setConfirm] = useState(false);
  const action = result?.action;
  const candidate = () => ({ ...draft, host: draft.host.trim(), port: Number(draft.port), password });
  const change = (name: keyof typeof draft, value: string) => {
    setDraft((old) => ({ ...old, [name]: value }));
    setResult(undefined);
    setError(undefined);
  };

  async function test() {
    setBusy('test');
    setResult(undefined);
    setError(undefined);
    try {
      const next = await api<Inspection>('/setup/postgres/test', { body: candidate() });
      setResult(next);
      if (!next.proof) setPassword('');
    } catch (failure) {
      setError(errorText(failure));
      setPassword('');
    } finally {
      setBusy(undefined);
    }
  }

  async function initialize() {
    if (!action || !result?.proof || busy) return;
    setConfirm(false);
    setBusy('initialize');
    setError(undefined);
    try {
      await api('/setup/postgres/initialize', { body: { ...candidate(), action, proof: result.proof }, timeout: 120000 });
    } catch (failure) {
      setError(errorText(failure));
    } finally {
      setPassword('');
      setResult(undefined);
      setBusy(undefined);
      refresh();
    }
  }

  return <Stack component="form" gap={1.5} onSubmit={(event) => { event.preventDefault(); if (!busy) void test(); }}>
    <Box sx={{ display: 'grid', gap: 1.5, gridTemplateColumns: { xs: '1fr', sm: '2fr 1fr' } }}>
      <TextField label="Host / Endpoint" required disabled={Boolean(busy)} value={draft.host} onChange={(event) => change('host', event.target.value)} />
      <TextField label="Port" type="number" required disabled={Boolean(busy)} value={draft.port} onChange={(event) => change('port', event.target.value)} slotProps={{ htmlInput: { min: 1, max: 65535 } }} />
    </Box>
    <TextField label="Database Name" required disabled={Boolean(busy)} value={draft.database} onChange={(event) => change('database', event.target.value)} />
    <TextField label="Username" required disabled={Boolean(busy)} value={draft.username} onChange={(event) => change('username', event.target.value)} />
    <TextField label="Password" required type="password" autoComplete="new-password" disabled={Boolean(busy)} value={password}
      onChange={(event) => { setPassword(event.target.value); setResult(undefined); setError(undefined); }} />
    <TextField select label="SSL Mode" disabled={Boolean(busy)} value={draft.ssl_mode} onChange={(event) => change('ssl_mode', event.target.value)}>
      {['require', 'verify-ca', 'verify-full', 'disable'].map((mode) => <MenuItem key={mode} value={mode}>{mode}</MenuItem>)}
    </TextField>
    {error && <Alert severity="error">{error}</Alert>}
    {result && <Alert severity={action ? 'success' : 'error'}>
      {action ? actions[action].description : errors[result.code ?? ''] ?? '数据库兼容性检查失败。'}
      {result.revision && <div>当前 Revision {result.revision}</div>}
      {result.target_revision && <div>目标 Revision {result.target_revision}</div>}
    </Alert>}
    <Stack direction="row" gap={1} flexWrap="wrap">
      <Button type="submit" variant="outlined" loading={busy === 'test'} disabled={Boolean(busy)}>测试连接</Button>
      {action && <Button variant="contained" loading={busy === 'initialize'} disabled={Boolean(busy)} onClick={() => setConfirm(true)}>{actions[action].label}</Button>}
    </Stack>
    {action && confirm && <ConfirmDialog title={actions[action].label} detail={actions[action].description}
      confirm={actions[action].label} onClose={() => setConfirm(false)} onConfirm={() => { void initialize(); }} />}
  </Stack>;
}

export function BootstrapDatabaseCard({ detail }: { detail: ReturnType<typeof useBootstrapStatus> }) {
  const status = detail.isError || detail.data?.source !== 'bootstrap' ? undefined : detail.data;
  const version = status?.server_version;
  const revision = status?.revision;
  const connected = status?.database_ready === true ? '已连接'
    : status?.state === 'DATABASE_UNREACHABLE' ? '连接失败' : '未知';
  const initialized = status?.configured && status.database_ready ? '已初始化'
    : status?.state === 'SETUP_REQUIRED' ? '未初始化' : '未就绪';
  const [running, setRunning] = useState(false);
  const [check, setCheck] = useState<Check>();
  const identity = JSON.stringify([connected, revision, version]);
  async function diagnose() {
    setRunning(true);
    try {
      const result = await api<ProbeResult>('/settings/connections/database', { method: 'POST' });
      setCheck({ at: Date.now(), revision: identity, failed: result.status !== 'ok',
        note: result.status !== 'ok' ? '请核对当前数据库连接及权限。' : undefined });
    } catch {
      setCheck({ at: Date.now(), revision: identity, failed: true, note: '诊断请求失败，请检查网络与管理会话。' });
    } finally {
      setRunning(false);
    }
  }
  return <ServiceSummary name="database" state={detail.isPending ? '加载中' : status ? connected : '状态不可用'}
    check={check} revision={identity} running={running}>
      {detail.isPending && <LoadingState />}
      {detail.isError && <Alert severity="error">无法读取数据库状态</Alert>}
      {status && <Stack gap={1.5}>
        <InfoGrid values={{ 连接状态: connected, 初始化状态: initialized, 配置方式: '启动配置',
            PostgreSQL版本: version && version >= 100000 ? Math.floor(version / 10000) + '.' + version % 10000 : '未知',
            'Schema 版本': revision ?? '未知' }} />
        <LastCheck check={check} running={running} revision={identity} />
        <Stack direction="row" sx={actionRow}>
          <Button variant="outlined" loading={running} onClick={diagnose}>测试连接</Button>
        </Stack>
      </Stack>}
  </ServiceSummary>;
}
