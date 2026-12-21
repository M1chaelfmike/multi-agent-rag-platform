import { useDeferredValue, useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import {
  Alert, Button, Chip, Dialog, DialogActions, DialogContent, DialogTitle,
  MenuItem, Snackbar, Stack, TextField, Typography,
} from '@mui/material';
import { ApiError } from '../../api/client';
import {
  accountStatusLabel,
  roleLabel,
  usersApi,
  type AccountStatus,
  type AuthSession,
  type CreateUserInput,
  type UpdateUserInput,
  type UserRecord,
  type UserRole,
} from '../../api/users';
import {
  ActionIconButton, ConfirmDialog, DataTable, ErrorState, Icon, PageHeader, Pagination,
  Panel, QueryStatus, StatusChip, formatDate,
} from '../../components/ui';
import { authQueryKey, useAuth } from '../../hooks/useAuth';

const PAGE_SIZE = 12;

function RoleChip({ role }: { role: UserRole }) {
  const color = role === 'SUPER_ADMIN' ? 'warning' : role === 'ADMIN' ? 'primary' : 'default';
  return <Chip size="small" color={color} variant={role === 'USER' ? 'outlined' : 'filled'} label={roleLabel[role]} />;
}

function UserFormDialog({
  user,
  currentUser,
  onClose,
  onSaved,
}: {
  user?: UserRecord;
  currentUser: AuthSession;
  onClose: () => void;
  onSaved: (user: UserRecord, changedSelf: boolean) => void;
}) {
  const editing = Boolean(user);
  const canChooseRole = currentUser.role === 'SUPER_ADMIN';
  const [employeeId, setEmployeeId] = useState(user?.employee_id ?? '');
  const [name, setName] = useState(user?.name ?? '');
  const [role, setRole] = useState<'USER' | 'ADMIN'>(user?.role === 'ADMIN' ? 'ADMIN' : 'USER');
  const [password, setPassword] = useState('');
  const [confirmPassword, setConfirmPassword] = useState('');
  const [localError, setLocalError] = useState('');

  const save = useMutation({
    mutationFn: async () => {
      setLocalError('');
      if (!/^[A-Za-z0-9_.-]{1,80}$/.test(employeeId.trim())) {
        throw new Error('工号只能包含字母、数字、下划线、点和连字符，且不超过 80 个字符。');
      }
      if (!name.trim() || name.trim().length > 120) {
        throw new Error('姓名必填，且不超过 120 个字符。');
      }
      if (!editing) {
        if (password.length < 12 || password.length > 256 || !password.trim()) {
          throw new Error('初始密码需为 12–256 个字符，且不能全部为空白。');
        }
        if (password !== confirmPassword) throw new Error('两次输入的密码不一致。');
        const body: CreateUserInput = {
          employee_id: employeeId.trim(),
          name: name.trim(),
          role,
          password,
          password_confirm: confirmPassword,
        };
        return usersApi.create(body);
      }
      const body: UpdateUserInput = { name: name.trim() };
      if (canChooseRole) body.role = role;
      return usersApi.update(user!.user_id, body);
    },
    onSuccess: (record) => {
      setPassword('');
      setConfirmPassword('');
      onSaved(record, Boolean(user && user.user_id === currentUser.principal_id));
    },
    onError: (error) => {
      if (!(error instanceof ApiError) && error instanceof Error) setLocalError(error.message);
    },
  });

  return <Dialog open onClose={save.isPending ? undefined : onClose} fullWidth maxWidth="sm">
    <DialogTitle>{editing ? '编辑用户' : '创建用户'}</DialogTitle>
    <Stack component="form" onSubmit={(event) => {
      event.preventDefault();
      if (!save.isPending) save.mutate();
    }}>
      <DialogContent>
        <Stack gap={1.7}>
          <TextField
            required
            label="员工工号"
            value={employeeId}
            onChange={(event) => { setEmployeeId(event.target.value); setLocalError(''); save.reset(); }}
            disabled={editing || save.isPending}
            helperText={editing ? '员工工号创建后永久不可修改。' : '数据库级唯一；已删除账号的工号不会重新分配。'}
            inputProps={{ maxLength: 80, spellCheck: false }}
          />
          <TextField
            required
            label="姓名"
            value={name}
            onChange={(event) => { setName(event.target.value); setLocalError(''); save.reset(); }}
            disabled={save.isPending}
            inputProps={{ maxLength: 120 }}
          />
          {canChooseRole && <TextField
            select
            required
            label="用户身份"
            value={role}
            onChange={(event) => { setRole(event.target.value as 'USER' | 'ADMIN'); setLocalError(''); save.reset(); }}
            disabled={save.isPending}
            helperText="管理员不会因身份自动获得知识库或文档权限。"
          >
            <MenuItem value="USER">普通用户</MenuItem>
            <MenuItem value="ADMIN">管理员</MenuItem>
          </TextField>}
          {!editing && <>
            <TextField
              required
              type="password"
              label="初始密码"
              autoComplete="new-password"
              value={password}
              onChange={(event) => { setPassword(event.target.value); setLocalError(''); save.reset(); }}
              helperText="12–256 个字符"
              disabled={save.isPending}
            />
            <TextField
              required
              type="password"
              label="确认初始密码"
              autoComplete="new-password"
              value={confirmPassword}
              onChange={(event) => { setConfirmPassword(event.target.value); setLocalError(''); save.reset(); }}
              disabled={save.isPending}
            />
          </>}
          {localError && <Alert severity="error">{localError}</Alert>}
          {save.isError && !localError && <ErrorState error={save.error} />}
        </Stack>
      </DialogContent>
      <DialogActions>
        <Button onClick={onClose} disabled={save.isPending}>取消</Button>
        <Button type="submit" variant="contained" loading={save.isPending}>
          {editing ? '保存修改' : '创建用户'}
        </Button>
      </DialogActions>
    </Stack>
  </Dialog>;
}

function ResetPasswordDialog({
  user,
  onClose,
  onSuccess,
}: {
  user: UserRecord;
  onClose: () => void;
  onSuccess: () => void;
}) {
  const [password, setPassword] = useState('');
  const [confirmPassword, setConfirmPassword] = useState('');
  const [localError, setLocalError] = useState('');
  const reset = useMutation({
    mutationFn: () => {
      setLocalError('');
      if (password.length < 12 || password.length > 256 || !password.trim()) {
        throw new Error('新密码需为 12–256 个字符，且不能全部为空白。');
      }
      if (password !== confirmPassword) throw new Error('两次输入的新密码不一致。');
      return usersApi.resetPassword(user.user_id, password, confirmPassword);
    },
    onSuccess: () => {
      setPassword('');
      setConfirmPassword('');
      onSuccess();
    },
    onError: (error) => {
      if (!(error instanceof ApiError) && error instanceof Error) setLocalError(error.message);
    },
  });
  return <Dialog open onClose={reset.isPending ? undefined : onClose} fullWidth maxWidth="xs">
    <DialogTitle>重置密码 · {user.name}</DialogTitle>
    <Stack component="form" onSubmit={(event) => {
      event.preventDefault();
      if (!reset.isPending) reset.mutate();
    }}>
      <DialogContent>
        <Stack gap={1.6}>
          <Alert severity="info">重置后，该用户的旧密码和全部现有会话会立即失效。</Alert>
          <TextField
            required
            type="password"
            label="新密码"
            autoComplete="new-password"
            value={password}
            onChange={(event) => { setPassword(event.target.value); setLocalError(''); reset.reset(); }}
            helperText="12–256 个字符"
            disabled={reset.isPending}
          />
          <TextField
            required
            type="password"
            label="确认新密码"
            autoComplete="new-password"
            value={confirmPassword}
            onChange={(event) => { setConfirmPassword(event.target.value); setLocalError(''); reset.reset(); }}
            disabled={reset.isPending}
          />
          {localError && <Alert severity="error">{localError}</Alert>}
          {reset.isError && !localError && <ErrorState error={reset.error} />}
        </Stack>
      </DialogContent>
      <DialogActions>
        <Button onClick={onClose} disabled={reset.isPending}>取消</Button>
        <Button type="submit" variant="contained" loading={reset.isPending}>确认重置</Button>
      </DialogActions>
    </Stack>
  </Dialog>;
}

export function UserManagement() {
  const currentUser = useAuth();
  const client = useQueryClient();
  const [page, setPage] = useState(1);
  const [employeeSearch, setEmployeeSearch] = useState('');
  const [nameSearch, setNameSearch] = useState('');
  const [roleFilter, setRoleFilter] = useState<UserRole | ''>('');
  const [statusFilter, setStatusFilter] = useState<AccountStatus | ''>('');
  const employeeQuery = useDeferredValue(employeeSearch.trim());
  const nameQuery = useDeferredValue(nameSearch.trim());
  const [formUser, setFormUser] = useState<UserRecord | 'new' | null>(null);
  const [statusTarget, setStatusTarget] = useState<{ user: UserRecord; next: 'ACTIVE' | 'DISABLED' } | null>(null);
  const [deleteTarget, setDeleteTarget] = useState<UserRecord | null>(null);
  const [resetTarget, setResetTarget] = useState<UserRecord | null>(null);
  const [confidentialTarget, setConfidentialTarget] = useState<UserRecord | null>(null);
  const [notice, setNotice] = useState('');
  const canManageConfidential = currentUser.role === 'SUPER_ADMIN'
    || (currentUser.role === 'ADMIN' && currentUser.can_view_confidential === true);

  const query = useQuery({
    queryKey: ['users', 'list', page, employeeQuery, nameQuery, roleFilter, statusFilter],
    queryFn: ({ signal }) => usersApi.list({
      employee_id: employeeQuery,
      name: nameQuery,
      role: roleFilter,
      status: statusFilter,
      offset: (page - 1) * PAGE_SIZE,
      limit: PAGE_SIZE,
    }, signal),
  });

  const statusChange = useMutation({
    mutationFn: ({ user, next }: { user: UserRecord; next: 'ACTIVE' | 'DISABLED' }) =>
      usersApi.updateStatus(user.user_id, next),
    onSuccess: (user) => {
      setStatusTarget(null);
      setNotice(user.status === 'ACTIVE' ? '账号已启用。' : '账号已停用，旧会话已失效。');
      void client.invalidateQueries({ queryKey: ['users'] });
    },
  });

  const removeUser = useMutation({
    mutationFn: (user: UserRecord) => usersApi.remove(user.user_id),
    onSuccess: () => {
      setDeleteTarget(null);
      setNotice('账号已逻辑删除，历史业务归属会显示为「账号已删除」。');
      void client.invalidateQueries({ queryKey: ['users'] });
    },
  });

  const changeConfidential = useMutation({
    mutationFn: (user: UserRecord) => usersApi.setConfidential(
      user.user_id,
      !user.can_view_confidential,
      user.can_view_confidential,
    ),
    onSuccess: (result) => {
      setConfidentialTarget(null);
      setNotice(result.can_view_confidential ? '已授予保密查看资格。' : '已撤销保密查看资格。');
      void client.invalidateQueries({ queryKey: ['users'] });
    },
  });

  function saved(user: UserRecord, changedSelf: boolean) {
    setFormUser(null);
    setNotice(formUser === 'new' ? '用户已创建。' : '用户信息已更新。');
    void client.invalidateQueries({ queryKey: ['users'] });
    if (changedSelf) void client.invalidateQueries({ queryKey: authQueryKey });
    if (user.status === 'DELETED') setPage(1);
  }

  const items = query.data?.items ?? [];
  return <>
    <PageHeader
      title="用户管理"
      description="管理内部员工账号、身份与生命周期。所有授权均由服务端校验。"
      actions={<Button
        variant="contained"
        startIcon={<Icon name="plus" size={17} />}
        onClick={() => setFormUser('new')}
      >创建用户</Button>}
    />
    <Panel>
      <Stack className="panel-body" direction={{ xs: 'column', md: 'row' }} gap={1.5} flexWrap="wrap">
        <TextField
          label="工号搜索"
          value={employeeSearch}
          onChange={(event) => { setEmployeeSearch(event.target.value); setPage(1); }}
          inputProps={{ maxLength: 80 }}
          sx={{ minWidth: { md: 190 }, flex: '1 1 190px' }}
        />
        <TextField
          label="姓名搜索"
          value={nameSearch}
          onChange={(event) => { setNameSearch(event.target.value); setPage(1); }}
          inputProps={{ maxLength: 120 }}
          sx={{ minWidth: { md: 190 }, flex: '1 1 190px' }}
        />
        {currentUser.role === 'SUPER_ADMIN' && <TextField
          select
          label="用户身份"
          value={roleFilter}
          onChange={(event) => { setRoleFilter(event.target.value as UserRole | ''); setPage(1); }}
          sx={{ minWidth: 150 }}
        >
          <MenuItem value="">全部身份</MenuItem>
          <MenuItem value="USER">普通用户</MenuItem>
          <MenuItem value="ADMIN">管理员</MenuItem>
        </TextField>}
        <TextField
          select
          label="账号状态"
          value={statusFilter}
          onChange={(event) => { setStatusFilter(event.target.value as AccountStatus | ''); setPage(1); }}
          sx={{ minWidth: 145 }}
        >
          <MenuItem value="">全部状态</MenuItem>
          {(['ACTIVE', 'DISABLED', 'DELETED'] as const).map((status) =>
            <MenuItem key={status} value={status}>{accountStatusLabel[status]}</MenuItem>)}
        </TextField>
      </Stack>
      <QueryStatus query={query} />
      {query.data && <>
        <DataTable
          headers={['工号', '姓名', '用户身份', '账号状态', '创建时间', '最近登录', '操作']}
          rows={items.map((user) => {
            const deleted = user.status === 'DELETED';
            const disableActions = deleted;
            return {
              id: user.user_id,
              cells: [
                <Typography className="mono wrap" fontWeight={650}>{user.employee_id}</Typography>,
                <Typography className="wrap">{user.name}</Typography>,
                <RoleChip role={user.role} />,
                <StatusChip value={user.status} />,
                formatDate(user.created_at),
                formatDate(user.last_login_at),
                <Stack direction="row" gap={0.25} justifyContent="flex-end">
                  <ActionIconButton
                    icon="edit"
                    label={`编辑用户 ${user.employee_id}`}
                    tooltip="编辑用户"
                    disabled={disableActions}
                    onClick={() => setFormUser(user)}
                  />
                  <ActionIconButton
                    icon={user.status === 'ACTIVE' ? 'lock' : 'unlock'}
                    label={user.status === 'ACTIVE' ? `停用用户 ${user.employee_id}` : `启用用户 ${user.employee_id}`}
                    tooltip={user.status === 'ACTIVE' ? '停用账号' : '启用账号'}
                    disabled={disableActions}
                    onClick={() => setStatusTarget({
                      user,
                      next: user.status === 'ACTIVE' ? 'DISABLED' : 'ACTIVE',
                    })}
                  />
                  <ActionIconButton
                    icon="key"
                    label={`重置密码 ${user.employee_id}`}
                    tooltip="重置密码"
                    disabled={disableActions}
                    onClick={() => setResetTarget(user)}
                  />
                  <ActionIconButton
                    icon="trash"
                    color="error"
                    label={`删除用户 ${user.employee_id}`}
                    tooltip="逻辑删除账号"
                    disabled={disableActions}
                    onClick={() => setDeleteTarget(user)}
                  />
                  {canManageConfidential && <ActionIconButton
                    icon="shieldCheck"
                    label={`${user.can_view_confidential ? '撤销' : '授予'}保密资格 ${user.employee_id}`}
                    tooltip={user.can_view_confidential ? '撤销保密查看资格' : '授予保密查看资格'}
                    color={user.can_view_confidential ? 'warning' : 'default'}
                    disabled={disableActions}
                    onClick={() => {
                      changeConfidential.reset();
                      setConfidentialTarget(user);
                    }}
                  />}
                </Stack>,
              ],
            };
          })}
          empty="没有符合条件的用户"
        />
        <Pagination page={page} size={PAGE_SIZE} total={query.data.total} onChange={setPage} />
      </>}
    </Panel>

    {formUser && <UserFormDialog
      key={formUser === 'new' ? 'new' : formUser.user_id}
      user={formUser === 'new' ? undefined : formUser}
      currentUser={currentUser}
      onClose={() => setFormUser(null)}
      onSaved={saved}
    />}
    {resetTarget && <ResetPasswordDialog
      user={resetTarget}
      onClose={() => setResetTarget(null)}
      onSuccess={() => {
        setResetTarget(null);
        setNotice('密码已重置，该用户的旧会话已失效。');
        void client.invalidateQueries({ queryKey: ['users'] });
      }}
    />}
    {statusTarget && <ConfirmDialog
      title={statusTarget.next === 'DISABLED' ? '停用账号' : '启用账号'}
      detail={
        <Typography>
          {statusTarget.next === 'DISABLED'
            ? `停用「${statusTarget.user.name}」（${statusTarget.user.employee_id}）后，该账号将无法登录，全部现有会话立即失效。`
            : `启用「${statusTarget.user.name}」（${statusTarget.user.employee_id}）后，该账号可重新登录。`}
        </Typography>
      }
      confirm={statusTarget.next === 'DISABLED' ? '确认停用' : '确认启用'}
      danger={statusTarget.next === 'DISABLED'}
      pending={statusChange.isPending}
      error={statusChange.error}
      onClose={() => { setStatusTarget(null); statusChange.reset(); }}
      onConfirm={() => statusChange.mutate(statusTarget)}
    />}
    {deleteTarget && <ConfirmDialog
      title="删除用户"
      danger
      detail={<Stack gap={1}>
        <Typography>确认逻辑删除「{deleteTarget.name}」（{deleteTarget.employee_id}）？</Typography>
        <Typography variant="body2" color="text.secondary">
          删除后不可恢复，工号永久不可重新分配；仅清理该账号在私有知识库中的成员关系，
          知识库、其他成员、文档和任务记录保留，历史归属显示为「账号已删除」。
        </Typography>
      </Stack>}
      confirm="确认删除"
      pending={removeUser.isPending}
      error={removeUser.error}
      onClose={() => { setDeleteTarget(null); removeUser.reset(); }}
      onConfirm={() => removeUser.mutate(deleteTarget)}
    />}
    {confidentialTarget && <ConfirmDialog
      title={confidentialTarget.can_view_confidential ? '撤销保密资格' : '授予保密资格'}
      danger={confidentialTarget.can_view_confidential}
      detail={
        <Typography>
          {confidentialTarget.can_view_confidential
            ? `确认撤销「${confidentialTarget.name}」（${confidentialTarget.employee_id}）的全局保密查看资格？撤销后下一次请求立即生效。`
            : `确认授予「${confidentialTarget.name}」（${confidentialTarget.employee_id}）全局保密查看资格？授权不会自动赋予知识库或文档访问权限。`}
        </Typography>
      }
      confirm={confidentialTarget.can_view_confidential ? '确认撤销' : '确认授予'}
      pending={changeConfidential.isPending}
      error={changeConfidential.error}
      onClose={() => { setConfidentialTarget(null); changeConfidential.reset(); }}
      onConfirm={() => changeConfidential.mutate(confidentialTarget)}
    />}
    <Snackbar open={Boolean(notice)} autoHideDuration={3600} onClose={() => setNotice('')}>
      <Alert severity="success" onClose={() => setNotice('')}>{notice}</Alert>
    </Snackbar>
  </>;
}
