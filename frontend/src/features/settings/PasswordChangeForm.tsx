import { useState } from 'react';
import { useMutation, useQueryClient } from '@tanstack/react-query';
import { Alert, Box, Button, Stack, TextField, Typography } from '@mui/material';
import { useNavigate } from 'react-router-dom';
import { authApi } from '../../api/users';
import { ErrorState, Panel } from '../../components/ui';

export function PasswordChangeForm({ initialAccount }: { initialAccount?: string }) {
  const navigate = useNavigate();
  const client = useQueryClient();
  const [currentPassword, setCurrentPassword] = useState('');
  const [newPassword, setNewPassword] = useState('');
  const [confirmPassword, setConfirmPassword] = useState('');
  const [localError, setLocalError] = useState('');

  const change = useMutation({
    mutationFn: () => authApi.changePassword(currentPassword, newPassword, confirmPassword),
    onSuccess: () => {
      setCurrentPassword('');
      setNewPassword('');
      setConfirmPassword('');
      client.clear();
      navigate('/login', { replace: true, state: { changed: true } });
    },
  });

  const logout = useMutation({
    mutationFn: authApi.logout,
    onSuccess: () => {
      client.clear();
      navigate('/login', { replace: true, state: { exited: true } });
    },
  });

  function submit() {
    setLocalError('');
    if (!currentPassword) {
      setLocalError('请输入当前密码。');
      return;
    }
    if (newPassword.length < 12 || newPassword.length > 256 || !newPassword.trim()) {
      setLocalError('新密码需为 12–256 个字符，且不能全部为空白。');
      return;
    }
    if (initialAccount && currentPassword === newPassword) {
      setLocalError('新密码不能与初始密码相同。');
      return;
    }
    if (newPassword !== confirmPassword) {
      setLocalError('两次输入的新密码不一致。');
      return;
    }
    change.mutate();
  }


  return (
    <Panel title={initialAccount ? '首次登录，请修改初始密码' : '修改自己的密码'}>
      <Stack
        component="form"
        className="panel-body"
        gap={1.6}
        onSubmit={(event) => {
          event.preventDefault();
          if (!change.isPending) submit();
        }}
      >
        {initialAccount && <Alert severity="info">
          当前账号 {initialAccount}。完成密码修改并重新登录后，即可进入工作台。
        </Alert>}
        <Typography variant="body2" color="text.secondary">
          修改成功后，当前账号在其他设备及当前浏览器中的旧会话都会立即失效，需要重新登录。
        </Typography>
        <TextField
          required
          type="password"
          label="当前密码"
          autoComplete="current-password"
          value={currentPassword}
          onChange={(event) => { setCurrentPassword(event.target.value); setLocalError(''); change.reset(); }}
          disabled={change.isPending}
        />
        <TextField
          required
          type="password"
          label="新密码"
          autoComplete="new-password"
          value={newPassword}
          onChange={(event) => { setNewPassword(event.target.value); setLocalError(''); change.reset(); }}
          helperText="12–256 个字符"
          disabled={change.isPending}
        />
        <TextField
          required
          type="password"
          label="确认新密码"
          autoComplete="new-password"
          value={confirmPassword}
          onChange={(event) => { setConfirmPassword(event.target.value); setLocalError(''); change.reset(); }}
          disabled={change.isPending}
        />
        {localError && <Alert severity="error">{localError}</Alert>}
        {change.isError && <ErrorState error={change.error} />}
        {logout.isError && <ErrorState error={logout.error} />}
        <Box sx={{ display: 'flex', gap: 2 }}>
          <Button
            type="submit"
            variant="contained"
            loading={change.isPending}
            disabled={logout.isPending || !currentPassword || !newPassword || !confirmPassword}
          >
            修改密码
          </Button>
          {initialAccount && <Button onClick={() => logout.mutate()} loading={logout.isPending}
            disabled={change.isPending}>退出登录</Button>}
        </Box>
      </Stack>
    </Panel>
  );
}
