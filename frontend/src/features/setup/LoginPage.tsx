import { useState } from 'react';
import { useMutation, useQueryClient } from '@tanstack/react-query';
import {
  Alert, Box, Button, IconButton, InputAdornment, Paper, Stack, TextField, Typography,
} from '@mui/material';
import { useLocation, useNavigate } from 'react-router-dom';
import { ApiError } from '../../api/client';
import { authApi } from '../../api/users';
import { Icon } from '../../components/ui';
import { authQueryKey } from '../../hooks/useAuth';

function loginError(error: unknown) {
  if (error instanceof ApiError) {
    if (error.status === 401 || error.status === 403) {
      return '工号或密码错误，或账号当前不可用。';
    }
    if (error.status === 429) return '尝试过于频繁，请稍后再试。';
  }
  return error instanceof Error ? error.message : '登录失败，请稍后重试。';
}

export function LoginPage() {
  const navigate = useNavigate();
  const location = useLocation();
  const client = useQueryClient();
  const [employeeId, setEmployeeId] = useState('');
  const [password, setPassword] = useState('');
  const [visible, setVisible] = useState(false);
  const changed = Boolean((location.state as { changed?: boolean } | null)?.changed);

  const login = useMutation({
    mutationFn: async () => {
      await authApi.login(employeeId.trim(), password);
      return authApi.session();
    },
    onSuccess: (session) => {
      setPassword('');
      client.setQueryData(authQueryKey, session);
      const from = (location.state as { from?: string } | null)?.from;
      const target = from?.startsWith('/') && !from.startsWith('//') ? from : '/';
      navigate(target, { replace: true });
    },
  });

  return <Box component="main" sx={{
    minHeight: '100vh', display: 'grid', placeItems: 'center', px: 2, py: 4,
    background: 'linear-gradient(155deg, #f7f8fb 0%, #eeecff 100%)',
  }}>
    <Paper variant="outlined" sx={{ width: '100%', maxWidth: 430, p: { xs: 2.5, sm: 3.5 }, borderRadius: 2.25 }}>
      <Stack gap={2.4}>
        <Stack direction="row" gap={1.5} alignItems="center">
          <Box className="metric-icon" sx={{ width: 42, height: 42 }}><Icon name="studio" size={22} /></Box>
          <Box>
            <Typography component="h1" variant="h5" fontWeight={760}>CDP V5 内部工作台</Typography>
            <Typography color="text.secondary" variant="body2">使用内部员工工号登录</Typography>
          </Box>
        </Stack>
        {changed && <Alert severity="success">密码已更新，请使用新密码重新登录。</Alert>}
        {login.isError && <Alert severity="error">{loginError(login.error)}</Alert>}
        <Stack component="form" gap={1.7} onSubmit={(event) => {
          event.preventDefault();
          if (employeeId.trim() && password && !login.isPending) login.mutate();
        }}>
          <TextField
            autoFocus
            required
            fullWidth
            label="员工工号"
            value={employeeId}
            onChange={(event) => setEmployeeId(event.target.value)}
            autoComplete="username"
            inputProps={{ maxLength: 80, spellCheck: false }}
            disabled={login.isPending}
          />
          <TextField
            required
            fullWidth
            label="密码"
            type={visible ? 'text' : 'password'}
            value={password}
            onChange={(event) => setPassword(event.target.value)}
            autoComplete="current-password"
            inputProps={{ maxLength: 256 }}
            disabled={login.isPending}
            slotProps={{
              input: {
                endAdornment: <InputAdornment position="end">
                  <IconButton
                    aria-label={visible ? '隐藏密码' : '显示密码'}
                    onClick={() => setVisible((value) => !value)}
                    edge="end"
                    disabled={login.isPending}
                  >
                    <Icon name={visible ? 'visibilityOff' : 'visibility'} size={18} />
                  </IconButton>
                </InputAdornment>,
              },
            }}
          />
          <Button
            type="submit"
            variant="contained"
            size="large"
            fullWidth
            loading={login.isPending}
            disabled={!employeeId.trim() || !password}
          >
            登录
          </Button>
        </Stack>
        <Typography variant="caption" color="text.secondary" textAlign="center">
          账号由管理员统一创建；如需重置账号，请联系管理员。
        </Typography>
      </Stack>
    </Paper>
  </Box>;
}
