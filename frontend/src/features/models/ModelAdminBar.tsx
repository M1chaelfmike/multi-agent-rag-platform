import { useState } from 'react';
import { useMutation, useQueryClient } from '@tanstack/react-query';
import {
  Alert, Button, Chip, Dialog, DialogActions, DialogContent, DialogTitle, Stack, TextField,
} from '@mui/material';
import { modelsApi } from '../../api/models';
import type { AdminSessionStatus } from '../../api/types';
import { ErrorState, Icon } from '../../components/ui';
import { scope } from '../../hooks/useQueries';

export function ModelAdminBar({
  session,
  bootstrap = false,
}: {
  session?: AdminSessionStatus;
  onLocked?: () => void;
  bootstrap?: boolean;
}) {
  if (!session) return null;
  if (bootstrap) return <LegacyTokenAdminBar session={session} />;
  return session.authenticated ? (
    <Chip
      size="small"
      color="success"
      icon={<Icon name="shieldCheck" size={14} />}
      label={`超级管理员已授权 · ${session.actor ?? ''}`}
      variant="outlined"
    />
  ) : (
    <Chip
      size="small"
      icon={<Icon name="lock" size={14} />}
      label="配置修改仅限 SUPER_ADMIN"
      variant="outlined"
    />
  );
}

function LegacyTokenAdminBar({
  session,
  onLocked,
}: {
  session?: AdminSessionStatus;
  onLocked?: () => void;
}) {
  const client = useQueryClient();
  const [dialogOpen, setDialogOpen] = useState(false);
  const [tokenInput, setTokenInput] = useState('');

  const unlock = useMutation({
    mutationFn: (token: string) => modelsApi.unlockAdmin(token),
    retry: false,
    onSuccess: (next) => {
      // Immediately wipe credential input from React state once HttpOnly session cookie is issued.
      setTokenInput('');
      setDialogOpen(false);
      client.setQueryData(scope.adminSession, next);
      void client.invalidateQueries({ queryKey: scope.models });
    },
  });

  const lock = useMutation({
    mutationFn: () => modelsApi.lockAdmin(),
    retry: false,
    onSuccess: (next) => {
      client.setQueryData(scope.adminSession, next);
      // Canonical management views may include hidden model configuration.
      client.removeQueries({ queryKey: scope.canonicalModels });
      onLocked?.();
      void client.invalidateQueries({ queryKey: scope.models });
    },
  });

  if (!session) return null;

  if (!session.configured) {
    return (
      <Chip
        size="small"
        icon={<Icon name="lock" size={14} />}
        label="模型管理未开启（服务端未配置管理凭据）"
        variant="outlined"
      />
    );
  }

  return (
    <>
      <Stack direction="row" gap={1} alignItems="center" flexWrap="wrap">
        {session.authenticated ? (
          <>
            <Chip
              size="small"
              color="success"
              icon={<Icon name="unlock" size={14} />}
              label={`Bootstrap 机器会话已解锁 · ${session.actor ?? 'operator'}`}
            />
            {session.auth_mode === 'session' && (
              <Button
                size="small"
                variant="outlined"
                disabled={lock.isPending}
                onClick={() => lock.mutate()}
              >
                {lock.isPending ? '正在锁定…' : '锁定 Bootstrap 会话'}
              </Button>
            )}
          </>
        ) : (
          <Button
            size="small"
            variant="outlined"
            startIcon={<Icon name="lock" size={15} />}
            onClick={() => {
              unlock.reset();
              setTokenInput('');
              setDialogOpen(true);
            }}
          >
            解锁管理操作
          </Button>
        )}
      </Stack>

      <Dialog
        open={dialogOpen}
        onClose={unlock.isPending ? undefined : () => { setTokenInput(''); setDialogOpen(false); }}
        fullWidth
        maxWidth="xs"
      >
        <DialogTitle>Bootstrap 机器凭据</DialogTitle>
        <Stack
          component="form"
          onSubmit={(event) => {
            event.preventDefault();
            if (!tokenInput.trim()) return;
            unlock.mutate(tokenInput.trim());
          }}
        >
          <DialogContent>
            <Stack gap={1.5}>
              <Alert severity="info">
                输入部署端配置的 Bootstrap 机器凭据以完成首次数据库初始化。该机器会话不能访问常规系统配置接口，也不能替代 SUPER_ADMIN 人类身份。
              </Alert>
              <TextField
                autoFocus
                type="password"
                label="Bootstrap Token"
                value={tokenInput}
                onChange={(event) => setTokenInput(event.target.value)}
                autoComplete="off"
                inputProps={{ maxLength: 512 }}
                disabled={unlock.isPending}
                required
              />
              {unlock.isError && <ErrorState error={unlock.error} />}
            </Stack>
          </DialogContent>
          <DialogActions>
            <Button
              onClick={() => { setTokenInput(''); setDialogOpen(false); }}
              disabled={unlock.isPending}
            >
              取消
            </Button>
            <Button
              type="submit"
              variant="contained"
              disabled={!tokenInput.trim() || unlock.isPending}
            >
              {unlock.isPending ? '正在校验…' : '解锁'}
            </Button>
          </DialogActions>
        </Stack>
      </Dialog>
    </>
  );
}
