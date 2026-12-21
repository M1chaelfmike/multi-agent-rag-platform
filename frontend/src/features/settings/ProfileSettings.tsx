import { Chip, Stack, Typography } from '@mui/material';
import { roleLabel } from '../../api/users';
import { PageHeader, Panel } from '../../components/ui';
import { useAuth } from '../../hooks/useAuth';
import { PasswordChangeForm } from './PasswordChangeForm';

export function ProfileSettings() {
  const user = useAuth();
  return <>
    <PageHeader title="个人设置" description="仅提供当前账号的密码修改。" />
    <Stack gap={2} sx={{ maxWidth: 680 }}>
      <Panel title="账号信息">
        <Stack className="panel-body" gap={1.25}>
          <Stack direction="row" justifyContent="space-between" gap={2}>
            <Typography color="text.secondary">员工工号</Typography>
            <Typography className="mono">{user.employee_id}</Typography>
          </Stack>
          <Stack direction="row" justifyContent="space-between" gap={2}>
            <Typography color="text.secondary">姓名</Typography>
            <Typography>{user.name}</Typography>
          </Stack>
          <Stack direction="row" justifyContent="space-between" gap={2} alignItems="center">
            <Typography color="text.secondary">用户身份</Typography>
            <Chip size="small" label={roleLabel[user.role]} />
          </Stack>
        </Stack>
      </Panel>
      <PasswordChangeForm />
    </Stack>
  </>;
}
