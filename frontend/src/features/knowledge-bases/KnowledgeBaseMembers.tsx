import { useDeferredValue, useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import {
  Alert,
  Box,
  Button,
  Checkbox,
  Chip,
  Dialog,
  DialogActions,
  DialogContent,
  DialogTitle,
  Paper,
  Popover,
  Stack,
  TextField,
  Typography,
} from '@mui/material';
import {
  knowledgeApi,
  type KnowledgeLibrary,
  type KnowledgeMember,
  type KnowledgeMemberOption,
} from '../../api/v5Knowledge';
import {
  ActionIconButton,
  EmptyState,
  ErrorState,
  Icon,
  QueryStatus,
} from '../../components/ui';
import { useAuth } from '../../hooks/useAuth';
import { knowledgeKeys, type KnowledgeToastNotice } from './knowledgeBaseUi';

type Notice = KnowledgeToastNotice;

const roleLabels: Record<KnowledgeMember['role'], string> = {
  USER: '普通用户',
  ADMIN: '管理员',
  SUPER_ADMIN: '系统管理员',
};

const roleColors: Record<KnowledgeMember['role'], { color: string; bgcolor: string }> = {
  SUPER_ADMIN: { color: '#6d28d9', bgcolor: '#f3e8ff' },
  ADMIN: { color: '#2563eb', bgcolor: '#eff6ff' },
  USER: { color: '#526174', bgcolor: '#f1f5f9' },
};

function MemberRoleChip({ role }: { role: KnowledgeMember['role'] }) {
  const palette = roleColors[role];
  return <Chip
    size="small"
    variant="outlined"
    label={roleLabels[role]}
    data-role={role}
    sx={{
      height: 22,
      color: palette.color,
      bgcolor: palette.bgcolor,
      borderColor: palette.color,
      fontWeight: 650,
      '& .MuiChip-label': { px: 0.9 },
    }}
  />;
}

function AddMemberDialog({
  kb,
  existing,
  onClose,
  onAdded,
  onError,
}: {
  kb: KnowledgeLibrary;
  existing: Set<string>;
  onClose: () => void;
  onAdded: (count: number) => void;
  onError?: (error: unknown) => void;
}) {
  const auth = useAuth();
  const client = useQueryClient();
  const [query, setQuery] = useState('');
  const deferredQuery = useDeferredValue(query.trim());
  const [selected, setSelected] = useState<Map<string, KnowledgeMemberOption>>(() => new Map());
  const options = useQuery({
    queryKey: knowledgeKeys.memberOptions(auth.principal_id, kb.kb_id, deferredQuery),
    queryFn: ({ signal }) => knowledgeApi.memberOptions(kb.kb_id, deferredQuery || undefined, signal),
  });
  const choices = (options.data?.items ?? []).filter((option) => (
    option.user_id !== auth.principal_id && !existing.has(option.user_id)
  ));
  const add = useMutation({
    mutationFn: (userIds: string[]) => {
      if (!userIds.length) throw new Error('请至少选择一名要加入的启用用户。');
      return knowledgeApi.batchAddMembers(kb.kb_id, {
        rev: kb.rev,
        user_ids: userIds,
      });
    },
    onSuccess: (saved, userIds) => {
      client.setQueryData(knowledgeKeys.library(auth.principal_id, kb.kb_id), saved);
      void client.invalidateQueries({ queryKey: knowledgeKeys.members(auth.principal_id, kb.kb_id) });
      void client.invalidateQueries({
        queryKey: ['v5-knowledge', auth.principal_id, 'member-options', kb.kb_id],
      });
      onAdded(userIds.length);
      onClose();
    },
    onError: (error) => onError?.(error),
  });
  const toggle = (option: KnowledgeMemberOption) => {
    add.reset();
    setSelected((current) => {
      const next = new Map(current);
      if (next.has(option.user_id)) next.delete(option.user_id);
      else next.set(option.user_id, option);
      return next;
    });
  };

  return <Dialog open onClose={add.isPending ? undefined : onClose} fullWidth maxWidth="sm">
    <DialogTitle>加入成员 · {kb.name}</DialogTitle>
    <DialogContent>
      <Stack gap={1.5} mt={0.5}>
        <Typography variant="body2" color="text.secondary">
          仅可加入启用状态的普通用户或管理员。保密知识库只显示当前具有全局保密资格的候选人。
        </Typography>
        <TextField
          autoFocus
          fullWidth
          label="搜索工号或姓名"
          placeholder="输入工号或姓名"
          value={query}
          onChange={(event) => {
            setQuery(event.target.value);
            setSelected(new Map());
            add.reset();
          }}
          slotProps={{ htmlInput: { 'aria-label': '搜索工号或姓名', maxLength: 120 } }}
        />
        <QueryStatus query={options} />
        {options.data && choices.length === 0 && <Alert severity="info">
          没有可加入的启用用户。
        </Alert>}
        {choices.length > 0 && <Stack gap={1} aria-label="可选用户">
          {choices.map((option) => {
            const active = selected.has(option.user_id);
            return <Paper key={option.user_id} variant="outlined">
              <Box
                role="checkbox"
                aria-checked={active}
                aria-label={`选择成员 ${option.name} ${option.employee_id}`}
                tabIndex={0}
                onClick={() => {
                  if (!add.isPending) toggle(option);
                }}
                onKeyDown={(event) => {
                  if (event.key === 'Enter' || event.key === ' ') {
                    event.preventDefault();
                    if (!add.isPending) toggle(option);
                  }
                }}
                sx={{
                  width: '100%',
                  display: 'flex',
                  alignItems: 'center',
                  textAlign: 'left',
                  gap: 1.5,
                  p: 1.5,
                  bgcolor: active ? 'action.selected' : 'transparent',
                  cursor: add.isPending ? 'default' : 'pointer',
                }}
              >
                <Checkbox
                  checked={active}
                  disabled={add.isPending}
                  tabIndex={-1}
                  sx={{ p: 0, pointerEvents: 'none' }}
                />
                <Box flex={1} minWidth={0}>
                  <Typography fontWeight={640} className="wrap">{option.name}</Typography>
                  <Typography variant="caption" color="text.secondary">
                    工号 {option.employee_id}
                  </Typography>
                </Box>
                <MemberRoleChip role={option.role} />
              </Box>
            </Paper>;
          })}
        </Stack>}
        {add.isError && <ErrorState error={add.error} />}
      </Stack>
    </DialogContent>
    <DialogActions>
      <Typography variant="caption" color="text.secondary" sx={{ mr: 'auto' }}>
        已选择 {selected.size} 人
      </Typography>
      <Button onClick={onClose} disabled={add.isPending}>取消</Button>
      <Button
        variant="contained"
        loading={add.isPending}
        disabled={selected.size === 0}
        onClick={() => add.mutate(Array.from(selected.keys()))}
      >加入成员{selected.size ? ` (${selected.size})` : ''}</Button>
    </DialogActions>
  </Dialog>;
}

export function KnowledgeBaseMembers({
  kb,
  onNotice,
}: {
  kb: KnowledgeLibrary;
  onNotice: (notice: Notice) => void;
}) {
  const auth = useAuth();
  const client = useQueryClient();
  const [addOpen, setAddOpen] = useState(false);
  const [removing, setRemoving] = useState<{
    member: KnowledgeMember;
    anchor: HTMLElement;
  } | null>(null);
  const canManage = auth.role === 'ADMIN' || auth.role === 'SUPER_ADMIN';
  const libraryKey = knowledgeKeys.library(auth.principal_id, kb.kb_id);
  const members = useQuery({
    queryKey: knowledgeKeys.members(auth.principal_id, kb.kb_id),
    queryFn: ({ signal }) => knowledgeApi.members(kb.kb_id, signal),
    enabled: kb.visibility === 'private' && kb.state === 'active',
    staleTime: 0,
    gcTime: 0,
    refetchOnMount: 'always',
  });
  const refreshingPrivateData = members.isFetching && members.isStale;
  const memberRows = members.isError || refreshingPrivateData
    ? undefined
    : members.data;
  const existing = new Set((memberRows ?? []).map((member) => member.grantee_id));
  const currentRevision = () => (
    client.getQueryData<KnowledgeLibrary>(libraryKey)?.rev ?? kb.rev
  );
  const restore = useMutation({
    mutationFn: (member: KnowledgeMember) => (
      knowledgeApi.undoMember(kb.kb_id, member.grantee_id, currentRevision())
    ),
    onSuccess: (saved, member) => {
      client.setQueryData(libraryKey, saved);
      void client.invalidateQueries({ queryKey: knowledgeKeys.members(auth.principal_id, kb.kb_id) });
      void client.invalidateQueries({
        queryKey: ['v5-knowledge', auth.principal_id, 'member-options', kb.kb_id],
      });
      onNotice({
        severity: 'success',
        message: `已恢复成员「${member.name}」。`,
      });
    },
    onError: (error) => {
      void client.invalidateQueries({ queryKey: knowledgeKeys.members(auth.principal_id, kb.kb_id) });
      onNotice({
        severity: 'error',
        message: error instanceof Error ? error.message : '撤销移除失败，请稍后重试。',
      });
    },
  });
  const remove = useMutation({
    mutationFn: (member: KnowledgeMember) => knowledgeApi.updateMember(
      kb.kb_id,
      member.grantee_id,
      { rev: currentRevision(), actions: [] },
    ),
    onSuccess: (saved, member) => {
      client.setQueryData(libraryKey, saved);
      void client.invalidateQueries({ queryKey: knowledgeKeys.members(auth.principal_id, kb.kb_id) });
      void client.invalidateQueries({
        queryKey: ['v5-knowledge', auth.principal_id, 'member-options', kb.kb_id],
      });
      setRemoving(null);
      onNotice({
        severity: 'success',
        message: `已移除成员「${member.name}」`,
        undoLabel: '撤销',
        onUndo: () => restore.mutate(member),
      });
    },
    onError: (error) => {
      onNotice({
        severity: 'error',
        message: error instanceof Error ? error.message : '移除成员失败，请稍后重试。',
      });
    },
  });
  const addButton = <Button
    variant="contained"
    startIcon={<Icon name="plus" size={17} />}
    onClick={() => setAddOpen(true)}
  >加入成员</Button>;

  return <>
    <Paper variant="outlined" sx={{ mb: 2 }}>
      <Stack
        className="panel-body"
        direction={{ xs: 'column', sm: 'row' }}
        justifyContent="space-between"
        alignItems={{ sm: 'center' }}
        gap={1.5}
      >
        <Box>
          <Typography component="h2" variant="h6">知识库成员</Typography>
          <Typography variant="body2" color="text.secondary">
            当前仅展示本知识库的显式授权成员。
          </Typography>
        </Box>
        {canManage && addButton}
      </Stack>
    </Paper>

    <QueryStatus query={{
      ...members,
      data: memberRows,
      isPending: members.isPending || refreshingPrivateData,
    }} />
    {memberRows && <>
      {memberRows.length
        ? <Paper variant="outlined" className="kb-member-list">
          {memberRows.map((member) => {
            const canRemove = auth.role === 'SUPER_ADMIN'
              ? member.role !== 'SUPER_ADMIN'
              : auth.role === 'ADMIN' && member.role === 'USER';
            return <Box className="kb-member-row" key={member.grantee_id}>
              <Box flex={1} minWidth={0}>
                <Stack direction="row" alignItems="center" gap={1} flexWrap="wrap">
                  <Typography fontWeight={640} className="wrap">{member.name}</Typography>
                  <MemberRoleChip role={member.role} />
                </Stack>
                <Typography variant="caption" color="text.secondary">
                  工号 {member.employee_id}
                </Typography>
              </Box>
              {canRemove && <ActionIconButton
                icon="trash"
                label={`移除成员 ${member.name}`}
                tooltip="移除成员"
                color="error"
                onClick={(event) => setRemoving({
                  member,
                  anchor: event.currentTarget,
                })}
              />}
            </Box>;
          })}
        </Paper>
        : <Paper variant="outlined">
          <EmptyState
            title="当前知识库暂无成员"
            detail="点击上方“加入成员”，从现有启用用户中选择并授予查看权限。"
          />
        </Paper>}
    </>}

    {addOpen && <AddMemberDialog
      kb={kb}
      existing={existing}
      onClose={() => setAddOpen(false)}
      onAdded={(count) => onNotice({
        severity: 'success',
        message: `已加入 ${count} 名成员。`,
      })}
      onError={(error) => onNotice({
        severity: 'error',
        message: error instanceof Error ? error.message : '加入成员失败，请稍后重试。',
      })}
    />}
    <Popover
      open={Boolean(removing)}
      anchorEl={removing?.anchor ?? null}
      onClose={remove.isPending ? undefined : () => setRemoving(null)}
      anchorOrigin={{ vertical: 'top', horizontal: 'right' }}
      transformOrigin={{ vertical: 'bottom', horizontal: 'right' }}
      marginThreshold={8}
    >
      <Stack gap={1.25} sx={{ minWidth: 220, p: 1.5 }}>
        <Typography fontWeight={640} className="wrap">
          确认删除「{removing?.member.name}」？
        </Typography>
        {remove.isError && <Typography variant="caption" color="error.main">
          {remove.error instanceof Error ? remove.error.message : '移除失败，请重试。'}
        </Typography>}
        <Stack direction="row" justifyContent="flex-end" gap={0.75}>
          <Button
            size="small"
            onClick={() => setRemoving(null)}
            disabled={remove.isPending}
          >取消</Button>
          <Button
            size="small"
            color="error"
            variant="contained"
            loading={remove.isPending}
            onClick={() => {
              if (removing) remove.mutate(removing.member);
            }}
          >确认删除</Button>
        </Stack>
      </Stack>
    </Popover>
  </>;
}
