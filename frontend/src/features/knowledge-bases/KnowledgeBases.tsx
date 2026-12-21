import { useDeferredValue, useEffect, useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import {
  Autocomplete,
  Box,
  Button,
  MenuItem,
  Paper,
  Stack,
  TextField,
  Tooltip,
  Typography,
} from '@mui/material';
import { useLocation, useNavigate } from 'react-router-dom';
import {
  knowledgeApi,
  type KnowledgeLibrary,
  type KnowledgeLibraryState,
  type KnowledgeVisibility,
  type OwnerOption,
} from '../../api/v5Knowledge';
import {
  EmptyState,
  Icon,
  PageHeader,
  Pagination,
  QueryStatus,
} from '../../components/ui';
import {
  ResourceCard, ResourceFilters, ResourceGrid, ResourceIndicator, ResourceInfo, ResourceTitle, twoLines,
} from '../../components/ResourceList';
import { useAuth } from '../../hooks/useAuth';
import { useUrlState } from '../../hooks/useUrlState';
import {
  DeleteKnowledgeBasePopover,
  KnowledgeBaseDetailsDialog,
  KnowledgeBaseDialog,
} from './V5KnowledgeBaseDialogs';
import {
  KnowledgeToast,
  KnowledgeSearchField,
  knowledgeKeys,
  ownerLabel,
  visibilityLabels,
  type KnowledgeToastNotice,
} from './knowledgeBaseUi';

const PAGE_SIZE = 12;

function ownerOptionLabel(option: OwnerOption) {
  const name = ownerLabel(option.label);
  if (option.owner_status !== 'normal' || !option.employee_id) return name;
  return `${name}（${option.employee_id}）`;
}

function LibraryCard({
  kb,
  pending,
  canManageKb,
  onDetails,
  onEdit,
  onToggleState,
  onDelete,
}: {
  kb: KnowledgeLibrary;
  pending: boolean;
  canManageKb: boolean;
  onDetails: () => void;
  onEdit: () => void;
  onToggleState: () => void;
  onDelete: (anchor: HTMLElement) => void;
}) {
  const navigate = useNavigate();
  const canToggle = kb.state === 'active' || kb.state === 'archived';
  const displayName = kb.name || kb.slug;
  const owner = ownerLabel(kb.owner_display);
  const description = kb.description?.trim() || '暂无描述';
  return <ResourceCard name={displayName} label={`进入知识库 ${displayName}`} updated={kb.updated_at}
    onOpen={() => navigate('/knowledge-bases/' + encodeURIComponent(kb.kb_id))}
    actions={[
      { label: '查看详情', icon: 'info', run: onDetails },
      ...canManageKb ? [{ label: '编辑知识库', icon: 'edit' as const, run: onEdit }] : [],
      ...canManageKb && canToggle ? [
        { label: kb.state === 'active' ? '停用知识库' : '重新启用',
          icon: 'powerSettingsNew' as const, disabled: pending, run: onToggleState },
        { label: '删除知识库', icon: 'trash' as const, danger: true, run: onDelete },
      ] : [],
    ]}>
    <Stack direction="row" gap={1} alignItems="flex-start">
      <Box color="primary.main" display="flex" flexShrink={0}><Icon name="library" size={21} /></Box>
      <ResourceTitle name={displayName} />
      <Stack direction="row" className="kb-card-property-icons">
        <ResourceIndicator icon={kb.visibility === 'public' ? 'globe' : 'lock'}
          tone={kb.visibility} label={kb.visibility === 'public' ? '公开知识库' : '私有知识库'} />
        {kb.confidential && <ResourceIndicator icon="shieldCheck" tone="confidential" label="保密知识库" />}
        {kb.state === 'archived' && <ResourceIndicator icon="pauseCircle" tone="inactive" label="已停用知识库" />}
      </Stack>
    </Stack>
    <Tooltip title={description} arrow describeChild>
      <Typography color="text.secondary" className="kb-card-description"
        sx={{ ...twoLines, fontSize: 13, lineHeight: '19px' }}>{description}</Typography>
    </Tooltip>
    <ResourceInfo>
      <Tooltip title={`归属人 ${owner}`} describeChild>
        <Stack direction="row" alignItems="center" gap={0.75} minWidth={0}>
          <Icon name="users" size={15} />
          <Typography fontSize={13} noWrap>{owner}</Typography>
        </Stack>
      </Tooltip>
      <Stack direction="row" alignItems="center" gap={0.75} flexShrink={0}>
        <Icon name="document" size={15} />{kb.document_count} 个文档
      </Stack>
    </ResourceInfo>
  </ResourceCard>;
}

export function KnowledgeBases() {
  const auth = useAuth();
  const client = useQueryClient();
  const location = useLocation();
  const navigate = useNavigate();
  const { params, page, update } = useUrlState();
  const currentPage = page();
  const queryValue = params.get('q') ?? '';
  const canViewConfidential = auth.role === 'SUPER_ADMIN'
    || Boolean(auth.can_view_confidential);
  const canManageLifecycle = auth.role !== 'USER';
  const rawLifecycle = params.get('lifecycle_status') ?? '';
  const requestedLifecycle: KnowledgeLibraryState | '' = (
    rawLifecycle === 'active' || rawLifecycle === 'archived' ? rawLifecycle : ''
  );
  const lifecycle: KnowledgeLibraryState | '' = canManageLifecycle
    ? requestedLifecycle
    : 'active';
  const ownerId = params.get('owner_id') ?? '';
  const rawOwnerStatus = params.get('owner_status') ?? '';
  const ownerStatus = rawOwnerStatus === 'deleted' || rawOwnerStatus === 'unknown'
    ? rawOwnerStatus
    : '';
  const rawVisibility = params.get('visibility') ?? '';
  const visibility: KnowledgeVisibility | '' = (
    rawVisibility === 'private' || rawVisibility === 'public' ? rawVisibility : ''
  );
  const rawConfidentiality = params.get('confidentiality') ?? '';
  const requestedConfidentiality = rawConfidentiality === 'true' || rawConfidentiality === 'false'
    ? rawConfidentiality
    : '';
  const confidentiality = canViewConfidential ? requestedConfidentiality : 'false';
  const accessScope = `${auth.role}:${canViewConfidential ? 'confidential' : 'ordinary'}:${canManageLifecycle ? 'lifecycle' : 'available'}`;
  const hasFilters = Boolean(
    queryValue
    || ownerId
    || ownerStatus
    || (canManageLifecycle && lifecycle)
    || visibility
    || (canViewConfidential && confidentiality),
  );
  const [edit, setEdit] = useState<KnowledgeLibrary | 'new' | null>(null);
  const [details, setDetails] = useState<KnowledgeLibrary | null>(null);
  const [remove, setRemove] = useState<{
    kb: KnowledgeLibrary;
    anchor: HTMLElement;
  } | null>(null);
  const [notice, setNotice] = useState<KnowledgeToastNotice | null>(null);
  const [reset, setReset] = useState(0);
  const [ownerQuery, setOwnerQuery] = useState('');
  const deferredOwnerQuery = useDeferredValue(ownerQuery.trim());
  const canCreate = auth.role === 'ADMIN' || auth.role === 'SUPER_ADMIN';

  const ownerOptions = useQuery({
    queryKey: knowledgeKeys.ownerOptions(auth.principal_id, deferredOwnerQuery),
    queryFn: ({ signal }) => knowledgeApi.ownerOptions(deferredOwnerQuery || undefined, signal),
  });
  const ownerChoices = (ownerOptions.data?.items ?? []).filter(
    (item) => item.owner_status !== 'normal' || item.owner_id,
  );

  const libraries = useQuery({
    queryKey: knowledgeKeys.libraries(
      auth.principal_id, currentPage, queryValue, ownerId, ownerStatus,
      lifecycle, visibility, confidentiality, accessScope,
    ),
    queryFn: ({ signal }) => knowledgeApi.list({
      limit: PAGE_SIZE,
      offset: (currentPage - 1) * PAGE_SIZE,
      q: queryValue || undefined,
      owner_id: ownerId || undefined,
      owner_status: ownerStatus || undefined,
      lifecycle_status: lifecycle || undefined,
      visibility: visibility || undefined,
      confidentiality: confidentiality === '' ? undefined : confidentiality === 'true',
    }, signal),
    staleTime: 0,
    gcTime: 0,
    refetchOnMount: 'always',
  });
  const refreshingPrivateData = libraries.isFetching && libraries.isStale;
  const libraryData = libraries.isError || refreshingPrivateData
    ? undefined
    : libraries.data;

  const selectedLibraryOwner = ownerId
    ? libraryData?.items.find((item) => item.owner_id === ownerId)?.owner_display
    : null;
  const selectedOwner: OwnerOption | null = ownerStatus
    ? ownerChoices.find((item) => item.owner_status === ownerStatus) ?? {
      label: ownerStatus === 'deleted' ? '账号已删除' : '未知账号',
      employee_id: null,
      owner_id: null,
      owner_status: ownerStatus,
    }
    : ownerId
      ? ownerChoices.find(
        (item) => item.owner_status === 'normal' && item.owner_id === ownerId,
      ) ?? {
        label: selectedLibraryOwner ? ownerLabel(selectedLibraryOwner) : '当前归属人',
        employee_id: null,
        owner_id: ownerId,
        owner_status: 'normal',
      }
      : null;
  const ownerSelection = selectedOwner
    ? selectedOwner.owner_status === 'normal'
      ? selectedOwner.owner_id ?? ''
      : 'status:' + selectedOwner.owner_status
    : '';
  useEffect(() => {
    setOwnerQuery('');
  }, [ownerSelection]);

  useEffect(() => {
    const values: Record<string, string | number | null> = {};
    if (!canManageLifecycle && rawLifecycle && rawLifecycle !== 'active') {
      values.lifecycle_status = null;
    }
    if (!canViewConfidential && rawConfidentiality && rawConfidentiality !== 'false') {
      values.confidentiality = null;
    }
    if (Object.keys(values).length) update({ ...values, page: null }, true);
  }, [
    auth.principal_id,
    auth.role,
    auth.can_view_confidential,
    rawLifecycle,
    rawConfidentiality,
  ]);

  const stateChange = useMutation({
    mutationFn: ({ kb, next }: { kb: KnowledgeLibrary; next: 'active' | 'archived' }) =>
      knowledgeApi.update(kb.kb_id, { rev: kb.rev, state: next }),
    onSuccess: (saved) => {
      void client.invalidateQueries({ queryKey: knowledgeKeys.root(auth.principal_id) });
      setNotice({
        severity: 'success',
        message: saved.state === 'archived' ? '知识库已停用。' : '知识库已重新启用。',
      });
    },
    onError: (error) => {
      void client.invalidateQueries({ queryKey: knowledgeKeys.root(auth.principal_id) });
      setNotice({ severity: 'error', message: error instanceof Error ? error.message : '状态更新失败，请稍后重试。' });
    },
  });
  const undoDelete = useMutation({
    mutationFn: ({ kbId, deletionId }: { kbId: string; deletionId: string }) =>
      knowledgeApi.undoDelete(kbId, deletionId),
    onSuccess: (restored) => {
      client.setQueryData(knowledgeKeys.library(auth.principal_id, restored.kb_id), restored);
      void client.invalidateQueries({ queryKey: knowledgeKeys.root(auth.principal_id) });
      setNotice({
        severity: 'success',
        message: `已恢复知识库「${restored.name}」。`,
      });
    },
    onError: (error) => {
      void client.invalidateQueries({ queryKey: knowledgeKeys.root(auth.principal_id) });
      setNotice({
        severity: 'error',
        message: error instanceof Error ? error.message : '撤销删除失败，请稍后重试。',
      });
    },
  });
  const announceDeleted = (deleted: KnowledgeLibrary) => {
    if (!deleted.deletion_id) {
      setNotice({ severity: 'error', message: '删除操作缺少可撤销标识。' });
      return;
    }
    setNotice({
      severity: 'success',
      message: `已删除知识库「${deleted.name}」`,
      undoLabel: '撤销',
      onUndo: () => undoDelete.mutate({
        kbId: deleted.kb_id,
        deletionId: deleted.deletion_id!,
      }),
    });
  };

  useEffect(() => {
    const deleted = (location.state as { deletedKb?: KnowledgeLibrary } | null)?.deletedKb;
    if (!deleted) return;
    announceDeleted(deleted);
    navigate(location.pathname, { replace: true, state: null });
  }, [location.state]);

  return <>
    <PageHeader
      title="知识库"
      actions={canCreate ? <Button
        variant="contained"
        sx={{ height: 38 }}
        startIcon={<Icon name="plus" size={17} />}
        onClick={() => setEdit('new')}
      >创建知识库</Button> : undefined}
    />
    <ResourceFilters onClear={() => {
      setOwnerQuery('');
      setReset(value => value + 1);
      update({ q: null, owner_id: null, owner_status: null, lifecycle_status: null,
        visibility: null, confidentiality: null, page: null });
    }}>
        <KnowledgeSearchField
          key={`${reset}:${queryValue}`}
          leadingIcon
          label="搜索知识库"
          placeholder="输入知识库名称或描述"
          initialValue={queryValue}
          onSearch={(q) => update({ q: q || null, page: null })}
          ariaLabel="搜索知识库"
        />
        <Autocomplete
          key={reset}
          size="small"
          autoHighlight
          options={ownerChoices}
          value={selectedOwner}
          loading={ownerOptions.isFetching}
          filterOptions={(options) => options}
          getOptionLabel={ownerOptionLabel}
          isOptionEqualToValue={(option, value) =>
            option.owner_status === value.owner_status
            && option.owner_id === value.owner_id
          }
          onChange={(_, option) => {
            setOwnerQuery('');
            if (!option) {
              update({ owner_id: null, owner_status: null, page: null });
            } else if (option.owner_status === 'normal') {
              update({ owner_id: option.owner_id, owner_status: null, page: null });
            } else {
              update({ owner_id: null, owner_status: option.owner_status, page: null });
            }
          }}
          onInputChange={(_, value, reason) => {
            if (reason === 'input' || reason === 'clear') setOwnerQuery(value);
          }}
          clearText="清空"
          loadingText="正在搜索…"
          noOptionsText={ownerOptions.isError
            ? '归属人加载失败，请稍后重试'
            : ownerOptions.isFetching ? '正在搜索…' : '没有匹配的归属人'}
          renderInput={(params) => (
            <TextField {...params} label="归属人" placeholder="输入姓名或工号" />
          )}
          sx={{ minWidth: 0 }}
        />
        <TextField
          size="small"
          select
          label="状态"
          value={lifecycle}
          disabled={!canManageLifecycle}
          onChange={(event) => update({ lifecycle_status: event.target.value || null, page: null })}
        >
          {canManageLifecycle
            ? [
              <MenuItem key="all" value="">全部状态</MenuItem>,
              <MenuItem key="active" value="active">正常</MenuItem>,
              <MenuItem key="archived" value="archived">停用</MenuItem>,
            ]
            : <MenuItem value="active">可用</MenuItem>}
        </TextField>
        <TextField
          size="small"
          select
          label="可见性"
          value={visibility}
          onChange={(event) => update({ visibility: event.target.value || null, page: null })}
        >
          <MenuItem value="">全部可见性</MenuItem>
          <MenuItem value="private">{visibilityLabels.private}</MenuItem>
          <MenuItem value="public">{visibilityLabels.public}</MenuItem>
        </TextField>
        <TextField
          size="small"
          select
          label="保密级别"
          value={confidentiality}
          disabled={!canViewConfidential}
          onChange={(event) => update({ confidentiality: event.target.value || null, page: null })}
        >
          {canViewConfidential
            ? [
              <MenuItem key="all" value="">全部保密级别</MenuItem>,
              <MenuItem key="confidential" value="true">保密</MenuItem>,
              <MenuItem key="ordinary" value="false">普通</MenuItem>,
            ]
            : <MenuItem value="false">普通</MenuItem>}
        </TextField>
    </ResourceFilters>
    <QueryStatus query={{
      ...libraries,
      data: libraryData,
      isPending: libraries.isPending || refreshingPrivateData,
    }} />
    {libraryData && <>
      {libraryData.items.length
        ? <ResourceGrid libraries>
          {libraryData.items.map((kb) => <LibraryCard
            key={kb.kb_id}
            kb={kb}
            pending={stateChange.isPending}
            canManageKb={auth.role === 'SUPER_ADMIN'
              || (auth.role === 'ADMIN' && kb.visibility === 'private')}
            onDetails={() => setDetails(kb)}
            onEdit={() => setEdit(kb)}
            onToggleState={() => stateChange.mutate({
              kb,
              next: kb.state === 'active' ? 'archived' : 'active',
            })}
            onDelete={(anchor) => setRemove({ kb, anchor })}
          />)}
        </ResourceGrid>
        : <Paper variant="outlined">
          <EmptyState
            title={hasFilters ? '没有符合当前条件的知识库' : '还没有知识库'}
            detail={hasFilters ? '请调整搜索或筛选条件后重试。' : '创建知识库后，即可进入工作区关联文件管理系统中的已有文档。'}
          />
        </Paper>}
      {libraryData.total > PAGE_SIZE && <Pagination
        page={currentPage}
        size={PAGE_SIZE}
        total={libraryData.total}
        onChange={(next) => update({ page: next === 1 ? null : next })}
      />}
    </>}
    {edit && <KnowledgeBaseDialog
      kb={edit === 'new' ? undefined : edit}
      onClose={() => setEdit(null)}
      onSaved={(saved) => setNotice({
        severity: 'success',
        message: edit === 'new' ? `已创建知识库“${saved.name}”。` : '知识库已更新。',
      })}
      onError={(error) => setNotice({
        severity: 'error',
        message: error instanceof Error ? error.message : '知识库保存失败，请稍后重试。',
      })}
    />}
    {details && <KnowledgeBaseDetailsDialog kb={details} onClose={() => setDetails(null)} />}
    {remove && <DeleteKnowledgeBasePopover
      kb={remove.kb}
      anchorEl={remove.anchor}
      onClose={() => setRemove(null)}
      onDeleted={(deleted) => {
        setRemove(null);
        announceDeleted(deleted);
      }}
      onError={(error) => setNotice({
        severity: 'error',
        message: error instanceof Error ? error.message : '删除知识库失败，请稍后重试。',
      })}
    />}
    <KnowledgeToast notice={notice} onClose={() => setNotice(null)} />
  </>;
}
