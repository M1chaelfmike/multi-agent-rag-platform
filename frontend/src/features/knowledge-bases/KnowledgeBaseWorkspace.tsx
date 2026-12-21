import { useState, type MouseEvent, type ReactNode } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import {
  Alert,
  Box,
  Button,
  Chip,
  CircularProgress,
  Menu,
  MenuItem,
  Paper,
  Stack,
  Tab,
  Tabs,
  TextField,
  Typography,
} from '@mui/material';
import { useNavigate, useParams } from 'react-router-dom';
import { documentManagementApi, type DocumentCard } from '../../api/documentManagement';
import { DocumentAiSelection } from '../documents/DocumentAiBatch';
import { DocumentTitle, documentTitle } from '../documents/DocumentTitle';
import { knowledgeApi } from '../../api/v5Knowledge';
import {
  ActionIconButton,
  EmptyState,
  ErrorState,
  Icon,
  PageHeader,
  Pagination,
  QueryStatus,
  fileSize,
  formatDate,
} from '../../components/ui';
import { useAuth } from '../../hooks/useAuth';
import { useUrlState } from '../../hooks/useUrlState';
import {
  AssociateExistingDocumentsDialog,
  DeleteKnowledgeBasePopover,
  KnowledgeBaseDetailsDialog,
  KnowledgeBaseDialog,
  RemoveDocumentDialog,
} from './V5KnowledgeBaseDialogs';
import { KnowledgeBaseMembers } from './KnowledgeBaseMembers';
import {
  KnowledgeToast,
  KnowledgeSearchField,
  KnowledgeStateChip,
  knowledgeKeys,
  ownerLabel,
  type KnowledgeToastNotice,
} from './knowledgeBaseUi';

const DOCUMENT_PAGE_SIZE = 10;

function DocumentRow({
  document,
  selection,
  canViewConfidential,
  onView,
  onMenu,
}: {
  document: DocumentCard;
  selection: ReactNode;
  canViewConfidential: boolean;
  onView: () => void;
  onMenu: (event: MouseEvent<HTMLElement>, document: DocumentCard) => void;
}) {
  return <Box
    className="kb-document-row"
    role="link"
    tabIndex={0}
    aria-label={`查看文档 ${documentTitle(document)}`}
    onClick={onView}
    onKeyDown={(event) => {
      if (event.target !== event.currentTarget) return;
      if (event.key === 'Enter' || event.key === ' ') {
        event.preventDefault();
        onView();
      }
    }}
  >
    {selection}
    <Box flex={1} minWidth={0}>
      <Stack direction="row" alignItems="center" gap={0.85} flexWrap="wrap">
        <DocumentTitle title={documentTitle(document)} original={document.name} />
        {canViewConfidential && document.confidential && (
          <Chip
            size="small"
            icon={<Icon name="lock" size={11} />}
            label="保密"
            data-testid="kb-doc-confidential-badge"
            sx={{
              height: 22,
              bgcolor: '#FEF3C7',
              color: '#92400E',
              border: '1px solid #FDE68A',
              fontSize: 11,
              fontWeight: 700,
              flexShrink: 0,
              '& .MuiChip-icon': { color: '#92400E', ml: 0.65, mr: -0.35 },
            }}
          />
        )}
        {document.retrieval_enabled === false && (
          <Chip
            size="small"
            label="检索已停用"
            data-testid="kb-doc-retrieval-disabled-badge"
            sx={{
              height: 22,
              bgcolor: '#F1F5F9',
              color: '#475569',
              border: '1px solid #CBD5E1',
              fontSize: 11,
              fontWeight: 650,
              flexShrink: 0,
            }}
          />
        )}
      </Stack>
      <Typography variant="caption" color="text.secondary">
        文件类型 {document.extension.toUpperCase()} · 文件大小 {fileSize(document.size_bytes)}
      </Typography>
    </Box>
    <ActionIconButton
      icon="dots"
      iconSize={18}
      label={`文档操作 ${documentTitle(document)}`}
      tooltip="更多操作"
      onClick={(event) => {
        event.stopPropagation();
        onMenu(event, document);
      }}
    />
  </Box>;
}

export function KnowledgeBaseWorkspace() {
  const { kbId = '' } = useParams();
  return <KnowledgeBaseContent key={kbId} id={kbId} />;
}

function KnowledgeBaseContent({ id }: { id: string }) {
  const auth = useAuth();
  const canViewConfidential = auth.role === 'SUPER_ADMIN' || auth.can_view_confidential === true;
  const client = useQueryClient();
  const navigate = useNavigate();
  const { params, page, update } = useUrlState();
  const documentPage = page();
  const queryValue = params.get('q') ?? '';
  const fileType = params.get('file_type') ?? '';
  const [editOpen, setEditOpen] = useState(false);
  const [detailsOpen, setDetailsOpen] = useState(false);
  const [removeKbAnchor, setRemoveKbAnchor] = useState<HTMLElement | null>(null);
  const [removeDocument, setRemoveDocument] = useState<DocumentCard | null>(null);
  const [menu, setMenu] = useState<HTMLElement | null>(null);
  const [documentMenu, setDocumentMenu] = useState<{ anchor: HTMLElement; document: DocumentCard } | null>(null);
  const [associateOpen, setAssociateOpen] = useState(false);
  const [notice, setNotice] = useState<KnowledgeToastNotice | null>(null);
  const [selectedTab, setSelectedTab] = useState<'documents' | 'members'>('documents');

  const kb = useQuery({
    queryKey: knowledgeKeys.library(auth.principal_id, id),
    queryFn: ({ signal }) => knowledgeApi.get(id, signal),
    enabled: Boolean(id),
    staleTime: 0,
    gcTime: 0,
    refetchOnMount: 'always',
  });
  const refreshingPrivateData = kb.isFetching && kb.isStale;
  const kbData = kb.isError || refreshingPrivateData ? undefined : kb.data;
  const active = kbData?.state === 'active';
  const privateWorkspace = kbData?.visibility === 'private';
  const canManageKb = Boolean(
    kbData
    && (auth.role === 'SUPER_ADMIN'
      || (auth.role === 'ADMIN' && kbData.visibility === 'private')),
  );
  const canManageDocuments = Boolean(
    active && (auth.role === 'SUPER_ADMIN' || auth.role === 'ADMIN'),
  );
  const workspaceTab = privateWorkspace ? selectedTab : 'documents';

  const count = useQuery({
    queryKey: ['phase3-kb-document-count', auth.principal_id, id, auth.role],
    queryFn: ({ signal }) => documentManagementApi.listByKb(id, { limit: 1, offset: 0 }, signal),
    enabled: Boolean(kbData && active),
  });
  const filters = {
    q: queryValue || undefined,
    extension: fileType === 'pdf' || fileType === 'md' ? fileType : undefined,
  } as const;
  const documents = useQuery({
    queryKey: ['phase3-kb-documents', id, auth.principal_id, documentPage, queryValue, fileType],
    queryFn: ({ signal }) => documentManagementApi.listByKb(id, {
      limit: DOCUMENT_PAGE_SIZE,
      offset: (documentPage - 1) * DOCUMENT_PAGE_SIZE,
      ...filters,
    }, signal),
    enabled: Boolean(kbData && active),
  });

  const stateChange = useMutation({
    mutationFn: (next: 'active' | 'archived') => {
      if (!kbData) throw new Error('知识库尚未加载。');
      return knowledgeApi.update(kbData.kb_id, { rev: kbData.rev, state: next });
    },
    onSuccess: (saved) => {
      void client.invalidateQueries({ queryKey: knowledgeKeys.root(auth.principal_id) });
      setNotice({
        severity: 'success',
        message: saved.state === 'archived' ? '知识库已停用，文档关联和底层数据均已保留。' : '知识库已重新启用，文档关联已恢复可用。',
      });
    },
    onError: (error) => {
      void client.invalidateQueries({ queryKey: knowledgeKeys.root(auth.principal_id) });
      setNotice({ severity: 'error', message: error instanceof Error ? error.message : '状态更新失败，请稍后重试。' });
    },
  });
  const retrievalChange = useMutation({
    mutationFn: (input: { document: DocumentCard; enabled: boolean }) =>
      documentManagementApi.setRetrievalEnabled(input.document.document_id, id, input.enabled),
    onSuccess: async (_, input) => {
      await Promise.all([
        client.invalidateQueries({ queryKey: ['phase3-kb-documents', id] }),
        client.invalidateQueries({ queryKey: ['phase3-kb-document-count', id] }),
        client.invalidateQueries({ queryKey: ['phase3-document', input.document.document_id] }),
      ]);
      setNotice({
        severity: 'success',
        message: input.enabled
          ? '文档已重新参与当前知识库检索，无需重新处理。'
          : '文档保留在当前知识库中，但检索结果已排除该文档。',
      });
    },
    onError: (error) => setNotice({
      severity: 'error',
      message: error instanceof Error ? error.message : '检索状态更新失败，请稍后重试。',
    }),
  });

  const openDocument = (document: DocumentCard) => navigate(
    '/documents/' + encodeURIComponent(document.document_id)
    + '?kb_id=' + encodeURIComponent(id),
  );

  const countContent = count.isPending
    ? <Stack direction="row" gap={0.75} alignItems="center"><CircularProgress size={14} /><span>正在统计…</span></Stack>
    : count.isError
      ? <ErrorState error={count.error} retry={() => void count.refetch()} />
      : active && count.data
        ? count.data.total
        : '停用期间不提供统计';

  const libraryMenuItems = kbData ? [
    <MenuItem key="details" onClick={() => { setMenu(null); setDetailsOpen(true); }}>查看详情</MenuItem>,
    ...(canManageKb ? [<MenuItem key="edit" onClick={() => {
      setMenu(null);
      setEditOpen(true);
    }}>编辑知识库</MenuItem>] : []),
    ...((canManageKb && (kbData.state === 'active' || kbData.state === 'archived')) ? [
      <MenuItem
        key="state"
        disabled={stateChange.isPending}
        onClick={() => {
          setMenu(null);
          stateChange.mutate(kbData.state === 'active' ? 'archived' : 'active');
        }}
      >{kbData.state === 'active' ? '停用知识库' : '重新启用'}</MenuItem>,
    ] : []),
    ...((canManageKb && (kbData.state === 'active' || kbData.state === 'archived')) ? [
      <MenuItem
        key="delete"
        sx={{ color: 'error.main' }}
        onClick={() => {
          const anchor = menu;
          setMenu(null);
          if (anchor) setRemoveKbAnchor(anchor);
        }}
      >删除知识库</MenuItem>,
    ] : []),
  ] : [];

  return <>
    <QueryStatus query={{
      ...kb,
      data: kbData,
      isPending: kb.isPending || refreshingPrivateData,
    }} />
    {kbData && <>
      <PageHeader
        title={kbData.name}
        description={kbData.description || '暂无描述'}
        actions={<Stack direction="row" gap={0.75}>
          <ActionIconButton
            icon="dots"
            label="知识库更多操作"
            tooltip="更多操作"
            onClick={(event) => setMenu(event.currentTarget)}
          />
        </Stack>}
      >
        <Stack direction="row" gap={1.5} flexWrap="wrap" alignItems="center" mt={1.25}>
          <KnowledgeStateChip state={kbData.state} />
          <Typography variant="body2" color="text.secondary" className="wrap">
            创建人：{ownerLabel(kbData.owner_display)}
          </Typography>
          <Typography variant="body2" color="text.secondary">
            更新时间：{formatDate(kbData.updated_at)}
          </Typography>
        </Stack>
      </PageHeader>

      {privateWorkspace && <Tabs
        value={workspaceTab}
        onChange={(_, value) => setSelectedTab(value as 'documents' | 'members')}
        className="section-tabs"
        aria-label="知识库工作区"
      >
        <Tab value="documents" label="文档" />
        <Tab value="members" label="成员" />
      </Tabs>}

      {workspaceTab === 'documents' && <>
      <Paper variant="outlined" className="kb-stat-card" aria-label="已关联文档">
        <Typography variant="body2" color="text.secondary">已关联文档</Typography>
        <Typography component="div" variant="h4" mt={0.5}>{countContent}</Typography>
        <Typography variant="caption" color="text.secondary">
          仅统计当前账号有权访问的关联文档。
        </Typography>
      </Paper>

      {kbData.state === 'archived' && <Alert severity="info" sx={{ mb: 2 }}>
        知识库已停用。现有文档关联与底层数据均保留，重新启用后可继续查看和管理。
      </Alert>}

      <Paper variant="outlined" sx={{ mb: 2 }}>
        <Stack className="panel-body" direction={{ xs: 'column', md: 'row' }} gap={1.5} alignItems={{ md: 'flex-start' }}>
          <KnowledgeSearchField
            key={queryValue}
            label="搜索文档名称"
            placeholder="输入文档名称"
            initialValue={queryValue}
            onSearch={(q) => update({ q: q || null, page: null })}
            ariaLabel="搜索文档"
          />
          <TextField
            select
            label="文件类型"
            value={fileType}
            onChange={(event) => update({ file_type: event.target.value || null, page: null })}
            sx={{ minWidth: { md: 220 }, flexShrink: 0 }}
          >
            <MenuItem value="">全部文件类型</MenuItem>
            <MenuItem value="pdf">PDF</MenuItem>
            <MenuItem value="md">Markdown</MenuItem>
          </TextField>
          {canManageDocuments && <Stack direction="row" gap={1} flexWrap="wrap" sx={{ flexShrink: 0 }}>
            <Button
              variant="outlined"
              disabled={!active}
              onClick={() => setAssociateOpen(true)}
            >关联已有文档</Button>
            <Button
              variant="contained"
              startIcon={<Icon name="plus" size={17} />}
              disabled={!active}
              onClick={() => navigate('/documents/upload?kb=' + encodeURIComponent(id))}
            >上传新文档</Button>
          </Stack>}
        </Stack>
      </Paper>

      {active && <>
        <QueryStatus query={documents} />
        {documents.data && !documents.isError && (() => {
          const visibleItems = canViewConfidential
            ? documents.data.items
            : documents.data.items.filter((item) => !item.confidential);
          return <>
            {visibleItems.length
              ? <DocumentAiSelection key={JSON.stringify([documentPage, filters])}
                enabled={canManageDocuments} kbId={id} documents={visibleItems} total={documents.data.total}
                loadAll={async signal => {
                  const page = await documentManagementApi.listByKb(id, { ...filters, offset: 0, limit: 100 }, signal);
                  return canViewConfidential ? page : { ...page, items: page.items.filter(item => !item.confidential) };
                }}>
                {selection => <Paper variant="outlined" className="kb-document-list">
                  {visibleItems.map((document) => <DocumentRow
                    key={document.document_id}
                    document={document}
                    selection={selection(document)}
                    canViewConfidential={canViewConfidential}
                    onView={() => openDocument(document)}
                    onMenu={(event, target) => setDocumentMenu({ anchor: event.currentTarget, document: target })}
                  />)}
                </Paper>}
              </DocumentAiSelection>
              : <Paper variant="outlined">
                <EmptyState
                  title={queryValue || fileType ? '没有符合当前条件的文档' : '当前知识库暂无已关联文档'}
                  detail={queryValue || fileType
                    ? '请调整文档名称或文件类型后重试。'
                    : canManageDocuments
                      ? '可使用上方“上传新文档”或“关联已有文档”。'
                      : '当前知识库暂无可查看的文档。'}
                />
              </Paper>}
            {documents.data.total > DOCUMENT_PAGE_SIZE && <Pagination
              page={documentPage}
              size={DOCUMENT_PAGE_SIZE}
              total={documents.data.total}
              onChange={(next) => update({ page: next === 1 ? null : next })}
            />}
          </>;
        })()}
      </>}
      </>}
      {workspaceTab === 'members' && <KnowledgeBaseMembers kb={kbData} onNotice={setNotice} />}
    </>}

    <Menu anchorEl={menu} open={Boolean(menu)} onClose={() => setMenu(null)}>
      {libraryMenuItems}
    </Menu>

    <Menu
      anchorEl={documentMenu?.anchor}
      open={Boolean(documentMenu)}
      onClose={() => setDocumentMenu(null)}
    >
      {documentMenu && <MenuItem onClick={() => {
        const target = documentMenu.document;
        setDocumentMenu(null);
        openDocument(target);
      }}>查看文档</MenuItem>}
      {documentMenu && canManageDocuments && <MenuItem
        disabled={retrievalChange.isPending}
        onClick={() => {
          const target = documentMenu.document;
          setDocumentMenu(null);
          retrievalChange.mutate({
            document: target,
            enabled: target.retrieval_enabled === false,
          });
        }}
      >
        {documentMenu.document.retrieval_enabled === false ? '启用参与检索' : '停用参与检索'}
      </MenuItem>}
      {documentMenu && canManageDocuments && <MenuItem sx={{ color: 'error.main' }} onClick={() => {
        const target = documentMenu.document;
        setDocumentMenu(null);
        setRemoveDocument(target);
      }}>从当前知识库移除</MenuItem>}
    </Menu>

    {editOpen && kbData && <KnowledgeBaseDialog
      kb={kbData}
      onClose={() => setEditOpen(false)}
      onSaved={() => setNotice({ severity: 'success', message: '知识库已更新。' })}
      onError={(error) => setNotice({
        severity: 'error',
        message: error instanceof Error ? error.message : '知识库更新失败，请稍后重试。',
      })}
    />}
    {detailsOpen && kbData && <KnowledgeBaseDetailsDialog kb={kbData} onClose={() => setDetailsOpen(false)} />}
    {associateOpen && kbData && <AssociateExistingDocumentsDialog
      kbId={id}
      kbName={kbData.name}
      onClose={() => setAssociateOpen(false)}
      onAssociated={({ linked, alreadyLinked }) => setNotice({
        severity: 'success',
        message: linked > 0
          ? `已关联 ${linked} 个已有文档${alreadyLinked ? `，另有 ${alreadyLinked} 个此前已关联` : ''}。`
          : `所选 ${alreadyLinked} 个文档已关联当前知识库，无需重复关联。`,
      })}
      onError={(error) => setNotice({
        severity: 'error',
        message: error instanceof Error ? error.message : '关联已有文档失败，请稍后重试。',
      })}
    />}
    {removeKbAnchor && kbData && <DeleteKnowledgeBasePopover
      kb={kbData}
      anchorEl={removeKbAnchor}
      onClose={() => setRemoveKbAnchor(null)}
      onDeleted={(deleted) => {
        setRemoveKbAnchor(null);
        void navigate('/knowledge-bases', { state: { deletedKb: deleted } });
      }}
      onError={(error) => setNotice({
        severity: 'error',
        message: error instanceof Error ? error.message : '删除知识库失败，请稍后重试。',
      })}
    />}
    {removeDocument && id && <RemoveDocumentDialog
      kbId={id}
      document={removeDocument}
      onClose={() => setRemoveDocument(null)}
      onRemoved={() => setNotice({
        severity: 'success',
        message: '已从知识库移除文档关联；原始文档及其他知识库关联保持不变。',
      })}
      onError={(error) => setNotice({
        severity: 'error',
        message: error instanceof Error ? error.message : '移除文档关联失败，请稍后重试。',
      })}
    />}
    <KnowledgeToast notice={notice} onClose={() => setNotice(null)} />
  </>;
}
