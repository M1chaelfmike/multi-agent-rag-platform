import { useEffect, useRef, useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import {
  Alert,
  Box,
  Button,
  Dialog,
  DialogActions,
  DialogContent,
  DialogTitle,
  FormControl,
  InputAdornment,
  InputLabel,
  MenuItem,
  Select,
  Stack,
  TextField,
  Typography,
} from '@mui/material';
import { Link, useNavigate } from 'react-router-dom';
import { documentManagementApi } from '../../api/documentManagement';
import {
  ActionIconButton,
  EmptyState,
  Icon,
  PageHeader,
  Pagination,
  QueryStatus,
  fileSize,
} from '../../components/ui';
import {
  ResourceCard, ResourceFilters, ResourceGrid, ResourceIndicator, ResourceInfo,
} from '../../components/ResourceList';
import { useUrlState } from '../../hooks/useUrlState';
import { DocumentAiSelection } from './DocumentAiBatch';
import { DocumentTitle, documentTitle } from './DocumentTitle';

const PAGE_SIZE = 12;
const MONO_FONT = 'ui-monospace, SFMono-Regular, Menlo, Consolas, monospace';

function FileTypeIcon({ extension }: { extension: string }) {
  const ext = extension.toLowerCase();
  const isPdf = ext === 'pdf';
  const isMd = ext === 'md';
  const palette = isPdf
    ? { bg: '#FFF1F2', border: '#FECDD3', color: '#BE123C', label: 'PDF', testId: 'file-icon-pdf' }
    : isMd
      ? { bg: '#EEF2FF', border: '#C7D2FE', color: '#4338CA', label: 'MD', testId: 'file-icon-md' }
      : { bg: '#F1F5F9', border: '#CBD5E1', color: '#475569', label: ext.toUpperCase() || 'FILE', testId: 'file-icon-other' };

  return (
    <Box
      data-testid={palette.testId}
      aria-label={`${palette.label} 文件`}
      sx={{
        width: 48,
        height: 52,
        borderRadius: 2,
        bgcolor: palette.bg,
        border: `1px solid ${palette.border}`,
        color: palette.color,
        display: 'flex',
        flexDirection: 'column',
        alignItems: 'center',
        justifyContent: 'center',
        gap: 0.2,
        flexShrink: 0,
      }}
    >
      <Icon name="document" size={22} />
      <Typography
        component="span"
        sx={{
          fontFamily: MONO_FONT,
          fontSize: 9.5,
          fontWeight: 800,
          lineHeight: 1,
          letterSpacing: '0.03em',
        }}
      >
        {palette.label.slice(0, 4)}
      </Typography>
    </Box>
  );
}

export function DocumentLibraryV3() {
  const client = useQueryClient();
  const navigate = useNavigate();
  const { params, page, update } = useUrlState();
  const currentPage = page();
  const queryValue = params.get('q') ?? '';
  const linkageParam = params.get('linkage') === 'unlinked' ? 'unlinked' : '';
  const linkage = linkageParam === 'unlinked' ? 'unlinked' as const : undefined;
  const confidentialityParam = params.get('confidential') ?? '';
  const confidential = confidentialityParam === 'true'
    ? true
    : confidentialityParam === 'false' ? false : undefined;
  const [search, setSearch] = useState(queryValue);
  const [notice, setNotice] = useState<{ severity: 'success' | 'error'; text: string } | null>(null);
  const [deleting, setDeleting] = useState<string | null>(null);
  const [deleteJob, setDeleteJob] = useState<string | null>(null);
  const [replacing, setReplacing] = useState<string | null>(null);
  const replaceInput = useRef<HTMLInputElement>(null);

  useEffect(() => {
    setSearch(queryValue);
  }, [queryValue]);

  const hasActiveFilters = Boolean(queryValue || linkageParam || confidentialityParam === 'true' || confidentialityParam === 'false');

  const submitSearch = (value = search) => {
    update({ q: value.trim() || null, page: null });
  };

  const clearFilters = () => {
    setSearch('');
    update({ q: null, linkage: null, confidential: null, page: null });
  };

  const filters = { q: queryValue || undefined, linkage, confidential };
  const documents = useQuery({
    queryKey: ['phase3-documents', currentPage, queryValue, linkage, confidential],
    queryFn: ({ signal }) => documentManagementApi.list({
      limit: PAGE_SIZE,
      offset: (currentPage - 1) * PAGE_SIZE,
      ...filters,
    }, signal),
  });

  const replace = useMutation({
    mutationFn: ({ id, file }: { id: string; file: File }) =>
      documentManagementApi.replace(id, file, 'UPLOAD', undefined, () => undefined),
    onSuccess: async () => {
      setReplacing(null);
      setNotice({ severity: 'success', text: '新的不可变原始文件版本已保存，未启动任何后续处理。' });
      await client.invalidateQueries({ queryKey: ['phase3-documents'] });
    },
    onError: (error) => setNotice({
      severity: 'error',
      text: error instanceof Error ? error.message : '替换原始文件失败。',
    }),
  });

  const remove = useMutation({
    mutationFn: (id: string) => documentManagementApi.remove(id),
    onSuccess: (accepted) => {
      setDeleting(null);
      setDeleteJob(accepted.job_id);
      void client.invalidateQueries({ queryKey: ['phase3-documents'] });
    },
    onError: (error) => setNotice({
      severity: 'error',
      text: error instanceof Error ? error.message : '删除任务启动失败。',
    }),
  });

  const deletion = useQuery({
    queryKey: ['phase3-document-deletion', deleteJob],
    queryFn: ({ signal }) => documentManagementApi.deletion(deleteJob!, signal),
    enabled: Boolean(deleteJob),
    refetchInterval: (current) =>
      current.state.data && !['verified', 'failed'].includes(current.state.data.state) ? 1000 : false,
  });

  return (
    <>
      <PageHeader
        title="全局文件管理"
        actions={(
          <Button component={Link} to="/documents/upload" sx={{ height: 38 }} variant="contained" startIcon={<Icon name="plus" size={17} />}>
            上传文档
          </Button>
        )}
      />
      <input
        ref={replaceInput}
        hidden
        type="file"
        accept=".pdf,.md,application/pdf,text/markdown"
        onChange={(event) => {
          const file = event.target.files?.[0];
          if (file && replacing) replace.mutate({ id: replacing, file });
          event.currentTarget.value = '';
        }}
      />
      {notice && <Alert severity={notice.severity} onClose={() => setNotice(null)}>{notice.text}</Alert>}
      {deletion.data && (
        <Alert severity={deletion.data.state === 'verified' ? 'success' : deletion.data.state === 'failed' ? 'error' : 'info'}>
          删除任务：{deletion.data.state}
          {deletion.data.last_error ? ` · ${deletion.data.last_error}` : ''}
        </Alert>
      )}

      <ResourceFilters testId="document-library-toolbar" onClear={clearFilters}>
        <TextField
          size="small"
          placeholder="搜索人工标题、AI 标题或文件名"
          value={search}
          onChange={(event) => setSearch(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === 'Enter') submitSearch();
          }}
          label="搜索文档名称"
          slotProps={{
            htmlInput: { 'aria-label': '搜索文档名称' },
            input: {
              startAdornment: (
                <InputAdornment position="start" sx={{ mr: 0.25 }}>
                  <ActionIconButton
                    icon="search"
                    label="执行搜索"
                    iconSize={17}
                    onClick={() => submitSearch()}
                  />
                </InputAdornment>
              ),
              endAdornment: search ? (
                <InputAdornment position="end">
                  <ActionIconButton
                    icon="close"
                    label="清空搜索"
                    iconSize={16}
                    onClick={() => {
                      setSearch('');
                      submitSearch('');
                    }}
                  />
                </InputAdornment>
              ) : undefined,
            },
          }}
        />
        <FormControl size="small">
          <InputLabel id="kb-linkage-filter-label">知识库归属</InputLabel>
          <Select
            labelId="kb-linkage-filter-label"
            label="知识库归属"
            value={linkageParam}
            onChange={(event) => {
              const next = String(event.target.value);
              update({ linkage: next === 'unlinked' ? 'unlinked' : null, page: null });
            }}
          >
            <MenuItem value="">全部文档</MenuItem>
            <MenuItem value="unlinked">未关联知识库</MenuItem>
          </Select>
        </FormControl>
        <FormControl size="small">
          <InputLabel id="doc-confidential-filter-label">保密级别</InputLabel>
          <Select
            labelId="doc-confidential-filter-label"
            label="保密级别"
            value={confidentialityParam === 'true' || confidentialityParam === 'false' ? confidentialityParam : ''}
            onChange={(event) => {
              const next = String(event.target.value);
              update({ confidential: next === 'true' || next === 'false' ? next : null, page: null });
            }}
          >
            <MenuItem value="">全部保密级别</MenuItem>
            <MenuItem value="false">普通</MenuItem>
            <MenuItem value="true">保密</MenuItem>
          </Select>
        </FormControl>
      </ResourceFilters>

      <QueryStatus query={documents} />

      {documents.data?.items.length === 0 && (
        hasActiveFilters ? (
          <EmptyState
            title="没有匹配的文档"
            detail="请调整搜索关键词或筛选条件。"
            action={<Button variant="outlined" onClick={clearFilters}>清空筛选</Button>}
          />
        ) : (
          <EmptyState title="暂无文档" detail="上传 PDF 或 Markdown 文件。" />
        )
      )}

      {documents.data && !documents.isError && documents.data.items.length > 0 && (
        <DocumentAiSelection key={JSON.stringify([currentPage, filters])}
          documents={documents.data.items} total={documents.data.total}
          loadAll={signal => documentManagementApi.list({ ...filters, offset: 0, limit: 100 }, signal)}>
          {selection => <ResourceGrid>
            {documents.data?.items.map(document => (
              <ResourceCard key={document.document_id} name={documentTitle(document)}
                selection={selection(document)}
                label={`查看文档 ${documentTitle(document)}`} updated={document.updated_at}
                testId={`document-card-${document.document_id}`}
                onOpen={() => navigate(`/documents/${encodeURIComponent(document.document_id)}`)}
                actions={[
                  { label: '替换原始文件', icon: 'upload', run: () => {
                    setReplacing(document.document_id);
                    replaceInput.current?.click();
                  } },
                  { label: '删除文档', icon: 'trash', danger: true, run: () => setDeleting(document.document_id) },
                ]}>
                <Stack direction="row" alignItems="flex-start" gap={1.25}>
                  <FileTypeIcon extension={document.extension} />
                  <Box flex={1} minWidth={0}>
                    <DocumentTitle title={documentTitle(document)} original={document.name} />
                    <Typography fontSize={13} color="text.secondary" mt={0.5}>
                      {fileSize(document.size_bytes)} · V{document.latest_source_revision}
                    </Typography>
                  </Box>
                  {document.confidential && (
                    <ResourceIndicator icon="shieldCheck" label="保密文档" tone="confidential" />
                  )}
                </Stack>
                <ResourceInfo>
                  {document.linked_kb_count != null && (
                    <Stack direction="row" alignItems="center" gap={0.75} ml="auto">
                      <Icon name="library" size={15} />
                      {document.linked_kb_count === 0 ? '未关联知识库' : `知识库 ${document.linked_kb_count} 个`}
                    </Stack>
                  )}
                </ResourceInfo>
              </ResourceCard>
            ))}
          </ResourceGrid>}
        </DocumentAiSelection>
      )}

      {documents.data && documents.data.total > PAGE_SIZE && (
        <Pagination
          page={currentPage}
          size={PAGE_SIZE}
          total={documents.data.total}
          onChange={(next) => update({ page: next === 1 ? null : next })}
        />
      )}

      <Dialog open={Boolean(deleting)} onClose={() => setDeleting(null)}>
        <DialogTitle>全局删除文档？</DialogTitle>
        <DialogContent>
          此操作会删除文档及相关处理数据，并影响所有关联知识库。确认继续吗？
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setDeleting(null)}>取消</Button>
          <Button color="error" variant="contained" disabled={remove.isPending} onClick={() => deleting && remove.mutate(deleting)}>
            确认删除
          </Button>
        </DialogActions>
      </Dialog>
    </>
  );
}

export const DocumentLibrary = DocumentLibraryV3;
