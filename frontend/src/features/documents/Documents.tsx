import { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { Box, Button, Menu, MenuItem, Stack, TextField, Typography } from '@mui/material';
import { Link } from 'react-router-dom';
import { documentsApi } from '../../api/documents';
import type { LibraryDocument } from '../../api/types';
import { privateAssetsApi } from '../../api/v5Knowledge';
import { ActionIconButton, DataTable, EmptyState, Icon, PageHeader, Pagination, Panel, QueryStatus, StatusChip, fileSize, formatDate } from '../../components/ui';
import { useAuth } from '../../hooks/useAuth';
import { scope, useIndexes } from '../../hooks/useQueries';
import { useUrlState } from '../../hooks/useUrlState';
import { AttachDocument, DetachDocument, EditDocument } from './DocumentActions';
import { documentName } from './DocumentSelector';

export const documentRoute = (doc: string, kbId?: string) => (kbId ? '/knowledge-bases/' + kbId : '') + '/documents/' + doc;
export const runStatuses = ['queued', 'running', 'completed', 'failed', 'interrupted', 'cancelled'] as const;
const statusNames = ['排队中', '运行中', '已完成', '失败', '已中断', '已取消'];

export function RunStatusFilter({ value, onChange }: { value: string; onChange: (value: string) => void }) {
  return <TextField sx={{ minWidth: 140 }} select label="处理状态" value={value} onChange={(event) => onChange(event.target.value)}>
    <MenuItem value="">全部状态</MenuItem>{runStatuses.map((status, index) => <MenuItem key={status} value={status}>{statusNames[index]}</MenuItem>)}
  </TextField>;
}
export function Documents(props: { kbId?: string; canAttach?: boolean }) {
  const { params } = useUrlState();
  if (!props.kbId && params.get('source') === 'v5') return <V5DocumentsList />;
  return <LegacyDocuments {...props} />;
}

const V5_ASSET_PAGE_SIZE = 12;

function V5DocumentsList() {
  const auth = useAuth();
  const { params, page, update } = useUrlState();
  const currentPage = page();
  const q = params.get('q') ?? '';
  const query = useQuery({
    queryKey: ['v5-private-assets', auth.principal_id, 'list', 'global', currentPage, q],
    queryFn: ({ signal }) => privateAssetsApi.list({
      limit: V5_ASSET_PAGE_SIZE,
      offset: (currentPage - 1) * V5_ASSET_PAGE_SIZE,
      q: q || undefined,
    }, signal),
  });
  return <>
    <PageHeader
      title="文档"
      description="浏览 V5 文件管理中的原始文件资产。"
      actions={<Button component={Link} to="/documents" variant="outlined">原有文档列表</Button>}
    />
    <Panel title="V5 原始文件">
      <Stack className="panel-body">
        <SearchDocuments key={q} query={q} onSearch={(next) => update({ q: next, page: null })} />
      </Stack>
      <QueryStatus query={query} />
      {query.data && <>
        {query.data.items.length
          ? <Stack>
            {query.data.items.map((asset) => <Link
              key={asset.asset_id}
              to={'/documents/' + encodeURIComponent(asset.asset_id) + '?source=v5'}
              style={{ color: 'inherit', textDecoration: 'none' }}
            >
              <Stack
                direction="row"
                alignItems="center"
                gap={1.5}
                px={2}
                py={1.35}
                sx={{ borderTop: '1px solid', borderColor: 'divider', '&:hover': { bgcolor: 'action.hover' } }}
              >
                <Box flex={1} minWidth={0}>
                  <Typography fontWeight={640} className="wrap">{asset.name}</Typography>
                  <Typography variant="caption" color="text.secondary">
                    {asset.file_type.toUpperCase()} · {fileSize(asset.size_bytes)} · 归属人 {asset.owner_display || '—'}
                    {asset.ephemeral ? ' · 临时文件' : ''}
                  </Typography>
                </Box>
                <Icon name="arrow" size={16} />
              </Stack>
            </Link>)}
          </Stack>
          : <EmptyState
            title={q ? '没有符合搜索条件的文件' : '暂无可访问的 V5 原始文件'}
            detail={q ? '请调整文件名后重试。' : '文件上传与处理仍由文件管理系统负责。'}
          />}
        {query.data.total > V5_ASSET_PAGE_SIZE && <Pagination
          page={currentPage}
          size={V5_ASSET_PAGE_SIZE}
          total={query.data.total}
          onChange={(next) => update({ page: next === 1 ? null : next })}
        />}
      </>}
    </Panel>
  </>;
}

function LegacyDocuments({ kbId, canAttach = true }: { kbId?: string; canAttach?: boolean }) {
  const { params, page, update } = useUrlState();
  const currentPage = page();
  const q = params.get('q') ?? '';
  const status = params.get('status') ?? '';
  const limit = 15;
  const query = useQuery({
    queryKey: [...scope.documents, 'list', kbId, currentPage, q, status],
    queryFn: ({ signal }) => documentsApi.list(kbId, { offset: (currentPage - 1) * limit, limit, q, run_status: status, details: 'true' }, signal),
  });
  const indexes = useIndexes(kbId);
  const [add, setAdd] = useState(false);
  const [edit, setEdit] = useState<LibraryDocument | null>(null);
  const [detach, setDetach] = useState<LibraryDocument | null>(null);
  const [menu, setMenu] = useState<{ anchor: HTMLElement; doc: LibraryDocument } | null>(null);
  return <>
    {!kbId && <PageHeader
      title="文档"
      description="浏览所有已登记的 PDF 与处理版本。"
      actions={<Button component={Link} to="/documents?source=v5" variant="outlined">V5 文件</Button>}
    />}
    <Panel title={kbId ? '库内文档' : '全部文档'} tools={kbId && canAttach ? <Button variant="outlined" startIcon={<Icon name="plus" size={16} />} onClick={() => setAdd(true)}>添加已有文档</Button> : undefined}>
      <Stack className="panel-body" direction={{ xs: 'column', sm: 'row' }} justifyContent="space-between" gap={2}>
        <SearchDocuments key={q} query={q} onSearch={(next) => update({ q: next, page: null })} />
        <RunStatusFilter value={status} onChange={(next) => update({ status: next, page: null })} />
      </Stack>
      <QueryStatus query={query} />
      {kbId && <QueryStatus query={indexes} />}
      {query.data && <>
        <DataTable headers={['文件名称', '文件大小', '解析状态', 'Chunk 数量', ...(kbId ? ['索引状态'] : []), '登记时间', '操作']} rows={query.data.items.map((doc) => {
          const count = indexes.data?.items.filter((index) => index.document_id === doc.id).length;
          return { id: doc.id, cells: [
            <Link to={documentRoute(doc.id, kbId)} className="wrap">{documentName(doc)}</Link>, fileSize(doc.size_bytes), <StatusChip value={doc.latest_run_status} />,
            doc.latest_chunk_count ?? '—', ...(kbId ? [count === undefined ? '—' : count ? <StatusChip value="ready" /> : '未索引'] : []),
            formatDate(doc.created_at), <ActionIconButton icon="dots" iconSize={17} label={'文档操作 ' + documentName(doc)} tooltip="更多文档操作" onClick={(event) => setMenu({ anchor: event.currentTarget, doc })} />,
          ] };
        })} empty="没有符合条件的文档" />
        <Pagination page={currentPage} size={limit} total={query.data.total} onChange={(value) => update({ page: value })} />
      </>}
    </Panel>
    <Menu open={Boolean(menu)} anchorEl={menu?.anchor} onClose={() => setMenu(null)}>
      {menu && <MenuItem component={Link} to={documentRoute(menu.doc.id, kbId)}>查看详情</MenuItem>}
      {menu && <MenuItem onClick={() => { setEdit(menu.doc); setMenu(null); }}>编辑文档</MenuItem>}
      {menu && kbId && <MenuItem sx={{ color: 'error.main' }} onClick={() => { setDetach(menu.doc); setMenu(null); }}>移出知识库</MenuItem>}
    </Menu>
    {add && kbId && <AttachDocument kbId={kbId} onClose={() => setAdd(false)} />}
    {edit && <EditDocument document={edit} onClose={() => setEdit(null)} />}
    {detach && kbId && <DetachDocument document={detach} kbId={kbId} onClose={() => setDetach(null)} />}
    {!kbId && <Typography variant="caption" color="text.secondary" display="block" mt={1}>从目标知识库上传 PDF 或添加已有文档。</Typography>}
  </>;
}
function SearchDocuments({ query, onSearch }: { query: string; onSearch: (value: string) => void }) {
  const [term, setTerm] = useState(query);
  return <Stack component="form" onSubmit={(event) => { event.preventDefault(); onSearch(term.trim()); }} direction="row" gap={1}>
    <TextField fullWidth label="文件名或标题" value={term} onChange={(event) => setTerm(event.target.value)} inputProps={{ maxLength: 200 }} />
    <Button type="submit" variant="outlined" sx={{ flexShrink: 0 }}>搜索</Button>
  </Stack>;
}
