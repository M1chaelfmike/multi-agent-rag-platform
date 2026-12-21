import { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { Alert, Box, Button, MenuItem, Stack, Tab, Tabs, TextField, Typography } from '@mui/material';
import { Link, useParams, useSearchParams } from 'react-router-dom';
import { documentsApi } from '../../api/documents';
import { knowledgeBasesApi } from '../../api/knowledgeBases';
import { processingRunsApi } from '../../api/processingRuns';
import { privateAssetsApi } from '../../api/v5Knowledge';
import type { LibraryDocument, ProcessingRun, RunContent } from '../../api/types';
import { KnowledgeBaseSelector } from '../../components/KnowledgeBaseSelector';
import { MarkdownPreview } from '../../components/MarkdownPreview';
import { modelLabel } from '../../components/ModelSelector';
import { ActionIconButton, CopyableId, DataTable, EmptyState, PageHeader, Pagination, Panel, QueryStatus, StatusChip, fileSize, formatDate } from '../../components/ui';
import { active, scope, useIndexes, useRun, useRuns } from '../../hooks/useQueries';
import { useAuth } from '../../hooks/useAuth';
import { useUrlState } from '../../hooks/useUrlState';
import { Indexing } from '../indexing/Indexing';
import { AutoIndexStatus } from '../indexing/AutoIndexStatus';
import { RunDetails } from '../processing/RunDetails';
import { Chunks } from './Chunks';
import { DocumentDeletionPlan } from './DocumentDeletionPlan';
import { EditDocument } from './DocumentActions';
import { documentName } from './DocumentSelector';
import { documentRoute } from './Documents';
import { RegenerateCaptions } from './RegenerateCaptions';

const tabs = [
  ['overview', '概览'], ['markdown', 'Markdown'], ['chunks', 'Chunks'], ['indexes', '向量索引'], ['runs', '处理记录'],
] as const;
export function DocumentDetails() {
  const { documentId, kbId } = useParams();
  const [search] = useSearchParams();
  if (search.get('source') === 'v5') {
    return <V5AssetDetails
      key={documentId + ':' + (search.get('kb_id') ?? '')}
      id={documentId!}
      kbId={search.get('kb_id') ?? undefined}
    />;
  }
  return <DocumentWorkspace key={String(kbId) + '/' + documentId} id={documentId!} kbId={kbId} />;
}

function V5AssetDetails({ id, kbId }: { id: string; kbId?: string }) {
  const auth = useAuth();
  const asset = useQuery({
    queryKey: ['v5-private-assets', auth.principal_id, 'detail', id, kbId ?? ''],
    queryFn: ({ signal }) => privateAssetsApi.get(id, kbId, signal),
  });
  return <>
    <QueryStatus query={asset} />
    {asset.data && <>
      <PageHeader title={asset.data.name} description="文件管理 · V5 原始文件" />
      <Box className="grid-two">
        <Panel title="文件元数据">
          <Stack gap={1} className="panel-body">
            <Typography>文件类型 · {asset.data.file_type.toUpperCase()}</Typography>
            <Typography>文件大小 · {fileSize(asset.data.size_bytes)}</Typography>
            <Typography className="wrap">归属人 · {asset.data.owner_display || '—'}</Typography>
            <Typography>文件状态 · {asset.data.ephemeral ? '临时文件' : '正式文件'}</Typography>
            {asset.data.expires_at && <Typography>过期时间 · {formatDate(asset.data.expires_at)}</Typography>}
            <Typography>版本 · {asset.data.rev}</Typography>
            <Typography variant="caption" color="text.secondary">文件资产标识</Typography>
            <CopyableId value={asset.data.asset_id} />
          </Stack>
        </Panel>
        <Panel title="身份说明">
          <Stack gap={1} className="panel-body">
            <Typography>当前详情使用 V5 文件管理权威身份 <code>asset_id</code> 加载。</Typography>
            <Typography color="text.secondary" variant="body2" className="wrap">
              同一文件资产可以关联多个知识库；知识库内的关联身份 `kb_document_id` 保持独立，不会改变文件的原始归属与访问权限。
            </Typography>
          </Stack>
        </Panel>
      </Box>
    </>}
  </>;
}
function DocumentWorkspace({ id, kbId }: { id: string; kbId?: string }) {
  const { params, update, page } = useUrlState();
  const tab = tabs.find(([value]) => value === params.get('tab'))?.[0] ?? 'overview';
  const index = page('runPage');
  const size = 12;
  const [edit, setEdit] = useState(false);
  const [regenerate, setRegenerate] = useState(false);
  const document = useQuery({ queryKey: [...scope.documents, 'detail', id], queryFn: ({ signal }) => documentsApi.get(id, signal) });
  const kb = useQuery({ queryKey: [...scope.kb, 'detail', kbId], queryFn: ({ signal }) => knowledgeBasesApi.get(kbId!, signal), enabled: Boolean(kbId) });
  const membership = useQuery({
    queryKey: [...scope.documents, 'membership', kbId, id],
    queryFn: ({ signal }) => documentsApi.list(kbId, { limit: 1, document_id: id }, signal).then((data) => data.items.some((item) => item.id === id)),
    enabled: Boolean(kbId),
  });
  const canUse = !kbId || membership.data === true;
  const requested = params.get('run');
  const build = params.get('build');
  const source = useRuns({ document_id: id, chunk_build_id: build || undefined, limit: 1 }, Boolean(canUse && build && !requested));
  const runs = useRuns({ document_id: id, limit: size, offset: (index - 1) * size }, canUse);
  const chosenRun = requested ?? (build ? source.data?.items[0]?.id : runs.data?.items[0]?.id);
  const selected = useRun(canUse ? chosenRun : undefined);
  const run = selected.data?.document_id === id ? selected.data : undefined;
  const needsContent = tab === 'overview' || tab === 'markdown' || tab === 'chunks';
  const content = useQuery({
    queryKey: [...scope.runs, 'content', run?.id, tab === 'overview'], queryFn: ({ signal }) => processingRunsApi.content(run!.id, signal, tab === 'overview'),
    enabled: Boolean(run && run.status === 'completed' && needsContent),
  });
  const indexes = useIndexes(canUse && tab !== 'indexes' ? kbId : undefined);
  const matches = indexes.data?.items.filter((item) => item.document_id === id);
  const data = document.data;
  const imageCount = run?.caption_regeneration_image_count;
  const parentRun = run?.model_config?.regenerated_from_run_id;
  const changeRun = (runId: string) => update({ run: runId, build: null, chunkPage: null, chunk: null, lines: null });
  return <>
    <QueryStatus query={document} />{kbId && <><QueryStatus query={kb} /><QueryStatus query={membership} /></>}
    {data && <PageHeader title={documentName(data)} description={kb.data ? '知识库 · ' + kb.data.name : data.original_filename}
      actions={<Stack direction="row" flexWrap="wrap" gap={1}>
        {run?.status === 'completed' && (imageCount ?? 0) > 0 &&
          <Button variant="contained" onClick={() => setRegenerate(true)}>重新生成图片解读</Button>}
        <ActionIconButton icon="edit" label="编辑文档" onClick={() => setEdit(true)} />
      </Stack>}>
      <Stack direction="row" alignItems="center" gap={1.3} mt={1.5} flexWrap="wrap">
        <StatusChip value={run?.status ?? data.storage_status} />
        <Typography color="text.secondary" variant="caption">{fileSize(data.size_bytes)} · {content.data?.chunk_builds[0]?.chunk_count ?? '—'} 个 Chunk</Typography>
        {kbId && matches && <Typography color="text.secondary" variant="caption">活动索引 {matches.length}</Typography>}
        {parentRun && <Button size="small" onClick={() => changeRun(parentRun)}>查看原处理版本</Button>}
      </Stack>
    </PageHeader>}
    {membership.data === false && <Alert severity="warning" action={<Button component={Link} to={documentRoute(id)}>查看全局文档</Button>}>此文档当前不属于该知识库。</Alert>}
    {data && canUse && <>
      <Tabs value={tab} onChange={(_, value: string) => update({ tab: value === 'overview' ? null : value })} className="section-tabs" aria-label="文档详情" variant="scrollable" scrollButtons="auto">
        {tabs.map(([value, label]) => <Tab key={value} value={value} label={label} />)}
      </Tabs>
      {tab !== 'runs' && <AutoIndexStatus requests={run?.auto_index} kbId={kbId} />}
      {tab !== 'indexes' && <Stack gap={1.2} mb={2}>
        <QueryStatus query={runs} />
        {build && !requested && <QueryStatus query={source} />}
        {build && !requested && source.data?.total === 0 && <Alert severity="warning">该 ChunkBuild 的源处理记录已不可用。</Alert>}
        {!!runs.data?.total && <Stack direction={{ xs: 'column', sm: 'row' }} alignItems={{ sm: 'center' }} gap={1.8}>
          <TextField select sx={{ minWidth: 265 }} value={chosenRun ?? ''} label="处理版本" onChange={(event) => changeRun(event.target.value)}>
            {chosenRun && !runs.data.items.some((item) => item.id === chosenRun) && <MenuItem value={chosenRun}>{chosenRun}</MenuItem>}
            {runs.data.items.map((item) => <MenuItem value={item.id} key={item.id}>{formatDate(item.created_at)} · {item.id.slice(0, 8)}</MenuItem>)}
          </TextField>
          <Pagination page={index} size={size} total={runs.data.total} onChange={(value) => update({ runPage: value, run: chosenRun ?? null })} />
        </Stack>}
        {chosenRun && <QueryStatus query={selected} />}
        {selected.data && !run && <Alert severity="error">所选处理版本不属于此文档。</Alert>}
      </Stack>}
      {tab === 'overview' && <DocumentOverview document={data} run={run} content={content.data} />}
      {(tab === 'markdown' || tab === 'chunks') && <>
        {tab === 'markdown' && run?.status === 'completed' && (imageCount ?? 0) === 0 &&
          <Alert severity="info" sx={{ mb: 2 }}>{imageCount === undefined ? '当前 API 版本尚未提供图片解读重新生成功能。'
            : imageCount === null ? '当前版本的本地 PDF 或解析产物不可用。' : '当前版本没有图片解读可重新生成。'}</Alert>}
        {run?.status === 'completed' ? <>
          <QueryStatus query={content} />
          {content.data && (tab === 'markdown' ? <Panel title="最终 Markdown"><Stack gap={1} className="panel-body">
            {params.get('lines') && <Alert severity="info">检索命中源 Markdown 行 {params.get('lines')}</Alert>}
            <MarkdownPreview key={run.id} markdown={content.data.markdown} showSource />
          </Stack></Panel> : <Chunks key={run.id} runId={run.id} content={content.data} />)}
        </> : <Panel>{run && parentRun && active(run.status)
          ? <EmptyState title="正在生成新的图片解读" detail="发布完成后，此处将显示新版 Markdown。"
            action={<Button component={Link} to={'/tasks?run=' + run.id + (kbId ? '&kb=' + kbId : '')}>查看任务进度</Button>} />
          : <EmptyState title="当前版本没有可读取的最终 Markdown 和 Chunk" />}</Panel>}
      </>}
      {tab === 'indexes' && (kbId
        ? <Indexing kbId={kbId} documentId={id} sourceFileId={data.source_file_id} readOnly={kb.data?.status !== 'active'} />
        : <GlobalDocumentIndexes id={id} />)}
      {tab === 'runs' && <Stack gap={2}>
        <Panel title="历史处理记录">{runs.data && <DataTable headers={['版本', '状态', '尝试', '开始时间', '完成时间']} empty="暂无处理记录" rows={runs.data.items.map((item) => ({
          id: item.id, cells: [<Button onClick={() => changeRun(item.id)}>{item.id.slice(0, 12)}</Button>, <StatusChip value={item.status} />,
            item.attempt_count + '/' + item.max_attempts, formatDate(item.started_at ?? item.created_at), formatDate(item.finished_at)],
        }))} />}</Panel>
        {run && <Panel title="选中记录"><Box className="panel-body"><RunDetails key={run.id} run={run} /></Box></Panel>}
      </Stack>}
    </>}
    {edit && data && <EditDocument document={data} onClose={() => setEdit(false)} />}
    {regenerate && run?.status === 'completed' && <RegenerateCaptions key={run.id} run={run} onClose={() => setRegenerate(false)}
      onQueued={(id) => {
        setRegenerate(false);
        update({ tab: 'markdown', run: id, build: null, chunkPage: null, chunk: null, lines: null, runPage: null });
      }} />}
  </>;
}
function DocumentOverview({ document, run, content }: { document: LibraryDocument; run?: ProcessingRun; content?: RunContent }) {
  return <Box className="grid-two">
    <Panel title="文件元数据"><Stack gap={1} className="panel-body">
      <Typography className="wrap">原文件 · {document.original_filename ?? '—'}</Typography>
      <Typography>文件大小 · {fileSize(document.size_bytes)}</Typography>
      <Typography>页数 {document.page_count ?? '—'} · 语言 {document.language ?? '—'}</Typography>
      <Typography className="wrap">DOI · {document.doi ?? '—'}</Typography>
      <Typography>登记时间 · {formatDate(document.created_at)}</Typography>
      <Typography variant="caption" color="text.secondary">SHA-256</Typography><CopyableId value={document.sha256} />
      <DocumentDeletionPlan id={document.id} />
    </Stack></Panel>
    <Panel title="解析与切分"><Stack gap={1} className="panel-body">
      {run ? <>
        <Typography className="wrap">VLM · {run.model_config ? modelLabel(run.model_config) : '无模型快照'}</Typography>
        <Typography>质量状态 · {run.quality_status ?? '—'}</Typography>
        <Typography>当前阶段 · {run.current_stage ?? '—'}</Typography>
        {content?.integrity && <Typography>质量检查 · 图片 {content.integrity.image_count ?? '—'} · 表格 {content.integrity.table_count ?? '—'}</Typography>}
        {content?.chunk_builds.map((build) => <Stack key={build.id} gap={0.5}>
          <Typography className="wrap">{build.chunker_version} · {build.chunk_count} 个 Chunk</Typography>
          {build.block_counts && <Typography variant="caption" className="wrap">{Object.entries(build.block_counts).map(([kind, count]) => kind + ' ' + count).join(' · ')}</Typography>}
          <CopyableId value={build.id} />
        </Stack>)}
      </> : <Typography color="text.secondary">暂无可读取的处理记录。</Typography>}
    </Stack></Panel>
  </Box>;
}
function GlobalDocumentIndexes({ id }: { id: string }) {
  const [kbId, setKbId] = useState('');
  return <Panel title="按知识库查看索引"><Stack className="panel-body" maxWidth={560} gap={1.5}>
    <KnowledgeBaseSelector value={kbId} onChange={setKbId} />
    <Button component={Link} disabled={!kbId} to={documentRoute(id, kbId) + '?tab=indexes'} variant="contained" sx={{ alignSelf: 'flex-start' }}>打开知识库文档</Button>
  </Stack></Panel>;
}
