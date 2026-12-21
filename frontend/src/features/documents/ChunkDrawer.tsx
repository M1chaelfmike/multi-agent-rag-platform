import { useEffect, useState } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { Alert, Box, Button, Chip, Divider, Drawer, MenuItem, Stack, Tab, Tabs, TextField, Typography } from '@mui/material';
import { ApiError } from '../../api/client';
import { documentManagementApi, type ChunkItem, type ChunkProjection, type ProjectionEmbedding } from '../../api/documentManagement';
import { v5RetrievalApi } from '../../api/v5Retrieval';
import { MarkdownPreview } from '../../components/MarkdownPreview';
import { formatResourceTime } from '../../components/ResourceList';
import { ActionIconButton, Icon, QueryStatus } from '../../components/ui';
import { useAuth } from '../../hooks/useAuth';

const kinds: Record<string, string> = {
  table: '表格', html_table: '表格', code_block: '代码', formula: '公式', image: '图片',
  caption: '图注', references: '参考文献', paragraph: '正文', heading: '标题',
};
const sources: Record<string, string> = {
  image: '原图', caption: '原始图注', vlm: 'VLM 图片描述（待核验）', mineru: 'MinerU 派生内容（待核验）',
};
const warnings: Record<string, string> = {
  image_url_fragment: '图片链接跨分块，检索时会排除残片', see_parent_for_header: '表头请查看上级结构',
  vlm_unverified: 'VLM 图片描述尚未核验', mineru_derived_unverified: 'MinerU 派生内容尚未核验',
  no_semantic_body: '正文缺少可检索内容，请核对原件',
};
function warningLabel(warning: string) {
  const kind = warning.match(/^(.+)_budget_exception$/)?.[1];
  return kind ? (kinds[kind] || kind) + '超过单块预算' : warnings[warning] || warning;
}
const states = {
  preview: '当前规则预览', verified: '历史摘要验证通过 · 重建输入',
  persisted: '已持久化输入', unavailable: '历史输入无法可靠恢复',
};
const strings = (v: unknown): string[] => Array.isArray(v) ? v.filter(x => typeof x === 'string' && x) : [];
const label = (v: unknown) => typeof v === 'string' ? v : '';

export function chunkFacts(chunk: ChunkItem) {
  const m = chunk.metadata ?? {};
  const kind = label(m.structure_type);
  const origin = new Set([...strings(m.sources), label(m.generated_by)].filter(Boolean));
  if (/^>\s*\*\*(Image description|图片解读)/im.test(chunk.text)) origin.add('vlm');
  if (/<details>\s*<summary>(line|flowchart|bar|scatter)<\/summary>/i.test(chunk.text)) origin.add('mineru');
  return {
    heading: strings(m.heading_path).join(' › ') || label(m.heading) || label(m.section),
    pages: Array.isArray(m.pages) ? m.pages.filter(n => Number.isInteger(n) && n > 0) as number[] : [],
    length: Array.from(chunk.text).length,
    tokens: typeof m.token_count === 'number' ? m.token_count : null,
    warnings: strings(m.warnings).map(warningLabel),
    kind: kinds[kind] ?? (kind || strings(m.block_kinds).join('、')),
    sources: [...origin].map(x => sources[x] ?? x),
  };
}

function Copy({ text, name }: { text: string; name: string }) {
  const [notice, setNotice] = useState('');
  return <Button size="small" startIcon={<Icon name="copy" size={16} />} onClick={async () => {
    try { await navigator.clipboard.writeText(text); setNotice('已复制'); }
    catch { setNotice('请手动复制'); }
  }}>{notice || name}</Button>;
}

function Facts({ values }: { values: Record<string, unknown> }) {
  return <Box component="dl" sx={{ display: 'grid', gridTemplateColumns: '105px minmax(0,1fr)', m: 0, gap: 1.25,
    '& dt': { color: 'text.secondary' }, '& dd': { m: 0, overflowWrap: 'anywhere' }, typography: 'body2' }}>
    {Object.entries(values).flatMap(([name, value]) => [
      <dt key={name}>{name}</dt>,
      <dd key={name + '-value'}>{value == null || value === '' ? '未提供'
        : typeof value === 'object' ? JSON.stringify(value) : String(value)}</dd>,
    ])}
  </Box>;
}

export function TokenCounts({ data, chunk }: { data?: ChunkProjection; chunk: ChunkItem }) {
  const size = chunk.params?.token_size ?? chunk.metadata?.token_size;
  const body = data?.body_tokens ?? chunkFacts(chunk).tokens;
  const input = data?.status === 'unavailable' ? null : data?.retrieval_tokens ?? data?.token_count;
  return <Box>
    <Facts values={{ '正文 Token': body, '检索文本 Token': input }} />
    <Typography variant="caption" color="text.secondary" component="p" mt={1}>
      离线估算{data?.token_source ? '（' + data.token_source + '）' : ''}，实际用量以服务商返回为准。
      {typeof size === 'number' && '切分窗口 ' + size + ' Token 仅限制原始正文。'}
      检索文本包含处理后的章节、表格和来源标记，完整输入受模型和服务商限制。
    </Typography>
  </Box>;
}

function Projection({ data, chunk }: { data: ChunkProjection; chunk: ChunkItem }) {
  const [compare, setCompare] = useState(false);
  const delta = data.char_count == null ? null : data.char_count - Array.from(chunk.text).length;
  return <>
    <Stack direction="row" gap={1} alignItems="center" flexWrap="wrap">
      <Chip size="small" color={data.status === 'preview' ? 'info' : data.status === 'unavailable' ? 'warning' : 'success'}
        label={states[data.status]} />
      <Typography variant="caption" color="text.secondary">{data.projection_version}</Typography>
    </Stack>
    {data.status !== 'unavailable' && data.retrieval_text && <>
      <Facts values={{
        '输入长度': data.char_count == null ? null : data.char_count + ' 字符'
          + (delta == null ? '' : '（较原文 ' + (delta > 0 ? '+' : '') + delta + '）')
          + (data.byte_count == null ? '' : ' · ' + data.byte_count + ' UTF-8 字节'),
      }} />
      <TokenCounts data={data} chunk={chunk} />
      <Stack direction="row" alignItems="center" justifyContent="space-between">
        <Button size="small" onClick={() => setCompare(!compare)} aria-pressed={compare}>
          {compare ? '收起对照' : '对照原文'}
        </Button>
        <Copy name="复制检索文本" text={data.retrieval_text} />
      </Stack>
      <Box sx={{ display: 'grid', gridTemplateColumns: { xs: 'minmax(0,1fr)', sm: compare ? 'repeat(2,minmax(0,1fr))' : 'minmax(0,1fr)' },
        gap: 1.5, '& pre': { whiteSpace: 'pre-wrap', overflowWrap: 'anywhere', m: 0, fontFamily: 'inherit', lineHeight: 1.8 } }}>
        {compare && <Box sx={{ p: 1.5, bgcolor: '#f8fafc', borderRadius: 1.5 }}>
          <Typography fontWeight={650} mb={1}>原始内容</Typography><pre>{chunk.text}</pre>
        </Box>}
        <Box sx={{ p: 1.5, bgcolor: '#f0f7ff', borderRadius: 1.5 }}>
          <Typography fontWeight={650} mb={1}>检索文本</Typography><pre>{data.retrieval_text}</pre>
        </Box>
      </Box>
      {data.parameters?.derived === 'quarantine' && <Typography variant="caption" color="text.secondary">
        移除内部图片地址和展示标记，区分图注与未核验的生成内容。
      </Typography>}
      <Facts values={{ '构造参数': data.parameters }} />
    </>}
  </>;
}

interface Props {
  documentId: string;
  kbId?: string;
  chunk: ChunkItem;
  move: (delta: number) => void;
  first: boolean;
  last: boolean;
  onDenied: (id: string) => void;
  close: () => void;
}

export function ChunkDrawer({ documentId, kbId, chunk, move, first, last, onDenied, close }: Props) {
  const auth = useAuth();
  const scope = [documentId, kbId, auth.principal_id, auth.role, auth.can_view_confidential, chunk.build_id];
  const [tab, setTab] = useState(0);
  const [embedding, setEmbedding] = useState('');
  const options = useQuery({
    queryKey: ['v5-chunk-embeddings', ...scope],
    queryFn: ({ signal }) => v5RetrievalApi.buildEmbeddings(documentId, chunk.build_id, kbId, signal),
    enabled: tab > 0, gcTime: 0, retry: false,
  });
  // Keep the preview's verified resource list while another input version loads.
  const inputQuery = (id?: string) => ({
    queryKey: ['v5-chunk-projection', ...scope, chunk.chunk_id, id],
    queryFn: ({ signal }: { signal: AbortSignal }) => documentManagementApi.projection(
      documentId, chunk.chunk_id, chunk.build_id, id, kbId, signal,
    ),
    enabled: tab > 0 && id !== '', gcTime: 0, retry: false,
  });
  const preview = useQuery(inputQuery());
  const selected = useQuery(inputQuery(embedding));
  const projection = embedding ? selected : preview;
  const client = useQueryClient();
  const denied = [preview.error, selected.error, options.error].some(e => e instanceof ApiError && [401, 403].includes(e.status));
  useEffect(() => {
    if (!denied) return;
    onDenied('');
    // Drop the visible page and force a new ACL check before showing any cached evidence.
    void client.resetQueries({ queryKey: ['v5-doc-chunks', documentId, kbId] });
    void client.invalidateQueries({ queryKey: ['phase3-document', documentId, kbId] });
  }, [client, denied, documentId, kbId, onDenied]);
  if (denied) return null;
  const facts = chunkFacts(chunk);
  const data = projection.isSuccess ? projection.data : undefined;
  const extra = data?.embeddings ?? (preview.isSuccess ? preview.data.embeddings : undefined);
  const indexed = options.isSuccess ? options.data.items.filter(e => e.build_id === chunk.build_id) : [];
  const indexedIds = new Set(indexed.map(e => e.embedding_id));
  const resources = new Map<string, ProjectionEmbedding>();
  for (const e of indexed) {
    resources.set(e.embedding_id, { ...e, label: e.model || e.label, projection_version: null });
  }
  for (const e of extra ?? []) {
    if (e.build_id !== chunk.build_id) continue;
    const known = resources.get(e.embedding_id);
    resources.set(e.embedding_id, { ...e, label: known?.label || e.label });
  }
  const m = chunk.metadata ?? {};
  const pdfUrl = chunk.source_version_id && chunk.source_extension === 'pdf' && facts.pages.length
    ? '/api/v1/v5/documents/' + encodeURIComponent(documentId) + '/source-versions/'
      + encodeURIComponent(chunk.source_version_id) + '/content' + (kbId ? '?kb_id=' + encodeURIComponent(kbId) : '')
      + '#page=' + facts.pages[0] : null;
  return <Drawer anchor="right" open onClose={close} slotProps={{ paper: {
    'aria-label': '分块详情', sx: { width: 'min(740px, 100%)', overflowWrap: 'anywhere' },
  } }}>
    <Stack direction="row" alignItems="center" gap={1} px={2.5} pt={2}>
      <Typography variant="h6">分块 #{chunk.seq}</Typography>
      {facts.kind && <Chip label={facts.kind} size="small" />}
      <Box flex={1} />
      <ActionIconButton icon="close" label="关闭分块详情" onClick={close} />
    </Stack>
    <Typography px={2.5} py={1} color="text.secondary" variant="body2">
      {facts.heading || '标题未提供'} · {facts.length} 字符
    </Typography>
    <Tabs value={tab} onChange={(_, next) => setTab(next)} sx={{ px: 1.5 }} aria-label="分块内容">
      {['原始内容', '检索文本', '元数据'].map(name => <Tab label={name} key={name} />)}
    </Tabs>
    <Divider />
    <Stack gap={2} p={{ xs: 2, sm: 2.5 }} overflow="auto" flex={1} key={tab}
      sx={{ '& > *': { flexShrink: 0 }, '& .md-preview': { overflowWrap: 'anywhere' } }}>
      {!!facts.warnings.length && <Alert severity="warning">{facts.warnings.join(' · ')}</Alert>}
      {tab === 0 ? <>
        <Stack direction="row" gap={1} flexWrap="wrap" alignItems="center">
          {pdfUrl && <Button component="a" size="small" href={pdfUrl} target="_blank" rel="noopener noreferrer">
            查看 PDF 第 {facts.pages[0]} 页
          </Button>}
          <Box flex={1} />
          <Copy name="复制正文" text={chunk.text} />
        </Stack>
        {!!facts.sources.length && <Typography variant="body2" color="text.secondary">
          内容来源 · {facts.sources.join(' / ')}
        </Typography>}
        {!!m.table_header && <Box component="details">
          <summary>关联表头</summary><MarkdownPreview markdown={label(m.table_header)}
            scope={{ documentId, markdownId: chunk.markdown_id, kbId }} />
        </Box>}
        <MarkdownPreview showSource markdown={chunk.text} scope={{ documentId, markdownId: chunk.markdown_id, kbId }} />
      </> : <>
        {options.isError && !extra && <Alert severity="info" action={<Button onClick={() => void options.refetch()}>重试</Button>}>
          无法列出此构建的向量资源。
        </Alert>}
        <TextField fullWidth size="small" select label="Embedding 输入版本" value={embedding}
          disabled={options.isPending && !extra} onChange={event => setEmbedding(event.target.value)}>
          <MenuItem value="">当前规则预览</MenuItem>
          {embedding && !resources.has(embedding) && <MenuItem value={embedding} disabled>所选版本不可用</MenuItem>}
          {[...resources.values()].map((e, i) => <MenuItem key={e.embedding_id} value={e.embedding_id}>
            {i + 1} · {e.label} · {formatResourceTime(e.created_at)}{e.projection_version && ' · ' + e.projection_version}
            {options.isSuccess && !indexedIds.has(e.embedding_id) && ' · 未列入检索'}
          </MenuItem>)}
        </TextField>
        {projection.error instanceof ApiError && projection.error.status === 404
          ? <Alert severity="info">此服务或资源暂未提供检索文本。</Alert> : <QueryStatus query={projection} />}
        {!!data?.warnings.length && <Alert severity="warning">{data.warnings.map(warningLabel).join(' · ')}</Alert>}
        {tab === 1 && data && <Projection key={embedding} data={data} chunk={chunk} />}
        {tab === 2 && <>
          <Facts values={{
            '切分策略': chunk.strategy_id, '策略版本': chunk.strategy_revision, '实现版本': m.implementation_rev,
            '标题路径': facts.heading, '原文页码': facts.pages.join('、'), '结构类型': facts.kind,
            '内容来源': facts.sources.join('、'), '切分参数': chunk.params, '切分原因': m.split_reason,
            '正文字符': facts.length, '来源范围': chunk.span,
            '规范化范围': m.normalized_span, '原始块范围': m.raw_block_spans,
            '原始块顺序': typeof m.discontinuous === 'boolean' ? m.discontinuous ? '非连续' : '连续' : null,
            '结构规则': m.structure_version, '正文校验': data ? data.content_verified ? '校验通过' : '未通过校验' : null,
            '检索规则': data?.projection_version, '输入来源': data && states[data.status],
          }} />
          <TokenCounts data={data} chunk={chunk} />
          <Box component="details" sx={{ '& summary': { cursor: 'pointer', color: 'primary.main', mb: 1.5 } }}>
            <summary>高级信息</summary>
            <Facts values={{
              'Chunk': chunk.chunk_id, 'ChunkBuild': chunk.build_id, 'Markdown': chunk.markdown_id,
              '父级结构': m.parent_id, '原始块': m.block_ids, '生成内容范围': m.generated_spans, '关联图片': strings(m.image_ids).join('、'),
              'Embedding': data?.embedding_id, '输入摘要': data?.retrieval_text_hash,
            }} />
          </Box>
        </>}
      </>}
    </Stack>
    <Divider />
    <Stack direction="row" justifyContent="space-between" px={2.5} py={1.5}>
      <Button size="small" disabled={first} onClick={() => move(-1)}>上一块</Button>
      <Button size="small" disabled={last} onClick={() => move(1)}>下一块</Button>
    </Stack>
  </Drawer>;
}
