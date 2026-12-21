import { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { Alert, Box, Button, Chip, Stack, Tooltip, Typography } from '@mui/material';
import { ApiError } from '../../api/client';
import { documentManagementApi } from '../../api/documentManagement';
import { v5RetrievalApi } from '../../api/v5Retrieval';
import { DataTable, EmptyState, QueryStatus } from '../../components/ui';
import { useAuth } from '../../hooks/useAuth';
import { ChunkBuildSelector } from '../retrieval/ChunkBuildSelector';
import { ChunkDrawer, chunkFacts } from './ChunkDrawer';

export function DocumentChunkTab({ documentId, kbId }: { documentId: string; kbId?: string }) {
  const auth = useAuth();
  const scope = [documentId, kbId, auth.principal_id, auth.role, auth.can_view_confidential];
  const [buildId, setBuildId] = useState('');
  const [cursors, setCursors] = useState<number[]>([]);
  const cursor = cursors.at(-1);
  const [selected, select] = useState('');
  const options = useQuery({
    queryKey: ['v5-chunk-options', ...scope],
    queryFn: ({ signal }) => v5RetrievalApi.documentOptions(documentId, kbId, signal),
    retry: false, gcTime: 0,
  });
  const active = 'cdp_native';
  const chunks = useQuery({
    queryKey: ['v5-doc-chunks', ...scope, active, cursor, buildId],
    queryFn: ({ signal }) => documentManagementApi.chunks(
      documentId, active, cursor, 50, kbId, signal, buildId || undefined,
    ),
    enabled: Boolean(documentId),
    retry: false, gcTime: 0,
  });
  if (chunks.error instanceof ApiError && chunks.error.status === 409 &&
    /STAGE_LOCKED|尚未开放|UPLOAD/.test(chunks.error.message)) {
    return <Alert severity="info">尚未开放。当前服务端最大开放阶段未包含 CHUNK，未创建 ChunkBuild 或 Chunk。</Alert>;
  }
  const data = chunks.isSuccess ? chunks.data : undefined;
  const resources = options.isSuccess ? options.data : undefined;
  const searchable = resources?.builds ?? [];
  const builds = [...searchable, ...(resources?.freshness?.builds ?? [])
    .filter(b => !searchable.some(other => other.build_id === b.build_id))].filter(b => b.strategy_id === active);
  const items = data?.items ?? [];
  const actual = items[0]?.build_id;
  const mismatch = !!(buildId && actual && actual !== buildId);
  const current = items.find(item => item.chunk_id === selected);
  function changePage(next: number[]) { setCursors(next); select(''); }
  return <Stack gap={2} data-testid="document-chunk-tab">
    <Stack direction="row" alignItems="center" gap={1.5} flexWrap="wrap">
      <Chip size="small" label="CDP Native V2" />
      {builds.length > 0 && <Box sx={{ width: { xs: '100%', sm: 275 }, maxWidth: '100%' }}>
        <ChunkBuildSelector builds={builds} value={builds.some(b => b.build_id === actual) ? actual! : ''}
          onChange={id => { setBuildId(id); changePage([]); }} />
      </Box>}
      {data && <Typography variant="body2" color="text.secondary">共 {data.total} 个 Chunk</Typography>}
      {data?.stale && <Chip size="small" color="warning" label="已有更新的原文版本" />}
      {(cursors.length > 0 || data?.next_cursor != null) && <Stack direction="row" gap={1} ml="auto" alignItems="center">
        <Button disabled={!cursors.length} onClick={() => changePage(cursors.slice(0, -1))}>上一页</Button>
        <Typography variant="body2">第 {cursors.length + 1} 页</Typography>
        <Button disabled={data?.next_cursor == null}
          onClick={() => data?.next_cursor != null && changePage([...cursors, data.next_cursor])}>下一页</Button>
      </Stack>}
    </Stack>
    {mismatch && <Alert severity="warning">当前服务未返回所选构建，以下显示实际返回的版本。</Alert>}
    <QueryStatus query={chunks} />
    {data && !items.length && <EmptyState title="尚未构建 Chunk" detail="可在任务中心继续推进至文档切分阶段。" />}
    {!!items.length && <Box sx={{
      '& .MuiTable-root': { tableLayout: 'fixed', width: '100%' },
      '& td, & th': { px: { xs: 0.5, sm: 1.25 }, py: 1.5 },
      '& :is(td,th):first-of-type': { width: { xs: 40, sm: 64 } },
      '& :is(td,th):nth-of-type(3)': { width: 148, display: { xs: 'none', sm: 'table-cell' } },
      '& :is(td,th):nth-of-type(4)': { width: 136, display: { xs: 'none', md: 'table-cell' } },
      '& :is(td,th):last-of-type': { width: { xs: 62, sm: 86 }, textAlign: 'right' },
    }}>
      <DataTable headers={['序号', '章节与摘要', '正文长度', '来源与结构', '操作']} rows={items.map(item => {
        const facts = chunkFacts(item);
        const source = [facts.pages.length ? '第 ' + facts.pages.join('、') + ' 页' : '', facts.kind].filter(Boolean).join(' · ');
        const length = facts.length + ' 字符' + (facts.tokens != null ? ' · 离线 ' + facts.tokens + ' Token' : '');
        return { id: item.chunk_id, cells: [
          <Typography variant="body2" color="text.secondary">#{item.seq}</Typography>,
          <Stack gap={0.4}>
            {facts.heading && <Typography fontWeight={650} variant="body2" noWrap>{facts.heading}</Typography>}
            <Typography variant="body2" color="text.secondary" sx={{ overflowWrap: 'anywhere', display: '-webkit-box',
              WebkitBoxOrient: 'vertical', WebkitLineClamp: 2, overflow: 'hidden' }}>
              {item.text.replace(/!\[[^\]]*\]\([^)]+\)/g, '[图片]').slice(0, 180)}
            </Typography>
            <Typography variant="caption" sx={{ display: { xs: 'block', sm: 'none' } }}>{length}</Typography>
            <Typography variant="caption" sx={{ display: { xs: 'block', md: 'none' } }}>{source}</Typography>
            {!!facts.warnings.length && <Tooltip title={facts.warnings.join(' · ')}>
              <Chip size="small" color="warning" variant="outlined" sx={{ alignSelf: 'start' }} label="需核查" />
            </Tooltip>}
          </Stack>,
          length, source || '未提供',
          <Button size="small" sx={{ minWidth: 0 }} aria-label={'查看分块 ' + item.seq}
            onClick={() => select(item.chunk_id)}>查看</Button>,
        ] };
      })} />
    </Box>}
    {current && <ChunkDrawer key={current.chunk_id} chunk={current} documentId={documentId} kbId={kbId}
      move={delta => select(items[items.indexOf(current) + delta]?.chunk_id ?? '')}
      first={current === items[0]} last={current === items.at(-1)} onDenied={select} close={() => select('')} />}
  </Stack>;
}
