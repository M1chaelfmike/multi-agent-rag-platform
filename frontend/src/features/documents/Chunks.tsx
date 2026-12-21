import { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { Box, Chip, List, ListItemButton, MenuItem, Stack, TextField, Typography } from '@mui/material';
import { processingRunsApi } from '../../api/processingRuns';
import type { Chunk, RunContent } from '../../api/types';
import { MarkdownPreview } from '../../components/MarkdownPreview';
import { CopyableId, EmptyState, Pagination, Panel, QueryStatus } from '../../components/ui';
import { useUrlState } from '../../hooks/useUrlState';

const size = 20;
export function Chunks({ runId, content }: { runId: string; content: RunContent }) {
  const { params, page, update } = useUrlState();
  const build = content.chunk_builds.find((item) => item.id === params.get('build')) ?? content.chunk_builds[0];
  const currentPage = page('chunkPage');
  const query = useQuery({ queryKey: ['chunks', runId, build?.id, currentPage], enabled: Boolean(build),
    queryFn: ({ signal }) => processingRunsApi.chunks(runId, build.id, { offset: (currentPage - 1) * size, limit: size }, signal) });
  const [filter, setFilter] = useState('');
  const [kind, setKind] = useState('');
  const items = query.data?.items ?? [];
  const kinds = [...new Set(items.flatMap((item) => item.block_kinds))];
  const needle = filter.trim().toLocaleLowerCase();
  const visible = items.filter((item) => (!kind || item.block_kinds.includes(kind)) &&
    (!needle || [item.chunk_text, ...item.heading_path].some((part) => part.toLocaleLowerCase().includes(needle))));
  const selected = visible.find((item) => item.id === params.get('chunk')) ?? visible[0];
  if (!build) return <Panel><EmptyState title="暂无已完成的 ChunkBuild" /></Panel>;
  return <Stack gap={2}>
    <TextField sx={{ maxWidth: 450 }} select value={build.id} label="ChunkBuild 版本" onChange={(event) => {
      setFilter(''); setKind(''); update({ build: event.target.value, chunkPage: null, chunk: null });
    }}>
      {content.chunk_builds.map((item) => <MenuItem key={item.id} value={item.id}>{item.chunker_version} · {item.chunk_count} 个 Chunk · {item.id.slice(0, 8)}</MenuItem>)}
    </TextField>
    <Box className="split-chunks">
      <Panel title="Chunk 列表">
        <Stack className="panel-body" gap={1}>
          <TextField label="搜索当前页" value={filter} onChange={(event) => setFilter(event.target.value)} />
          <TextField select label="类型（当前页）" value={kinds.includes(kind) ? kind : ''} onChange={(event) => setKind(event.target.value)}>
            <MenuItem value="">全部类型</MenuItem>{kinds.map((value) => <MenuItem key={value} value={value}>{value}</MenuItem>)}
          </TextField>
        </Stack>
        <QueryStatus query={query} />
        {query.data && <>
          {visible.length ? <List disablePadding sx={{ maxHeight: 490, overflowY: 'auto', borderTop: '1px solid', borderColor: 'divider' }}>
            {visible.map((item) => <ListItemButton key={item.id} selected={item.id === selected?.id} onClick={() => update({ chunk: item.id })}
              sx={{ borderBottom: '1px solid', borderColor: 'divider', alignItems: 'flex-start' }}>
              <Stack gap={0.5} minWidth={0}><Typography fontWeight={700}>#{item.chunk_index + 1} · {item.block_kinds.join(' / ')}</Typography>
                <Typography className="wrap" variant="caption">{item.heading_path.join(' › ')}</Typography>
                <Typography className="wrap" variant="caption" color="text.secondary">{item.chunk_text.slice(0, 124)}{item.chunk_text.length > 124 ? '…' : ''}</Typography>
              </Stack>
            </ListItemButton>)}
          </List> : <EmptyState title="当前页没有匹配的 Chunk" />}
          <Pagination page={currentPage} size={size} total={query.data.total} onChange={(value) => { setKind(''); update({ chunkPage: value, chunk: null }); }} />
        </>}
      </Panel>
      <Panel title={selected ? 'Chunk #' + (selected.chunk_index + 1) : 'Chunk 内容'}>
        {selected ? <ChunkDetail key={selected.id} chunk={selected} version={build.chunker_version} /> : <EmptyState title="请选择一个 Chunk" />}
      </Panel>
    </Box>
  </Stack>;
}
function ChunkDetail({ chunk, version }: { chunk: Chunk; version: string }) {
  return <Stack className="panel-body" gap={1.5}>
    <Stack direction="row" gap={0.75} flexWrap="wrap">{chunk.block_kinds.map((value) => <Chip key={value} label={value} size="small" />)}{chunk.is_oversized && <Chip label="Oversized" color="warning" size="small" />}</Stack>
    <Typography color="text.secondary" variant="body2" className="wrap">{chunk.heading_path.join(' › ') || '无标题路径'}</Typography>
    <Typography color="text.secondary" variant="caption">来源行 {chunk.source_start_line}–{chunk.source_end_line} · {chunk.char_count ?? Array.from(chunk.chunk_text).length} 字符 · {version}</Typography>
    <CopyableId value={chunk.id} />
    {chunk.content_sha256 && <Typography variant="caption" className="wrap">SHA-256 · {chunk.content_sha256}</Typography>}
    <MarkdownPreview markdown={chunk.chunk_text} />
  </Stack>;
}
