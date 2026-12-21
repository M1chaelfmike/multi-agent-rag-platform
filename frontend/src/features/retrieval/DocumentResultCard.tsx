import { useLayoutEffect, useRef, useState } from 'react';
import { Box, Button, Chip, Stack, Tooltip, Typography } from '@mui/material';
import { Link } from 'react-router-dom';
import type { RetrievalResultItem } from '../../api/v5Retrieval';
import { DocumentTitle } from '../documents/DocumentTitle';

function Score({ value, rerank = false }: { value: number | null; rerank?: boolean }) {
  if (value == null || !Number.isFinite(value)) return null;
  return (
    <Chip
      size="small"
      title={String(value)}
      label={`${rerank ? '重排' : '向量'} ${value.toFixed(4)}`}
      sx={{
        bgcolor: rerank ? '#ECFDF5' : '#F1F5F9',
        color: rerank ? '#047857' : '#475569',
        fontVariantNumeric: 'tabular-nums',
      }}
    />
  );
}

export function DocumentResultCard({ item, reranked, documentLink }: {
  item: RetrievalResultItem;
  reranked: boolean;
  documentLink?: string;
}) {
  const body = useRef<HTMLParagraphElement>(null);
  const [expanded, setExpanded] = useState(false);
  const [overflow, setOverflow] = useState(false);
  const title = item.display_title?.trim() || item.document_name;

  useLayoutEffect(() => {
    const node = body.current;
    if (!node) return;
    const measure = () => {
      const lineHeight = parseFloat(getComputedStyle(node).lineHeight);
      const clipped = node.scrollHeight > Math.ceil(lineHeight * 5);
      setOverflow(clipped);
      if (!clipped) setExpanded(false);
    };
    measure();
    if (typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver(measure);
    observer.observe(node);
    return () => observer.disconnect();
  }, [item.text]);

  return (
    <Stack gap={1} data-testid={documentLink ? 'retrieval-result-item' : undefined} sx={{ p: 1.75, minWidth: 0, border: '1px solid #E2E8F0', borderRadius: 2, bgcolor: 'white' }}>
      <Stack direction="row" justifyContent="space-between" alignItems="center" gap={1} flexWrap="wrap">
        {documentLink ? (
          <Stack direction="row" alignItems="center" minWidth={0} flex="1 1 180px" gap={1}>
            <Typography variant="body2" color="primary.main" fontWeight={750}>#{item.rank}</Typography>
            <DocumentTitle title={title} original={item.document_name} />
          </Stack>
        ) : <Typography variant="body2" fontWeight={750}>第 {item.rank} 名 · Chunk #{item.seq}</Typography>}
        <Stack direction="row" gap={0.75} flexWrap="wrap">
          <Score value={item.vector_score} />
          {item.lexical_score != null && <Chip size="small" label={'BM25 ' + item.lexical_score.toFixed(4)} />}
          {reranked && <Score value={item.rerank_score} rerank />}
        </Stack>
      </Stack>
      {!documentLink && title !== item.document_name && <DocumentTitle title={title} original={item.document_name} />}
      {documentLink && (
        <Stack direction="row" alignItems="center" gap={0.75} flexWrap="wrap">
          {item.source_kbs.length > 0 && (
            <Tooltip title={item.source_kbs.join('、')}>
              <Typography noWrap color="text.secondary" variant="body2" maxWidth="65%">
                {item.source_kbs[0]}
              </Typography>
            </Tooltip>
          )}
          {item.source_kbs.length > 1 && (
            <Tooltip title={item.source_kbs.slice(1).join('、')}>
              <Chip size="small" label={`+${item.source_kbs.length - 1}`} />
            </Tooltip>
          )}
          <Typography variant="body2" color="text.secondary">
            {item.source_kbs.length > 0 && '· '}Chunk #{item.seq}
          </Typography>
        </Stack>
      )}
      {(!!item.pages?.length || !!item.heading_path?.length) && <Typography variant="body2" color="text.secondary"
        sx={{ overflowWrap: 'anywhere' }}>
        {[item.pages?.length ? '第 ' + item.pages.join('、') + ' 页' : '', item.heading_path?.join(' › ')].filter(Boolean).join(' · ')}
      </Typography>}
      <Box component="p" ref={body} sx={{
        m: 0, typography: 'body2', lineHeight: 1.75,
        whiteSpace: 'pre-wrap', overflowWrap: 'anywhere',
        maxHeight: expanded ? 'none' : '8.75em', overflow: 'hidden',
      }}>
        {item.text}
      </Box>
      {(item.source_version_id || item.dense_rank || item.lexical_rank || item.rrf_rank) && (
        <Box component="details" typography="body2" color="text.secondary" sx={{ overflowWrap: 'anywhere' }}>
          <summary>排名与证据来源</summary>
          <div>最终排名 #{item.rank} · {title} · Chunk #{item.seq}</div>
          {!!item.source_kbs.length && <div>知识库 · {item.source_kbs.join('、')}</div>}
          {item.dense_rank != null && <div>Dense #{item.dense_rank} · 向量分 {item.vector_score ?? '未提供'}</div>}
          {item.lexical_rank != null && <div>Lexical #{item.lexical_rank} · BM25 {item.lexical_score ?? '未提供'}</div>}
          {item.rrf_rank != null && <div>RRF #{item.rrf_rank} · 融合分 {item.rrf_score ?? '未提供'}（仅用于排序）</div>}
          {item.rerank_score != null && <div>重排分 · {item.rerank_score}</div>}
          {item.source_version_id && <div>原文版本 · {item.source_version_id}</div>}
          <div>切分策略 · {item.build_strategy_id} · {item.build_strategy_revision}</div>
          <div>分块 · {item.chunk_id}</div>
          <div>构建 · {item.build_id}</div>
          <div>索引 · {item.index_version_id}</div>
        </Box>
      )}
      {(documentLink || overflow) && (
        <Stack direction="row" alignItems="center" gap={1} flexWrap="wrap">
          {documentLink && (
            <Button size="small" component={Link} to={documentLink} sx={{ whiteSpace: 'nowrap' }}>
              查看文档 ↗
            </Button>
          )}
          {overflow && (
            <Button size="small" aria-expanded={expanded} onClick={() => setExpanded(!expanded)}
              sx={{ ml: 'auto', whiteSpace: 'nowrap' }}>
              {expanded ? '收起' : '展开完整内容'}
            </Button>
          )}
        </Stack>
      )}
    </Stack>
  );
}
