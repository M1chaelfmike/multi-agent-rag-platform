import { useState } from 'react';
import { Alert, Box, Chip, Collapse, Stack, Typography } from '@mui/material';
import type { RetrievalConsoleSearchResult, RetrievalConsoleKB } from '../../api/v5Retrieval';
import { DetailsButton } from './ConsoleCoverage';
import { ExecutionStatus } from './RetrievalControls';
import { DocumentResultCard } from './DocumentResultCard';
import { shortModel } from './EmbeddingProfileSelector';

export interface ExecutedSearch {
  result: RetrievalConsoleSearchResult;
  strategy: string;
  libraries: RetrievalConsoleKB[];
  reranker?: string;
}

export function RetrievalResultList({ execution }: { execution: ExecutedSearch }) {
  const [open, setOpen] = useState(false);
  const { result, strategy, libraries, reranker } = execution;
  const degraded = ['failed', 'unavailable'].includes(result.reranker_status);
  const reranked = result.reranked && !degraded;
  const model = result.reranker_model || reranker;
  const details = [
    ['Embedding 模型', shortModel(result.profile.model)],
    ['切分策略', strategy],
    ['TopK / TopN', `${result.top_k} / ${result.top_n}`],
    ['去重后候选数', result.unique_candidate_count],
    ['重排模型', model ? shortModel(model) : undefined],
    ['模型版本', result.profile.revision_status === 'provider_managed_unpinned' ? undefined : result.profile.revision],
  ];
  return (
    <Stack gap={1.5} minWidth={0}>
      <Stack direction="row" alignItems="center" gap={1} flexWrap="wrap">
        <Typography component="h2" variant="h6">检索结果</Typography>
        <Chip size="small" label={`${result.items.length} 条`} />
        <Chip size="small" label={degraded ? '重排降级' : reranked ? '已重排' : '未重排'}
          sx={degraded ? { bgcolor: '#FFFBEB', color: '#B45309' }
            : reranked ? { bgcolor: '#ECFDF5', color: '#047857' } : {}} />
        {result.diversified && <Chip size="small" label="多文档对比" />}
        <Box ml="auto"><DetailsButton label="检索详情" open={open} toggle={() => setOpen(!open)} /></Box>
      </Stack>
      <ExecutionStatus result={result} />
      {(degraded || result.reranker_error) && (
        <Alert severity="warning">重排未生效，已保留召回排序。{result.reranker_error}</Alert>
      )}
      <Collapse in={open} unmountOnExit>
        <Box sx={{ p: 1.5, borderRadius: 2, bgcolor: '#F8FAFC', display: 'grid', gap: 1,
          gridTemplateColumns: 'repeat(auto-fit, minmax(min(100%, 180px), 1fr))' }}>
          {details.map(([label, value]) => value != null && (
            <Box key={label}>
              <Typography variant="caption" color="text.secondary">{label}</Typography>
              <Typography variant="body2">{value}</Typography>
            </Box>
          ))}
          {result.message && <Typography variant="body2" sx={{ gridColumn: '1 / -1' }}>{result.message}</Typography>}
        </Box>
      </Collapse>
      {!result.items.length && <Typography textAlign="center" py={5}>未找到匹配的文档片段。</Typography>}
      <Stack gap={1.5} data-testid="retrieval-console-result-list">
        {result.items.map(item => {
          const source = item.source_kb_ids
            ? libraries.find(kb => item.source_kb_ids?.includes(kb.id))
            : item.source_kbs.map(name => libraries.filter(kb => kb.name === name))
              .find(matches => matches.length === 1)?.[0];
          const path = `/documents/${encodeURIComponent(item.document_id)}`;
          return (
            <DocumentResultCard key={`${item.build_id}:${item.chunk_id}`} item={item} reranked={reranked}
              documentLink={source ? `${path}?kb_id=${encodeURIComponent(source.id)}` : path} />
          );
        })}
      </Stack>
    </Stack>
  );
}
