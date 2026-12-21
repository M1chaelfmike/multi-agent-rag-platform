import { useEffect, useState } from 'react';
import { useMutation, useQuery } from '@tanstack/react-query';
import {
  Alert,
  Box,
  Button,
  Chip,
  MenuItem,
  Stack,
  TextField,
  Typography,
} from '@mui/material';
import { Link } from 'react-router-dom';
import {
  documentManagementApi,
  type RetrievalResult,
} from '../../api/documentManagement';
import { knowledgeBasesApi } from '../../api/v5Knowledge';
import { EmptyState, Icon, PageHeader, Panel, QueryStatus } from '../../components/ui';

export function MultiImplementationRetrieval() {
  const [kbId, setKbId] = useState('');
  const [embeddingIdentity, setEmbeddingIdentity] = useState('');
  const [query, setQuery] = useState('');
  const [topK, setTopK] = useState(10);
  const [result, setResult] = useState<RetrievalResult | null>(null);

  const libraries = useQuery({
    queryKey: ['s78-retrieval-kbs'],
    queryFn: ({ signal }) => knowledgeBasesApi.list({ limit: 100 }, signal),
  });
  const configs = useQuery({
    queryKey: ['s78-document-configurations'],
    queryFn: ({ signal }) => documentManagementApi.configurations(signal),
  });
  const native = configs.data?.chunkers.find(item => item.strategy_id === 'cdp_native' && item.strategy_revision.startsWith('1+s7.9'));
  const chunkerId = native?.strategy_id ?? '';
  useEffect(() => {
    if (!kbId && libraries.data?.items.length) setKbId(libraries.data.items[0].kb_id);
  }, [kbId, libraries.data]);
  useEffect(() => {
    if (!embeddingIdentity && configs.data?.embeddings.length) {
      setEmbeddingIdentity(configs.data.embeddings[0].identity);
    }
  }, [embeddingIdentity, configs.data]);

  const search = useMutation({
    mutationFn: () => documentManagementApi.retrieve({
      kb_id: kbId,
      chunker_id: chunkerId,
      embedding_identity: embeddingIdentity,
      query: query.trim(),
      top_k: topK,
    }),
    onSuccess: setResult,
  });

  const ready = Boolean(
    kbId && chunkerId && embeddingIdentity && query.trim() && topK >= 1 && topK <= 100,
  );
  return (
    <>
      <PageHeader
        title="多实现检索"
        description="仅检索 CDP Native V2 与所选 Embedding 当前已发布的索引。"
      />
      <Box
        sx={{
          display: 'grid',
          gridTemplateColumns: { lg: '380px minmax(0, 1fr)' },
          gap: 2,
          alignItems: 'start',
        }}
      >
        <Panel title="检索条件">
          <Stack className="panel-body" gap={2} component="form" onSubmit={(event) => {
            event.preventDefault();
            if (ready) search.mutate();
          }}>
            <QueryStatus query={libraries} />
            <TextField
              select
              label="知识库"
              value={kbId}
              onChange={(event) => {
                setKbId(event.target.value);
                setResult(null);
              }}
            >
              {(libraries.data?.items ?? []).map((kb) => (
                <MenuItem key={kb.kb_id} value={kb.kb_id}>{kb.name}</MenuItem>
              ))}
            </TextField>
            <QueryStatus query={configs} />
            <TextField label="切分策略" value={native?.display_name ?? ''}
              slotProps={{ input: { readOnly: true }, inputLabel: { shrink: true } }} />
            <TextField
              select
              label="Embedding"
              value={embeddingIdentity}
              onChange={(event) => {
                setEmbeddingIdentity(event.target.value);
                setResult(null);
              }}
            >
              {(configs.data?.embeddings ?? []).map((item) => (
                <MenuItem key={item.identity} value={item.identity}>
                  {item.model} · {item.dimension} 维 · {item.revision}
                </MenuItem>
              ))}
            </TextField>
            <TextField
              label="查询内容"
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              multiline
              minRows={5}
              inputProps={{ maxLength: 8000 }}
              helperText={`${query.length} / 8000`}
            />
            <TextField
              type="number"
              label="返回数量"
              value={topK}
              onChange={(event) => setTopK(Number(event.target.value))}
              inputProps={{ min: 1, max: 100 }}
            />
            {search.error && <Alert severity="error">{search.error.message}</Alert>}
            <Button
              type="submit"
              variant="contained"
              disabled={!ready || search.isPending}
              startIcon={<Icon name="search" size={16} />}
            >
              {search.isPending ? '检索中…' : '检索所选实现'}
            </Button>
          </Stack>
        </Panel>
        <Panel title={result ? `检索结果 · ${result.items.length}` : '检索结果'}>
          <Stack className="panel-body" gap={2}>
            {!result && !search.isPending && (
              <EmptyState
                title="选择实现后开始检索"
                detail="所选 KB 中没有该组合的正式文档时会明确返回不可用，不会静默切换模型。"
              />
            )}
            {result?.message && <Alert severity="warning">{result.message}</Alert>}
            {result && (
              <Stack direction="row" gap={1} flexWrap="wrap">
                <Chip size="small" label={`可用文档 ${result.available_documents}`} />
                <Chip size="small" label={`Chunker ${result.chunker_id}`} />
                <Chip size="small" label={`Embedding ${result.embedding_identity}`} />
              </Stack>
            )}
            {result?.items.map((hit, index) => (
              <Box
                key={`${hit.index_version_id}:${hit.chunk_id}`}
                sx={{ border: '1px solid', borderColor: 'divider', borderRadius: 2, p: 2 }}
              >
                <Stack direction="row" justifyContent="space-between" alignItems="flex-start" gap={1}>
                  <Typography fontWeight={700}>
                    #{index + 1} · Chunk {hit.seq + 1}
                  </Typography>
                  <Chip size="small" color="primary" label={`score ${hit.score.toFixed(6)}`} />
                </Stack>
                <Typography
                  component="pre"
                  whiteSpace="pre-wrap"
                  fontFamily="inherit"
                  my={1.5}
                >
                  {hit.text}
                </Typography>
                <Typography variant="caption" color="text.secondary">
                  <Link to={`/documents/${encodeURIComponent(hit.document_id)}`}>查看文档</Link>
                  {' · '}Index {hit.index_version_id.slice(0, 8)}
                  {' · '}Build {hit.build_id.slice(0, 8)}
                  {' · '}Embedding {hit.embedding_id.slice(0, 8)}
                </Typography>
              </Box>
            ))}
          </Stack>
        </Panel>
      </Box>
    </>
  );
}
