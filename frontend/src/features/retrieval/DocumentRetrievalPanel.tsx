import { ExecutionStatus, useRetrievalControls } from './RetrievalControls';
import { useEffect, useMemo, useState } from 'react';
import { useMutation, useQuery } from '@tanstack/react-query';
import {
  Alert,
  Box,
  Button,
  Checkbox,
  Chip,
  FormControlLabel,
  MenuItem,
  Stack,
  TextField,
  Typography,
} from '@mui/material';
import {
  v5RetrievalApi,
  type EmbeddingOption,
} from '../../api/v5Retrieval';
import { EmptyState, Icon, QueryStatus } from '../../components/ui';
import { ChunkBuildSelector } from './ChunkBuildSelector';
import { DocumentResultCard } from './DocumentResultCard';
import { buildEmbeddingQuery, documentEmbeddingChoices, embeddingCatalogQuery } from './documentEmbeddingChoices';

export function DocumentRetrievalPanel({
  documentId,
  kbId,
}: {
  documentId: string;
  kbId?: string;
}) {
  const [selectedBuildId, setSelectedBuildId] = useState('');
  const [preference, setPreference] = useState<EmbeddingOption>();
  const [query, setQuery] = useState('');
  const optionsQuery = useQuery({
    queryKey: ['v5-document-retrieval-options', documentId, kbId ?? null],
    queryFn: ({ signal }) => v5RetrievalApi.documentOptions(documentId, kbId, signal),
    enabled: Boolean(documentId),
    retry: false,
  });

  const catalog = useQuery({
    ...embeddingCatalogQuery(),
    enabled: Boolean(optionsQuery.data),
  });
  const builds = useMemo(() => {
    const data = optionsQuery.data;
    if (!data) return [];
    // Retrieval options omit builds without searchable resources.
    const ids = new Set(data.builds.map(item => item.build_id));
    return [...data.builds, ...data.freshness.builds.filter(item => !ids.has(item.build_id))];
  }, [optionsQuery.data]);
  useEffect(() => {
    if (builds.some(item => item.build_id === selectedBuildId)) return;
    const current = builds.find(item => !('is_effective' in item) || item.is_effective);
    setSelectedBuildId(current?.build_id ?? builds[0]?.build_id ?? '');
  }, [builds, selectedBuildId]);

  const embeddingsQuery = useQuery(buildEmbeddingQuery(documentId, selectedBuildId, kbId));
  const options = optionsQuery.data;
  const choices = useMemo(() => {
    if (!options || embeddingsQuery.isError) return [];
    const profiles = catalog.isError ? [] : catalog.data ?? [];
    return documentEmbeddingChoices(
      selectedBuildId, embeddingsQuery.data,
      options.default_profile ? [...profiles, options.default_profile] : profiles,
      options.freshness,
    );
  }, [options, catalog.data, catalog.isError, selectedBuildId,
    embeddingsQuery.data, embeddingsQuery.isError]);
  const resources = choices.flatMap(item => item.resource ?? []);
  const selected = resources.find(item => item.build_id === preference?.build_id
    && item.embedding_id === preference.embedding_id)
    ?? resources.find(item => item.is_default_profile)
    ?? resources.find(item => item.profile_key === preference?.profile_key)
    ?? resources[0];
  const selectedEmbeddingId = selected?.embedding_id ?? '';
  const rerankerAvailable = Boolean(optionsQuery.data?.reranker?.available);

  const controls = useRetrievalControls(options, rerankerAvailable);
  const parameterKey = JSON.stringify(controls.params);
  const queryValid = query.trim().length > 0;

  const search = useMutation({
    mutationFn: () => v5RetrievalApi.searchDocument(documentId, {
      kb_id: kbId,
      build_id: selectedBuildId,
      embedding_id: selectedEmbeddingId,
      query: query.trim(),
      ...controls.params,
    }),
  });

  const result = search.data;
  const { reset } = search;
  useEffect(() => {
    reset();
  }, [reset, selectedBuildId, selectedEmbeddingId, selected?.index_version_id,
    query, parameterKey]);

  const ready = Boolean(
    selectedBuildId
    && !embeddingsQuery.isFetching
    && selectedEmbeddingId
    && queryValid
    && controls.valid
    && !search.isPending,
  );

  const clear = () => {
    setQuery('');
    search.reset();
  };

  return (
    <Stack gap={2} sx={{
      containerType: 'inline-size', minWidth: 0, overflowWrap: 'anywhere',
      '& .MuiSelect-select': { minWidth: 0, pr: '36px !important' },
      '& button': { whiteSpace: 'nowrap' },
    }} data-testid="document-retrieval-panel">
      <QueryStatus query={optionsQuery} />
      {optionsQuery.data && builds.length === 0 && (
        <EmptyState title="当前文档尚无有效 ChunkBuild" detail="请先完成文档切分。" />
      )}
      {optionsQuery.data && builds.length > 0 && (
        <Box
          sx={{
            display: 'grid',
            gridTemplateColumns: 'minmax(0, 1fr)',
            '@container (min-width: 740px)': {
              gridTemplateColumns: 'minmax(290px, 35fr) minmax(0, 65fr)',
            },
            gap: 2.25,
            alignItems: 'start',
          }}
        >
          <Box
            component="form"
            onSubmit={(event) => {
              event.preventDefault();
              if (ready) search.mutate();
            }}
            sx={{
              minWidth: 0,
              p: 2,
              borderRadius: 2.25,
              border: '1px solid #E2E8F0',
              bgcolor: '#FFFFFF',
              boxShadow: '0 1px 3px rgba(15, 23, 42, 0.03)',
            }}
          >
            <Stack gap={2}>
              <Typography fontSize={15} fontWeight={750}>单文档检索</Typography>
              <ChunkBuildSelector
                builds={builds}
                value={selectedBuildId}
                onChange={(next) => {
                  if (next === selectedBuildId) return;
                  setSelectedBuildId(next);
                  setPreference(selected);
                  search.reset();
                }}
                disabled={search.isPending}
              />

              {embeddingsQuery.isError && (
                <Alert severity="error">
                  {embeddingsQuery.error instanceof Error
                    ? embeddingsQuery.error.message
                    : '加载该 ChunkBuild 的 Embedding 失败。'}
                </Alert>
              )}
              {catalog.isError && <Alert severity="warning">模型列表加载失败，仅显示已知模型。</Alert>}
              <TextField
                select
                size="small"
                fullWidth
                label="Embedding"
                value={selectedEmbeddingId}
                disabled={!choices.length || embeddingsQuery.isFetching || search.isPending}
                onChange={event => setPreference(resources.find(item => item.embedding_id === event.target.value))}
                helperText={embeddingsQuery.isFetching ? '正在加载…'
                  : !selected && embeddingsQuery.isSuccess ? '此 ChunkBuild 暂无可用模型' : undefined}
                slotProps={{ inputLabel: { shrink: true } }}
              >
                {choices.map(({ key, name, badge, resource }) => (
                  <MenuItem key={key} value={key} disabled={!resource}
                    sx={{ '&.Mui-disabled': { opacity: 1, color: 'text.disabled' } }}>
                    <Stack direction="row" alignItems="center" gap={1} minWidth={0} maxWidth="100%">
                      <Typography variant="body2" noWrap title={name}>{name}</Typography>
                      {badge && <Chip size="small" label={badge} sx={{
                        flexShrink: 0, height: 21,
                        ...(resource ? { bgcolor: '#EEF2FF', color: '#3730A3' } : { color: 'inherit' }),
                      }} />}
                    </Stack>
                  </MenuItem>
                ))}
              </TextField>

              <TextField
                label="Query"
                value={query}
                onChange={(event) => setQuery(event.target.value)}
                multiline
                minRows={5}
                required
                disabled={search.isPending}
                inputProps={{ maxLength: 8000 }}
                helperText={
                  query.trim()
                    ? `${query.length} / 8000`
                    : 'Query 为必填项'
                }
                data-testid="document-retrieval-query"
              />

              {controls.controls(search.isPending)}

              <Stack direction="row" alignItems="center" justifyContent="space-between" gap={1} flexWrap="wrap">
                <FormControlLabel
                  control={(
                    <Checkbox
                      size="small"
                      checked={controls.params.rerank}
                      disabled={!rerankerAvailable || search.isPending}
                      onChange={(event) => controls.setRerank(event.target.checked)}
                    />
                  )}
                  label={(
                    <Typography variant="body2" color="text.secondary">
                      {rerankerAvailable
                        ? '启用重排'
                        : '重排不可用'}
                    </Typography>
                  )}
                />
              </Stack>

              {search.error && (
                <Alert severity="error">
                  {search.error instanceof Error ? search.error.message : '检索失败。'}
                </Alert>
              )}

              <Stack direction="row" gap={1} flexWrap="wrap">
                <Button
                  type="submit"
                  variant="contained"
                  disabled={!ready}
                  startIcon={<Icon name="search" size={16} />}
                  sx={{ minWidth: 120 }}
                >
                  {search.isPending ? '检索中…' : '执行检索'}
                </Button>
                <Button
                  variant="outlined"
                  disabled={search.isPending || (!query && !result)}
                  onClick={clear}
                >
                  清空
                </Button>
              </Stack>
            </Stack>
          </Box>

          <Box
            sx={{
              minWidth: 0,
              p: 2.25,
              borderRadius: 2.25,
              border: '1px solid #E2E8F0',
              bgcolor: '#FCFCFD',
            }}
          >
            <Stack gap={1.5}>
              <Stack direction="row" alignItems="center" justifyContent="space-between" gap={1} flexWrap="wrap">
                <Typography fontSize={15} fontWeight={750} color="text.primary">
                  检索结果
                </Typography>
                {result && (
                  <Stack direction="row" gap={0.75} flexWrap="wrap">
                    <Chip
                      size="small"
                      label={`返回 ${result.items.length} 条`}
                      sx={{ height: 23, fontSize: 11.5, bgcolor: '#EEF2FF', color: '#3730A3' }}
                    />
                    {result.reranked ? (
                      <Chip
                        size="small"
                        label="已重排"
                        sx={{ height: 23, fontSize: 11.5, bgcolor: '#ECFDF5', color: '#047857' }}
                      />
                    ) : (
                      <Chip
                        size="small"
                        label={['failed', 'unavailable'].includes(result.reranker_status) ? '重排降级' : '未重排'}
                        sx={{ height: 23, fontSize: 11.5, bgcolor: '#F1F5F9', color: '#475569' }}
                      />
                    )}
                  </Stack>
                )}
              </Stack>
              {result && <ExecutionStatus result={result} />}
              {result?.reranker_error && result.reranker_status !== 'not_needed' && (
                <Alert severity="warning">
                  重排未生效：{result.reranker_error}。已保留召回排序。
                </Alert>
              )}
              {!result && !search.isPending && <EmptyState title="选择配置并开始检索" detail="" />}
              {result && (
                <Stack gap={1.5} data-testid="document-retrieval-result-list">
                  {!result.items.length && <EmptyState title="没有匹配的 Chunk" detail="" />}
                  {result.items.map(item => (
                    <DocumentResultCard key={item.chunk_id} item={item} reranked={result.reranked} />
                  ))}
                </Stack>
              )}
            </Stack>
          </Box>
        </Box>
      )}
    </Stack>
  );
}
