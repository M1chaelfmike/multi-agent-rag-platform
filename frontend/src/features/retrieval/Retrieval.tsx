import { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { Accordion, AccordionDetails, AccordionSummary, Alert, Box, Button, Chip, MenuItem, Stack, TextField, Typography } from '@mui/material';
import { Link } from 'react-router-dom';
import { documentsApi } from '../../api/documents';
import { retrievalApi } from '../../api/retrieval';
import type { Match, ModelSelection, SearchConfigDefaults, SearchMode, SearchParams, SearchResult } from '../../api/types';
import { KnowledgeBaseSelector } from '../../components/KnowledgeBaseSelector';
import { MarkdownPreview } from '../../components/MarkdownPreview';
import { ModelProbe, modelKey, modelLabel, providerFullLabel } from '../../components/ModelSelector';
import { EmptyState, Icon, PageHeader, Panel, QueryStatus } from '../../components/ui';
import { scope, useEmbedding, useIndexes, useModelChoices, useRetrievalDefaults } from '../../hooks/useQueries';
import { useUrlState } from '../../hooks/useUrlState';
import { documentName } from '../documents/DocumentSelector';
import { documentRoute } from '../documents/Documents';

type Mode = 'vector' | 'rerank' | 'compare';
type Submission = { version: number; mode: Mode; body: SearchParams };
const strategies = { vector: '向量', keyword: '关键词 BM25', hybrid: '混合 RRF' };
const stages: Record<string, string> = { embedding: '查询向量', dense: '向量召回', keyword: '关键词', fusion: '融合', rerank: '重排', total: '总耗时' };

const FALLBACK_SEARCH_CONFIG: SearchConfigDefaults = {
  default_mode: 'vector',
  candidate_top_k: 10,
  keyword_top_k: 10,
  final_top_k: 5,
  rrf_k: 60,
  max_candidate_top_k: 50,
  max_keyword_top_k: 50,
  max_final_top_k: 20,
  max_query_chars: 8000,
  rerank_max_candidates: 50,
};

export function Retrieval({ kbId }: { kbId?: string }) {
  const { params, update } = useUrlState();
  const id = kbId ?? params.get('kb') ?? '';
  return (
    <>
      {!kbId && <PageHeader title="检索实验台" description="检查向量、BM25 与 Hybrid/RRF 命中和来源，按 S5 配置边界调整召回与同 Provider 重排策略。" />}
      <RetrievalWorkspace key={id} id={id} onChange={kbId ? undefined : (value) => update({ kb: value })} />
    </>
  );
}

function RetrievalWorkspace({ id, onChange }: { id: string; onChange?: (value: string) => void }) {
  const defaults = useRetrievalDefaults();
  const searchConfig = defaults.data?.search ?? FALLBACK_SEARCH_CONFIG;

  const [text, setText] = useState('');
  const [candidateInput, setCandidateInput] = useState<string | null>(null);
  const [finalInput, setFinalInput] = useState<string | null>(null);
  const [mode, setMode] = useState<Mode>('vector');
  const [strategyInput, setStrategyInput] = useState<SearchMode | null>(null);
  const [keywordInput, setKeywordInput] = useState<string | null>(null);
  const [fusionInput, setFusionInput] = useState<string | null>(null);
  const [submission, setSubmission] = useState<Submission>();
  const [rankerOverride, setRankerOverride] = useState('');

  const strategy = strategyInput ?? searchConfig.default_mode;
  const candidate = candidateInput ?? String(searchConfig.candidate_top_k);
  const final = finalInput ?? String(searchConfig.final_top_k);
  const keywordLimit = keywordInput ?? String(searchConfig.keyword_top_k);
  const fusion = fusionInput ?? String(searchConfig.rrf_k);

  const state = useEmbedding(id);
  const indexes = useIndexes(id);
  const models = useModelChoices();
  const bound = state.data?.binding ?? indexes.data?.items[0]?.model_config;
  const paired = bound && models.data?.models.find((model) => model.purpose === 'embedding' && modelKey(model) === modelKey(bound))?.paired_reranker;
  const hasBindingApi = Boolean(state.data && 'reranker_binding' in state.data);
  const choices = models.data?.models.filter((model) => model.purpose === 'reranker' && model.provider === bound?.provider && model.enabled && model.id) ?? [];
  const reranker = hasBindingApi
    ? (rankerOverride ? choices.find((model) => model.id === rankerOverride) : state.data?.reranker_binding?.model)
    : bound && models.data?.models.find((model) => model.purpose === 'reranker' && model.provider === bound.provider && model.model === paired);

  const availability = state.data?.availability;
  const embeddingUnavailable = Boolean(bound && availability && !availability.embedding.available);
  const boundRerankerUnavailable = Boolean(
    hasBindingApi && state.data?.reranker_binding?.model_id && availability && !availability.reranker.available,
  );
  const rerankerAvailable = Boolean(
    reranker && (
      rankerOverride
        ? (reranker.enabled && reranker.status !== 'unavailable')
        : hasBindingApi
          ? (availability ? availability.reranker.available : (reranker.usable_for_existing ?? reranker.enabled) && reranker.status !== 'unavailable')
          : (reranker.enabled && reranker.status !== 'unavailable')
    ),
  );

  const finalTopK = Number(final);
  const denseCandidate = strategy === 'hybrid' || (strategy === 'vector' && mode !== 'vector');
  const candidateTopK = denseCandidate ? Number(candidate) : finalTopK;
  const keywordTopK = Number(keywordLimit);
  const rrfK = Number(fusion);

  const validInt = (value: number, low: number, high: number) => Number.isInteger(value) && value >= low && value <= high;
  const queryTooLong = text.length > searchConfig.max_query_chars;
  const valid = !queryTooLong
    && validInt(finalTopK, 1, searchConfig.max_final_top_k)
    && (strategy === 'keyword' || validInt(candidateTopK, finalTopK, searchConfig.max_candidate_top_k))
    && (strategy === 'vector' || validInt(keywordTopK, finalTopK, searchConfig.max_keyword_top_k))
    && (strategy !== 'hybrid' || validInt(rrfK, 1, 200));

  const strategyBlocked = embeddingUnavailable && strategy !== 'keyword';
  const canSearch = Boolean(
    id && text.trim() && valid && !strategyBlocked && (mode === 'vector' || rerankerAvailable),
  );

  const vector = useQuery({
    queryKey: ['retrieval', id, submission?.version, 'vector', submission?.body],
    enabled: Boolean(submission && submission.mode !== 'rerank'),
    queryFn: ({ signal }) => retrievalApi.search(id, {
      ...submission!.body,
      reranker: undefined,
      reranker_model_id: undefined,
      rerank_mode: submission!.body.rerank_mode ? 'off' : undefined,
    }, signal),
    retry: false, refetchOnWindowFocus: false, refetchOnReconnect: false, staleTime: Infinity, gcTime: 0,
  });

  const rerank = useQuery({
    queryKey: ['retrieval', id, submission?.version, 'rerank', submission?.body],
    enabled: Boolean(submission && submission.mode !== 'vector'),
    queryFn: ({ signal }) => retrievalApi.search(id, submission!.body, signal),
    retry: false, refetchOnWindowFocus: false, refetchOnReconnect: false, staleTime: Infinity, gcTime: 0,
  });

  const executing = Boolean(submission && (vector.isFetching || rerank.isFetching));
  const hasCustomParams = Boolean(
    strategyInput !== null || candidateInput !== null || finalInput !== null || keywordInput !== null || fusionInput !== null,
  );

  return (
    <Box className="split-retrieval">
      <Panel
        title="检索设置"
        tools={hasCustomParams ? (
          <Button
            size="small"
            onClick={() => {
              setStrategyInput(null);
              setCandidateInput(null);
              setFinalInput(null);
              setKeywordInput(null);
              setFusionInput(null);
            }}
          >
            恢复配置默认
          </Button>
        ) : undefined}
      >
        <Stack
          className="panel-body"
          gap={1.7}
          component="form"
          onSubmit={(event) => {
            event.preventDefault();
            if (!canSearch) return;
            const rank: ModelSelection | undefined = !hasBindingApi && mode !== 'vector' && reranker
              ? { provider: reranker.provider, model: reranker.model }
              : undefined;
            // Always send explicit mode and only the candidate parameters belonging to that mode
            // so explicit overrides never collide with backend deployment defaults.
            const body: SearchParams = {
              query: text.trim(),
              mode: strategy,
              final_top_k: finalTopK,
              ...(strategy !== 'keyword' ? { candidate_top_k: candidateTopK } : {}),
              ...(strategy !== 'vector' ? { keyword_top_k: keywordTopK } : {}),
              ...(strategy === 'hybrid' ? { rrf_k: rrfK } : {}),
              reranker: rank,
              rerank_mode: hasBindingApi ? (mode === 'vector' ? 'off' : rankerOverride ? 'override' : 'default') : undefined,
              reranker_model_id: hasBindingApi && mode !== 'vector' ? (rankerOverride || undefined) : undefined,
            };
            setSubmission((value) => ({ version: (value?.version ?? 0) + 1, mode, body }));
          }}
        >
          {onChange && <KnowledgeBaseSelector value={id} onChange={onChange} activeOnly />}
          {id && <QueryStatus query={state} />}
          <Box sx={{ p: 1.3, bgcolor: '#f7f7fe', borderRadius: 1.5 }}>
            <Stack direction="row" gap={0.75} alignItems="center" flexWrap="wrap">
              <Typography variant="caption" color="text.secondary">知识库索引 Embedding</Typography>
              {embeddingUnavailable && <Chip size="small" color="error" label="模型不可用" />}
              {availability?.embedding.lifecycle_state === 'hidden' && availability.embedding.available && (
                <Chip size="small" color="info" label="已隐藏（可用）" />
              )}
            </Stack>
            <Typography fontWeight={650} className="wrap">
              {modelLabel(bound)}{bound ? ` · ${providerFullLabel(bound.provider)}` : ''}
            </Typography>
            {hasBindingApi && (
              <Stack direction="row" gap={0.75} alignItems="center" flexWrap="wrap" mt={0.4}>
                <Typography variant="caption" color="text.secondary" className="wrap">
                  知识库默认 Reranker：{state.data?.reranker_binding?.model
                    ? (state.data.reranker_binding.model.display_name ?? modelLabel(state.data.reranker_binding.model))
                    : '已关闭'}
                </Typography>
                {boundRerankerUnavailable && <Chip size="small" color="warning" label="Reranker 已停用/不可用" />}
                {availability?.reranker.lifecycle_state === 'hidden' && availability.reranker.available && (
                  <Chip size="small" color="info" label="已隐藏（可用）" />
                )}
              </Stack>
            )}
          </Box>
          {embeddingUnavailable && (
            <Alert
              severity="error"
              action={strategy !== 'keyword' ? (
                <Button size="small" color="inherit" onClick={() => setStrategyInput('keyword')}>
                  切至 BM25
                </Button>
              ) : undefined}
            >
              {availability?.embedding.message ?? '该知识库绑定的 Embedding 模型已停用或不可用，Vector 与 Hybrid 检索已禁止，关键词 BM25 独立检索仍可使用。'}
            </Alert>
          )}
          {boundRerankerUnavailable && !rankerOverride && (
            <Alert severity="warning">
              {availability?.reranker.message ?? '知识库默认 Reranker 已停用，禁止调用该重排模型。'}
              {' '}基础 Vector / BM25 / Hybrid 检索仍可使用；使用无重排模式时，结果区将明确标注“已降级 · 未重排”。
            </Alert>
          )}
          <Typography variant="caption" color="text.secondary">
            配置上限：返回 ≤ {searchConfig.max_final_top_k} · 向量候选 ≤ {searchConfig.max_candidate_top_k} · 关键词候选 ≤ {searchConfig.max_keyword_top_k} · 查询 ≤ {searchConfig.max_query_chars} 字符
          </Typography>
          <TextField
            label="查询文本"
            multiline
            minRows={4}
            value={text}
            error={queryTooLong}
            helperText={queryTooLong ? `查询超过配置上限（${searchConfig.max_query_chars} 字符）` : undefined}
            onChange={(event) => setText(event.target.value)}
            inputProps={{ maxLength: searchConfig.max_query_chars }}
          />
          <TextField select label="召回策略" value={strategy} onChange={(event) => setStrategyInput(event.target.value as SearchMode)}>
            {Object.entries(strategies).map(([value, title]) => <MenuItem key={value} value={value}>{title}</MenuItem>)}
          </TextField>
          <TextField select label="检索模式" value={mode} onChange={(event) => setMode(event.target.value as Mode)}>
            <MenuItem value="vector">{strategy === 'vector' ? '仅向量检索（本次关闭 Reranker）' : '仅召回（本次关闭 Reranker）'}</MenuItem>
            <MenuItem value="rerank">{strategy === 'vector' ? '向量 + Reranker' : '召回 + Reranker'}</MenuItem>
            <MenuItem value="compare">对比两种模式</MenuItem>
          </TextField>
          <Stack direction={{ xs: 'column', xl: 'row' }} gap={1.1}>
            {denseCandidate && (
              <TextField
                fullWidth
                type="number"
                label="向量候选 Top-K"
                value={candidate}
                error={!valid}
                onChange={(event) => setCandidateInput(event.target.value)}
                inputProps={{ min: 1, max: searchConfig.max_candidate_top_k }}
              />
            )}
            <TextField
              fullWidth
              type="number"
              label="返回 Top-K"
              value={final}
              error={!valid}
              onChange={(event) => setFinalInput(event.target.value)}
              inputProps={{ min: 1, max: searchConfig.max_final_top_k }}
            />
          </Stack>
          {strategy !== 'vector' && (
            <TextField
              type="number"
              label="关键词候选 Top-K"
              value={keywordLimit}
              error={!valid}
              onChange={(event) => setKeywordInput(event.target.value)}
              inputProps={{ min: 1, max: searchConfig.max_keyword_top_k }}
            />
          )}
          {strategy === 'hybrid' && (
            <TextField
              type="number"
              label="RRF 参数 k"
              value={fusion}
              error={!valid}
              onChange={(event) => setFusionInput(event.target.value)}
              inputProps={{ min: 1, max: 200 }}
            />
          )}
          {!valid && (
            <Typography color="error" variant="caption">
              返回数量须在 1–{searchConfig.max_final_top_k} 之间，且不能超过所选召回通道的候选数量（上限：向量 {searchConfig.max_candidate_top_k} / 关键词 {searchConfig.max_keyword_top_k}）。
            </Typography>
          )}
          {mode !== 'vector' && (
            <>
              <QueryStatus query={models} />
              {hasBindingApi ? (
                <>
                  <TextField
                    select
                    label="本次检索的 Reranker"
                    value={rankerOverride}
                    helperText="仅可选当前知识库同 Provider 的已验证启用 Reranker 进行本次临时覆盖"
                    onChange={(event) => setRankerOverride(event.target.value)}
                  >
                    <MenuItem value="">
                      {state.data?.reranker_binding?.model ? '使用知识库默认' : '请选择同 Provider 模型'}
                    </MenuItem>
                    {choices.map((model) => (
                      <MenuItem key={model.id} value={model.id}>
                        {model.display_name ?? model.model}
                      </MenuItem>
                    ))}
                  </TextField>
                  {reranker && (
                    <Typography variant="body2">
                      本次重排模型：{modelLabel(reranker)}
                      {rerankerAvailable
                        ? (availability?.reranker.lifecycle_state === 'hidden' && !rankerOverride ? ' · 已隐藏（现有绑定可用）' : '')
                        : ' · 不可用（已停用或配置异常）'}
                    </Typography>
                  )}
                </>
              ) : reranker ? (
                <Stack gap={1} alignItems="flex-start">
                  <Typography variant="body2" className="wrap">配对 Reranker · {modelLabel(reranker)}</Typography>
                  {reranker.status === 'unavailable' && <Alert severity="warning">当前配对模型不可用。</Alert>}
                  <ModelProbe key={modelKey(reranker)} model={reranker} />
                </Stack>
              ) : (
                <Alert severity="warning">当前索引的 Embedding 没有可用的配对 Reranker。</Alert>
              )}
            </>
          )}
          <Button type="submit" variant="contained" disabled={!canSearch} startIcon={<Icon name="search" size={16} />}>
            {executing ? '重新执行查询' : '执行检索'}
          </Button>
        </Stack>
      </Panel>

      <Stack gap={2}>
        {!submission && <Panel title="检索结果"><EmptyState title="等待查询" detail="选择知识库并输入查询文本。" /></Panel>}
        {submission && (
          <>
            {submission.mode === 'compare' && (
              <Alert severity="info">两次查询使用同一文本和召回策略。排名变化根据重排响应中的召回排名计算。</Alert>
            )}
            {submission.mode !== 'rerank' && (
              <Panel title={strategies[submission.body.mode ?? 'vector'] + '检索结果'}>
                <QueryStatus query={vector} />
                {vector.data && <ResultList result={vector.data} kbId={id} title={'返回 Top-' + submission.body.final_top_k} />}
              </Panel>
            )}
            {submission.mode !== 'vector' && (
              <Panel title="重排序结果">
                <QueryStatus query={rerank} />
                {rerank.data && <ResultList result={rerank.data} kbId={id} title={'返回 Top-' + submission.body.final_top_k} />}
              </Panel>
            )}
          </>
        )}
      </Stack>
    </Box>
  );
}

function ResultList({ result, kbId, title }: { result: SearchResult; kbId: string; title: string }) {
  const [open, setOpen] = useState('');
  if (!result.matches.length) {
    return <EmptyState title={result.result === 'NO_READY_INDEXES' ? '知识库还没有可检索的索引' : '没有匹配的 Chunk'} />;
  }
  const degraded = Boolean(result.reranker_degraded || result.reranker_status === 'degraded_unavailable');
  return (
    <Stack className="panel-body" gap={1}>
      {degraded && (
        <Alert severity="warning">
          已降级为无 Reranker 基础检索（未重排）：{result.reranker_unavailable?.message ?? '知识库默认 Reranker 已停用或不可用，本次未调用外部重排模型。'}
        </Alert>
      )}
      <Stack direction="row" gap={0.75} alignItems="center" flexWrap="wrap">
        <Typography variant="caption" color="text.secondary">
          {title} · 候选 {result.candidate_count} 条 · 实际返回 {result.matches.length} 条
        </Typography>
        {result.embedding_config && (
          <Chip size="small" variant="outlined" label={`Embedding: ${modelLabel(result.embedding_config)}`} />
        )}
        <Chip
          size="small"
          variant={degraded ? 'filled' : 'outlined'}
          color={result.reranker ? 'primary' : degraded ? 'warning' : 'default'}
          label={
            result.reranker
              ? `Reranker: ${modelLabel(result.reranker)}`
              : degraded
                ? '已降级 · 未重排（Reranker 不可用）'
                : 'Reranker: 已关闭'
          }
        />
      </Stack>
      {result.timings_ms && (
        <Typography variant="caption" color="text.secondary">
          {Object.entries(result.timings_ms).map(([key, value]) => (stages[key] ?? key) + ' ' + value + ' ms').join(' · ')}
        </Typography>
      )}
      {result.matches.map((item) => (
        <ResultItem
          key={item.chunk_id}
          item={item}
          kbId={kbId}
          reranked={Boolean(result.reranker)}
          open={open === item.chunk_id}
          toggle={(value) => setOpen(value ? item.chunk_id : '')}
        />
      ))}
    </Stack>
  );
}

function ResultItem({ item, kbId, reranked, open, toggle }: { item: Match; kbId: string; reranked: boolean; open: boolean; toggle: (value: boolean) => void }) {
  const document = useQuery({
    queryKey: [...scope.documents, 'detail', item.document_id],
    queryFn: ({ signal }) => documentsApi.get(item.document_id, signal),
    enabled: open,
  });
  const baseRank = item.fusion_rank ?? item.vector_rank ?? item.keyword_rank;
  const difference = baseRank === undefined ? undefined : baseRank - item.rank;
  const lines = item.source_start_line + '–' + item.source_end_line;
  const source = documentRoute(item.document_id, kbId) + '?tab=markdown&build=' + encodeURIComponent(item.chunk_build_id) + '&lines=' + encodeURIComponent(lines);
  return (
    <Accordion expanded={open} onChange={(_, value) => toggle(value)} disableGutters variant="outlined">
      <AccordionSummary expandIcon={<Icon name="chevron" size={17} />}>
        <Stack gap={0.7} minWidth={0}>
          <Stack direction="row" gap={0.75} alignItems="center" flexWrap="wrap">
            <Typography fontWeight={750}>#{item.rank}</Typography>
            {item.vector_rank != null && <Chip size="small" label={'向量 #' + item.vector_rank} />}
            {item.vector_score != null && <Typography variant="caption">COSINE {item.vector_score.toFixed(4)}</Typography>}
            {item.keyword_rank != null && <Chip size="small" label={'关键词 #' + item.keyword_rank} />}
            {item.keyword_score != null && <Typography variant="caption">BM25 {item.keyword_score.toFixed(4)}</Typography>}
            {item.fusion_rank != null && <Chip size="small" label={'融合 #' + item.fusion_rank} />}
            {item.fusion_score != null && <Typography variant="caption">RRF {item.fusion_score.toFixed(4)}</Typography>}
            {item.rerank_score != null && <Typography variant="caption">Rerank {item.rerank_score.toFixed(4)}</Typography>}
            {reranked && difference !== undefined && (
              <Typography variant="caption" color={difference > 0 ? 'success.main' : 'text.secondary'}>
                {difference === 0 ? '排名持平' : difference > 0 ? '上升 ' + difference : '下降 ' + -difference}
              </Typography>
            )}
          </Stack>
          <Typography className="wrap" fontWeight={650}>{item.heading_path.join(' › ') || 'Chunk #' + (item.chunk_index + 1)}</Typography>
          <Typography variant="caption" color="text.secondary" className="wrap">{item.block_kinds.join(' · ')} · 来源行 {lines}</Typography>
          {!open && <Typography variant="body2" className="wrap" color="text.secondary">{item.text.slice(0, 144)}{item.text.length > 144 ? '…' : ''}</Typography>}
        </Stack>
      </AccordionSummary>
      {open && (
        <AccordionDetails>
          <Stack gap={1.4}>
            <Typography className="wrap" variant="body2">来源文档 · {document.data ? documentName(document.data) : item.document_title ?? item.document_id}</Typography>
            <Button component={Link} to={source} sx={{ alignSelf: 'flex-start' }} variant="outlined">查看原文</Button>
            <MarkdownPreview markdown={item.text} />
          </Stack>
        </AccordionDetails>
      )}
    </Accordion>
  );
}
