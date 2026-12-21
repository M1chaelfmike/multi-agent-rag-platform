import { useState } from 'react';
import { useMutation, useQueryClient } from '@tanstack/react-query';
import { Alert, Box, Button, Chip, MenuItem, Stack, TextField, Typography } from '@mui/material';
import { Link } from 'react-router-dom';
import { vectorIndexesApi } from '../../api/vectorIndexes';
import type { Compatibility, EmbeddingState } from '../../api/types';
import { ModelSelector, modelKey, modelLabel, providerFullLabel } from '../../components/ModelSelector';
import { ConfirmDialog, DataTable, EmptyState, ErrorState, Pagination, Panel, QueryStatus, StatusChip, TaskStatus, formatDate } from '../../components/ui';
import { active, scope, useEmbedding, useIndexJobs, useIndexes, useModelChoices, useRuns } from '../../hooks/useQueries';
import { DocumentSelector } from '../documents/DocumentSelector';

const compatLabels: Record<Compatibility['state'], string> = {
  ready_to_index: '可以创建索引', compatible: '已有兼容索引', rebuild_required: '需要显式替换索引', kb_model_conflict: '存在其他模型的活动索引',
};

export function Indexing({ kbId, documentId, sourceFileId, readOnly = false }: { kbId: string; documentId?: string; sourceFileId?: string; readOnly?: boolean }) {
  const state = useEmbedding(kbId);
  const indexes = useIndexes(kbId);
  const jobs = useIndexJobs(kbId);
  const activeJobs = jobs.data?.items.some((job) => active(job.status)) ?? false;
  const rebuilding = active(state.data?.rebuild?.status);
  const visible = indexes.data?.items.filter((index) => !documentId || index.document_id === documentId) ?? [];
  return (
    <Stack gap={2}>
      <Panel title="活动 Embedding 与索引">
        <Stack className="panel-body" gap={1.4}>
          <QueryStatus query={state} /><QueryStatus query={indexes} />
          {state.data && (
            <>
              <Stack direction="row" gap={1} alignItems="center" flexWrap="wrap">
                <Typography className="wrap" fontWeight={700}>
                  {modelLabel(state.data.binding)}
                  {state.data.embedding_model?.display_name && state.data.embedding_model.display_name !== state.data.binding?.model
                    ? `（${state.data.embedding_model.display_name}）` : ''}
                </Typography>
                {state.data.binding && (
                  <Chip size="small" variant="outlined" label={providerFullLabel(state.data.binding.provider)} />
                )}
                {state.data.legacy_binding && <Chip size="small" variant="outlined" label="V1 历史绑定" />}
                {state.data.binding?.fingerprint_version === 2 && <Chip size="small" color="primary" variant="outlined" label="V2 语义绑定" />}
                {state.data.availability?.embedding.lifecycle_state === 'hidden' && state.data.availability.embedding.available && (
                  <Chip size="small" color="info" label="已隐藏（现有绑定可用）" />
                )}
                {state.data.binding && state.data.availability && !state.data.availability.embedding.available && (
                  <Chip
                    size="small"
                    color="error"
                    label={state.data.availability.embedding.code === 'MODEL_DISABLED'
                      ? 'Embedding 模型不可用（已停用）'
                      : `Embedding 模型不可用（${state.data.availability.embedding.code ?? '异常'}）`}
                  />
                )}
                {!state.data.availability && state.data.embedding_model && !(state.data.embedding_model.usable_for_existing ?? state.data.embedding_model.enabled) && (
                  <Chip size="small" color="error" label="Embedding 模型不可用" />
                )}
              </Stack>
              {state.data.binding && state.data.availability && !state.data.availability.embedding.available && (
                <Alert severity="error">
                  {state.data.availability.embedding.message ?? '该知识库绑定的 Embedding 模型当前不可用。'}
                  {' '}历史向量与索引记录均已保留，未自动切换模型；关键词 BM25 独立检索仍可使用。
                </Alert>
              )}
              {'reranker_binding' in state.data && (
                <>
                  <Stack direction="row" gap={1} alignItems="center" flexWrap="wrap">
                    <Typography className="wrap">
                      Reranker · {state.data.reranker_binding?.model
                        ? `${state.data.reranker_binding.model.display_name ?? modelLabel(state.data.reranker_binding.model)}（${modelLabel(state.data.reranker_binding.model)}）`
                        : '未启用'}
                    </Typography>
                    {state.data.reranker_binding && (
                      <Chip size="small" variant="outlined" label={`v${state.data.reranker_binding.version} · ${state.data.reranker_binding.source}`} />
                    )}
                    {state.data.availability?.reranker.lifecycle_state === 'hidden' && state.data.availability.reranker.available && (
                      <Chip size="small" color="info" label="已隐藏（现有绑定可用）" />
                    )}
                    {state.data.reranker_binding?.model_id && state.data.availability && !state.data.availability.reranker.available && (
                      <Chip
                        size="small"
                        color="warning"
                        label={state.data.availability.reranker.code === 'MODEL_DISABLED'
                          ? 'Reranker 不可用（已停用）'
                          : `Reranker 不可用（${state.data.availability.reranker.code ?? '异常'}）`}
                      />
                    )}
                    {!state.data.availability && state.data.reranker_binding?.model && !(state.data.reranker_binding.model.usable_for_existing ?? state.data.reranker_binding.model.enabled) && (
                      <Chip size="small" color="warning" label="Reranker 不可用" />
                    )}
                  </Stack>
                  {state.data.reranker_binding?.model_id && state.data.availability && !state.data.availability.reranker.available && (
                    <Alert severity="warning">
                      {state.data.availability.reranker.message ?? '知识库默认 Reranker 当前不可用。'}
                      {' '}基础 Vector / BM25 / Hybrid 检索仍可使用，无重排结果将在检索页明确标注降级状态。
                    </Alert>
                  )}
                </>
              )}
              <Typography color="text.secondary">
                向量维度 {state.data.binding?.dimension ?? '—'} · 活动索引 {indexes.data ? visible.length : '—'} · 已索引 Chunk {indexes.data ? visible.reduce((sum, index) => sum + index.chunk_count, 0) : '—'}
              </Typography>
              {state.data.rebuild && (
                <Stack gap={0.65} sx={{ p: 1.4, bgcolor: '#f7f7fe', borderRadius: 1.5 }}>
                  <TaskStatus status={state.data.rebuild.status} phase={'整库重建 · ' + modelLabel(state.data.rebuild.target)} updated={state.data.rebuild.updated_at} />
                  <Typography variant="caption">
                    {state.data.rebuild.completed_chunks}/{state.data.rebuild.total_chunks} 个 Chunk · {state.data.rebuild.documents} 个文档
                  </Typography>
                  {state.data.rebuild.status === 'failed' && (
                    <Alert severity="warning">
                      整库重建失败，已自动保留原有 Embedding 绑定与现有活动向量索引，检索服务不受影响。
                    </Alert>
                  )}
                  {state.data.rebuild.status === 'completed' && (
                    <Alert severity="success">
                      整库重建已完成并原子切换至目标 Embedding 绑定与新向量集合。
                    </Alert>
                  )}
                  {state.data.rebuild.error_code && <ErrorState error={new Error(state.data.rebuild.error_code)} />}
                </Stack>
              )}
            </>
          )}
        </Stack>
        {indexes.data && (
          <DataTable
            headers={['索引 ID', 'ChunkBuild', 'Chunk', '状态']}
            empty="暂无活动索引"
            rows={visible.map((index) => ({
              id: index.id,
              cells: [<code>{index.id}</code>, <code>{index.chunk_build_id}</code>, index.chunk_count, <StatusChip value={index.status} />],
            }))}
          />
        )}
      </Panel>
      {!readOnly && !documentId && state.data && (
        <>
          <BindingControls kbId={kbId} state={state.data} busy={Boolean(rebuilding || activeJobs)} />
          {'reranker_binding' in state.data && state.data.binding && (
            <RerankerControls
              key={kbId}
              kbId={kbId}
              state={state.data}
              busy={rebuilding}
            />
          )}
        </>
      )}
      {!readOnly && (
        <Panel title="文档索引">
          <Box className="panel-body">
            {state.data?.binding
              ? <IndexRunForm key={kbId + ':' + (documentId ?? '') + ':' + modelKey(state.data.binding)} kbId={kbId} documentId={documentId} busy={Boolean(rebuilding)} />
              : <EmptyState title="请先绑定知识库 Embedding" />}
          </Box>
        </Panel>
      )}
      <Panel title="索引任务" tools={<Button component={Link} to={'/tasks?type=index&kb=' + kbId}>打开任务中心</Button>}>
        <QueryStatus query={jobs} />
        {jobs.data && (
          <DataTable
            headers={['处理记录', '阶段', '状态', '已处理 Chunk', '更新时间']}
            empty="暂无相关索引任务"
            rows={jobs.data.items
              .filter((job) => !documentId || job.source_file_id === sourceFileId)
              .map((job) => ({
                id: job.id,
                cells: [
                  <Link to={'/tasks?type=index&kb=' + kbId + '&job=' + job.id}>{job.run_id.slice(0, 12)}</Link>,
                  job.phase,
                  <StatusChip value={job.status} />,
                  job.completed_chunks + '/' + job.total_chunks,
                  formatDate(job.updated_at),
                ],
              }))}
          />
        )}
      </Panel>
    </Stack>
  );
}

function BindingControls({ kbId, state, busy }: { kbId: string; state: EmbeddingState; busy: boolean }) {
  const { binding, indexed_documents: indexed } = state;
  const [value, setValue] = useState('');
  const [ranker, setRanker] = useState('');
  const [confirm, setConfirm] = useState(false);
  const client = useQueryClient();
  const models = useModelChoices();
  const target = models.data?.models.find((entry) => entry.purpose === 'embedding' && entry.enabled && modelKey(entry) === value);
  const changed = Boolean(target && (!binding || modelKey(binding) !== modelKey(target) || (state.legacy_binding && indexed)));
  const switchProvider = Boolean(target && binding && target.provider !== binding.provider && state.reranker_binding?.model_id);
  const rankOptions = models.data?.models.filter((item) => item.provider === target?.provider && item.purpose === 'reranker' && item.enabled && item.id) ?? [];
  const action = useMutation({
    mutationFn: async (rebuild: boolean) => {
      if (!target) throw new Error('请选择 Embedding 模型。');
      const body = {
        provider: target.provider,
        model: target.model,
        ...(switchProvider ? { reranker_model_id: ranker === 'off' ? null : ranker } : {}),
      };
      if (rebuild) await vectorIndexesApi.rebuild(kbId, body);
      else await vectorIndexesApi.bind(kbId, body);
    },
    onSuccess: () => {
      setConfirm(false);
      void client.invalidateQueries({ queryKey: scope.embedding(kbId) });
      void client.invalidateQueries({ queryKey: scope.indexes(kbId) });
    },
  });
  return (
    <Panel title="Embedding 绑定">
      <Stack className="panel-body" gap={1.5}>
        <ModelSelector
          purpose="embedding"
          label="候选 Embedding 模型"
          value={value}
          disabled={busy || action.isPending}
          onChange={(key) => { action.reset(); setValue(key); setRanker(''); }}
        />
        {switchProvider && (
          <>
            <Alert severity="info">
              跨 Provider 切换 Embedding 时（{binding && providerFullLabel(binding.provider)} → {target && providerFullLabel(target.provider)}），必须同步选择目标 Provider 的 Reranker 或关闭重排，禁止跨 Provider 混用。
            </Alert>
            <TextField select label="目标 Provider 的 Reranker" value={ranker} onChange={(event) => setRanker(event.target.value)}>
              <MenuItem value="" disabled>选择同 Provider 模型或关闭</MenuItem>
              <MenuItem value="off">关闭 Reranker</MenuItem>
              {rankOptions.map((item) => <MenuItem key={item.id} value={item.id}>{item.display_name ?? item.model}</MenuItem>)}
            </TextField>
          </>
        )}
        {!!indexed && (
          <Typography variant="caption" color="text.secondary">
            已有 {indexed} 个文档索引。更换模型将执行整库安全重建：重建失败保留原绑定与原索引，成功后原子切换。
          </Typography>
        )}
        {action.isError && !confirm && <ErrorState error={action.error} />}
        {action.isSuccess && <Alert severity="success">已提交 Embedding 配置变更。</Alert>}
        <Button
          variant="contained"
          disabled={!changed || (switchProvider && !ranker) || busy || action.isPending || target?.status === 'unavailable'}
          sx={{ alignSelf: 'flex-start' }}
          onClick={() => indexed ? setConfirm(true) : action.mutate(false)}
        >
          {indexed ? '提交安全重建' : '保存 Embedding 绑定'}
        </Button>
        {confirm && (
          <ConfirmDialog
            title="整库安全重建"
            confirm="提交重建"
            detail={
              <Typography className="wrap">
                将为 {indexed} 个已索引文档生成 {modelLabel(target)} 向量。重建失败会保留原绑定与原索引；仅在全部重建成功发布后原子切换活动绑定。
              </Typography>
            }
            pending={action.isPending}
            error={action.error}
            onClose={() => setConfirm(false)}
            onConfirm={() => action.mutate(true)}
          />
        )}
      </Stack>
    </Panel>
  );
}

function RerankerControls({ kbId, state, busy }: { kbId: string; state: EmbeddingState; busy: boolean }) {
  const current = state.reranker_binding;
  const serverVersion = current?.version ?? 0;
  const serverModelId = current?.model_id ?? '';
  const [draft, setDraft] = useState<{ version: number; modelId: string } | null>(null);
  const modelId = draft && draft.version === serverVersion ? draft.modelId : serverModelId;
  const client = useQueryClient();
  const models = useModelChoices();
  const choices = models.data?.models.filter((item) => item.provider === state.binding?.provider && item.purpose === 'reranker' && item.enabled && item.id) ?? [];
  const save = useMutation({
    mutationFn: () => vectorIndexesApi.setReranker(kbId, modelId || null, serverVersion),
    onSuccess: () => {
      setDraft(null);
      void client.invalidateQueries({ queryKey: scope.embedding(kbId) });
    },
  });
  return (
    <Panel title="Reranker 绑定">
      <Stack className="panel-body" gap={1.5}>
        <TextField
          select
          label="默认 Reranker"
          value={modelId}
          disabled={busy || save.isPending}
          helperText={`仅展示与当前 Embedding 同属 ${state.binding ? providerFullLabel(state.binding.provider) : '当前 Provider'} 的已验证启用模型`}
          onChange={(event) => {
            save.reset();
            setDraft({ version: serverVersion, modelId: event.target.value });
          }}
        >
          <MenuItem value="">关闭重排</MenuItem>
          {current?.model_id && !choices.some((item) => item.id === current.model_id) && (
            <MenuItem value={current.model_id} disabled>
              {modelLabel(current.model)} · {state.availability?.reranker.lifecycle_state === 'hidden' && state.availability.reranker.available
                ? '已隐藏（现有绑定可用）'
                : '不可用'}
            </MenuItem>
          )}
          {choices.map((item) => <MenuItem key={item.id} value={item.id}>{item.display_name ?? item.model}</MenuItem>)}
        </TextField>
        <Typography variant="caption" color="text.secondary">
          Reranker 独立于向量索引生命周期，更换或关闭 Reranker 无需重建向量索引。
        </Typography>
        {save.isError && <ErrorState error={save.error} />}
        {save.isSuccess && <Alert severity="success">已更新默认 Reranker 绑定。</Alert>}
        <Button
          variant="contained"
          sx={{ alignSelf: 'flex-start' }}
          disabled={busy || save.isPending || modelId === serverModelId}
          onClick={() => save.mutate()}
        >
          保存 Reranker 绑定
        </Button>
      </Stack>
    </Panel>
  );
}

function IndexRunForm({ kbId, documentId, busy }: { kbId: string; documentId?: string; busy: boolean }) {
  const [doc, setDoc] = useState(documentId ?? '');
  return (
    <Stack gap={1.7}>
      {!documentId && <DocumentSelector kbId={kbId} value={doc} onChange={(item) => setDoc(item?.id ?? '')} />}
      {doc && <IndexRunSelection key={doc} kbId={kbId} documentId={doc} busy={busy} />}
    </Stack>
  );
}

function IndexRunSelection({ kbId, documentId, busy }: { kbId: string; documentId: string; busy: boolean }) {
  const [run, setRun] = useState('');
  const [page, setPage] = useState(1);
  const size = 12;
  const [confirm, setConfirm] = useState(false);
  const runs = useRuns({ kb_id: kbId, document_id: documentId, status: 'completed', limit: size, offset: (page - 1) * size });
  const client = useQueryClient();
  const check = useMutation({ mutationFn: (id: string) => vectorIndexesApi.compatibility(kbId, id) });
  const create = useMutation({
    mutationFn: (scopeId?: string) => vectorIndexesApi.create(kbId, run, scopeId),
    onSuccess: () => {
      setConfirm(false);
      check.reset();
      void client.invalidateQueries({ queryKey: scope.jobs(kbId) });
      void client.invalidateQueries({ queryKey: scope.indexes(kbId) });
      void client.invalidateQueries({ queryKey: scope.embedding(kbId) });
      void client.invalidateQueries({ queryKey: ['studio', 'indexed-count'] });
    },
  });
  const compatibility = check.variables === run ? check.data : undefined;
  const items = runs.data?.items ?? [];
  return (
    <Stack gap={1.25}>
      <QueryStatus query={runs} />
      <TextField
        select
        label="已完成的处理记录"
        value={run}
        fullWidth
        disabled={check.isPending || create.isPending}
        onChange={(event) => { setRun(event.target.value); check.reset(); create.reset(); }}
      >
        <MenuItem value="" disabled>选择处理记录</MenuItem>
        {run && !items.some((item) => item.id === run) && <MenuItem value={run}>{run}</MenuItem>}
        {items.map((item) => <MenuItem value={item.id} key={item.id}>{formatDate(item.created_at)} · {item.id.slice(0, 8)}</MenuItem>)}
      </TextField>
      {runs.data && <Pagination page={page} size={size} total={runs.data.total} onChange={setPage} />}
      {compatibility && <Alert severity={compatibility.state === 'kb_model_conflict' ? 'warning' : 'info'}>{compatLabels[compatibility.state]}</Alert>}
      {check.isError && <ErrorState error={check.error} />}
      {create.isError && !confirm && <ErrorState error={create.error} />}
      {create.isSuccess && <Alert severity="success">{create.data.result === 'ALREADY_INDEXED' ? '已有可用索引。' : '索引任务已排队。'}</Alert>}
      <Stack direction="row" flexWrap="wrap" gap={1}>
        <Button variant="outlined" disabled={!run || busy || check.isPending || create.isPending} onClick={() => check.mutate(run)}>检查兼容性</Button>
        {compatibility?.state === 'ready_to_index' && <Button variant="contained" disabled={busy || create.isPending} onClick={() => create.mutate(undefined)}>创建索引</Button>}
        {compatibility?.state === 'rebuild_required' && compatibility.index && <Button variant="contained" disabled={busy || create.isPending} onClick={() => setConfirm(true)}>替换索引</Button>}
      </Stack>
      {confirm && (
        <ConfirmDialog
          title="替换文档索引"
          confirm="提交替换"
          detail={<Typography>用选定处理版本的 Chunk 替换当前文档索引。</Typography>}
          pending={create.isPending}
          error={create.error}
          onClose={() => setConfirm(false)}
          onConfirm={() => { const id = compatibility?.index?.vector_scope_id; if (id) create.mutate(id); }}
        />
      )}
    </Stack>
  );
}
