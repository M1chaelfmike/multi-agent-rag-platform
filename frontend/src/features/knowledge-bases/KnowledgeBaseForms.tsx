import { useState } from 'react';
import { useMutation, useQueryClient } from '@tanstack/react-query';
import { Alert, Button, Dialog, DialogTitle, DialogContent, DialogActions, MenuItem, Stack, TextField, Typography } from '@mui/material';
import { useNavigate } from 'react-router-dom';
import { knowledgeBasesApi } from '../../api/knowledgeBases';
import type { KnowledgeBase, Provider, Purpose } from '../../api/types';
import { providerFullLabel } from '../../components/ModelSelector';
import { ConfirmDialog, ErrorState, Panel } from '../../components/ui';
import { scope, useModelChoices, useRetrievalDefaults } from '../../hooks/useQueries';

export function KnowledgeBaseForm({ kb, onClose }: { kb?: KnowledgeBase; onClose?: () => void }) {
  const client = useQueryClient();
  const [name, setName] = useState(kb?.name ?? '');
  const [description, setDescription] = useState(kb?.description ?? '');
  const [status, setStatus] = useState(kb?.status ?? 'active');
  const [provider, setProvider] = useState<Provider>();
  const [embeddingId, setEmbeddingId] = useState('');
  const [rerankerId, setRerankerId] = useState('');
  const defaults = useRetrievalDefaults(!kb);
  const models = useModelChoices();
  const defaultProvider: Provider = defaults.data?.provider ?? 'cloud';
  const selection: Provider = provider ?? defaultProvider;
  const candidates = (purpose: Purpose) => (models.data?.models ?? []).filter((item) =>
    item.provider === selection && item.purpose === purpose && item.enabled && item.id);
  const embedding = candidates('embedding');
  const rerankers = candidates('reranker');
  const defaultEmbeddingId = selection === defaultProvider ? defaults.data?.embedding?.registry_id : undefined;
  const defaultRerankerId = selection === defaultProvider ? defaults.data?.reranker?.registry_id : undefined;
  const defaultEmbeddingModel = (defaultEmbeddingId ? embedding.find((item) => item.id === defaultEmbeddingId) : undefined)
    ?? embedding.find((item) => item.default);
  const defaultRerankerModel = (defaultRerankerId ? rerankers.find((item) => item.id === defaultRerankerId) : undefined)
    ?? rerankers.find((item) => item.default);
  const chosenEmbedding = embedding.find((item) => item.id === embeddingId) ?? defaultEmbeddingModel;
  const chosenReranker = rerankers.find((item) => item.id === rerankerId) ?? defaultRerankerModel;
  const hasPair = Boolean(chosenEmbedding && chosenReranker);
  const save = useMutation({
    mutationFn: () => kb ? knowledgeBasesApi.update(kb.id, { name: name.trim(), description: description.trim() || null, status })
      : knowledgeBasesApi.create({ name: name.trim(), description: description.trim() || null,
        embedding_model_id: embeddingId || (provider ? chosenEmbedding?.id : undefined),
        reranker_model_id: rerankerId || (provider ? chosenReranker?.id : undefined) }),
    onSuccess: (saved) => {
      client.setQueryData([...scope.kb, 'detail', saved.id], saved);
      void client.invalidateQueries({ queryKey: scope.kb });
      onClose?.();
    },
  });
  return (
    <Stack component="form" onSubmit={(event) => { event.preventDefault(); save.mutate(); }}>
      <Stack className="panel-body" gap={2}>
        <TextField autoFocus={Boolean(onClose)} label="名称" required value={name} onChange={(event) => setName(event.target.value)} inputProps={{ maxLength: 200 }} />
        <TextField label="描述" multiline minRows={3} value={description} onChange={(event) => setDescription(event.target.value)} inputProps={{ maxLength: 5000 }} />
        {kb && (
          <TextField select label="状态" value={status} onChange={(event) => setStatus(event.target.value as KnowledgeBase['status'])}>
            <MenuItem value="active">使用中</MenuItem>
            <MenuItem value="archived">已归档</MenuItem>
          </TextField>
        )}
        {!kb && (
          <>
            <Alert severity="info">
              新知识库默认使用 {providerFullLabel(defaultProvider)}（{defaultProvider === 'cloud' ? 'Cloud' : 'Local'}）组合，也可自由切换至 Local 或同 Provider 下已验证且启用的模型。同一知识库不允许跨 Provider 混用；修改默认模型不会影响已有知识库。
            </Alert>
            <TextField
              select
              label="Embedding Provider"
              value={selection}
              helperText={`当前已选：${providerFullLabel(selection)}（Embedding 与 Reranker 强制同 Provider）`}
              onChange={(event) => {
                setProvider(event.target.value as Provider);
                setEmbeddingId('');
                setRerankerId('');
              }}
            >
              <MenuItem value="cloud">Cloud</MenuItem>
              <MenuItem value="local">Local</MenuItem>
            </TextField>
            <TextField
              select
              label="Embedding Model"
              value={embeddingId}
              helperText={chosenEmbedding ? `已选：${chosenEmbedding.display_name ?? chosenEmbedding.model}${chosenEmbedding.dimension ? ` · ${chosenEmbedding.dimension} 维` : ''}` : '需选择同 Provider 已验证启用的 Embedding 模型'}
              onChange={(event) => setEmbeddingId(event.target.value)}
            >
              <MenuItem value="">
                {defaultEmbeddingModel
                  ? `使用默认：${defaultEmbeddingModel.display_name ?? defaultEmbeddingModel.model}`
                  : '选择模型'}
              </MenuItem>
              {embedding.map((item) => (
                <MenuItem key={item.id} value={item.id}>
                  {item.display_name ?? item.model}{item.dimension ? ` (${item.dimension}d)` : ''}
                </MenuItem>
              ))}
            </TextField>
            <TextField
              select
              label="Reranker Model"
              value={rerankerId}
              helperText={chosenReranker ? `已选：${chosenReranker.display_name ?? chosenReranker.model}（创建后可独立更换，无需重建索引）` : '需选择同 Provider 已验证启用的 Reranker 模型'}
              onChange={(event) => setRerankerId(event.target.value)}
            >
              <MenuItem value="">
                {defaultRerankerModel
                  ? `使用默认：${defaultRerankerModel.display_name ?? defaultRerankerModel.model}`
                  : '选择模型'}
              </MenuItem>
              {rerankers.map((item) => (
                <MenuItem key={item.id} value={item.id}>{item.display_name ?? item.model}</MenuItem>
              ))}
            </TextField>
            {!hasPair && !models.isPending && (
              <Alert severity="warning">
                请选择同一 Provider 下两个已验证且启用的模型。{!provider && defaults.data?.error && ` ${defaults.data.error}`}
              </Alert>
            )}
          </>
        )}
        {save.isError && <ErrorState error={save.error} />}
        {save.isSuccess && !onClose && <Alert severity="success">知识库已保存。</Alert>}
      </Stack>
      <DialogActions sx={{ px: 2, pb: 2 }}>
        {onClose && <Button onClick={onClose} disabled={save.isPending}>取消</Button>}
        <Button type="submit" variant="contained" disabled={!name.trim() || save.isPending || (!kb && !hasPair)}>
          {save.isPending ? '正在保存…' : '保存'}
        </Button>
      </DialogActions>
    </Stack>
  );
}
export function KnowledgeBaseDialog({ kb, onClose }: { kb?: KnowledgeBase; onClose: () => void }) {
  return (
    <Dialog open onClose={onClose} fullWidth maxWidth="sm">
      <DialogTitle>{kb ? '编辑知识库' : '创建知识库'}</DialogTitle>
      <DialogContent sx={{ p: 0 }}><KnowledgeBaseForm kb={kb} onClose={onClose} /></DialogContent>
    </Dialog>
  );
}
export function DeleteKnowledgeBase({ kb, onClose, redirect = false }: { kb: KnowledgeBase; onClose: () => void; redirect?: boolean }) {
  const navigate = useNavigate();
  const client = useQueryClient();
  const mutation = useMutation({
    mutationFn: () => knowledgeBasesApi.remove(kb.id),
    onSuccess: () => {
      if (redirect) void navigate('/knowledge-bases');
      client.removeQueries({ queryKey: [...scope.kb, 'detail', kb.id] });
      void client.invalidateQueries({ queryKey: scope.kb });
      void client.invalidateQueries({ queryKey: ['studio', 'indexed-count'] });
      onClose();
    },
  });
  return (
    <ConfirmDialog
      title="删除知识库"
      danger
      confirm="删除知识库"
      detail={
        <Typography className="wrap">
          将删除「{kb.name}」、该库的文档关联、向量索引登记和索引任务记录。全局文档及其 PDF 处理历史会保留。
        </Typography>
      }
      pending={mutation.isPending}
      error={mutation.error}
      onClose={onClose}
      onConfirm={() => mutation.mutate()}
    />
  );
}
export function KnowledgeBaseSettings({ kb }: { kb: KnowledgeBase }) {
  return <Panel title="知识库设置"><KnowledgeBaseForm kb={kb} key={kb.id + kb.updated_at} /></Panel>;
}
