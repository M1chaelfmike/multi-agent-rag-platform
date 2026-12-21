import { useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import {
  Alert, Button, Chip, Dialog, DialogActions, DialogContent, DialogTitle, MenuItem, Stack, TextField, Typography,
} from '@mui/material';
import { ApiError } from '../../api/client';
import { modelsApi } from '../../api/models';
import type { ModelDisableImpact, ModelDraftInput, ModelFeature, ModelPatchInput, ProviderInfo, RegisteredModel, RegistryCapability } from '../../api/types';
import { ActionIconButton, CopyableId, DataTable, ErrorState, QueryStatus, formatDate } from '../../components/ui';
import { scope } from '../../hooks/useQueries';

const CAPABILITY_LABELS: Record<RegistryCapability, string> = {
  chat: 'Chat',
  vlm_caption: 'VLM Caption',
  embedding: 'Embedding',
  reranker: 'Reranker',
};

const EVENT_LABELS: Record<string, string> = {
  registered: '新增草稿',
  updated: '更新配置',
  default_changed: '变更默认',
  verify_started: '开始验证',
  verify_succeeded: '验证通过',
  verify_failed: '验证失败',
  verify_unavailable: '服务暂不可用',
  verify_interrupted: '验证中断',
  kb_reranker_changed: '知识库 Reranker 变更',
};

export function AddModelDialog({
  providers,
  initialProviderId,
  onClose,
}: {
  providers: ProviderInfo[];
  initialProviderId?: string;
  onClose: () => void;
}) {
  const enabledProviders = providers.filter((item) => item.enabled);
  const defaultProvider = enabledProviders.find((item) => item.id === initialProviderId)?.id ?? enabledProviders[0]?.id ?? 'local';
  const [providerId, setProviderId] = useState(defaultProvider);
  const activeProvider = enabledProviders.find((item) => item.id === providerId);
  const supportedCapabilities = (activeProvider?.capabilities ?? ['vlm_caption', 'embedding', 'reranker']).filter(
    (cap): cap is RegistryCapability => cap in CAPABILITY_LABELS,
  );
  const [capability, setCapability] = useState<RegistryCapability>(supportedCapabilities[0] ?? 'embedding');
  const [displayName, setDisplayName] = useState('');
  const [apiModelName, setApiModelName] = useState('');
  const [contextTokens, setContextTokens] = useState('');
  const [modelRevision, setModelRevision] = useState('');
  const [vectorContract, setVectorContract] = useState('');
  const client = useQueryClient();

  const parsedContext = contextTokens.trim() ? Number(contextTokens.trim()) : undefined;
  const contextValid = parsedContext === undefined || (Number.isInteger(parsedContext) && parsedContext >= 1 && parsedContext <= 10_000_000);

  const create = useMutation({
    mutationFn: () => {
      const metadata: NonNullable<ModelDraftInput['model_metadata']> = {};
      if (parsedContext !== undefined) metadata.context_tokens = parsedContext;
      if (modelRevision.trim()) metadata.model_revision = modelRevision.trim();
      if (capability === 'embedding' && vectorContract.trim()) metadata.vector_contract = vectorContract.trim();
      return modelsApi.create({
        provider_id: providerId,
        capability,
        display_name: displayName.trim(),
        api_model_name: apiModelName.trim(),
        model_metadata: metadata,
      });
    },
    retry: false,
    onSuccess: () => {
      void client.invalidateQueries({ queryKey: scope.models });
      onClose();
    },
  });

  const canSubmit = Boolean(providerId && displayName.trim() && apiModelName.trim() && contextValid && !create.isPending);

  return (
    <Dialog open onClose={create.isPending ? undefined : onClose} fullWidth maxWidth="sm">
      <DialogTitle>新增模型草稿</DialogTitle>
      <Stack component="form" onSubmit={(event) => { event.preventDefault(); if (canSubmit) create.mutate(); }}>
        <DialogContent>
          <Stack gap={1.6}>
            <Alert severity="info">
              模型保存为待验证草稿。启用或设为默认前，请点击对应能力标签验证。
            </Alert>
            <TextField
              select
              label="Provider"
              value={providerId}
              disabled={create.isPending}
              onChange={(event) => {
                const nextId = event.target.value;
                setProviderId(nextId);
                const nextProvider = enabledProviders.find((item) => item.id === nextId);
                const nextCaps = (nextProvider?.capabilities ?? []).filter((cap): cap is RegistryCapability => cap in CAPABILITY_LABELS);
                if (nextCaps.length && !nextCaps.includes(capability)) setCapability(nextCaps[0]);
              }}
            >
              {enabledProviders.map((item) => (
                <MenuItem key={item.id} value={item.id}>
                  {item.display_name} ({item.id})
                </MenuItem>
              ))}
            </TextField>
            <TextField
              select
              label="模型能力"
              value={capability}
              disabled={create.isPending}
              onChange={(event) => {
                const next = event.target.value as RegistryCapability;
                setCapability(next);
                if (next !== 'embedding') setVectorContract('');
              }}
            >
              {supportedCapabilities.map((cap) => (
                <MenuItem key={cap} value={cap}>{CAPABILITY_LABELS[cap]}</MenuItem>
              ))}
            </TextField>
            <TextField
              label="显示名称"
              required
              value={displayName}
              onChange={(event) => setDisplayName(event.target.value)}
              inputProps={{ maxLength: 200 }}
              disabled={create.isPending}
              placeholder="例如：Qwen3 Embedding 0.6B（测试）"
            />
            <TextField
              label="API Model ID"
              required
              value={apiModelName}
              onChange={(event) => setApiModelName(event.target.value)}
              inputProps={{ maxLength: 200 }}
              disabled={create.isPending}
              helperText="保留上游精确大小写，保存后历史语义身份不可覆盖。"
              placeholder="例如：BAAI/bge-m3 或 qwen3-embedding-0.6b"
            />
            <TextField
              type="number"
              label="上下文长度（可选）"
              value={contextTokens}
              error={!contextValid}
              helperText={contextValid ? '可选整数，1–10,000,000' : '请输入 1 到 10,000,000 之间的整数'}
              onChange={(event) => setContextTokens(event.target.value)}
              inputProps={{ min: 1, max: 10000000 }}
              disabled={create.isPending}
            />
            <TextField
              label="模型修订标签（可选）"
              value={modelRevision}
              onChange={(event) => setModelRevision(event.target.value)}
              inputProps={{ maxLength: 100 }}
              helperText="仅支持字母、数字及 _ . : / -"
              disabled={create.isPending}
            />
            {capability === 'embedding' && (
              <TextField
                label="向量契约标识（可选）"
                value={vectorContract}
                onChange={(event) => setVectorContract(event.target.value)}
                inputProps={{ maxLength: 100 }}
                helperText="Embedding 专属语义标识；维度将由主动验证实测自动记录。"
                disabled={create.isPending}
              />
            )}
            {create.isError && <ErrorState error={create.error} />}
          </Stack>
        </DialogContent>
        <DialogActions>
          <Button onClick={onClose} disabled={create.isPending}>取消</Button>
          <Button type="submit" variant="contained" disabled={!canSubmit}>
            {create.isPending ? '正在保存…' : '保存草稿'}
          </Button>
        </DialogActions>
      </Stack>
    </Dialog>
  );
}

export type CapabilityOption = { value: string; label: string; row: RegisteredModel } & (
  { capability: RegistryCapability; feature?: never } | { feature: ModelFeature; capability?: never }
);

export function AddCapabilityDialog({ options, onClose }: { options: CapabilityOption[]; onClose: () => void }) {
  const client = useQueryClient();
  const [selection, setSelection] = useState('');
  const choice = options.find(({ value }) => value === selection);
  const add = useMutation({
    mutationFn: (option: CapabilityOption) => {
      const { row } = option;
      if (option.capability) {
        return modelsApi.create({
          identity_id: row.identity_id, provider_id: row.provider, capability: option.capability,
          api_model_name: row.api_model_name ?? row.model, display_name: row.display_name ?? row.model,
        });
      }
      return modelsApi.patch(row.id!, { row_version: row.row_version!, add_feature: option.feature });
    },
    retry: false,
    onSuccess: async () => {
      await client.invalidateQueries({ queryKey: scope.models });
      onClose();
    },
  });
  return <Dialog open onClose={add.isPending ? undefined : onClose} fullWidth maxWidth="xs">
    <DialogTitle>添加能力</DialogTitle>
    <Stack component="form" onSubmit={(event) => {
      event.preventDefault();
      if (choice && !add.isPending) add.mutate(choice);
    }}>
      <DialogContent>
        <Stack gap={1.5}>
          <TextField select autoFocus fullWidth label="模型能力" value={selection} disabled={add.isPending}
            onChange={(event) => setSelection(event.target.value)}>
            {options.map(({ value, label }) => <MenuItem key={value} value={value}>{label}</MenuItem>)}
          </TextField>
          {add.isError && <ErrorState error={add.error} />}
        </Stack>
      </DialogContent>
      <DialogActions>
        <Button onClick={onClose} disabled={add.isPending}>取消</Button>
        <Button type="submit" variant="contained" disabled={!choice || add.isPending}>添加</Button>
      </DialogActions>
    </Stack>
  </Dialog>;
}

type CapabilityDraft = { context: string; revision: string; vectorContract: string };
const capabilityName = (model: RegisteredModel) => CAPABILITY_LABELS[model.purpose as RegistryCapability] ?? model.purpose;
const metadataDraft = (model: RegisteredModel): CapabilityDraft => ({
  context: model.model_metadata?.context_tokens?.toString() ?? '',
  revision: model.model_metadata?.model_revision ?? '',
  vectorContract: model.model_metadata?.vector_contract ?? '',
});
const parseContext = (value: string) => value.trim() ? Number(value) : null;
const contextIsValid = (value: string) => {
  const parsed = parseContext(value);
  return parsed === null || (Number.isInteger(parsed) && parsed >= 1 && parsed <= 10_000_000);
};

export function EditModelDialog({ models, providerName, onClose }: {
  models: RegisteredModel[]; providerName: string; onClose: () => void;
}) {
  const client = useQueryClient();
  const [saved, setSaved] = useState(models);
  const [primary] = saved;
  const initialName = primary.display_name ?? primary.model;
  const [displayName, setDisplayName] = useState(initialName);
  const [fields, setFields] = useState(() => Object.fromEntries(models.map((row) => [row.purpose, metadataDraft(row)])));
  const lockIdentity = (row: RegisteredModel) => Boolean(row.verified_at || row.origin !== 'user' || saved.length > 1);
  const uuid = primary.identity_id ?? primary.id;
  const changes = saved.map((row) => {
    const draft = fields[row.purpose];
    const before = metadataDraft(row);
    const model_metadata: NonNullable<ModelPatchInput['model_metadata']> = {};
    if (parseContext(draft.context) !== parseContext(before.context)) model_metadata.context_tokens = parseContext(draft.context);
    if (!lockIdentity(row)) {
      if (draft.revision.trim() !== before.revision) model_metadata.model_revision = draft.revision.trim() || null;
      if (row.purpose === 'embedding' && draft.vectorContract.trim() !== before.vectorContract)
        model_metadata.vector_contract = draft.vectorContract.trim() || null;
    }
    const body = {
      ...(Object.keys(model_metadata).length ? { model_metadata } : {}),
      ...(row === primary && displayName.trim() !== initialName ? { display_name: displayName.trim() } : {}),
    };
    return { row, body };
  }).filter(({ body }) => Object.keys(body).length > 0);
  const patch = useMutation({
    mutationFn: async () => {
      // Rename last because the identity PATCH increments sibling versions.
      for (const { row, body } of [...changes].reverse()) {
        if (!row.id || !row.row_version) throw new Error('模型缺少目录版本号，无法保存。');
        const updated = await modelsApi.patch(row.id, { row_version: row.row_version, ...body });
        setSaved((current) => current.map((entry) => entry.id === row.id ? updated : entry));
        void client.invalidateQueries({ queryKey: scope.modelEvents(row.id) });
      }
    },
    retry: false,
    onSettled: () => { void client.invalidateQueries({ queryKey: scope.models }); },
    onSuccess: onClose,
  });
  const valid = Boolean(displayName.trim()) && Object.values(fields).every((draft) => contextIsValid(draft.context));
  const update = (purpose: RegisteredModel['purpose'], key: keyof CapabilityDraft, value: string) => {
    setFields((current) => ({ ...current, [purpose]: { ...current[purpose], [key]: value } }));
  };

  return <Dialog open onClose={patch.isPending ? undefined : onClose} fullWidth maxWidth="sm">
    <DialogTitle>编辑模型</DialogTitle>
    <Stack component="form" onSubmit={(event) => {
      event.preventDefault();
      if (valid && changes.length && !patch.isPending) patch.mutate();
    }}>
      <DialogContent>
        <Stack gap={2}>
          <TextField autoFocus label="模型名称" required value={displayName} disabled={patch.isPending}
            inputProps={{ maxLength: 200 }} onChange={(event) => setDisplayName(event.target.value)} />
          <Stack gap={0.5}>
            <Typography variant="body2">Provider · {providerName}</Typography>
            <Typography variant="caption" color="text.secondary">API Model ID</Typography>
            <CopyableId value={primary.api_model_name ?? primary.model} />
            {uuid && <>
              <Typography variant="caption" color="text.secondary">Registry UUID</Typography>
              <CopyableId value={uuid} />
            </>}
          </Stack>
          <Typography fontWeight={650}>已注册能力</Typography>
          {saved.map((row) => {
            const draft = fields[row.purpose];
            const locked = lockIdentity(row);
            return <Stack key={row.purpose} component="fieldset" gap={1.25}
              sx={{ m: 0, p: 1.5, minWidth: 0, borderRadius: 1, border: 1, borderColor: 'divider' }}>
              <Typography component="legend" variant="body2" fontWeight={650}>{capabilityName(row)}</Typography>
              {row.id && row.id !== uuid && <Stack gap={0.25}>
                <Typography variant="caption" color="text.secondary">能力 UUID</Typography>
                <CopyableId value={row.id} />
              </Stack>}
              <TextField type="number" label="上下文长度（可选）" value={draft.context}
                disabled={patch.isPending} error={!contextIsValid(draft.context)} inputProps={{ min: 1, max: 10000000 }}
                helperText={!contextIsValid(draft.context) ? '请输入 1 到 10,000,000 之间的整数' : undefined}
                onChange={(event) => update(row.purpose, 'context', event.target.value)} />
              <TextField label="模型修订标签" value={draft.revision} disabled={patch.isPending || locked}
                onChange={(event) => update(row.purpose, 'revision', event.target.value)} />
              {row.purpose === 'embedding' && <TextField label="向量契约标识" value={draft.vectorContract}
                disabled={patch.isPending || locked}
                onChange={(event) => update(row.purpose, 'vectorContract', event.target.value)} />}
              {row.dimension != null && <Typography variant="caption">向量维度 · {row.dimension}</Typography>}
              {row.model_metadata?.max_output_tokens != null &&
                <Typography variant="caption">最大输出 Token · {row.model_metadata.max_output_tokens}</Typography>}
            </Stack>;
          })}
          {patch.isError && <ErrorState error={patch.error} />}
        </Stack>
      </DialogContent>
      <DialogActions>
        <Button onClick={onClose} disabled={patch.isPending}>取消</Button>
        <Button type="submit" variant="contained" disabled={!valid || !changes.length || patch.isPending}>
          {patch.isPending ? '正在保存…' : '保存修改'}
        </Button>
      </DialogActions>
    </Stack>
  </Dialog>;
}

export function ModelEventsDialog({
  model,
  canManage,
  onClose,
}: {
  model: RegisteredModel;
  canManage: boolean;
  onClose: () => void;
}) {
  const query = useQuery({
    queryKey: scope.modelEvents(model.id ?? model.model),
    enabled: Boolean(model.id && canManage),
    queryFn: ({ signal }) => modelsApi.events(model.id!, 50, signal),
    retry: false,
  });

  return (
    <Dialog open onClose={onClose} fullWidth maxWidth="md">
      <DialogTitle>
        <Stack direction="row" justifyContent="space-between" alignItems="center" gap={1}>
          <span>审计事件 · {model.display_name ?? model.model}</span>
          <ActionIconButton icon="close" label="关闭审计事件" onClick={onClose} />
        </Stack>
      </DialogTitle>
      <DialogContent>
        <Stack gap={1.5}>
          <Typography variant="body2" color="text.secondary" className="wrap">
            模型身份：{model.provider} / {model.api_model_name ?? model.model}（只追加审计日志，支持追溯变更与验证记录）
          </Typography>
          {!canManage ? (
            <Alert severity="warning">查看模型审计事件需要先解锁管理员会话。</Alert>
          ) : (
            <>
              <QueryStatus query={query} />
              {query.data && (
                <DataTable
                  headers={['时间', '事件', '操作者', '请求 ID', '详情']}
                  empty="暂无审计事件"
                  rows={query.data.events.map((event) => ({
                    id: event.id,
                    cells: [
                      formatDate(event.created_at),
                      <Chip size="small" label={EVENT_LABELS[event.event_type] ?? event.event_type} />,
                      event.actor,
                      <code>{event.request_id.slice(0, 8)}</code>,
                      <Typography variant="caption" component="pre" sx={{ m: 0, whiteSpace: 'pre-wrap', wordBreak: 'break-word' }}>
                        {Object.keys(event.details ?? {}).length ? JSON.stringify(event.details) : '—'}
                      </Typography>,
                    ],
                  }))}
                />
              )}
            </>
          )}
        </Stack>
      </DialogContent>
    </Dialog>
  );
}

const CAPABILITY_EFFECT_LABELS: Record<string, string> = {
  vector_search: '向量检索（Vector）',
  hybrid_search: '混合检索（Hybrid / RRF）',
  manual_index: '手动创建/替换向量索引',
  auto_index: '上传后自动向量索引',
  embedding_rebuild: '整库 Embedding 重建',
  rerank: 'Reranker 重排序',
  new_caption: '新文档图片解读（Caption）',
  recaption: '重新生成图片解读（RECAPTION）',
  keyword_bm25_search: '关键词 BM25 独立检索',
  historical_vectors_and_indexes: '历史向量与索引记录（保留不删除）',
  existing_documents_and_chunks: '已有文档、Markdown 与 Chunk',
  existing_captions_and_markdown: '已生成的历史图片解读与 Markdown',
  knowledge_base_retrieval: '已有知识库检索',
  vector_and_keyword_search: '已有知识库 Vector / BM25 / Hybrid 检索',
};

export function DisableModelDialog({
  model,
  onClose,
}: {
  model: RegisteredModel;
  onClose: () => void;
}) {
  const client = useQueryClient();
  const [freshImpact, setFreshImpact] = useState<ModelDisableImpact | null>(null);
  const impactQuery = useQuery({
    queryKey: scope.modelDisableImpact(model.id ?? model.model),
    enabled: Boolean(model.id),
    queryFn: ({ signal }) => modelsApi.disableImpact(model.id!, signal),
    retry: false,
    staleTime: 0,
    gcTime: 0,
  });

  const impact = freshImpact ?? impactQuery.data ?? null;

  const disable = useMutation({
    mutationFn: () => {
      if (!model.id || !impact) throw new Error('尚未完成停用影响预检。');
      return modelsApi.patch(model.id, {
        row_version: impact.row_version,
        enabled: false,
        confirm_disable: true,
        expected_impact_digest: impact.impact_digest,
      });
    },
    retry: false,
    onSuccess: (updated) => {
      void client.invalidateQueries({ queryKey: scope.models });
      void client.invalidateQueries({ queryKey: scope.providers });
      void client.invalidateQueries({ queryKey: scope.retrievalDefaults });
      void client.invalidateQueries({ queryKey: ['embedding'] });
      if (updated.id) void client.invalidateQueries({ queryKey: scope.modelEvents(updated.id) });
      onClose();
    },
    onError: (err) => {
      if (err instanceof ApiError && err.detail && typeof err.detail === 'object' && 'impact' in err.detail) {
        const updatedImpact = (err.detail as { impact?: ModelDisableImpact }).impact;
        if (updatedImpact) setFreshImpact(updatedImpact);
      }
    },
  });

  return (
    <Dialog open onClose={disable.isPending ? undefined : onClose} fullWidth maxWidth="sm">
      <DialogTitle>确认停用模型</DialogTitle>
      <DialogContent>
        <Stack gap={1.5} pt={0.5}>
          <Alert severity="warning">
            停用属于全局禁止调用（区别于“隐藏”）：将立即阻止所有新任务及已绑定知识库继续调用该模型。
            历史绑定、向量、索引和已生成的文档产物都会保留，重新启用原模型后可恢复。
          </Alert>
          <Stack gap={0.4} sx={{ p: 1.3, bgcolor: '#f7f7fe', borderRadius: 1.5 }}>
            <Typography variant="body2" fontWeight={700} className="wrap">
              {model.display_name ?? model.model}
            </Typography>
            <Typography variant="caption" color="text.secondary" className="wrap">
              {model.provider} / <code>{model.api_model_name ?? model.model}</code> · {CAPABILITY_LABELS[model.purpose as RegistryCapability] ?? model.purpose}
            </Typography>
          </Stack>

          <QueryStatus query={impactQuery} />

          {impact && (
            <Stack gap={1.2}>
              <Typography variant="subtitle2" fontWeight={700}>影响范围预检（只读）</Typography>
              <Stack direction="row" gap={0.8} flexWrap="wrap">
                <Chip size="small" color={impact.counts.bound_knowledge_bases ? 'warning' : 'default'} label={`已绑定知识库：${impact.counts.bound_knowledge_bases}`} />
                <Chip size="small" color={impact.counts.active_vector_indexes ? 'warning' : 'default'} label={`有效索引：${impact.counts.active_vector_indexes}`} />
                <Chip size="small" label={`相关 ProcessingRun：${impact.counts.processing_runs_total}（进行中 ${impact.counts.active_processing_runs}）`} />
                <Chip size="small" color={impact.counts.active_index_jobs ? 'warning' : 'default'} label={`排队/运行 Index Job：${impact.counts.queued_index_jobs}/${impact.counts.running_index_jobs}`} />
                <Chip size="small" color={impact.counts.active_rebuild_jobs ? 'warning' : 'default'} label={`活动 Rebuild Job：${impact.counts.active_rebuild_jobs}`} />
                <Chip size="small" label={`其他依赖任务：${impact.counts.other_dependent_tasks}`} />
                {impact.counts.agent_node_profiles !== undefined && <Chip size="small"
                  label={`节点配置：${impact.counts.agent_node_profiles}`} />}
              </Stack>

              {impact.bound_knowledge_bases.length > 0 && (
                <Typography variant="caption" color="text.secondary" className="wrap">
                  受影响知识库：{impact.bound_knowledge_bases.map((kb) => kb.name).join('、')}
                  {impact.counts.bound_knowledge_bases > impact.bound_knowledge_bases.length ? ' 等' : ''}
                </Typography>
              )}

              <Stack gap={0.5}>
                <Typography variant="caption" fontWeight={700} color="error.main">停用后不可用的能力：</Typography>
                <Stack direction="row" gap={0.6} flexWrap="wrap">
                  {impact.blocked_capabilities.map((cap) => (
                    <Chip key={cap} size="small" color="error" variant="outlined" label={CAPABILITY_EFFECT_LABELS[cap] ?? cap} />
                  ))}
                </Stack>
              </Stack>

              <Stack gap={0.5}>
                <Typography variant="caption" fontWeight={700} color="success.main">停用后保留的能力与数据：</Typography>
                <Stack direction="row" gap={0.6} flexWrap="wrap">
                  {impact.preserved_capabilities.map((cap) => (
                    <Chip key={cap} size="small" color="success" variant="outlined" label={CAPABILITY_EFFECT_LABELS[cap] ?? cap} />
                  ))}
                </Stack>
              </Stack>

              {impact.warnings.map((warning, index) => (
                <Alert key={index} severity="info" sx={{ py: 0.4 }}>
                  {warning}
                </Alert>
              ))}
            </Stack>
          )}

          {disable.isError && <ErrorState error={disable.error} />}
        </Stack>
      </DialogContent>
      <DialogActions>
        <Button onClick={onClose} disabled={disable.isPending}>取消</Button>
        <Button
          variant="contained"
          color="error"
          disabled={!impact || impactQuery.isPending || disable.isPending}
          onClick={() => disable.mutate()}
        >
          {disable.isPending ? '正在停用…' : '确认停用模型'}
        </Button>
      </DialogActions>
    </Dialog>
  );
}
