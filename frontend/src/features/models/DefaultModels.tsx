import { useMemo, useState, type ReactNode } from 'react';
import { useMutation, useQueryClient } from '@tanstack/react-query';
import {
  Alert, Box, Button, Dialog, DialogActions, DialogContent, DialogTitle, Divider,
  ListSubheader, MenuItem, Stack, TextField, Tooltip, Typography,
} from '@mui/material';
import { modelsApi } from '../../api/models';
import type {
  GlobalDefaultStatus,
  GlobalKnowledgeBaseDefaultSlot,
  GlobalSingleDefaultSlot,
  ProviderInfo,
  RegisteredModel,
} from '../../api/types';
import { ActionIconButton, ErrorState, Icon, PageHeader, Panel, QueryStatus, type IconName } from '../../components/ui';
import { scope, useAdminSession, useGlobalDefaults, useModels, useProviders } from '../../hooks/useQueries';
import { ModelAdminBar } from './ModelAdminBar';

const actionIconSx = {
  width: 32,
  height: 32,
  borderRadius: 1.5,
  '&:hover': { bgcolor: 'action.hover' },
  '&.Mui-focusVisible': { bgcolor: 'action.focus', outline: '2px solid', outlineColor: 'primary.main', outlineOffset: 1 },
};

const RETRIEVAL_PROVIDER_IDS = new Set(['local', 'cloud']);

function modelDisplay(model?: RegisteredModel | null) {
  return model ? (model.display_name || model.model) : '未配置';
}

function isModelSelectable(item: RegisteredModel, providersById: Map<string, ProviderInfo>) {
  if (!item.id) return false;
  const provider = providersById.get(item.provider);
  if (provider && !provider.enabled) return false;
  return Boolean(item.selectable ?? (item.enabled && item.visible !== false && item.status === 'verified'));
}

function statusMeta(status: GlobalDefaultStatus, code: string | null): {
  icon: IconName;
  color: string;
  label: string;
} {
  if (status === 'available') {
    return { icon: 'checkCircle', color: 'success.main', label: '可用' };
  }
  if (status === 'warning') {
    return {
      icon: code === 'UNCONFIGURED' ? 'helpCircle' : 'warning',
      color: 'warning.main',
      label: code === 'UNCONFIGURED' ? '未配置' : '需处理',
    };
  }
  return { icon: 'errorCircle', color: 'error.main', label: '不可用' };
}

function DefaultStatusIcon({
  title,
  status,
  code,
  reason,
  consumerNote,
}: {
  title: string;
  status: GlobalDefaultStatus;
  code: string | null;
  reason: string;
  consumerNote?: string;
}) {
  const meta = statusMeta(status, code);
  const tooltipContent = (
    <Stack gap={0.35} sx={{ maxWidth: 300 }}>
      <Typography variant="caption" fontWeight={700} color="inherit">
        {title} · {meta.label}
      </Typography>
      <Typography variant="caption" color="inherit">
        {reason}
      </Typography>
      {code && code !== 'UNCONFIGURED' && (
        <Typography variant="caption" color="inherit" sx={{ opacity: 0.85 }}>
          状态码：{code}
        </Typography>
      )}
      {consumerNote && (
        <Typography variant="caption" color="inherit" sx={{ opacity: 0.85 }}>
          用途：{consumerNote}
        </Typography>
      )}
    </Stack>
  );

  return (
    <Tooltip title={tooltipContent} arrow enterTouchDelay={0}>
      <Box
        component="span"
        tabIndex={0}
        role="img"
        aria-label={`${title}状态：${meta.label}。${reason}`}
        data-testid={`default-status-${status}`}
        sx={{
          display: 'inline-flex',
          alignItems: 'center',
          color: meta.color,
          cursor: 'help',
          borderRadius: '50%',
          '&:focus-visible': { outline: '2px solid', outlineColor: 'primary.main', outlineOffset: 2 },
        }}
      >
        <Icon name={meta.icon} size={17} />
      </Box>
    </Tooltip>
  );
}

function groupByProvider(
  items: RegisteredModel[],
  providers: ProviderInfo[],
): Array<{ provider: ProviderInfo; models: RegisteredModel[] }> {
  const groups: Array<{ provider: ProviderInfo; models: RegisteredModel[] }> = [];
  for (const provider of providers) {
    const matched = items.filter((item) => item.provider === provider.id);
    if (matched.length > 0) {
      groups.push({ provider, models: matched });
    }
  }
  return groups;
}

function renderGroupedMenuItems(
  groups: Array<{ provider: ProviderInfo; models: RegisteredModel[] }>,
  extraLabel?: (item: RegisteredModel) => string,
): ReactNode[] {
  const nodes: ReactNode[] = [];
  for (const group of groups) {
    nodes.push(
      <ListSubheader key={`group-${group.provider.id}`} disableSticky sx={{ lineHeight: '30px', fontSize: 12, fontWeight: 700 }}>
        {group.provider.display_name}
      </ListSubheader>,
    );
    for (const item of group.models) {
      nodes.push(
        <MenuItem key={item.id} value={item.id!}>
          {modelDisplay(item)}{extraLabel ? extraLabel(item) : ''}
        </MenuItem>,
      );
    }
  }
  return nodes;
}

function EditSingleDefaultDialog({
  slot,
  title,
  description,
  rowVersion,
  models,
  providers,
  onClose,
}: {
  slot: GlobalSingleDefaultSlot;
  title: string;
  description: string;
  rowVersion: number;
  models: RegisteredModel[];
  providers: ProviderInfo[];
  onClose: () => void;
}) {
  const client = useQueryClient();
  const capability = slot.slot;
  const initialId = slot.model?.id ?? '';
  const [selectedId, setSelectedId] = useState<string>(initialId);

  const providersById = useMemo(() => new Map(providers.map((p) => [p.id, p])), [providers]);
  const eligible = useMemo(
    () => models.filter((item) => item.purpose === capability && isModelSelectable(item, providersById)),
    [models, capability, providersById],
  );
  const grouped = useMemo(() => groupByProvider(eligible, providers), [eligible, providers]);
  const currentInEligible = Boolean(initialId && eligible.some((item) => item.id === initialId));
  const unchanged = selectedId === initialId;
  const selectedUnavailable = Boolean(selectedId && !eligible.some((item) => item.id === selectedId));

  const save = useMutation({
    mutationFn: () => {
      const body = { row_version: rowVersion, model_id: selectedId || null };
      return capability === 'chat'
        ? modelsApi.setChatDefault(body)
        : modelsApi.setVlmCaptionDefault(body);
    },
    onSuccess: (updated) => {
      client.setQueryData(scope.globalDefaults, updated);
      void client.invalidateQueries({ queryKey: scope.globalDefaults });
      void client.invalidateQueries({ queryKey: scope.models });
      onClose();
    },
  });

  return (
    <Dialog open onClose={save.isPending ? undefined : onClose} fullWidth maxWidth="xs">
      <DialogTitle>{title}</DialogTitle>
      <DialogContent>
        <Stack gap={2} sx={{ pt: 1 }}>
          <Typography variant="body2" color="text.secondary">
            {description}
          </Typography>
          <TextField
            select
            size="small"
            fullWidth
            label={capability === 'chat' ? 'Chat 模型' : 'VLM Caption 模型'}
            value={selectedId}
            disabled={save.isPending}
            onChange={(event) => setSelectedId(event.target.value)}
            helperText={
              eligible.length === 0
                ? '暂无已验证且启用的候选模型，请先在模型中心完成验证并启用。'
                : '候选列表按 Provider 分组，可跨 Provider 独立选择。'
            }
          >
            <MenuItem value="">未设置（清除默认）</MenuItem>
            {slot.model?.id && !currentInEligible && (
              <MenuItem value={slot.model.id} disabled>
                {modelDisplay(slot.model)}（当前不可用 · {slot.provider_display_name ?? slot.provider_id}）
              </MenuItem>
            )}
            {renderGroupedMenuItems(grouped)}
          </TextField>
          {save.isError && <ErrorState error={save.error} />}
        </Stack>
      </DialogContent>
      <DialogActions sx={{ px: 3, pb: 2 }}>
        <Button onClick={onClose} disabled={save.isPending}>取消</Button>
        <Button
          variant="contained"
          disabled={save.isPending || unchanged || selectedUnavailable}
          onClick={() => save.mutate()}
        >
          {save.isPending ? '保存中…' : '保存'}
        </Button>
      </DialogActions>
    </Dialog>
  );
}

function EditKbDefaultDialog({
  slot,
  rowVersion,
  models,
  providers,
  onClose,
}: {
  slot: GlobalKnowledgeBaseDefaultSlot;
  rowVersion: number;
  models: RegisteredModel[];
  providers: ProviderInfo[];
  onClose: () => void;
}) {
  const client = useQueryClient();
  const initialEmbedId = slot.embedding?.model.id ?? '';
  const initialRankerId = slot.reranker?.model.id ?? '';
  const [embeddingId, setEmbeddingId] = useState<string>(initialEmbedId);
  const [rerankerId, setRerankerId] = useState<string>(initialRankerId);

  const retrievalProviders = useMemo(
    () => providers.filter((p) => RETRIEVAL_PROVIDER_IDS.has(p.id)),
    [providers],
  );
  const providersById = useMemo(() => new Map(providers.map((p) => [p.id, p])), [providers]);

  const eligibleEmbeddings = useMemo(
    () =>
      models.filter(
        (item) =>
          item.purpose === 'embedding' &&
          RETRIEVAL_PROVIDER_IDS.has(item.provider) &&
          isModelSelectable(item, providersById),
      ),
    [models, providersById],
  );
  const eligibleRerankers = useMemo(
    () =>
      models.filter(
        (item) =>
          item.purpose === 'reranker' &&
          RETRIEVAL_PROVIDER_IDS.has(item.provider) &&
          isModelSelectable(item, providersById),
      ),
    [models, providersById],
  );

  const selectedEmbedding = useMemo(
    () =>
      eligibleEmbeddings.find((item) => item.id === embeddingId) ??
      (slot.embedding?.model.id === embeddingId ? slot.embedding.model : undefined),
    [eligibleEmbeddings, embeddingId, slot.embedding],
  );
  const activeProviderId = selectedEmbedding?.provider ?? null;
  const activeProviderName = activeProviderId
    ? providersById.get(activeProviderId)?.display_name ?? activeProviderId
    : null;

  const compatibleRerankers = useMemo(
    () => (activeProviderId ? eligibleRerankers.filter((item) => item.provider === activeProviderId) : []),
    [eligibleRerankers, activeProviderId],
  );

  const groupedEmbeddings = useMemo(
    () => groupByProvider(eligibleEmbeddings, retrievalProviders),
    [eligibleEmbeddings, retrievalProviders],
  );

  const handleEmbeddingChange = (nextEmbedId: string) => {
    setEmbeddingId(nextEmbedId);
    if (!nextEmbedId) {
      setRerankerId('');
      return;
    }
    const nextEmbed = eligibleEmbeddings.find((item) => item.id === nextEmbedId);
    if (!nextEmbed) {
      setRerankerId('');
      return;
    }
    const nextCompatible = eligibleRerankers.filter((item) => item.provider === nextEmbed.provider);
    if (!nextCompatible.some((item) => item.id === rerankerId)) {
      setRerankerId(nextCompatible.length === 1 ? nextCompatible[0].id! : '');
    }
  };

  const currentEmbedInEligible = Boolean(initialEmbedId && eligibleEmbeddings.some((item) => item.id === initialEmbedId));
  const currentRankerInCompatible = Boolean(
    initialRankerId && compatibleRerankers.some((item) => item.id === initialRankerId),
  );
  const clearingBoth = !embeddingId && !rerankerId;
  const validPair = Boolean(
    embeddingId &&
      rerankerId &&
      eligibleEmbeddings.some((item) => item.id === embeddingId) &&
      compatibleRerankers.some((item) => item.id === rerankerId),
  );
  const unchanged = embeddingId === initialEmbedId && rerankerId === initialRankerId;
  const canSave = (clearingBoth || validPair) && !unchanged;

  const save = useMutation({
    mutationFn: () =>
      modelsApi.setKnowledgeBaseDefault({
        row_version: rowVersion,
        embedding_model_id: embeddingId || null,
        reranker_model_id: rerankerId || null,
      }),
    onSuccess: (updated) => {
      client.setQueryData(scope.globalDefaults, updated);
      void client.invalidateQueries({ queryKey: scope.globalDefaults });
      void client.invalidateQueries({ queryKey: scope.retrievalDefaults });
      void client.invalidateQueries({ queryKey: scope.models });
      onClose();
    },
  });

  return (
    <Dialog open onClose={save.isPending ? undefined : onClose} fullWidth maxWidth="xs">
      <DialogTitle>编辑知识库默认模型</DialogTitle>
      <DialogContent>
        <Stack gap={2} sx={{ pt: 1 }}>
          <Typography variant="body2" color="text.secondary">
            仅作为新建知识库的初始预设；Embedding 与 Reranker 必须属于同一 Provider，修改不会影响已有知识库。
          </Typography>
          <TextField
            select
            size="small"
            fullWidth
            label="Embedding 模型"
            value={embeddingId}
            disabled={save.isPending}
            onChange={(event) => handleEmbeddingChange(event.target.value)}
            helperText={
              eligibleEmbeddings.length === 0
                ? '暂无已验证且启用的 Embedding 候选模型。'
                : activeProviderName
                  ? `当前锁定 Provider：${activeProviderName}`
                  : '按 Provider 分组选择，选定后将自动限定同 Provider 的 Reranker。'
            }
          >
            <MenuItem value="">未设置（清除组合）</MenuItem>
            {slot.embedding?.model.id && !currentEmbedInEligible && (
              <MenuItem value={slot.embedding.model.id} disabled>
                {modelDisplay(slot.embedding.model)}（当前不可用 · {slot.provider_display_name ?? slot.provider_id}）
              </MenuItem>
            )}
            {renderGroupedMenuItems(groupedEmbeddings, (item) => (item.dimension ? ` (${item.dimension}d)` : ''))}
          </TextField>
          <TextField
            select
            size="small"
            fullWidth
            label="Reranker 模型"
            value={rerankerId}
            disabled={save.isPending || !activeProviderId}
            onChange={(event) => setRerankerId(event.target.value)}
            helperText={
              !activeProviderId
                ? '请先选择 Embedding 模型。'
                : compatibleRerankers.length === 0
                  ? `${activeProviderName} 下暂无已验证且启用的 Reranker 模型。`
                  : `仅展示 ${activeProviderName} 下的可用 Reranker 模型。`
            }
          >
            <MenuItem value="">{activeProviderId ? '请选择同 Provider Reranker' : '请先选择 Embedding'}</MenuItem>
            {slot.reranker?.model.id &&
              slot.reranker.model.provider === activeProviderId &&
              !currentRankerInCompatible && (
                <MenuItem value={slot.reranker.model.id} disabled>
                  {modelDisplay(slot.reranker.model)}（当前不可用）
                </MenuItem>
              )}
            {compatibleRerankers.map((item) => (
              <MenuItem key={item.id} value={item.id!}>
                {modelDisplay(item)}
              </MenuItem>
            ))}
          </TextField>
          {Boolean(embeddingId) && !rerankerId && (
            <Alert severity="warning">
              必须同时选择同 Provider 的 Embedding 与 Reranker 后才能保存，不支持不完整组合。
            </Alert>
          )}
          {save.isError && <ErrorState error={save.error} />}
        </Stack>
      </DialogContent>
      <DialogActions sx={{ px: 3, pb: 2 }}>
        <Button onClick={onClose} disabled={save.isPending}>取消</Button>
        <Button
          variant="contained"
          disabled={save.isPending || !canSave}
          onClick={() => save.mutate()}
        >
          {save.isPending ? '保存中…' : '保存'}
        </Button>
      </DialogActions>
    </Dialog>
  );
}

function DefaultItemRow({
  testId,
  title,
  subtitle,
  statusIcon,
  middle,
  editLabel,
  editTooltip,
  canManage,
  onEdit,
}: {
  testId: string;
  title: string;
  subtitle: string;
  statusIcon: ReactNode;
  middle: ReactNode;
  editLabel: string;
  editTooltip: string;
  canManage: boolean;
  onEdit: () => void;
}) {
  return (
    <Stack
      data-testid={testId}
      direction="row"
      alignItems="center"
      gap={{ xs: 1.25, sm: 2.5 }}
      sx={{ py: 1.5, minWidth: 0 }}
    >
      <Stack
        direction={{ xs: 'column', sm: 'row' }}
        alignItems={{ xs: 'stretch', sm: 'center' }}
        gap={{ xs: 0.75, sm: 2.5 }}
        sx={{ flex: 1, minWidth: 0 }}
      >
        <Stack gap={0.25} sx={{ width: { sm: 200 }, flexShrink: 0, minWidth: 0 }}>
          <Stack direction="row" alignItems="center" gap={0.75} minWidth={0}>
            <Typography component="h3" fontWeight={650} className="wrap" sx={{ minWidth: 0 }}>
              {title}
            </Typography>
            {statusIcon}
          </Stack>
          <Typography variant="caption" color="text.secondary" className="wrap">
            {subtitle}
          </Typography>
        </Stack>
        <Stack gap={0.25} sx={{ flex: 1, minWidth: 0 }}>
          {middle}
        </Stack>
      </Stack>
      <Box sx={{ display: 'flex', alignItems: 'center', flexShrink: 0 }}>
        <ActionIconButton
          icon="edit"
          label={editLabel}
          tooltip={canManage ? editTooltip : `${editTooltip}（需先解锁管理会话）`}
          disabled={!canManage}
          sx={actionIconSx}
          onClick={onEdit}
        />
      </Box>
    </Stack>
  );
}

export function DefaultModels() {
  const admin = useAdminSession();
  const canManage = Boolean(admin.data?.authenticated);
  const defaults = useGlobalDefaults();
  const models = useModels();
  const providers = useProviders();
  const [editing, setEditing] = useState<'chat' | 'vlm_caption' | 'knowledge_base'>();

  const data = defaults.data;
  const allModels = models.data?.models ?? [];
  const allProviders = providers.data?.providers ?? [];

  return (
    <Stack gap={2}>
      <PageHeader title="默认模型" actions={<ModelAdminBar session={admin.data} />} />
      <QueryStatus query={defaults} />
      <QueryStatus query={models} />
      <QueryStatus query={providers} />
      {data && (
        <Panel title="系统默认模型">
          <Stack divider={<Divider />} sx={{ px: 2, py: 0.5 }}>
            <DefaultItemRow
              testId="default-row-chat"
              title="Chat"
              subtitle="默认文本对话"
              statusIcon={
                <DefaultStatusIcon
                  title="默认 Chat"
                  status={data.chat.status}
                  code={data.chat.code}
                  reason={data.chat.reason}
                  consumerNote={data.chat.consumer_note}
                />
              }
              middle={
                <>
                  <Typography
                    variant="body2"
                    fontWeight={data.chat.configured ? 600 : 400}
                    color={data.chat.configured ? 'text.primary' : 'text.secondary'}
                    className="wrap"
                  >
                    {modelDisplay(data.chat.model)}
                  </Typography>
                  <Typography variant="caption" color="text.secondary" className="wrap">
                    {data.chat.provider_display_name ?? '—'}
                  </Typography>
                </>
              }
              editLabel="编辑默认 Chat 模型"
              editTooltip="编辑默认 Chat 模型"
              canManage={canManage}
              onEdit={() => setEditing('chat')}
            />
            <DefaultItemRow
              testId="default-row-vlm_caption"
              title="VLM Caption"
              subtitle="文档图片理解与描述"
              statusIcon={
                <DefaultStatusIcon
                  title="默认 VLM Caption"
                  status={data.vlm_caption.status}
                  code={data.vlm_caption.code}
                  reason={data.vlm_caption.reason}
                  consumerNote={data.vlm_caption.consumer_note}
                />
              }
              middle={
                <>
                  <Typography
                    variant="body2"
                    fontWeight={data.vlm_caption.configured ? 600 : 400}
                    color={data.vlm_caption.configured ? 'text.primary' : 'text.secondary'}
                    className="wrap"
                  >
                    {modelDisplay(data.vlm_caption.model)}
                  </Typography>
                  <Typography variant="caption" color="text.secondary" className="wrap">
                    {data.vlm_caption.provider_display_name ?? '—'}
                  </Typography>
                </>
              }
              editLabel="编辑默认 VLM Caption 模型"
              editTooltip="编辑默认 VLM Caption 模型"
              canManage={canManage}
              onEdit={() => setEditing('vlm_caption')}
            />
            <DefaultItemRow
              testId="default-row-knowledge_base"
              title="知识库默认模型"
              subtitle="新建知识库时使用"
              statusIcon={
                <DefaultStatusIcon
                  title="知识库默认模型"
                  status={data.knowledge_base.status}
                  code={data.knowledge_base.code}
                  reason={data.knowledge_base.reason}
                  consumerNote={data.knowledge_base.consumer_note}
                />
              }
              middle={
                data.knowledge_base.configured ? (
                  <>
                    <Typography variant="caption" color="text.secondary" className="wrap">
                      {data.knowledge_base.provider_display_name ?? data.knowledge_base.provider_id}
                    </Typography>
                    <Typography variant="body2" fontWeight={600} className="wrap">
                      Embedding：{modelDisplay(data.knowledge_base.embedding?.model)}
                    </Typography>
                    <Typography variant="body2" fontWeight={600} className="wrap">
                      Reranker：{modelDisplay(data.knowledge_base.reranker?.model)}
                    </Typography>
                  </>
                ) : (
                  <>
                    <Typography variant="body2" color="text.secondary" className="wrap">
                      未配置
                    </Typography>
                    <Typography variant="caption" color="text.secondary" className="wrap">
                      Embedding / Reranker 联合预设
                    </Typography>
                  </>
                )
              }
              editLabel="编辑知识库默认模型"
              editTooltip="编辑知识库默认模型"
              canManage={canManage}
              onEdit={() => setEditing('knowledge_base')}
            />
          </Stack>
        </Panel>
      )}
      {editing === 'chat' && data && (
        <EditSingleDefaultDialog
          slot={data.chat}
          title="编辑默认 Chat 模型"
          description="系统级默认文本对话预设，用于后续 Agent Runtime 或未显式指定模型的 Chat 调用。"
          rowVersion={data.row_version}
          models={allModels}
          providers={allProviders}
          onClose={() => setEditing(undefined)}
        />
      )}
      {editing === 'vlm_caption' && data && (
        <EditSingleDefaultDialog
          slot={data.vlm_caption}
          title="编辑默认 VLM Caption 模型"
          description="文档上传与图片理解默认模型，可独立于知识库检索 Provider 选择。"
          rowVersion={data.row_version}
          models={allModels}
          providers={allProviders}
          onClose={() => setEditing(undefined)}
        />
      )}
      {editing === 'knowledge_base' && data && (
        <EditKbDefaultDialog
          slot={data.knowledge_base}
          rowVersion={data.row_version}
          models={allModels}
          providers={allProviders}
          onClose={() => setEditing(undefined)}
        />
      )}
    </Stack>
  );
}
