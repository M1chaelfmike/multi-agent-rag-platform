import { useRef, useState } from 'react';
import { useMutation, useQueryClient } from '@tanstack/react-query';
import {
  Accordion, AccordionDetails, AccordionSummary, Alert, Box, Button, Chip, Divider, MenuItem, Stack, TextField, Typography,
} from '@mui/material';
import { modelsApi } from '../../api/models';
import type { ModelFeature, ModelVerification, ProviderInfo, RegisteredModel, RegistryCapability } from '../../api/types';
import { ActionIconButton, ConfirmDialog, ErrorState, PageHeader, Panel, QueryStatus } from '../../components/ui';
import { scope, useAdminSession, useModels, useProviders } from '../../hooks/useQueries';
import { ModelAdminBar } from './ModelAdminBar';
import { AddCapabilityDialog, AddModelDialog, DisableModelDialog, EditModelDialog, type CapabilityOption } from './ModelDialogs';
import { CanonicalAuditPicker } from './CanonicalAudit';
import { ModelObservations } from './ModelObservations';
import { createRequestId } from './ModelVerifyButton';
import { VerificationChip } from './VerificationChip';

export const capabilityLabels: Record<RegistryCapability, string> = {
  chat: 'Chat', vlm_caption: 'VLM Caption', embedding: 'Embedding', reranker: 'Reranker',
};
export const featureLabels: Record<ModelFeature, string> = {
  tool_calling: 'Tool Calling', json_object: 'JSON Object', json_schema: 'JSON Schema',
  reasoning: 'Thinking', streaming: 'Streaming',
};
const capabilities = Object.keys(capabilityLabels) as RegistryCapability[];
const features = Object.keys(featureLabels) as ModelFeature[];
const capLabel = (item: RegisteredModel) => capabilityLabels[item.purpose as RegistryCapability] ?? item.purpose;
const modelId = (item: RegisteredModel) => item.identity_id ?? item.id ?? [item.provider, item.purpose, item.model].join(':');
const registryActionSx = {
  width: 32, height: 32, borderRadius: 1.5,
  '&:hover': { bgcolor: 'action.hover' },
  '&.Mui-focusVisible': { bgcolor: 'action.focus', outline: '2px solid', outlineColor: 'primary.main', outlineOffset: 1 },
};
type LifecycleChange = { enabled: boolean; visible?: never } | { visible: boolean; enabled?: never };

type VerificationTarget = {
  key: string; label: string; row: RegisteredModel; feature?: ModelFeature; verification: ModelVerification;
};

function availableOptions(rows: RegisteredModel[], provider: ProviderInfo): CapabilityOption[] {
  const [primary] = rows;
  const additional = primary.purpose === 'chat' ? 'vlm_caption' : primary.purpose === 'vlm_caption' ? 'chat' : null;
  const options: CapabilityOption[] = [];
  const modalities = primary.model_metadata?.input_modalities;
  const visionAllowed = (provider.id !== 'deepseek' || primary.model !== 'deepseek-v4-pro')
    && (!modalities || modalities.includes('image'));
  if (additional && rows.length === 1 && primary.identity_id && primary.visible !== false && provider.enabled
    && provider.capabilities.includes(additional)
    && (additional !== 'vlm_caption' || visionAllowed)) {
    options.push({ value: additional, label: capabilityLabels[additional], row: primary, capability: additional });
  }
  for (const row of rows) {
    if (!row.id || !row.row_version) continue;
    for (const feature of row.addable_features ?? []) {
      const shared = rows.some((other) => other !== row && other.addable_features?.includes(feature));
      options.push({ value: `${row.id}:${feature}`, label: shared ? `${featureLabels[feature]}（${capLabel(row)}）` : featureLabels[feature],
        row, feature });
    }
  }
  return options;
}

function RegistryModelRow({ rows, provider, canManage, patchPending, pendingChange, onPatch, onDisable, onEdit, onAdd }: {
  rows: RegisteredModel[]; provider: ProviderInfo;
  canManage: boolean; patchPending: boolean; pendingChange?: LifecycleChange;
  onPatch: (row: RegisteredModel, change: LifecycleChange) => void;
  onDisable: (row: RegisteredModel) => void; onEdit: () => void; onAdd: (options: CapabilityOption[]) => void;
}) {
  const client = useQueryClient();
  const [selected, setSelected] = useState<VerificationTarget>();
  const requestInProgress = useRef(false);
  const verify = useMutation({
    mutationFn: (target: VerificationTarget) => modelsApi.verify(target.row.id!, createRequestId(), target.feature),
    retry: false,
    onSettled: async (_result, _error, target) => {
      await Promise.all([client.invalidateQueries({ queryKey: scope.models }),
        client.invalidateQueries({ queryKey: scope.modelEvents(target.row.id!) })]);
      requestInProgress.current = false;
    },
  });
  const [primary] = rows;
  const enabled = rows.some((row) => row.global_enabled ?? row.configured_enabled ?? row.enabled);
  const hidden = primary.visible === false;
  const verified = rows.find((row) => row.status === 'verified');
  const options = availableOptions(rows, provider);
  const baseTargets = rows.map((row) => ({ key: row.purpose, label: capLabel(row), row, verification: row.verification ?? {
    status: row.status === 'verified' ? row.status : row.verification_status ?? row.status,
    checked_at: row.verified_at, error: row.verification_error,
  } }));
  const featureTargets = rows.flatMap((row) => features.flatMap((feature) => {
    const state = row.model_metadata?.features?.[feature];
    const verification = row.feature_verification?.[feature] ?? (state && ['declared', 'verified', 'failed'].includes(state)
      ? { status: state, can_verify: false } : undefined);
    return verification ? [{ key: `${row.purpose}:${feature}`, label: featureLabels[feature], row, verification, feature }] : [];
  }));
  const providerError = rows.find((row) => row.provider_error && row.provider_error !== 'PROVIDER_DISABLED'
    && !provider.errors?.includes(row.provider_error))?.provider_error;
  const transientError = verify.data?.attempt.status !== 'failed' ? verify.data?.attempt.error : undefined;
  const lifecycleHint = !provider.enabled ? 'Provider 已停用，业务调用不可用' : !enabled ? '模型已停用，业务调用不可用' : '';
  const powerLabel = enabled ? '已启用，停用模型' : '已停用，启用模型';
  const powerTooltip = !canManage ? `${powerLabel}。需先解锁管理会话`
    : !provider.enabled ? `${powerLabel}。Provider 已停用，业务调用不可用`
      : !enabled && !verified ? '已停用。验证通过后可启用模型' : powerLabel;
  const visibilityLabel = hidden ? '已隐藏，恢复显示' : '正常显示，隐藏模型';

  return <Stack data-testid={`registry-${primary.provider}-${primary.model}`} sx={{ py: 1, minWidth: 0 }}>
    <Stack direction={{ xs: 'column', sm: 'row' }} alignItems={{ xs: 'stretch', sm: 'center' }} gap={{ xs: 0.5, sm: 2 }}>
      <Stack gap={0.5} sx={{ flex: 1, minWidth: 0 }}>
        <Stack direction="row" gap={0.75} alignItems="center" flexWrap="wrap" minWidth={0}>
          <Typography component="h4" fontWeight={650} className="wrap" sx={{ minWidth: 0 }}>
            {primary.display_name || primary.model}
          </Typography>
          {rows.some((row) => row.is_default) && <Chip size="small" label="默认" />}
        </Stack>
        <Stack role="group" aria-label="模型能力" direction="row" gap={0.65} flexWrap="wrap" minWidth={0}>
          {[...baseTargets, ...featureTargets].map((target: VerificationTarget) => {
            const { row, feature, verification } = target;
            const busy = (verify.isPending && verify.variables?.key === target.key) || (feature
              ? row.verifying_feature === feature : row.verification_status === 'verifying');
            const restriction = feature && (feature === 'json_schema' || verification.can_verify === false) ? '暂不支持独立验证'
              : !provider.enabled ? 'Provider 已停用，业务调用不可用'
                : row.provider_error ? `Provider 不可用：${row.provider_error}`
                  : !canManage ? '需先解锁管理会话'
                    : !row.id ? '缺少能力目录记录'
                      : verify.isPending || row.verifying_feature || row.verification_status === 'verifying'
                        ? '请等当前验证完成' : undefined;
            const context = feature && featureTargets.some((other) => other !== target && other.feature === feature) ? capLabel(row) : undefined;
            return <VerificationChip key={target.key} label={target.label} verification={verification} context={context}
              busy={busy} restriction={restriction} availability={lifecycleHint}
              onVerify={() => setSelected(target)} />;
          })}
        </Stack>
      </Stack>
      <Stack role="group" aria-label="模型操作" direction="row" gap={0.25} alignItems="center" justifyContent="flex-end" flexShrink={0}>
        <ActionIconButton icon="addCircleOutline" label="添加能力" sx={registryActionSx}
          tooltip={!canManage ? '添加能力需先解锁管理会话' : options.length ? '添加能力' : '暂无可添加的能力'}
          disabled={!canManage || !options.length} onClick={() => onAdd(options)} />
        <ActionIconButton icon="edit" label="编辑模型" sx={registryActionSx} disabled={!canManage} onClick={onEdit} />
        <ActionIconButton icon="powerSettingsNew" label={powerLabel} tooltip={powerTooltip}
          sx={enabled ? { ...registryActionSx, '&.Mui-disabled': { color: 'success.main', opacity: 0.6 } } : registryActionSx}
          color={enabled ? 'success' : 'default'} loading={pendingChange?.enabled !== undefined}
          disabled={!canManage || !primary.id || patchPending || (!enabled && (!verified || !provider.enabled))}
          onClick={() => enabled ? onDisable(primary) : onPatch(verified!, { enabled: true })} />
        <ActionIconButton icon={hidden ? 'visibilityOff' : 'visibility'} label={visibilityLabel} sx={registryActionSx}
          tooltip={!canManage ? `${visibilityLabel}。需先解锁管理会话` : visibilityLabel}
          loading={pendingChange?.visible !== undefined} disabled={!canManage || !primary.id || patchPending}
          onClick={() => onPatch(primary, { visible: hidden })} />
      </Stack>
    </Stack>
    {(providerError || verify.isError || transientError) && <Stack sx={{ pt: 0.5 }}>
      {providerError && <Alert severity="warning">{providerError}</Alert>}
      {verify.isError && <ErrorState error={verify.error} />}
      {transientError && <Alert severity="warning">{verify.variables?.label} · {transientError}</Alert>}
    </Stack>}
    {selected && <ConfirmDialog title={`验证 ${selected.label}`} confirm="确认验证"
      detail={<Typography variant="body2">
        {selected.feature === 'tool_calling'
          ? '将向 Provider 发送最多 2 次模型请求（第 1 轮自动工具调用 + 第 2 轮工具结果回传，零自动重试），云端可能产生费用。'
          : '将向 Provider 发送 1 次模型请求（零自动重试），云端可能产生费用。'}
      </Typography>}
      onClose={() => setSelected(undefined)} onConfirm={() => {
        if (requestInProgress.current) return;
        requestInProgress.current = true;
        verify.mutate(selected);
        setSelected(undefined);
      }} />}
  </Stack>;
}

// Transitional V4 view retained only for legacy interaction regressions until S5.3.
export function LegacyModels() {
  const client = useQueryClient();
  const admin = useAdminSession();
  const canManage = Boolean(admin.data?.authenticated);
  const providers = useProviders();
  const [provider, setProvider] = useState('');
  const [capability, setCapability] = useState('');
  const [status, setStatus] = useState('');
  const [search, setSearch] = useState('');
  const [closedProviders, setClosedProviders] = useState(new Set<string>());
  const [adding, setAdding] = useState<{ provider: string }>();
  const [addingCapability, setAddingCapability] = useState<CapabilityOption[]>();
  const [editing, setEditing] = useState<{ id: string; provider: ProviderInfo }>();
  const [disabling, setDisabling] = useState<RegisteredModel>();
  const models = useModels(canManage && status === 'hidden');
  const patch = useMutation({
    mutationFn: ({ item, change }: { item: RegisteredModel; change: LifecycleChange }) =>
      modelsApi.patch(item.id!, { row_version: item.row_version!, ...change }),
    onSuccess: () => client.invalidateQueries({ queryKey: scope.models }),
  });
  const grouped = new Map<string, RegisteredModel[]>();
  for (const item of models.data?.models ?? []) {
    if (item.purpose === 'answer_llm') continue;
    const identity = modelId(item);
    const siblings = grouped.get(identity) ?? [];
    siblings.push(item);
    grouped.set(identity, siblings);
  }
  const matches = [...grouped].filter(([, siblings]) => {
    const primary = siblings[0];
    const enabled = siblings.some((item) => item.global_enabled ?? item.configured_enabled ?? item.enabled);
    return (!provider || provider === primary.provider) && (!capability || siblings.some((item) => item.purpose === capability))
      && (!status || (status === 'hidden' ? primary.visible === false :
        status === 'enabled' ? enabled : status === 'disabled' ? !enabled :
          siblings.some((item) => item.verification_status === 'pending')))
      && (!search || `${primary.display_name ?? ''} ${primary.model}`.toLowerCase().includes(search.trim().toLowerCase()));
  });
  return <Stack gap={2}>
    <PageHeader title="模型中心" actions={<ModelAdminBar session={admin.data} />} />
    <Panel title="Model Registry" tools={<Stack direction="row" gap={{ xs: 0, sm: 1 }} flexWrap="wrap" justifyContent="flex-end">
      <Button size="small" disabled={!canManage || !providers.data?.providers.some((item) => item.enabled)}
        onClick={() => setAdding({ provider: provider || providers.data!.providers.find((item) => item.enabled)!.id })}>添加模型</Button>
      <Button size="small" onClick={() => setClosedProviders(new Set())}>全部展开</Button>
      <Button size="small" onClick={() => setClosedProviders(new Set(providers.data?.providers.map(({ id }) => id)))}>全部折叠</Button>
    </Stack>}>
      <Stack className="panel-body" direction="row" gap={1.25} flexWrap="wrap">
        <TextField size="small" label="搜索模型" value={search} onChange={(event) => setSearch(event.target.value)} />
        <TextField select size="small" label="Provider" value={provider} sx={{ minWidth: 155 }} onChange={(event) => setProvider(event.target.value)}>
          <MenuItem value="">全部</MenuItem>{providers.data?.providers.map((item) => <MenuItem key={item.id} value={item.id}>{item.display_name}</MenuItem>)}
        </TextField>
        <TextField select size="small" label="能力分类" value={capability} sx={{ minWidth: 150 }} onChange={(event) => setCapability(event.target.value)}>
          <MenuItem value="">全部能力</MenuItem>{capabilities.map((item) => <MenuItem key={item} value={item}>{capabilityLabels[item]}</MenuItem>)}
        </TextField>
        <TextField select size="small" label="状态" value={status} sx={{ minWidth: 130 }} onChange={(event) => setStatus(event.target.value)}>
          <MenuItem value="">全部状态</MenuItem><MenuItem value="enabled">已启用</MenuItem><MenuItem value="disabled">已停用</MenuItem>
          <MenuItem value="pending">待验证</MenuItem>{canManage && <MenuItem value="hidden">已隐藏</MenuItem>}
        </TextField>
      </Stack>
      <QueryStatus query={models} /><QueryStatus query={providers} />
    </Panel>
    {patch.isError && <ErrorState error={patch.error} />}
    {providers.data?.providers.filter((item) => !provider || provider === item.id).map((item) => {
      const items = matches.filter(([, rows]) => rows[0].provider === item.id);
      const errors = item.errors?.filter((error) => error !== 'PROVIDER_DISABLED');
      const headingId = `registry-provider-${item.id}`;
      const detailsId = `${headingId}-models`;
      return <Accordion key={item.id} disableGutters slots={{ heading: 'div' }} expanded={!closedProviders.has(item.id)} onChange={(_, open) => {
        setClosedProviders((previous) => {
          const next = new Set(previous);
          if (open) next.delete(item.id); else next.add(item.id);
          return next;
        });
      }}>
        <Stack id={headingId} aria-controls={detailsId} direction="row" alignItems="center" sx={{ pr: 2 }}>
          <Box component="h3" sx={{ m: 0, flex: 1, minWidth: 0 }}>
            <AccordionSummary aria-controls={detailsId} expandIcon={<span aria-hidden>▾</span>} sx={{ pr: 1 }}>
              <Stack component="span" direction="row" alignItems="center" gap={0.75} flexWrap="wrap" minWidth={0}>
                <Typography component="span" fontWeight={700} className="wrap" sx={{ minWidth: 0 }}>
                  {item.display_name} ({item.id})
                </Typography>
                <Chip component="span" size="small" label={items.length} />
                {!item.enabled && <Chip component="span" size="small" color="warning" label="Provider 已停用" />}
              </Stack>
            </AccordionSummary>
          </Box>
          <ActionIconButton icon="addCircleOutline" label="在此 Provider 添加模型" sx={registryActionSx}
            disabled={!canManage || !item.enabled} onClick={() => setAdding({ provider: item.id })} />
        </Stack>
        <AccordionDetails sx={{ pt: 0, pb: 0.5 }}>
          <Stack divider={<Divider />}>
            {item.available === false && errors?.length ? <Alert severity="warning">{errors.join('、')}</Alert> : null}
            {items.map(([id, rows]) => <RegistryModelRow key={id} rows={rows} provider={item}
              canManage={canManage} patchPending={patch.isPending}
              pendingChange={patch.isPending && modelId(patch.variables.item) === id ? patch.variables.change : undefined}
              onEdit={() => setEditing({ id, provider: item })}
              onAdd={setAddingCapability}
              onDisable={setDisabling}
              onPatch={(row, change) => patch.mutate({ item: row, change })} />)}
            {items.length === 0 && <Typography variant="body2" color="text.secondary" sx={{ py: 1 }}>没有符合条件的模型。</Typography>}
          </Stack>
        </AccordionDetails>
      </Accordion>;
    })}
    {adding && providers.data && <AddModelDialog providers={providers.data.providers}
      initialProviderId={adding.provider} onClose={() => setAdding(undefined)} />}
    {addingCapability && <AddCapabilityDialog options={addingCapability} onClose={() => setAddingCapability(undefined)} />}
    {editing && grouped.get(editing.id) && <EditModelDialog models={grouped.get(editing.id)!}
      providerName={editing.provider.display_name} onClose={() => setEditing(undefined)} />}
    {disabling && <DisableModelDialog model={disabling} onClose={() => setDisabling(undefined)} />}
  </Stack>;
}

export { DefaultModels } from './DefaultModels';

export function ObservationsPage() {
  const admin = useAdminSession();
  return <Stack gap={2}>
    <PageHeader title="调用统计" actions={<ModelAdminBar session={admin.isError ? undefined : admin.data} />} />
    <QueryStatus query={admin} />
    {!admin.isError && admin.data?.authenticated && <>
      <ModelObservations key={admin.data.actor} actor={admin.data.actor} />
      <Panel title="模型配置操作审计"><Box className="panel-body"><CanonicalAuditPicker /></Box></Panel>
    </>}
  </Stack>;
}
