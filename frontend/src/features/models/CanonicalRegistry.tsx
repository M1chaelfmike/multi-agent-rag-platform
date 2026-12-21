import { useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import { Alert, Box, Button, Chip, IconButton, Menu, MenuItem, Stack, SvgIcon, Switch, Table, TableBody, TableCell, TableContainer, TableHead, TablePagination, TableRow, TextField, Typography } from '@mui/material';
import type { CanonicalManagedModel } from '../../api/canonicalModelTypes';
import { ActionIconButton, Panel, QueryStatus } from '../../components/ui';
import { useAdminSession, useCanonicalModels, useProviders } from '../../hooks/useQueries';
import { CanonicalActionDialog, type RegistryAction } from './CanonicalModelActions';
import { supportedModelTypes, canManageModel } from './canonicalRegistryActions';
import { CanonicalLifecycleDialog } from './CanonicalLifecycle';
import { CanonicalDeleteDialog } from './CanonicalDeleteDialog';
import { lifecycleActions, type BusinessAction } from './canonicalBusinessActions';
import { capabilityNames, canonicalRowKey, declaredCapabilities, evidencePresentation, filterRegistry, groupRegistry, modelKind } from './canonicalRegistryView';
import { ModelDetails } from './ModelDetails';

function RegistryContent() {
  const registry = useCanonicalModels(true);
  const providers = useProviders();
  const [params] = useSearchParams();
  const [filters, setFilters] = useState({ provider: params.get('provider') ?? '', modelType: '', status: '', search: '', ability: '', visibility: '' });
  const [page, setPage] = useState(0);
  const [limit, setLimit] = useState(10);
  const [details, setDetails] = useState<{ key: string; tab: number }>();
  const [menu, setMenu] = useState<{ key: string; anchor: HTMLElement }>();
  const [action, setAction] = useState<RegistryAction | null>(null);
  const [deleting, setDeleting] = useState<CanonicalManagedModel | null>(null);
  const [business, setBusiness] = useState<{ model: CanonicalManagedModel; action: BusinessAction } | null>(null);
  const models = registry.data?.models ?? [];
  const items = providers.data?.providers ?? [];
  const groups = groupRegistry(models, items, '');
  const providerOf = (model: CanonicalManagedModel) => items.find(item => item.id === model.provider_id);
  const matches = filterRegistry(models, { ...filters, modelType: '' }).filter(model =>
    (!filters.modelType || modelKind(model) === filters.modelType)
    && (!filters.ability || declaredCapabilities(model).some(entry => entry.capability === filters.ability))
    && (!filters.visibility || model.visible === (filters.visibility === 'visible')));
  const current = Math.min(page, Math.max(0, Math.ceil(matches.length / limit) - 1));
  const selected = models.find(model => canonicalRowKey(model) === details?.key);
  const target = matches.find(model => canonicalRowKey(model) === menu?.key);
  const update = (field: keyof typeof filters, value: string) => {
    setFilters({ ...filters, [field]: value });
    setPage(0);
    setMenu(undefined);
  };
  const filter = (field: keyof typeof filters, label: string, options: Record<string, string>) =>
    <TextField select size="small" label={label} value={filters[field]} onChange={event => update(field, event.target.value)}>
      <MenuItem value="">全部</MenuItem>{Object.entries(options).map(([key, text]) => <MenuItem key={key} value={key}>{text}</MenuItem>)}
    </TextField>;
  return <>
    <Panel title="模型管理" tools={<Stack direction="row" gap={1}>
      <ActionIconButton icon="refresh" label="刷新模型目录" loading={registry.isFetching} onClick={() => void registry.refetch()} />
      <Button variant="contained" disabled={!registry.data || registry.isError || !items.some(item => supportedModelTypes(item).length)} onClick={() => setAction({ kind: 'create', providerId: filters.provider })}>＋ 注册模型</Button>
    </Stack>}>
      <Box className="panel-body" sx={{ display: 'grid', gap: 1.25, gridTemplateColumns: { xs: 'repeat(2,minmax(0,1fr))', md: 'repeat(3,minmax(0,1fr))', lg: '1.5fr 1.2fr 1.2fr repeat(3,1fr)' } }}>
        <TextField size="small" label="搜索模型" value={filters.search} onChange={event => update('search', event.target.value)} />
        {filter('provider', '服务商', Object.fromEntries(groups.map(group => [group.id, group.provider?.display_name ?? group.id])))}
        {filter('modelType', '模型类型', { 生成模型: '生成模型', 多模态生成模型: '多模态生成模型', Embedding: 'Embedding', Reranker: 'Reranker' })}
        {filter('ability', '能力', capabilityNames)}
        {filter('status', '状态', { enabled: '已启用', disabled: '已停用', hidden: '已隐藏', pending: '待验证 / 失效', conflict: '历史身份冲突' })}
        {filter('visibility', '可见性', { visible: '可见', hidden: '已隐藏' })}
      </Box>
      <QueryStatus query={registry} /><QueryStatus query={providers} />
      <TableContainer><Table size="small" sx={{
        '& th': { whiteSpace: 'nowrap' },
        '@media(max-width: 900px)': {
          '&, tbody': { display: 'block' }, '& thead': { display: 'none' },
          '& tr': { display: 'grid', gridTemplateColumns: '1fr auto auto', borderTop: 1, borderColor: 'divider', p: 1 },
          '& td': { minWidth: 0, border: 0, p: 0.5, alignSelf: 'center' },
          '& td:nth-of-type(1)': { gridColumn: '1', gridRow: '1' },
          '& td:nth-of-type(6)': { gridColumn: '2', gridRow: '1' },
          '& td:nth-of-type(7)': { gridColumn: '3', gridRow: '1' },
          '& td:nth-of-type(3), & td:nth-of-type(5)': { gridColumn: '2 / span 2' },
        },
      }}>
        <TableHead><TableRow>{['模型名称','服务商','类型','模型能力','验证状态','启用','操作'].map(label => <TableCell key={label}>{label}</TableCell>)}</TableRow></TableHead>
        <TableBody>{matches.slice(current * limit, (current + 1) * limit).map(model => {
          const key = canonicalRowKey(model);
          const provider = providerOf(model);
          const entries = declaredCapabilities(model);
          const state = evidencePresentation(model.base_verification);
          const power = model.configured_enabled ? 'disabled' : 'enabled';
          const failed = entries.slice(1).some(({ evidence }) => evidence.status === 'failed');
          return <TableRow hover key={key} data-testid={`canonical-model-${key}`} data-model-api-name={model.api_model_name}>
            <TableCell className="wrap"><Button sx={{ textAlign: 'left', p: 0, minWidth: 0, overflowWrap: 'anywhere' }} onClick={() => setDetails({ key, tab: 0 })}>{model.display_name}</Button>
              {!model.visible && <Typography display="block" variant="caption">已隐藏</Typography>}
              {!!model.migration_issues.length && <Typography display="block" variant="caption" color="warning.main">历史身份需处理</Typography>}
            </TableCell>
            <TableCell className="wrap">{provider?.display_name ?? model.provider_id}{provider && !provider.enabled && '（已停用）'}</TableCell>
            <TableCell>{modelKind(model)}</TableCell>
            <TableCell><Stack direction="row" gap={0.5} flexWrap="wrap" aria-label="模型能力">
              {entries.slice(0, 2).map(({ capability, evidence }) => {
                const status = evidencePresentation(evidence);
                return <Chip size="small" variant="outlined" key={capability} color={status.color} aria-label={capabilityNames[capability] + '，' + status.label} label={capabilityNames[capability]} onClick={() => setDetails({ key, tab: 1 })} />;
              })}
              {entries.length > 2 && <Chip size="small" label={'+' + (entries.length - 2)} onClick={() => setDetails({ key, tab: 1 })} />}
            </Stack></TableCell>
            <TableCell><Chip size="small" color={failed ? 'warning' : state.color} label={failed ? '部分失败' : state.label} onClick={() => setDetails({ key, tab: 1 })} /></TableCell>
            <TableCell><Switch size="small" slotProps={{ input: { 'aria-label': model.configured_enabled ? '停用模型' : '启用模型' } }} checked={model.configured_enabled} disabled={registry.isError || !lifecycleActions(model).includes(power)} onChange={() => setBusiness({ model, action: power })} /></TableCell>
            <TableCell><IconButton aria-label="更多操作" size="small" onClick={event => setMenu({ key, anchor: event.currentTarget })}>
              <SvgIcon><path d="M6 10a2 2 0 1 0 0 4 2 2 0 0 0 0-4m6 0a2 2 0 1 0 0 4 2 2 0 0 0 0-4m6 0a2 2 0 1 0 0 4 2 2 0 0 0 0-4" /></SvgIcon>
            </IconButton></TableCell>
          </TableRow>;
        })}</TableBody>
      </Table></TableContainer>
      {registry.data && !matches.length && <Typography sx={{ p: 2 }}>没有符合条件的模型。</Typography>}
      <TablePagination component="div" count={matches.length} page={current} rowsPerPage={limit} labelRowsPerPage="每页" labelDisplayedRows={({ from, to, count }) => `${from}–${to} / ${count}`} onPageChange={(_, next) => setPage(next)} onRowsPerPageChange={event => { setLimit(Number(event.target.value)); setPage(0); }} />
    </Panel>
    {menu && target && <Menu open anchorEl={menu.anchor} onClose={() => setMenu(undefined)} onClick={() => setMenu(undefined)}>
      <MenuItem onClick={() => setDetails({ key: menu.key, tab: 1 })}>能力验证</MenuItem>
      {!registry.isError && canManageModel(target) && [
        <MenuItem key="edit" onClick={() => setAction({ kind: 'edit', model: target })}>编辑模型</MenuItem>,
        <MenuItem key="add" disabled={!target.addable_features.length} onClick={() => setAction({ kind: 'add', model: target })}>添加能力</MenuItem>,
        <MenuItem key="hide" disabled={!target.configured_enabled} onClick={() => setBusiness({ model: target, action: target.visible ? 'hidden' : 'enabled' })}>{target.visible ? '隐藏模型' : '恢复显示'}</MenuItem>,
        <MenuItem key="delete" sx={{ color: 'error.main' }} onClick={() => setDeleting(target)}>删除模型</MenuItem>,
      ]}
    </Menu>}
    {selected && details && <ModelDetails model={selected} provider={providerOf(selected)} tab={details.tab} writable={!registry.isError} onTab={tab => setDetails({ ...details, tab })} onClose={() => setDetails(undefined)} onAction={setAction} />}
    {registry.data && deleting && <CanonicalDeleteDialog model={deleting} onClose={() => setDeleting(null)} />}
    {registry.data && business && <CanonicalLifecycleDialog model={business.model} action={business.action} onClose={() => setBusiness(null)} />}
    {registry.data && action && <CanonicalActionDialog action={action} providers={providers.data?.providers ?? []} onClose={() => setAction(null)} />}
  </>;
}

export function CanonicalRegistry() {
  const admin = useAdminSession();
  const authenticated = !admin.isError && Boolean(admin.data?.authenticated);
  return <Stack gap={2}>
    <QueryStatus query={admin} />
    {authenticated ? <RegistryContent /> : !admin.isPending && !admin.isError && <Alert severity="info">请先解锁管理会话，查看统一模型目录。</Alert>}
  </Stack>;
}
