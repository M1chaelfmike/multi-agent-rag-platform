import { useState } from 'react';
import { Link } from 'react-router-dom';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Alert, Box, Button, Chip, Divider, FormControlLabel, MenuItem, Paper, Stack, Switch,
  TextField, Tooltip, Typography } from '@mui/material';
import { api, ApiError } from '../../api/client';
import { ConfirmDialog, formatDate, QueryStatus, StatusChip } from '../../components/ui';
import { maximumTaskStage, fromTaskStage } from '../../api/taskCenter';

import type { TargetStage } from '../../api/documentManagement';

const labels = { UPLOAD: '文件上传', MARKDOWN: '文档解析', VLM_CAPTION: '图片分析', CHUNK: '文档切分', PUBLISHED: '向量索引' };
type Stage = keyof typeof labels;
const stages = Object.keys(labels) as Stage[];
type Settings = { target_stage: Stage; analyze_images: boolean };
type Policy = { revision: number; settings: Settings; maximum_open_stage: TargetStage };
type Event = { revision: number; changed_at: string; actor: string; settings: Settings; restored_from?: number };
const path = '/settings/processing-defaults';
const key = ['settings', 'processing-defaults'];

function Preview({ settings }: { settings: Settings }) {
  return <Stack gap={1}>
    <Typography variant="subtitle2">默认流程预览</Typography>
    <Box sx={{ display: 'grid', gridTemplateColumns: { xs: '1fr', md: 'repeat(5, 1fr)' }, gap: 1 }}>
      {stages.map((stage, index) => {
        const target = stage === settings.target_stage;
        const outside = index > stages.indexOf(settings.target_stage);
        const skip = !outside && !target && stage === 'VLM_CAPTION' && !settings.analyze_images;
        const selected = !outside && !skip;
        return <Stack key={stage} gap={1} direction={{ xs: 'row', md: 'column' }} alignItems="center"
          sx={{ border: '1px solid', borderRadius: 1.5, p: 1.5, borderStyle: skip ? 'dashed' : 'solid',
            borderColor: target ? 'primary.main' : 'divider', bgcolor: selected ? 'action.hover' : 'transparent' }}>
          <Typography variant="body2" fontWeight={600} color={selected ? 'text.primary' : 'text.secondary'}>
            {index + 1} · {labels[stage]}
          </Typography>
          <Chip size="small" color={target ? 'primary' : 'default'} variant={target ? 'filled' : 'outlined'}
            label={outside ? '未选择' : skip ? '跳过' : target ? '默认目标' : '已选择'} />
        </Stack>;
      })}
    </Box>
    <Typography variant="caption" color="text.secondary">
      {settings.target_stage === 'UPLOAD' ? '仅保存文件，不自动创建任务。手动启动时仍可选处理目标。'
        : settings.target_stage === 'PUBLISHED' ? '向量索引包含入库与发布，仍需满足发布权限及校验条件。'
        : '上传后自动处理至所选目标。图片分析仅在文档含图片时执行。'}
    </Typography>
  </Stack>;
}

export function ProcessingSettings() {
  const client = useQueryClient();
  const [draft, setDraft] = useState<Policy>();
  const [history, setHistory] = useState(false);
  const [restore, setRestore] = useState<Policy & { source: number }>();
  const [error, setError] = useState('');
  const query = useQuery({ queryKey: key, queryFn: ({ signal }) => api<Policy>(path, { signal }) });
  const events = useQuery({ queryKey: [...key, 'history'], enabled: history,
    queryFn: ({ signal }) => api<Event[]>(path + '/history', { signal }) });
  const save = useMutation({
    mutationFn: (input: Policy & { source?: number }) => input.source
      ? api<Policy>(path + '/restore', { method: 'POST', body: { expected_revision: input.revision, source_revision: input.source } })
      : api<Policy>(path, { method: 'PUT', body: { expected_revision: input.revision, settings: input.settings } }),
    onSuccess: result => {
      client.setQueryData(key, result);
      setDraft(undefined);
      setRestore(undefined);
      setError('');
      for (const queryKey of [['phase3-document-upload-options'], ['v5-task-chains'], [...key, 'history']]) {
        void client.invalidateQueries({ queryKey });
      }
    },
    onError: reason => {
      setRestore(undefined);
      if (reason instanceof ApiError && reason.status === 409) {
        setDraft(undefined);
        setError('配置已更新，请核对最新版本后重新编辑。');
        void query.refetch();
      } else setError('操作失败，请核对目标阶段是否开放，或稍后重试。');
    },
  });
  const data = query.data;
  if (!data) return <QueryStatus query={query} />;
  const settings = draft?.settings ?? data.settings;
  const limit = stages.indexOf(fromTaskStage(maximumTaskStage(data.maximum_open_stage)) as Stage);
  const invalid = settings.target_stage === 'VLM_CAPTION' && !settings.analyze_images;
  const locked = stages.indexOf(settings.target_stage) > limit;
  const dirty = settings.target_stage !== data.settings.target_stage || settings.analyze_images !== data.settings.analyze_images;
  const busy = save.isPending;
  return <Stack gap={2} sx={{ overflowWrap: 'anywhere' }}>
    <Paper variant="outlined" sx={{ p: 2.5 }}>
      <Stack gap={2}>
        <Stack direction="row" alignItems="center" flexWrap="wrap" gap={1}>
          <Typography variant="subtitle1" fontWeight={650}>默认处理流程</Typography>
          {data.revision ? <StatusChip value="configured" /> : <Chip size="small" label="沿用原有默认值" />}
          <Typography variant="caption" color="text.secondary">{data.revision ? '版本 ' + data.revision : ''}</Typography>
          <Box flex={1} />
          {draft ? <>
            <Button disabled={busy} onClick={() => { setDraft(undefined); setError(''); }}>取消</Button>
            <Button variant="contained" disabled={invalid || locked || busy || (!dirty && !!data.revision)}
              onClick={() => save.mutate(draft)}>保存</Button>
          </> : <>
            <Button onClick={() => setHistory(!history)}>{history ? '收起历史' : '配置历史'}</Button>
            <Button variant="outlined" disabled={busy} onClick={() => { setDraft(data); setError(''); }}>编辑</Button>
          </>}
        </Stack>
        <Typography variant="body2" color="text.secondary">新任务使用这些默认值，单次选择优先。已受理的任务及其重试保留原设置。</Typography>
        {error && <Alert severity="error">{error}</Alert>}
        {draft && dirty && <Alert severity="warning">修改尚未保存，离开页面将丢失修改。</Alert>}
        <Stack direction={{ xs: 'column', sm: 'row' }} gap={2} alignItems={{ sm: 'center' }}>
          {draft ? <TextField select size="small" label="默认目标阶段" sx={{ minWidth: 220 }}
            value={settings.target_stage} disabled={busy}
            onChange={e => setDraft({ ...draft, settings: { ...settings, target_stage: e.target.value as Stage } })}>
            {stages.map((stage, i) => <MenuItem key={stage} value={stage} disabled={i > limit}>{labels[stage]}</MenuItem>)}
          </TextField> : <Typography variant="body2">默认目标阶段 <strong>{labels[settings.target_stage]}</strong></Typography>}
          <Tooltip title="选择文档切分或向量索引时可跳过图片分析">
            <FormControlLabel label="默认分析图片" control={<Switch disabled={!draft || busy}
              checked={settings.analyze_images} onChange={e => draft && setDraft({ ...draft,
                settings: { ...settings, analyze_images: e.target.checked } })} />} />
          </Tooltip>
        </Stack>
        {locked && <Alert severity="error">目标超出当前开放范围，请重新选择。</Alert>}
        {invalid && <Alert severity="error">以图片分析为目标时，请开启图片分析或更换目标阶段。</Alert>}
        <Divider />
        <Preview settings={settings} />
      </Stack>
    </Paper>
    {history && !draft && <Paper variant="outlined" sx={{ p: 2 }}>
      <QueryStatus query={events} />
      {events.data?.length === 0 && '暂无配置历史'}
      {events.data?.map(item => <Stack key={item.revision} direction="row" gap={1} flexWrap="wrap" alignItems="center">
        <Typography variant="body2" flex={1}>版本 {item.revision} · {labels[item.settings.target_stage]} ·
          {item.settings.analyze_images ? ' 分析图片' : ' 跳过图片分析'} · {item.actor} · {formatDate(item.changed_at)}
          {item.restored_from && ' · 恢复自版本 ' + item.restored_from}</Typography>
        <Button disabled={busy || item.revision === data.revision} onClick={() => setRestore({ ...data, source: item.revision })}>恢复</Button>
      </Stack>)}
    </Paper>}
    {restore && <ConfirmDialog title={'恢复版本 ' + restore.source + '？'} detail="恢复后会生成新版本，仅影响后续任务。"
      pending={busy} onClose={() => setRestore(undefined)} onConfirm={() => save.mutate(restore)} />}
    <Paper variant="outlined" sx={{ p: 2.5 }}>
      <Typography variant="subtitle2">相关配置</Typography>
      <Stack direction={{ xs: 'column', sm: 'row' }} flexWrap="wrap" gap={1} mt={1} alignItems="start">
        <Button component={Link} to="/settings/chunking">默认切分策略与参数</Button>
        <Button component={Link} to="/models/defaults">默认向量与视觉模型</Button>
        <Button component={Link} to="/settings/infrastructure">MinerU 解析服务</Button>
      </Stack>
    </Paper>
  </Stack>;
}
