import { useState } from 'react';
import { useMutation, useQueryClient } from '@tanstack/react-query';
import {
  Alert, Box, Button, Chip, Dialog, DialogActions, DialogContent, DialogTitle, Stack, TextField, Typography,
} from '@mui/material';
import { ApiError } from '../../api/client';
import {
  documentManagementApi, type DocumentAiField, type DocumentAiInfo, type DocumentAiPatch, type DocumentDetail,
} from '../../api/documentManagement';
import { ActionIconButton, ErrorState, Icon } from '../../components/ui';
import { formatResourceTime } from '../../components/ResourceList';
import { aiReason, DocumentAiDialog, refreshAiInfo } from './DocumentAiBatch';

const statuses = {
  missing: '待生成', queued: '排队中', running: '生成中', completed: '已完成', failed: '生成失败',
  stale: '已过期', restricted: '受限', cancelled: '已取消',
};
const labels = { title: '标题', description: '描述', keywords: '关键词' };
const fields: DocumentAiField[] = ['title', 'description', 'keywords'];

function EditAiInfo({ documentId, kbId, initial, onClose }: {
  documentId: string; kbId?: string; initial: DocumentAiInfo; onClose: () => void;
}) {
  const client = useQueryClient();
  const [draft, setDraft] = useState({
    title: initial.title ?? '', description: initial.description ?? '', keywords: initial.keywords?.join('\n') ?? '',
  });
  const [restore, setRestore] = useState<Partial<Record<DocumentAiField, boolean>>>({});
  const save = useMutation({
    mutationFn: (patch: DocumentAiPatch) => documentManagementApi.updateAiInfo(documentId, patch, kbId),
    onSuccess: async () => {
      await refreshAiInfo(client);
      onClose();
    },
    onError: () => client.invalidateQueries({ queryKey: ['phase3-document', documentId] }),
  });

  const changes: Partial<Pick<DocumentAiInfo, DocumentAiField>> = {};
  const errors: Partial<Record<DocumentAiField, string>> = {};
  for (const field of fields) {
    if (restore[field]) {
      changes[field] = null;
    } else if (field === 'keywords') {
      if (draft.keywords === (initial.keywords ?? []).join('\n')) continue;
      const values = [...new Set(draft.keywords.split('\n').map(value => value.trim()).filter(Boolean))];
      if (JSON.stringify(values) === JSON.stringify(initial.keywords ?? [])) continue;
      if (!values.length || values.length > 20 || values.some(value => Array.from(value).length > 100)) {
        errors.keywords = '请填写 1–20 个关键词，每个最多 100 字。';
      }
      changes.keywords = values;
    } else {
      const text = draft[field].trim();
      if (text === (initial[field] ?? '').trim()) continue;
      const max = field === 'title' ? 255 : 2000;
      if (!text || Array.from(text).length > max) errors[field] = `请填写 1–${max} 字。`;
      changes[field] = text;
    }
  }
  const conflict = save.error instanceof ApiError && save.error.status === 409;
  return <Dialog open fullWidth maxWidth="sm" onClose={save.isPending ? undefined : onClose}>
    <DialogTitle>编辑文档信息</DialogTitle>
    <DialogContent>
      <Stack gap={2.25} mt={0.5}>
        <Typography variant="body2" color="text.secondary">
          修改的字段将在所有关联知识库中受到保护。生成时仍可更新其余字段。
        </Typography>
        {fields.map(field => {
          const canRestore = initial.protected_fields.includes(field) && initial.ai_fields.includes(field);
          const restoreLabel = restore[field] ? '撤销恢复' : '恢复为 AI 结果';
          return <Box key={field}>
            <TextField fullWidth size="small" label={labels[field]} value={draft[field]}
              disabled={save.isPending || !!restore[field]} error={!!errors[field]}
              multiline={field !== 'title'} minRows={field !== 'title' ? 3 : undefined}
              helperText={restore[field] ? '保存后将恢复为 AI 结果' : errors[field] ?? (field === 'keywords' ? '每行一个关键词' : undefined)}
              onChange={event => setDraft({ ...draft, [field]: event.target.value })} />
            {canRestore && <Button size="small" disabled={save.isPending}
              aria-label={labels[field] + restoreLabel}
              onClick={() => setRestore({ ...restore, [field]: !restore[field] })}>
              {restoreLabel}
            </Button>}
          </Box>;
        })}
        {conflict ? <Alert severity="warning">文档或信息已更新。请取消编辑并核对最新内容后重试。</Alert>
          : save.isError && <ErrorState error={save.error} />}
      </Stack>
    </DialogContent>
    <DialogActions>
      <Button disabled={save.isPending} onClick={onClose}>取消</Button>
      <Button variant="contained" disabled={conflict || save.isPending || !Object.keys(changes).length || !!Object.keys(errors).length}
        onClick={() => save.mutate({
          revision: initial.revision, markdown_version_id: initial.markdown_version_id, ...changes,
        })}>保存</Button>
    </DialogActions>
  </Dialog>;
}

export function DocumentAiSection({ document, kbId, canViewTasks }: {
  document: DocumentDetail; kbId?: string; canViewTasks: boolean;
}) {
  const [editing, setEditing] = useState<DocumentAiInfo>();
  const [generating, setGenerating] = useState(false);
  const info = document.ai_info;
  const busy = info?.status === 'queued' || info?.status === 'running';
  const hasAi = !!info?.ai_fields.length;
  const protectedFields = info?.protected_fields ?? [];
  const task = info?.job_id;
  return <Stack gap={1} data-testid="document-description-section" sx={{ overflowWrap: 'anywhere' }}>
    <Stack direction="row" gap={1} alignItems="center" flexWrap="wrap">
      <Typography fontSize={15} fontWeight={750}>文档描述</Typography>
      {info && <Chip size="small" variant="outlined" aria-live="polite"
        label={info.status === 'missing' && !info.markdown_version_id ? aiReason('NO_MARKDOWN') : statuses[info.status]}
        color={info.status === 'failed' ? 'error' : busy ? 'info' : info.status === 'completed' ? 'success' : 'default'} />}
      <Stack direction="row" ml="auto" gap={0.5}>
        {canViewTasks && task && <ActionIconButton icon="info" label="查看 AI 任务"
          to={'/tasks?stage=DOCUMENT_AI&run=' + encodeURIComponent(task)} />}
        {info?.can_edit && <ActionIconButton icon="edit" label="编辑文档信息" onClick={() => setEditing(info)} />}
        {info?.can_generate && <Button size="small" startIcon={<Icon name="sparkles" size={16} />}
          disabled={busy || protectedFields.length === fields.length}
          onClick={() => setGenerating(true)}>{hasAi ? '重新生成' : '生成 AI 信息'}</Button>}
      </Stack>
    </Stack>
    {info?.error && <Typography variant="body2" color={info.status === 'failed' ? 'error' : 'text.secondary'}>
      {aiReason(info.error)}
    </Typography>}
    <Typography variant="body2" color="text.secondary" sx={{ whiteSpace: 'pre-wrap' }}>
      {info?.description?.trim() || document.description?.trim() || '暂无文档描述'}
    </Typography>
    {!!info?.keywords?.length && <Stack direction="row" alignItems="center" flexWrap="wrap" gap={0.75}>
      <Typography variant="caption" color="text.secondary">关键词</Typography>
      {info.keywords.map(keyword => <Chip key={keyword} label={keyword} title={keyword} size="small" />)}
    </Stack>}
    {info && (hasAi || !!protectedFields.length) && <Typography variant="caption" color="text.secondary">
      {[
        hasAi && 'AI 生成', hasAi && info.markdown_version_id && '当前 Markdown 版本',
        info.model, info.generated_at && formatResourceTime(info.generated_at),
        protectedFields.length > 0 && '人工保护 · ' + protectedFields.map(field => labels[field]).join('、'),
      ].filter(Boolean).join(' · ')}
    </Typography>}
    {editing && info?.can_edit && <EditAiInfo documentId={document.document_id} kbId={kbId}
      initial={editing} onClose={() => setEditing(undefined)} />}
    {generating && <DocumentAiDialog documents={[document]} kbId={kbId}
      initialMode={hasAi ? 'regenerate' : 'missing'} onClose={() => setGenerating(false)} />}
  </Stack>;
}
