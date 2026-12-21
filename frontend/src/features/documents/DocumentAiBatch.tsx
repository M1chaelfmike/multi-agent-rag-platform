import { useId, useRef, useState, type ReactNode } from 'react';
import { useMutation, useQuery, useQueryClient, type QueryClient } from '@tanstack/react-query';
import {
  Alert, Box, Button, Checkbox, Dialog, DialogActions, DialogContent, DialogTitle, FormControlLabel,
  Radio, RadioGroup, Stack, Typography,
} from '@mui/material';
import { Link } from 'react-router-dom';
import {
  documentManagementApi, type DocumentAiBatch, type DocumentCard, type DocumentPage,
} from '../../api/documentManagement';
import { Icon, QueryStatus } from '../../components/ui';
import { DocumentTitle, documentTitle } from './DocumentTitle';

type SelectedDocument = Pick<DocumentCard, 'document_id' | 'name' | 'display_title'>;
type Selection = {
  documents: SelectedDocument[];
  kbId?: string;
  total?: number;
  loadAll?: (signal: AbortSignal) => Promise<DocumentPage>;
};

const reasons: Record<string, string> = {
  COMPLETE: '已有完整信息', PROTECTED: '全部字段已人工保护', IN_PROGRESS: '任务已在进行中',
  NO_MARKDOWN: '暂无有效正文', MARKDOWN_UNAVAILABLE: '正文不可读取', TOO_SHORT: '正文过短', FORBIDDEN: '无权生成',
  RESTRICTED: '禁止外发', MODEL_UNAVAILABLE: '模型不可用', UNCERTAIN: '调用结果未确认，请核对任务记录',
  VERSION_CHANGED: '文档已换版', DELETED: '文档已删除',
};
export function aiReason(code: string) {
  return reasons[code] ?? '生成失败，请查看任务记录';
}

export function refreshAiInfo(client: QueryClient) {
  return Promise.all(['phase3-document', 'phase3-documents', 'phase3-kb-documents', 'phase3-document-history',
    'phase3-document-candidates', 'v5-task-chains', 'v5-task-chain-detail']
    .map(key => client.invalidateQueries({ queryKey: [key] })));
}

export function DocumentAiDialog({ documents, total, kbId, loadAll, initialMode = 'missing', onClose }: Selection & {
  initialMode?: DocumentAiBatch['mode'];
  onClose: () => void;
}) {
  const client = useQueryClient();
  const dialogId = useId();
  const submitted = useRef(false);
  const [mode, setMode] = useState(initialMode);
  const [all, setAll] = useState(false);
  const preview = useQuery({
    queryKey: ['document-ai-preview', dialogId, mode, all],
    retry: false, gcTime: 0, staleTime: Infinity,
    queryFn: async ({ signal }) => {
      let selected = documents;
      if (all && loadAll) {
        const page = await loadAll(signal);
        if (page.items.length !== total || page.total !== total) {
          throw new Error('匹配范围发生变化，请刷新列表后重新选择。');
        }
        selected = page.items;
      }
      const result = await documentManagementApi.generateAiInfo({
        document_ids: selected.map(doc => doc.document_id), kb_id: kbId, mode, dry_run: true,
      }, signal);
      const byId = new Map(result.items.map(item => [item.document_id, item.reason]));
      const eligible = selected.filter(doc => byId.get(doc.document_id) === null);
      if (result.total !== selected.length || eligible.length !== result.eligible || byId.size !== selected.length
        || selected.some(doc => !byId.has(doc.document_id))) {
        throw new Error('所选范围与预检结果不符，请重新选择。');
      }
      return { selected, result, eligible, byId };
    },
  });
  const submit = useMutation({
    retry: false,
    mutationFn: (ids: string[]) => documentManagementApi.generateAiInfo({
      document_ids: ids, kb_id: kbId, mode, dry_run: false,
    }),
    onSuccess: () => refreshAiInfo(client),
  });
  const plan = preview.data;
  const receipt = submit.data;
  const locked = !submit.isIdle;
  return <Dialog open fullWidth maxWidth="sm" onClose={submit.isPending ? undefined : onClose}>
    <DialogTitle>生成 AI 信息</DialogTitle>
    <DialogContent>
      <Stack gap={1.5}>
        {loadAll && total != null && <RadioGroup aria-label="选择范围" row value={all ? 'all' : 'selected'}
          onChange={event => setAll(event.target.value === 'all')}>
          <FormControlLabel disabled={locked} value="selected" control={<Radio size="small" />}
            label={`当前页已选 ${documents.length} 份`} />
          <FormControlLabel disabled={locked || total > 100 || total === documents.length} value="all"
            control={<Radio size="small" />} label={`全部匹配项 ${total} 份${total > 100 ? '（每批最多 100 份）' : ''}`} />
        </RadioGroup>}
        <RadioGroup row aria-label="生成方式" value={mode}
          onChange={event => setMode(event.target.value === 'regenerate' ? 'regenerate' : 'missing')}>
          <FormControlLabel disabled={locked} value="missing" control={<Radio size="small" />} label="仅补缺失" />
          <FormControlLabel disabled={locked} value="regenerate" control={<Radio size="small" />} label="重新生成" />
        </RadioGroup>
        <Typography variant="body2" color="text.secondary">
          将向受管模型发送正文和文字图注。{mode === 'regenerate' && '将更新已有 AI 结果。'}人工修改的字段会保留，全部受保护的文档会跳过。
        </Typography>
        <QueryStatus query={preview} />
        {plan && <>
          <Alert severity={receipt ? 'success' : 'info'} aria-live="polite">
            已选 {plan.selected.length} 份 · {receipt ? `已提交 ${receipt.eligible}` : `预计调用模型 ${plan.eligible.length}`} 份
            {' · '}跳过 {plan.result.skipped + (receipt?.skipped ?? 0)} 份
          </Alert>
          <Stack gap={1} maxHeight="30vh" overflow="auto">
            {plan.selected.map(doc => {
              const reason = receipt?.items.find(item => item.document_id === doc.document_id)?.reason
                ?? plan.byId.get(doc.document_id);
              return <Stack key={doc.document_id} direction="row" justifyContent="space-between" gap={1} alignItems="center">
                {reason === 'FORBIDDEN' || reason === 'DELETED'
                  ? <Typography variant="body2">文档不可用</Typography>
                  : <DocumentTitle title={documentTitle(doc)} original={doc.name} />}
                <Typography variant="caption" color="text.secondary" flexShrink={0} maxWidth="45%">
                  {reason ? aiReason(reason) : receipt ? '已提交' : '待提交'}
                </Typography>
              </Stack>;
            })}
          </Stack>
        </>}
        {submit.isError && <Alert severity="error">提交结果未确认，请先查看任务中心，避免重复计费。</Alert>}
      </Stack>
    </DialogContent>
    <DialogActions>
      <Button disabled={submit.isPending} onClick={onClose}>{receipt || submit.isError ? '关闭' : '取消'}</Button>
      {receipt || submit.isError
        ? <Button component={Link} to="/tasks?stage=DOCUMENT_AI">查看任务中心</Button>
        : <Button variant="contained" disabled={locked || !plan?.eligible.length || preview.isError}
          onClick={() => {
            if (submitted.current || !plan?.eligible.length) return;
            submitted.current = true;
            submit.mutate(plan.eligible.map(doc => doc.document_id));
          }}>
          {submit.isPending ? '提交中…' : '确认生成'}
        </Button>}
    </DialogActions>
  </Dialog>;
}

export function DocumentAiSelection({ documents, kbId, total, loadAll, children, enabled = true }: Selection & {
  enabled?: boolean;
  children: (selection: (doc: SelectedDocument) => ReactNode) => ReactNode;
}) {
  const [ids, setIds] = useState<string[]>([]);
  const [snapshot, setSnapshot] = useState<SelectedDocument[]>();
  const selected = documents.filter(doc => ids.includes(doc.document_id));
  if (!enabled || !documents.length) return children(() => null);
  return <>
    <Stack direction="row" gap={1} flexWrap="wrap" alignItems="center" mb={1.5}>
      <FormControlLabel sx={{ ml: 0 }} label="全选本页" control={<Checkbox size="small"
        checked={selected.length === documents.length} indeterminate={selected.length > 0 && selected.length < documents.length}
        onChange={(_, checked) => setIds(checked ? documents.map(doc => doc.document_id) : [])} />} />
      <Typography variant="body2" color="text.secondary">本页已选 {selected.length} 份 · 共匹配 {total} 份</Typography>
      <Box ml="auto">
        <Button variant="outlined" size="small" startIcon={<Icon name="sparkles" size={16} />}
          disabled={!selected.length} onClick={() => setSnapshot(selected)}>生成 AI 信息</Button>
      </Box>
    </Stack>
    {children(doc => <Checkbox size="small" checked={ids.includes(doc.document_id)}
      slotProps={{ input: { 'aria-label': '选择文档 ' + documentTitle(doc) } }}
      onClick={event => event.stopPropagation()}
      onChange={(_, checked) => setIds(current => checked ? [...current, doc.document_id]
        : current.filter(id => id !== doc.document_id))} />)}
    {snapshot && <DocumentAiDialog documents={snapshot} total={total} kbId={kbId}
      loadAll={loadAll} onClose={() => setSnapshot(undefined)} />}
  </>;
}
