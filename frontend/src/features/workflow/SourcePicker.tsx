import { useEffect, useState } from 'react';
import { ApiError } from '../../api/client';
import {
  Alert, Box, Button, Checkbox, Dialog, DialogActions, DialogContent, DialogTitle,
  Divider, FormControlLabel, MenuItem, Stack, TextField, Typography,
} from '@mui/material';
import { workflows, type ManualKind, type Snapshot, type SourceOption, type SourceScope } from '../../api/workflows';
import { Pagination } from '../../components/ui';

const labels = { auto: '自动选择', only_kb: '指定知识库', only_documents: '指定文档' };
export interface Selection { kind: SourceScope['kind']; items: SourceOption[] }
export const automatic: Selection = { kind: 'auto', items: [] };
const size = 10;

export function scopeLabel(scope: Snapshot['source_scope']) {
  if (!scope) return undefined;
  return [labels[scope.kind], ...scope.ids.map((id, i) => scope.labels?.[i] || id)].join(' · ');
}

interface PickerProps {
  value: Selection; disabled: boolean; onChange: (value: Selection) => void; onAccessError?: (reason: unknown) => void;
}
export function SourcePicker({ value, disabled, onChange, onAccessError }: PickerProps) {
  const [open, setOpen] = useState(false);
  const { kind, items } = value;
  return <Stack direction="row" gap={1} flexWrap="wrap" alignItems="center">
    <TextField select size="small" label="资料范围" value={kind} disabled={disabled} sx={{ width: 150 }}
      onChange={e => {
        const next = e.target.value as Selection['kind'];
        onChange({ kind: next, items: [] });
        setOpen(next !== 'auto');
      }}>
      {Object.entries(labels).map(([key, label]) => <MenuItem key={key} value={key}>{label}</MenuItem>)}
    </TextField>
    {kind !== 'auto' && <>
      <Button variant="outlined" size="small" disabled={disabled} onClick={() => setOpen(true)}>
        {items.length ? '已选 ' + items.length + ' · 修改' : '选择资料'}
      </Button>
      <Button size="small" disabled={disabled} onClick={() => onChange(automatic)}>恢复自动</Button>
      {items.length ? <Typography variant="body2" noWrap sx={{ flex: '1 1 180px', minWidth: 0 }}>
        {items.map(item => item.title || item.filename).join('、')}
      </Typography> : <Typography variant="body2" color="error" role="status">请至少选择一项资料</Typography>}
      {open && !disabled && <SelectSources kind={kind} items={items} onAccessError={onAccessError}
        onChange={items => onChange({ kind, items })} onClose={() => setOpen(false)} />}
    </>}
  </Stack>;
}

function SelectSources({ kind, items, onChange, onClose, onAccessError }: {
  onAccessError?: PickerProps['onAccessError'];
  kind: ManualKind; items: SourceOption[]; onChange: (items: SourceOption[]) => void; onClose: () => void;
}) {
  const documents = kind === 'only_documents';
  const [selectedOnly, showSelected] = useState(false);
  const [query, setQuery] = useState('');
  const [search, setSearch] = useState({ q: '', page: 1 });
  const [result, setResult] = useState<{ items: SourceOption[]; total: number } | null>();
  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    workflows.sources({ kind, q: search.q, limit: size, offset: (search.page - 1) * size }, signal)
      .then(page => { if (!signal.aborted) setResult(page); })
      .catch(reason => {
        if (signal.aborted) return;
        setResult(null);
        if (reason instanceof ApiError && (reason.status === 401 || reason.status === 403)) onAccessError?.(reason);
      });
    return () => controller.abort();
  }, [kind, search, onAccessError]);
  function load(q: string, page: number) {
    setResult(undefined);
    setSearch({ q, page });
  }
  const rows = selectedOnly ? items : result?.items;
  return <Dialog open fullWidth maxWidth="sm" onClose={onClose} aria-labelledby="source-title">
    <DialogTitle id="source-title">{labels[kind]}</DialogTitle>
    <Stack px={3} gap={1}>
      <Stack direction="row" component="form" gap={1} onSubmit={e => { e.preventDefault(); load(query.trim(), 1); }}>
        <TextField label={documents ? '搜索标题、文件名、描述或关键词' : '搜索知识库'}
          size="small" fullWidth value={query} onChange={e => setQuery(e.target.value)}
          disabled={selectedOnly} slotProps={{ htmlInput: { maxLength: 200 } }} />
        <Button type="submit" disabled={selectedOnly} variant="outlined">搜索</Button>
      </Stack>
      <Stack direction="row" alignItems="center" flexWrap="wrap">
        <FormControlLabel label={'只看已选（' + items.length + '）'} control={<Checkbox size="small"
          checked={selectedOnly} onChange={e => showSelected(e.target.checked)} />} />
        <Typography color="text.secondary" variant="caption">仅限可检索资料{documents && ' · 最多 8 份'}</Typography>
      </Stack>
    </Stack>
    <DialogContent dividers sx={{ py: 0 }}>
      {!rows && (result === null ? <Alert severity="error">资料加载失败，请重新搜索或检查访问权限。</Alert>
        : <Typography role="status">正在加载…</Typography>)}
      {rows?.length === 0 && <Typography py={2}>{selectedOnly ? '尚未选择资料' : '没有匹配的资料'}</Typography>}
      <Stack divider={<Divider />}>
        {rows?.map(item => {
          const checked = items.some(row => row.id === item.id);
          const title = item.title || item.filename;
          return <Box key={item.id} py={1} sx={{ overflowWrap: 'anywhere' }}>
            <FormControlLabel sx={{ mr: 0, width: '100%' }} control={<Checkbox checked={checked}
              disabled={!checked && documents && items.length >= 8}
              onChange={() => onChange(checked ? items.filter(row => row.id !== item.id) : [...items, item])} />}
              label={<>
                <Typography component="span" variant="body2" fontWeight={650}>{title}</Typography>
                {item.filename && title !== item.filename && <Typography component="span" display="block" variant="caption"
                  color="text.secondary">{item.filename}</Typography>}
              </>} />
            {!!(item.kb_names?.length || item.description || item.keywords?.length) &&
              <Box component="details" sx={{ ml: 4, fontSize: '0.85rem' }}>
                <Box component="summary" sx={{ cursor: 'pointer', color: 'text.secondary' }}>
                  {item.kb_names?.join('、') || '查看详情'}
                </Box>
                {item.description && <Typography variant="body2">{item.description}</Typography>}
                {!!item.keywords?.length && <Typography variant="caption">关键词 · {item.keywords.join('、')}</Typography>}
              </Box>}
          </Box>;
        })}
      </Stack>
    </DialogContent>
    <DialogActions sx={{ flexWrap: 'wrap', justifyContent: 'space-between', px: 3 }}>
      {!selectedOnly && result && <Pagination total={result.total} page={search.page} size={size}
        onChange={page => load(search.q, page)} />}
      <Button variant="contained" onClick={onClose}>完成</Button>
    </DialogActions>
  </Dialog>;
}
