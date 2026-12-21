import { useQuery } from '@tanstack/react-query';
import { Button, MenuItem, Stack, TextField, Typography } from '@mui/material';
import { useState } from 'react';
import { knowledgeBasesApi } from '../api/knowledgeBases';
import { scope } from '../hooks/useQueries';
import { QueryStatus } from './ui';

const size = 15;
export function KnowledgeBaseSelector({ value, onChange, activeOnly = false, optional = false }: {
  value: string; onChange: (id: string) => void; activeOnly?: boolean; optional?: boolean;
}) {
  const [page, setPage] = useState(1);
  const selected = useQuery({ queryKey: [...scope.kb, 'detail', value], queryFn: ({ signal }) => knowledgeBasesApi.get(value, signal), enabled: Boolean(value) });
  const query = useQuery({ queryKey: [...scope.kb, 'select', activeOnly, page], queryFn: ({ signal }) =>
    knowledgeBasesApi.list({ limit: size, offset: (page - 1) * size, status: activeOnly ? 'active' : undefined }, signal) });
  const items = query.data?.items ?? [];
  const isVisible = items.some((item) => item.id === value);
  return <Stack gap={0.75}>
    <QueryStatus query={query} />
    <TextField select fullWidth label="知识库" value={value} onChange={(event) => onChange(event.target.value)}>
      <MenuItem value="" disabled={!optional}>{optional ? '所有知识库' : '请选择知识库'}</MenuItem>
      {value && !isVisible && <MenuItem value={value}>{selected.data?.name ?? value}</MenuItem>}
      {items.map((kb) => <MenuItem key={kb.id} value={kb.id}>{kb.name}</MenuItem>)}
    </TextField>
    <Stack direction="row" justifyContent="space-between" alignItems="center" gap={1}>
      <Button size="small" onClick={() => setPage(page - 1)} disabled={page <= 1}>上一页</Button>
      <Typography variant="caption" color="text.secondary">第 {page} 页</Typography>
      <Button size="small" onClick={() => setPage(page + 1)} disabled={page * size >= (query.data?.total ?? 0)}>下一页</Button>
    </Stack>
  </Stack>;
}
