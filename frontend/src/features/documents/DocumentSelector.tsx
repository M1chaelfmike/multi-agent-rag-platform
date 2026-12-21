import { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { Button, MenuItem, Stack, TextField } from '@mui/material';
import { documentsApi } from '../../api/documents';
import type { LibraryDocument } from '../../api/types';
import { scope } from '../../hooks/useQueries';
import { Pagination, QueryStatus } from '../../components/ui';

export const documentName = (document: LibraryDocument) => document.title || document.original_filename || document.id;
export function DocumentSelector({ kbId, value, onChange }: { kbId?: string; value: string; onChange: (doc: LibraryDocument | undefined) => void }) {
  const [page, setPage] = useState(1);
  const [term, setTerm] = useState('');
  const [search, setSearch] = useState('');
  const limit = 12;
  const list = useQuery({
    queryKey: [...scope.documents, 'select', kbId, page, search],
    queryFn: ({ signal }) => documentsApi.list(kbId, { limit, offset: (page - 1) * limit, q: search }, signal),
  });
  const picked = useQuery({ queryKey: [...scope.documents, 'detail', value], queryFn: ({ signal }) => documentsApi.get(value, signal), enabled: Boolean(value) });
  const documents = list.data?.items ?? [];
  return <Stack gap={1}>
    <Stack component="form" direction="row" gap={1} onSubmit={(event) => { event.preventDefault(); setPage(1); setSearch(term.trim()); }}>
      <TextField fullWidth label="搜索文件名或标题" value={term} onChange={(event) => setTerm(event.target.value)} inputProps={{ maxLength: 200 }} />
      <Button type="submit" variant="outlined">搜索</Button>
    </Stack>
    <QueryStatus query={list} />
    <TextField select fullWidth label="文档" value={value} onChange={(event) => onChange(documents.find((doc) => doc.id === event.target.value) ?? picked.data)}>
      <MenuItem value="" disabled>请选择文档</MenuItem>
      {value && !documents.some((doc) => doc.id === value) && <MenuItem value={value}>{picked.data ? documentName(picked.data) : value}</MenuItem>}
      {documents.map((doc) => <MenuItem value={doc.id} key={doc.id} sx={{ whiteSpace: 'normal', overflowWrap: 'anywhere' }}>{documentName(doc)}</MenuItem>)}
    </TextField>
    {list.data && <Pagination page={page} size={limit} total={list.data.total} onChange={setPage} />}
  </Stack>;
}
