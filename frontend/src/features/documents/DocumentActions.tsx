import { useState } from 'react';
import { useMutation, useQueryClient } from '@tanstack/react-query';
import { Button, Dialog, DialogActions, DialogContent, DialogTitle, Stack, TextField, Typography } from '@mui/material';
import { documentsApi } from '../../api/documents';
import type { LibraryDocument } from '../../api/types';
import { ConfirmDialog, ErrorState } from '../../components/ui';
import { scope } from '../../hooks/useQueries';
import { DocumentSelector, documentName } from './DocumentSelector';

export function EditDocument({ document, onClose }: { document: LibraryDocument; onClose: () => void }) {
  const [title, setTitle] = useState(document.title ?? '');
  const [language, setLanguage] = useState(document.language ?? '');
  const [doi, setDoi] = useState(document.doi ?? '');
  const client = useQueryClient();
  const save = useMutation({ mutationFn: () => documentsApi.update(document.id, {
    title: title.trim() || null, language: language.trim() || null, doi: doi.trim() || null,
  }), onSuccess: (result) => {
    client.setQueryData([...scope.documents, 'detail', document.id], result);
    void client.invalidateQueries({ queryKey: scope.documents });
    void client.invalidateQueries({ queryKey: scope.runs });
    onClose();
  } });
  return <Dialog open onClose={save.isPending ? undefined : onClose} fullWidth maxWidth="sm">
    <DialogTitle>编辑文档信息</DialogTitle>
    <Stack component="form" onSubmit={(event) => { event.preventDefault(); save.mutate(); }}>
      <DialogContent><Stack gap={2}>
        <TextField label="标题" value={title} onChange={(event) => setTitle(event.target.value)} inputProps={{ maxLength: 1000 }} />
        <TextField label="语言" value={language} onChange={(event) => setLanguage(event.target.value)} inputProps={{ maxLength: 16 }} />
        <TextField label="DOI" value={doi} onChange={(event) => setDoi(event.target.value)} inputProps={{ maxLength: 255 }} />
        {save.isError && <ErrorState error={save.error} />}
      </Stack></DialogContent>
      <DialogActions><Button onClick={onClose} disabled={save.isPending}>取消</Button><Button type="submit" variant="contained" disabled={save.isPending}>保存文档</Button></DialogActions>
    </Stack>
  </Dialog>;
}
export function AttachDocument({ kbId, onClose }: { kbId: string; onClose: () => void }) {
  const [id, setId] = useState('');
  const client = useQueryClient();
  const add = useMutation({ mutationFn: () => documentsApi.attach(kbId, id), onSuccess: () => {
    void client.invalidateQueries({ queryKey: [...scope.documents, 'list', kbId] });
    void client.invalidateQueries({ queryKey: [...scope.documents, 'count', kbId] });
    void client.invalidateQueries({ queryKey: [...scope.documents, 'membership', kbId, id] });
    void client.invalidateQueries({ queryKey: scope.embedding(kbId) });
    void client.invalidateQueries({ queryKey: scope.indexes(kbId) });
    void client.invalidateQueries({ queryKey: ['studio', 'indexed-count'] });
    onClose();
  } });
  return <Dialog open onClose={add.isPending ? undefined : onClose} fullWidth maxWidth="sm">
    <DialogTitle>添加已有文档</DialogTitle><DialogContent><Stack gap={1.5} mt={0.5}>
      <DocumentSelector value={id} onChange={(doc) => setId(doc?.id ?? '')} />{add.isError && <ErrorState error={add.error} />}
    </Stack></DialogContent><DialogActions>
      <Button onClick={onClose} disabled={add.isPending}>取消</Button>
      <Button onClick={() => add.mutate()} disabled={!id || add.isPending} variant="contained">添加到知识库</Button>
    </DialogActions>
  </Dialog>;
}
export function DetachDocument({ kbId, document, onClose }: { kbId: string; document: LibraryDocument; onClose: () => void }) {
  const client = useQueryClient();
  const detach = useMutation({ mutationFn: () => documentsApi.detach(kbId, document.id), onSuccess: () => {
    void client.invalidateQueries({ queryKey: [...scope.documents, 'list', kbId] });
    void client.invalidateQueries({ queryKey: [...scope.documents, 'count', kbId] });
    void client.invalidateQueries({ queryKey: [...scope.documents, 'membership', kbId, document.id] });
    void client.invalidateQueries({ queryKey: scope.indexes(kbId) });
    void client.invalidateQueries({ queryKey: scope.embedding(kbId) });
    void client.invalidateQueries({ queryKey: ['studio', 'indexed-count'] });
    onClose();
  } });
  return <ConfirmDialog title="移出知识库" detail={<Typography className="wrap">将「{documentName(document)}」移出当前知识库。文件、全局文档与处理历史仍然保留。</Typography>}
    danger confirm="解除关联" pending={detach.isPending} error={detach.error} onClose={onClose} onConfirm={() => detach.mutate()} />;
}
