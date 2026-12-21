import { useRef, useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import {
  Accordion, AccordionDetails, AccordionSummary, Alert, Box, Button, Checkbox, Dialog, DialogActions, DialogContent, DialogTitle, FormControlLabel,
  LinearProgress, Stack, Step, StepLabel, Stepper, TextField, Typography,
} from '@mui/material';
import { Link } from 'react-router-dom';
import { api } from '../../api/client';
import { documentsApi } from '../../api/documents';
import type { KnowledgeBase, UploadResult } from '../../api/types';
import { ModelSelector, modelKey, modelLabel } from '../../components/ModelSelector';
import { ActionIconButton, ErrorState, Icon, QueryStatus, fileSize } from '../../components/ui';
import { scope, useEmbedding, useModelChoices } from '../../hooks/useQueries';

export function UploadWizard({ kb, onClose, onReturn }: { kb: KnowledgeBase; onClose: () => void; onReturn: () => void }) {
  const [step, setStep] = useState(0);
  const [files, setFiles] = useState<File[]>([]);
  const [validation, setValidation] = useState('');
  const [model, setModel] = useState('');
  const [concurrency, setConcurrency] = useState('');
  const [retries, setRetries] = useState('');
  const [autoIndex, setAutoIndex] = useState(false);
  const [progress, setProgress] = useState<number>();
  const [result, setResult] = useState<UploadResult>();
  const [dragging, setDragging] = useState(false);
  const picker = useRef<HTMLInputElement>(null);
  const client = useQueryClient();
  const models = useModelChoices();
  const state = useEmbedding(kb.id);
  const limits = useQuery({ queryKey: ['studio', 'upload-limits'], queryFn: ({ signal }) => api<{
    max_files: number; max_size_mb: number; auto_index_supported?: boolean;
  }>('/studio/upload-limits', { signal }) });
  const autoIndexAvailable = Boolean(limits.data?.auto_index_supported);
  const caption = models.data?.models.filter((item) => item.purpose === 'vlm_caption' && item.enabled) ?? [];
  const selected = model ? caption.find((item) => modelKey(item) === model) : caption.find((item) => item.default) ?? caption[0];
  const validInt = (value: string, low: number, high: number) => !value || (Number.isInteger(Number(value)) && Number(value) >= low && Number(value) <= high);
  const configValid = validInt(concurrency, 1, 8) && validInt(retries, 0, 4);
  const upload = useMutation({
    mutationFn: () => {
      if (!selected) throw new Error('请选择 VLM 模型。');
      setProgress(undefined);
      return documentsApi.upload(kb.id, files, { provider: selected.provider, model: selected.model,
        concurrency: concurrency ? Number(concurrency) : undefined, retries: retries ? Number(retries) : undefined },
      setProgress, { autoIndex: autoIndex && autoIndexAvailable });
    },
    onSuccess: (data) => {
      setResult(data);
      void client.invalidateQueries({ queryKey: scope.documents });
      void client.invalidateQueries({ queryKey: scope.runs });
    },
  });
  const addFiles = (incoming: File[]) => {
    const all = [...files];
    const errors: string[] = [];
    // The server revalidates limits using the active deployment configuration.
    for (const file of incoming) {
      if (!/\.pdf$/i.test(file.name) || !file.size) { errors.push(file.name + ' 不是有效的非空 PDF。'); continue; }
      if (limits.data && file.size > limits.data.max_size_mb * 1024 * 1024) { errors.push(file.name + ' 超过大小限制。'); continue; }
      if (all.some((item) => item.name === file.name && item.size === file.size && item.lastModified === file.lastModified)) continue;
      if (limits.data && all.length >= limits.data.max_files) { errors.push('已达到每批文件数量上限。'); break; }
      all.push(file);
    }
    setFiles(all);
    setValidation(errors.join('\n'));
  };
  return <Dialog open onClose={upload.isPending ? undefined : onClose} fullWidth maxWidth="sm">
    <DialogTitle>上传 PDF</DialogTitle>
    <DialogContent dividers>
      {result ? <Stack gap={1.5}>
        <Alert severity="success">已接收 {result.total_documents} 份 PDF 并提交处理。关闭向导后，任务仍会在后台执行。</Alert>
        <Button component={Link} to={'/tasks?kb=' + kb.id} onClick={onClose} sx={{ alignSelf: 'flex-start' }} variant="outlined">查看任务中心</Button>
      </Stack> : <Stack gap={2.5}>
        <Stepper activeStep={step} alternativeLabel>{['选择文件', '配置模型', '检查并提交'].map((label) => <Step key={label}><StepLabel>{label}</StepLabel></Step>)}</Stepper>
        {step === 0 && <>
          <Box onDragOver={(event) => { event.preventDefault(); setDragging(true); }} onDragLeave={() => setDragging(false)}
            onDrop={(event) => { event.preventDefault(); setDragging(false); addFiles(Array.from(event.dataTransfer.files)); }}
            sx={{ border: '1px dashed', borderColor: dragging ? 'primary.main' : 'divider', bgcolor: dragging ? '#eeecff' : '#fafbfe', borderRadius: 2, p: 3 }}>
            <Stack gap={1} alignItems="center" textAlign="center">
              <Icon name="upload" size={24} /><Typography fontWeight={700}>拖拽 PDF 到这里</Typography>
              <input type="file" multiple accept=".pdf,application/pdf" hidden ref={picker} aria-label="选择 PDF" onChange={(event) => {
                addFiles(Array.from(event.target.files ?? [])); event.target.value = '';
              }} />
              <Button onClick={() => picker.current?.click()} variant="outlined">选择 PDF</Button>
              {limits.data && <Typography variant="caption" color="text.secondary">每批最多 {limits.data.max_files} 个，单个文件最多 {limits.data.max_size_mb} MB</Typography>}
            </Stack>
          </Box>
          {limits.isError && <Alert severity="info">当前无法读取上传限制。文件大小和数量由服务端校验。</Alert>}
          {validation && <Alert severity="warning" sx={{ whiteSpace: 'pre-line' }}>{validation}</Alert>}
          {files.map((file, index) => <Stack key={file.name + file.size} direction="row" gap={1.25} alignItems="center">
            <Icon name="document" size={17} /><Typography className="wrap" flex={1}>{file.name}</Typography><Typography variant="caption" flexShrink={0}>{fileSize(file.size)}</Typography>
            <ActionIconButton icon="close" iconSize={16} label={'移除 ' + file.name} onClick={() => setFiles((previous) => previous.filter((_, i) => i !== index))} />
          </Stack>)}
        </>}
        {step === 1 && <>
          <TextField label="目标知识库" value={kb.name} slotProps={{ input: { readOnly: true } }} />
          <ModelSelector purpose="vlm_caption" label="VLM Provider / Model" value={selected ? modelKey(selected) : ''} onChange={setModel} />
          <QueryStatus query={state} />
          {state.data && <Typography color="text.secondary">知识库 Embedding · {modelLabel(state.data.binding)}</Typography>}
          <FormControlLabel control={<Checkbox checked={autoIndex && autoIndexAvailable} disabled={!autoIndexAvailable}
            onChange={(event) => setAutoIndex(event.target.checked)} />} label="解析完成后自动创建向量索引" />
          {!autoIndexAvailable && <Typography variant="caption" color="text.secondary">当前后端未启用自动索引。</Typography>}
          {autoIndex && autoIndexAvailable && !state.data?.binding && <Alert severity="info">任务会等待知识库设置 Embedding 绑定。</Alert>}
          {autoIndex && autoIndexAvailable && state.data?.binding && state.data?.availability && !state.data.availability.embedding.available && (
            <Alert severity="error">
              知识库绑定的 Embedding 模型当前不可用（{state.data.availability.embedding.code ?? '异常'}），开启自动索引将在后端预检阶段被拒绝。
            </Alert>
          )}
          <Accordion disableGutters variant="outlined">
            <AccordionSummary expandIcon={<Icon name="chevron" size={14} />}>高级选项</AccordionSummary>
            <AccordionDetails><Stack direction={{ xs: 'column', sm: 'row' }} gap={1.5}>
              <TextField fullWidth type="number" label="并发" placeholder="服务端默认" value={concurrency} error={!validInt(concurrency, 1, 8)} onChange={(event) => setConcurrency(event.target.value)} inputProps={{ min: 1, max: 8 }} />
              <TextField fullWidth type="number" label="单图重试" placeholder="服务端默认" value={retries} error={!validInt(retries, 0, 4)} onChange={(event) => setRetries(event.target.value)} inputProps={{ min: 0, max: 4 }} />
            </Stack></AccordionDetails>
          </Accordion>
        </>}
        {step === 2 && <Stack gap={1}>
          <Typography fontWeight={700}>{files.length} 个 PDF → {kb.name}</Typography>
          <Typography className="wrap">VLM · {modelLabel(selected)}</Typography>
          <Typography>并发 {concurrency || '默认'} · 单图重试 {retries || '默认'}</Typography>
          <Typography className="wrap">Embedding · {state.data ? modelLabel(state.data.binding) : '读取失败'}</Typography>
          <Alert severity="info">{autoIndex && autoIndexAvailable ? 'Worker 将在解析完成后接续向量索引。可在处理版本或任务中心查看进度。'
            : 'PDF 处理完成后，可在文档的「向量索引」中选择处理版本并创建索引。'}</Alert>
          {upload.isPending && <Stack gap={0.75}><LinearProgress variant={progress === undefined ? 'indeterminate' : 'determinate'} value={progress} />
            <Typography variant="caption" role="status">{progress === 100 ? '文件已发送，等待服务端确认入队…' : '正在上传' + (progress === undefined ? '…' : ' ' + Math.floor(progress) + '%')}</Typography></Stack>}
          {upload.isError && <ErrorState error={upload.error} />}
        </Stack>}
      </Stack>}
    </DialogContent>
    <DialogActions>
      <Button onClick={result ? onReturn : onClose} disabled={upload.isPending}>{result ? '返回文档列表' : '取消'}</Button>
      {!result && <>
        {step > 0 && <Button onClick={() => setStep(step - 1)} disabled={upload.isPending}>上一步</Button>}
        {step < 2 ? <Button variant="contained" onClick={() => setStep(step + 1)} disabled={step === 0 ? !files.length : !selected || selected.status === 'unavailable' || !configValid}>下一步</Button>
          : <Button variant="contained" onClick={() => upload.mutate()} disabled={upload.isPending}>提交上传</Button>}
      </>}
    </DialogActions>
  </Dialog>;
}
