import { useState } from 'react';
import { useMutation, useQueryClient } from '@tanstack/react-query';
import { Button, Dialog, DialogActions, DialogContent, DialogTitle, MenuItem, Stack, TextField, Typography } from '@mui/material';
import { processingRunsApi } from '../../api/processingRuns';
import type { CaptionLanguage, ProcessingRun } from '../../api/types';
import { ModelSelector, modelKey, modelLabel } from '../../components/ModelSelector';
import { ErrorState } from '../../components/ui';
import { scope, useModelChoices } from '../../hooks/useQueries';

const languages: Record<CaptionLanguage, string> = { auto: '跟随原文', en: '英文', zh: '简体中文' };

export function RegenerateCaptions({ run, onClose, onQueued }: {
  run: ProcessingRun; onClose: () => void; onQueued: (id: string) => void;
}) {
  const models = useModelChoices();
  const client = useQueryClient();
  const [model, setModel] = useState('');
  const [language, setLanguage] = useState<CaptionLanguage>('auto');
  const [requestId, setRequestId] = useState(() => crypto.randomUUID());
  const options = models.data?.models.filter((item) => item.purpose === 'vlm_caption' && item.enabled) ?? [];
  const currentModel = run.model_config;
  const selected = model ? options.find((item) => modelKey(item) === model)
    : options.find((item) => currentModel && modelKey(item) === modelKey(currentModel)) ?? options.find((item) => item.default) ?? options[0];
  const submit = useMutation({
    mutationFn: () => {
      if (!selected) throw new Error('请选择 VLM 模型。');
      return processingRunsApi.regenerateCaptions(run.id, {
        provider: selected.provider, model: selected.model, language, request_id: requestId,
      });
    },
    onSuccess: ({ run_id }) => {
      void client.invalidateQueries({ queryKey: scope.runs });
      void client.invalidateQueries({ queryKey: scope.documents });
      onQueued(run_id);
    },
  });
  const newRequest = () => {
    submit.reset();
    setRequestId(crypto.randomUUID());
  };
  return <Dialog open onClose={submit.isPending ? undefined : onClose} fullWidth maxWidth="sm">
    <DialogTitle>重新生成图片解读</DialogTitle>
    <DialogContent>
      <Stack gap={2} pt={0.5}>
        <Typography className="wrap">根据此处理版本中已解析的 {run.caption_regeneration_image_count} 张图片生成新的解读。完成后可在「处理版本」中切换查看。</Typography>
        {currentModel && <Typography color="text.secondary" variant="body2" className="wrap">原 VLM · {modelLabel(currentModel)}</Typography>}
        <ModelSelector purpose="vlm_caption" label="VLM Provider / Model" value={selected ? modelKey(selected) : ''} disabled={submit.isPending}
          onChange={(key) => { setModel(key); newRequest(); }} />
        <TextField select fullWidth label="解读语言" value={language} disabled={submit.isPending}
          onChange={(event) => { setLanguage(event.target.value as CaptionLanguage); newRequest(); }}>
          {Object.entries(languages).map(([value, label]) => <MenuItem key={value} value={value}>{label}</MenuItem>)}
        </TextField>
        {submit.isError && <ErrorState error={submit.error} />}
      </Stack>
    </DialogContent>
    <DialogActions>
      <Button onClick={onClose} disabled={submit.isPending}>取消</Button>
      <Button variant="contained" disabled={!selected || selected.status === 'unavailable' || submit.isPending} onClick={() => submit.mutate()}>
        {submit.isPending ? '正在提交…' : '提交重新生成'}
      </Button>
    </DialogActions>
  </Dialog>;
}
