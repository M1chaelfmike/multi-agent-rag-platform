import { useState } from 'react';
import { Alert, Box, MenuItem, Stack, TextField, Typography } from '@mui/material';
import type { RetrievalExecution, RetrievalMode, RetrievalOptions, RetrievalParameters } from '../../api/v5Retrieval';

export const modeNames = { dense: 'Dense · 向量', lexical: 'Lexical · 关键词', hybrid: 'Hybrid · 混合' };
export const limitField = { dense: 'dense_top_k', lexical: 'lexical_top_k', hybrid: 'fusion_top_k' } as const;
const limits = { dense_top_k: 100, lexical_top_k: 100, fusion_top_k: 100, top_n: 100, rrf_k: 1000 };
type Limit = keyof typeof limits;
const labels = { dense_top_k: 'Dense TopK', lexical_top_k: 'Lexical TopK', fusion_top_k: '融合 TopK', top_n: 'TopN', rrf_k: 'RRF k' };
const invalid = (name: Limit, value: number) => !Number.isInteger(value) || value < 1 || value > limits[name];
const invalidScore = (score: number | null) => score !== null && !(score >= 0 && score <= 1);
export const parameterError = (values: RetrievalParameters, modes: RetrievalMode[]) =>
  (Object.keys(limits) as Limit[]).some(name => invalid(name, values[name])) ||
  modes.some(mode => values.top_n > values[limitField[mode]]) || invalidScore(values.min_rerank_score);

export function ParameterFields({ values, onChange, modes, disabled, settings = false }: {
  values: RetrievalParameters;
  onChange: (v: Partial<RetrievalParameters>) => void;
  modes: RetrievalMode[];
  disabled: boolean;
  settings?: boolean;
}) {
  const fields: Limit[] = settings || modes.includes('hybrid')
    ? ['dense_top_k', 'lexical_top_k', 'fusion_top_k', 'rrf_k', 'top_n'] : [limitField[modes[0]], 'top_n'];
  const relation = modes.some(mode => values.top_n > values[limitField[mode]]);
  return <Box display="grid" gap={1.5} gridTemplateColumns="repeat(auto-fit,minmax(min(138px,100%),1fr))">
    {fields.map(name => {
      const error = invalid(name, values[name]) ? '需为 1–' + limits[name] + ' 的整数'
        : name === 'top_n' && relation ? 'TopN 不得大于 TopK' : undefined;
      return <TextField key={name} label={labels[name]} size="small" type="number"
        value={Number.isFinite(values[name]) ? values[name] : ''} disabled={disabled}
        onChange={e => onChange({ [name]: e.target.value === '' ? NaN : Number(e.target.value) })}
        error={!!error} helperText={error} slotProps={{ htmlInput: { min: 1, max: limits[name], step: 1 } }} />;
    })}
    {(settings || values.rerank) && <TextField size="small" type="number" label="最低重排分" disabled={disabled}
      error={invalidScore(values.min_rerank_score)} value={values.min_rerank_score ?? ''}
      onChange={e => onChange({ min_rerank_score: e.target.value === '' ? null : Number(e.target.value) })}
      helperText="0–1，可留空，仅重排成功时生效" slotProps={{ htmlInput: { min: 0, max: 1, step: 'any' } }} />}
  </Box>;
}

export function useRetrievalControls(options: RetrievalOptions | undefined, available: boolean) {
  const [selection, setMode] = useState<RetrievalMode>();
  const [draft, setDraft] = useState<Partial<RetrievalParameters>>({});
  const modes: RetrievalMode[] = options?.modes ?? ['dense'];
  const mode = selection ?? options?.defaults?.default_mode ?? modes[0] ?? 'dense';
  const initial = options?.defaults;
  const values = {
    dense_top_k: initial?.dense_top_k ?? 10, lexical_top_k: initial?.lexical_top_k ?? 10,
    fusion_top_k: initial?.fusion_top_k ?? 10, rrf_k: initial?.rrf_k ?? 60, top_n: initial?.top_n ?? 10,
    min_rerank_score: initial?.min_rerank_score ?? null, ...draft,
    rerank: available && (draft.rerank ?? initial?.rerank ?? true),
  };
  const top_k = values[limitField[mode]];
  const params = options?.modes ? { ...values, mode, top_k }
    : { top_k, top_n: values.top_n, rerank: values.rerank };
  const change = (patch: Partial<RetrievalParameters>) => setDraft(old => ({ ...old, ...patch }));
  const controls = (disabled: boolean) => modes.length ? <>
    {options?.modes && <TextField select size="small" fullWidth label="检索模式" value={modes.includes(mode) ? mode : ''}
      disabled={disabled} onChange={event => {
        setMode(event.target.value as RetrievalMode);
        setDraft(old => ({ rerank: old.rerank }));
      }}
      helperText={mode === 'lexical' ? '仅使用词项召回，启用重排时仍会调用重排模型。'
        : mode === 'hybrid' ? '按两路排名融合，融合 TopK 限制重排前候选数量。' : undefined}>
      {modes.map(item => <MenuItem key={item} value={item}>{modeNames[item]}</MenuItem>)}
    </TextField>}
    <ParameterFields values={options?.modes ? values : { ...values, rerank: false }}
      modes={[mode]} disabled={disabled} onChange={change} />
  </> : <Alert severity="warning">暂无开放的检索模式。</Alert>;
  return { params, controls, mode, valid: modes.includes(mode) && !parameterError(values, [mode]),
    setRerank: (rerank: boolean) => change({ rerank }), reset: () => { setMode(undefined); setDraft({}); } };
}

export function ExecutionStatus({ result }: { result: RetrievalExecution }) {
  const d = result.diagnostics?.timings_ms ? result.diagnostics : undefined;
  return <Stack gap={1} sx={{ overflowWrap: 'anywhere' }}>
    {result.actual_mode && <Typography variant="body2">实际模式 · {modeNames[result.actual_mode]}
      {d?.timings_ms.total != null && ' · ' + d.timings_ms.total.toFixed(1) + ' ms'}</Typography>}
    {result.degraded_reason && <Alert severity="warning">检索降级 · {result.degraded_reason}</Alert>}
    {result.insufficient_evidence && <Alert severity="info">证据不足。请调整查询内容或检查可检索的文档范围。</Alert>}
    {d && <Box component="details" typography="body2" color="text.secondary">
      <summary>候选数量与耗时</summary>
      <div>重复 {d.duplicates} · 截断前 {d.before_limit} · 截断后 {d.after_limit}</div>
      {Object.entries(d.timings_ms).map(([name, ms]) => <div key={name}>{name} · {ms.toFixed(1)} ms</div>)}
    </Box>}
  </Stack>;
}
