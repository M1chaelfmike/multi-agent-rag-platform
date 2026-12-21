import { Stack, TextField } from '@mui/material';
import type { Fields, Values } from '../api/chunking';

const labels: Record<string, string> = {
  max_chars: '最大长度（字符）',
  min_tokens: '最小长度（Token）', target_tokens: '目标长度（Token）',
  max_tokens: '最大长度（Token）', overlap_tokens: '强制窗口重叠（Token）',
  chunk_size: '切分长度（字符）', overlap: '重叠长度（字符）',
  token_size: '窗口大小（Token）', token_overlap: '重叠数量（Token）',
};

export const fieldLabel = (name: string) => labels[name] ?? name;
export const builtins = (fields: Fields): Values =>
  Object.fromEntries(Object.entries(fields).map(([name, spec]) => [name, spec.default]));

function issue(fields: Fields, values: Values, name: string) {
  const { minimum, maximum, constraint } = fields[name];
  const value = values[name];
  const bound = constraint?.match(/^less than (\w+)$/)?.[1];
  if (!Number.isSafeInteger(value) || value < minimum || value > maximum)
    return `请输入 ${minimum} 至 ${maximum} 的整数`;
  if (bound && value >= values[bound]) return '必须小于' + fieldLabel(bound);
  if (name === 'min_tokens' && value > values.target_tokens) return '最小长度不能超过目标长度';
  if (name === 'max_tokens' && value < values.target_tokens) return '最大长度不能小于目标长度';
  if (name === 'overlap_tokens' && value >= values.target_tokens) return '重叠必须小于目标长度';
  return '';
}

export const invalid = (fields: Fields, values: Values) =>
  Object.keys(fields).some(name => issue(fields, values, name));

export function ChunkParameters({ fields, values, onChange, disabled }: {
  fields: Fields; values: Values; onChange: (values: Values) => void; disabled?: boolean;
}) {
  return <Stack gap={2.5} pt={1}>
    {Object.entries(fields).map(([name, spec]) => {
      const error = issue(fields, values, name);
      const bound = spec.constraint?.match(/^less than (\w+)$/)?.[1];
      return <TextField key={name} fullWidth label={fieldLabel(name)} type="number" disabled={disabled}
        slotProps={{ htmlInput: { min: spec.minimum, max: spec.maximum, step: 1 } }}
        value={Number.isFinite(values[name]) ? values[name] : ''}
        onChange={e => onChange({ ...values, [name]: e.target.value === '' ? NaN : Number(e.target.value) })}
        error={!!error} helperText={error || (bound
          ? `至少 ${spec.minimum}，且小于${fieldLabel(bound)}`
          : `允许范围 ${spec.minimum}–${spec.maximum}`)} />;
    })}
  </Stack>;
}
