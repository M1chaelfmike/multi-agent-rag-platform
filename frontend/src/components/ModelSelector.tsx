import { MenuItem, Stack, TextField, Typography } from '@mui/material';
import { Link } from 'react-router-dom';
import { useModelChoices } from '../hooks/useQueries';
import { canManageSystem, useAuth } from '../hooks/useAuth';
import type { ModelSelection, Provider, Purpose, RegisteredModel } from '../api/types';
import { ModelVerifyButton } from '../features/models/ModelVerifyButton';
import { QueryStatus, StatusChip } from './ui';

export const providerLabel = (provider: Provider) => provider === 'local' ? 'Local' : provider === 'cloud' ? 'Cloud' : 'DeepSeek';
export const providerFullLabel = (provider: Provider) => provider === 'local' ? 'Local LlamaSwap' : provider === 'cloud' ? 'SiliconFlow' : 'DeepSeek';
export const modelLabel = (model?: ModelSelection | null) => model ? providerLabel(model.provider) + ' / ' + model.model : '未绑定';
export const modelKey = (model: ModelSelection) => model.provider + ':' + model.model;

export function ModelProbe({ model }: { model: RegisteredModel }) {
  const canManage = canManageSystem(useAuth());
  if (canManage && model.id) {
    return <ModelVerifyButton model={model} canManage />;
  }
  return canManage && (
    <Typography variant="caption" color="text.secondary">
      前往 <Link to="/models">模型中心</Link> 主动验证
    </Typography>
  );
}

export function ModelSelector({ purpose, value, onChange, disabled, label = '模型' }: {
  purpose: Purpose; value: string; onChange: (key: string) => void; disabled?: boolean; label?: string;
}) {
  const query = useModelChoices();
  const options = query.data?.models.filter((model) => model.purpose === purpose) ?? [];
  const picked = options.find((option) => modelKey(option) === value);
  return (
    <Stack gap={1.25}>
      <QueryStatus query={query} />
      <TextField
        select
        label={label}
        value={picked ? value : ''}
        onChange={(event) => onChange(event.target.value)}
        fullWidth
        disabled={disabled || !options.length}
      >
        <MenuItem value="" disabled>请选择模型</MenuItem>
        {options.map((model) => (
          <MenuItem
            key={model.id ?? modelKey(model)}
            value={modelKey(model)}
            disabled={!model.enabled}
            sx={{ whiteSpace: 'normal', overflowWrap: 'anywhere' }}
          >
            {modelLabel(model)}{model.display_name && model.display_name !== model.model ? `（${model.display_name}）` : ''}
          </MenuItem>
        ))}
      </TextField>
      {picked && (
        <Stack direction="row" alignItems="center" gap={1} flexWrap="wrap">
          <StatusChip value={picked.status} />
          <ModelProbe key={picked.id ?? modelKey(picked)} model={picked} />
          {picked.error && <Typography variant="caption" color="error" className="wrap">{picked.error}</Typography>}
        </Stack>
      )}
    </Stack>
  );
}
