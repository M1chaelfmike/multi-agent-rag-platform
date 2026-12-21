import { Chip, MenuItem, Stack, TextField, Tooltip, Typography } from '@mui/material';
import type { EmbeddingProfileView } from '../../api/v5Retrieval';

export function shortModel(model: string) {
  return model.split('/').pop() || model;
}

export function EmbeddingProfileSelector({ profiles, value, onChange, disabled }: {
  profiles: EmbeddingProfileView[];
  value: string;
  onChange: (key: string) => void;
  disabled: boolean;
}) {
  return (
    <TextField select size="small" label="Embedding 模型" value={value}
      disabled={disabled || !profiles.length} onChange={event => onChange(event.target.value)}
      slotProps={{ inputLabel: { shrink: true } }}>
      {profiles.map(profile => {
        const name = shortModel(profile.model);
        const peers = profiles.filter(item => shortModel(item.model) === name);
        const info = [profile.provider_display_name, profile.model, profile.revision,
          `${profile.dimension} 维`, profile.metric.toUpperCase()].join(' · ');
        return (
          <MenuItem key={profile.profile_key} value={profile.profile_key}>
            <Tooltip title={info} describeChild>
              <Stack direction="row" alignItems="center" gap={1} minWidth={0} maxWidth="100%">
                <Typography variant="body2" noWrap>
                  {peers.length > 1 && `${peers.indexOf(profile) + 1} · `}{name}
                </Typography>
                {profile.is_default && (
                  <Chip size="small" label="默认" sx={{ flexShrink: 0, height: 21, bgcolor: '#EEF2FF', color: '#3730A3' }} />
                )}
              </Stack>
            </Tooltip>
          </MenuItem>
        );
      })}
    </TextField>
  );
}
