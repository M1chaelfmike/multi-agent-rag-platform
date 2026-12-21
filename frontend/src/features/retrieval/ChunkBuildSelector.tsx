import { MenuItem, Stack, TextField, Typography } from '@mui/material';
import type { BuildFreshness, ChunkBuildOption } from '../../api/v5Retrieval';

type Build = ChunkBuildOption | BuildFreshness;

export function buildNames(builds: Build[]) {
  const strategies = builds.map(build => 'strategy_display_name' in build
    ? build.strategy_display_name : build.label.split(' · ')[0]);
  return strategies.map((name, index) => {
    if (strategies.indexOf(name) === strategies.lastIndexOf(name)) return name;
    const number = strategies.slice(0, index + 1).filter(item => item === name).length;
    return `${name}（${number}）`;
  });
}

export function ChunkBuildSelector({
  builds, value, onChange, disabled,
}: {
  builds: Build[];
  value: string;
  onChange: (value: string) => void;
  disabled?: boolean;
}) {
  const names = buildNames(builds);
  return (
    <TextField
      select
      size="small"
      fullWidth
      label="ChunkBuild"
      value={value}
      disabled={disabled}
      onChange={(event) => onChange(event.target.value)}
      slotProps={{ inputLabel: { shrink: true } }}
    >
      {builds.map((build, index) => {
        const name = names[index];
        const effective = !('is_effective' in build) || build.is_effective;
        return (
          <MenuItem key={build.build_id} value={build.build_id}>
            <Stack minWidth={0} maxWidth="100%">
              <Typography variant="body2" fontWeight={650} noWrap title={name}>{name}</Typography>
              <Typography variant="caption" color="text.secondary">
                {build.chunk_count} 个 Chunk{effective && ' · 当前有效'}
              </Typography>
            </Stack>
          </MenuItem>
        );
      })}
    </TextField>
  );
}
