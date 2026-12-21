import { useState, type ComponentProps, type ReactNode } from 'react';
import { Box, Divider, Menu, MenuItem, Paper, Stack, Tooltip, Typography } from '@mui/material';
import { ActionIconButton, Icon } from './ui';

type IconName = ComponentProps<typeof Icon>['name'];

export function ResourceFilters({ children, onClear, testId }: {
  children: ReactNode;
  onClear: () => void;
  testId?: string;
}) {
  return <Paper variant="outlined" data-testid={testId} sx={{
    p: 2, mb: 2, display: 'flex', alignItems: 'center', flexWrap: 'wrap', gap: 1.5,
    '& > :first-child': { flex: '2 1 240px', minWidth: 0 },
    '& > .MuiFormControl-root:not(:first-child), & > .MuiAutocomplete-root': {
      flex: '1 1 144px', minWidth: 0, maxWidth: { md: 190 },
    },
    '& .MuiOutlinedInput-root': { height: 40 },
  }}>
    {children}
    <ActionIconButton icon="refresh" label="清空筛选" tooltip="清空筛选" onClick={onClear} />
  </Paper>;
}

export function ResourceGrid({ children, libraries = false }: { children: ReactNode; libraries?: boolean }) {
  return <Box className={libraries ? 'kb-card-grid' : undefined} sx={{
    display: 'grid', gap: 2, mb: 2, gridAutoRows: 'auto',
    gridTemplateColumns: `repeat(auto-fill, minmax(min(100%, ${libraries ? 304 : 368}px), 1fr))`,
  }}>{children}</Box>;
}

export function ResourceIndicator({ icon, label, tone }: {
  icon: IconName;
  label: string;
  tone: 'public' | 'private' | 'confidential' | 'inactive';
}) {
  return <Tooltip title={label} arrow describeChild>
    <Box component="span" role="img" aria-label={label} tabIndex={0}
      className={`kb-card-property-icon ${tone}`}>
      <Icon name={icon} size={16} />
    </Box>
  </Tooltip>;
}

const dateFormat = new Intl.DateTimeFormat('en-CA', {
  year: 'numeric', month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit', hourCycle: 'h23',
});

export function formatResourceTime(value: string) {
  const date = new Date(value);
  if (!value || Number.isNaN(date.getTime())) return '—';
  const parts = Object.fromEntries(dateFormat.formatToParts(date).map(part => [part.type, part.value]));
  return `${parts.year}-${parts.month}-${parts.day} ${parts.hour}:${parts.minute}`;
}

export const twoLines = {
  display: '-webkit-box', WebkitLineClamp: 2, WebkitBoxOrient: 'vertical',
  overflow: 'hidden', overflowWrap: 'anywhere',
} as const;

type Action = {
  label: string;
  icon: IconName;
  danger?: boolean;
  disabled?: boolean;
  run: (anchor: HTMLElement) => void;
};

export function ResourceCard({ name, label, updated, children, actions, onOpen, testId, selection }: {
  name: string;
  label: string;
  updated: string;
  children: ReactNode;
  actions: Action[];
  selection?: ReactNode;
  onOpen: () => void;
  testId?: string;
}) {
  const [anchor, setAnchor] = useState<HTMLElement | null>(null);
  return <Paper variant="outlined" className="kb-card" sx={{
    position: 'relative', display: 'flex', minWidth: 0, minHeight: 178, borderRadius: '12px',
    transition: 'box-shadow 150ms, border-color 150ms',
    '&:hover, &:focus-within': { borderColor: 'primary.light', boxShadow: '0 3px 12px #0f172a0d' },
  }}>
    <Box role="link" aria-label={label} tabIndex={0} data-testid={testId} onClick={onOpen}
      onKeyDown={event => {
        if (event.target === event.currentTarget && (event.key === 'Enter' || event.key === ' ')) {
          event.preventDefault();
          onOpen();
        }
      }}
      sx={{ p: 2, flex: 1, minWidth: 0, display: 'flex', flexDirection: 'column', gap: 1,
        cursor: 'pointer', borderRadius: 'inherit',
        '&:focus-visible': { outline: '2px solid', outlineColor: 'primary.main', outlineOffset: -2 }, '& > :first-child': { pr: 4 } }}>
      {children}
      <Divider />
      <Typography variant="caption" color="text.secondary" pr={selection ? 4 : 0}>更新于 {formatResourceTime(updated)}</Typography>
    </Box>
    {selection && <Box position="absolute" right={10} bottom={7}>{selection}</Box>}
    <ActionIconButton icon="dots" iconSize={19} label={`更多操作 ${name}`} tooltip="更多操作"
      sx={{ position: 'absolute', top: 11, right: 10 }} onClick={event => setAnchor(event.currentTarget)} />
    <Menu open={Boolean(anchor)} anchorEl={anchor} onClose={() => setAnchor(null)}
      anchorOrigin={{ vertical: 'bottom', horizontal: 'right' }}
      transformOrigin={{ vertical: 'top', horizontal: 'right' }}>
      {actions.map(action => <MenuItem key={action.label} disabled={action.disabled}
        sx={{ gap: 1.25, minWidth: 160, minHeight: 38, color: action.danger ? 'error.main' : 'text.primary' }}
        onClick={() => {
          setAnchor(null);
          if (anchor) action.run(anchor);
        }}>
        <Icon name={action.icon} size={16} />{action.label}
      </MenuItem>)}
    </Menu>
  </Paper>;
}

export function ResourceTitle({ name }: { name: string }) {
  return <Tooltip title={name} arrow describeChild>
    <Typography sx={{ ...twoLines, minWidth: 0, fontSize: 15, fontWeight: 650, lineHeight: '21px' }}>
      {name}
    </Typography>
  </Tooltip>;
}

export function ResourceInfo({ children }: { children: ReactNode }) {
  return <Stack direction="row" gap={1} alignItems="center" justifyContent="space-between"
    sx={{ mt: 'auto', fontSize: 13, color: 'text.secondary', minWidth: 0 }}>
    {children}
  </Stack>;
}
