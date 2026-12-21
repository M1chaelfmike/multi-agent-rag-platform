import { useState, type ReactNode } from 'react';
import {
  Alert,
  Box,
  Button,
  Chip,
  IconButton,
  InputAdornment,
  Snackbar,
  Stack,
  TextField,
  Typography,
} from '@mui/material';
import { Icon } from '../../components/ui';
import type { KnowledgeLibraryState } from '../../api/v5Knowledge';

export interface KnowledgeToastNotice {
  severity: 'success' | 'error' | 'info' | 'warning';
  message: string;
  undoLabel?: string;
  onUndo?: () => void;
}

export function KnowledgeToast({
  notice,
  onClose,
}: {
  notice: KnowledgeToastNotice | null;
  onClose: () => void;
}) {
  return <Snackbar
    open={Boolean(notice)}
    autoHideDuration={5000}
    onClose={(_, reason) => {
      if (reason !== 'clickaway') onClose();
    }}
    anchorOrigin={{ vertical: 'top', horizontal: 'center' }}
    sx={{ mt: { xs: 6, sm: 7 } }}
  >
    <Alert
      severity={notice?.severity ?? 'info'}
      variant="filled"
      sx={{ minWidth: 280, maxWidth: 520, alignItems: 'center' }}
      action={notice && <Stack direction="row" alignItems="center" gap={0.25}>
        {notice.onUndo && <Button
          color="inherit"
          size="small"
          onClick={() => {
            notice.onUndo?.();
            onClose();
          }}
        >{notice.undoLabel ?? '撤销'}</Button>}
        <IconButton
          size="small"
          color="inherit"
          aria-label="关闭提示"
          onClick={onClose}
        >
          <Icon name="close" size={16} />
        </IconButton>
      </Stack>}
    >
      {notice?.message}
    </Alert>
  </Snackbar>;
}

export const knowledgeKeys = {
  root: (principalId: string) => ['v5-knowledge', principalId] as const,
  ownerOptions: (principalId: string, query = '') =>
    ['v5-knowledge', principalId, 'owner-options', query] as const,
  libraries: (
    principalId: string,
    page: number,
    query: string,
    ownerId: string,
    ownerStatus: string,
    lifecycle: string,
    visibility: string,
    confidentiality: string,
    accessScope: string,
  ) => [
    'v5-knowledge', principalId, 'libraries', page, query, ownerId, ownerStatus,
    lifecycle, visibility, confidentiality, accessScope,
  ] as const,
  library: (principalId: string, kbId: string) =>
    ['v5-knowledge', principalId, 'library', kbId] as const,
  documents: (principalId: string, kbId: string, page: number, query: string, fileType: string) =>
    ['v5-knowledge', principalId, 'documents', kbId, page, query, fileType] as const,
  members: (principalId: string, kbId: string) =>
    ['v5-knowledge', principalId, 'members', kbId] as const,
  memberOptions: (principalId: string, kbId: string, query = '') =>
    ['v5-knowledge', principalId, 'member-options', kbId, query] as const,
  documentCount: (principalId: string, kbId: string) =>
    ['v5-knowledge', principalId, 'document-count', kbId] as const,
  assetsRoot: (principalId: string) =>
    ['v5-private-assets', principalId] as const,
  assets: (principalId: string, kbId: string, page: number, query: string) =>
    ['v5-private-assets', principalId, 'list', kbId, page, query] as const,
};

const stateDetails: Record<KnowledgeLibraryState, { label: string; color: 'success' | 'default' | 'warning' | 'error' }> = {
  active: { label: '正常', color: 'success' },
  archived: { label: '停用', color: 'default' },
  deleting: { label: '删除中', color: 'warning' },
  gone: { label: '已删除', color: 'error' },
};

export function knowledgeStateLabel(state: KnowledgeLibraryState) {
  return stateDetails[state]?.label ?? state;
}

export function KnowledgeStateChip({ state }: { state: KnowledgeLibraryState }) {
  const details = stateDetails[state] ?? { label: state, color: 'default' as const };
  return <Chip size="small" color={details.color} variant={state === 'archived' ? 'outlined' : 'filled'} label={details.label} />;
}

export function KnowledgeSearchField({
  label,
  placeholder,
  initialValue,
  onSearch,
  ariaLabel,
  leadingIcon = false,
}: {
  label: string;
  placeholder: string;
  initialValue: string;
  onSearch: (value: string) => void;
  ariaLabel: string;
  leadingIcon?: boolean;
}) {
  const [term, setTerm] = useState(initialValue);
  const submit = () => onSearch(term.trim());
  return <Box
    component="form"
    className="kb-search-field"
    onSubmit={(event) => {
      event.preventDefault();
      submit();
    }}
    sx={{ flexGrow: 1, minWidth: 0 }}
  >
    <TextField
      fullWidth
      size={leadingIcon ? 'small' : undefined}
      label={label}
      placeholder={placeholder}
      value={term}
      onChange={(event) => setTerm(event.target.value)}
      onKeyDown={(event) => {
        if (event.key === 'Enter') {
          event.preventDefault();
          submit();
        }
      }}
      slotProps={{
        htmlInput: { maxLength: 255 },
        input: {
          [leadingIcon ? 'startAdornment' : 'endAdornment']: <InputAdornment position={leadingIcon ? 'start' : 'end'}>
            <IconButton type="submit" size="small" edge={leadingIcon ? 'start' : 'end'} aria-label={ariaLabel}>
              <Icon name="search" size={17} />
            </IconButton>
          </InputAdornment>,
        },
      }}
    />
  </Box>;
}

export const visibilityLabels = {
  private: '私有',
  public: '公开',
} as const;

export function confidentialityLabel(value: boolean) {
  return value ? '保密' : '普通';
}

export function DetailRow({ label, children }: { label: string; children: ReactNode }) {
  return <Stack direction={{ xs: 'column', sm: 'row' }} justifyContent="space-between" gap={{ xs: 0.25, sm: 2 }}>
    <Typography variant="body2" color="text.secondary">{label}</Typography>
    <Typography component="div" variant="body2" textAlign={{ xs: 'left', sm: 'right' }} className="wrap">{children}</Typography>
  </Stack>;
}

export function ownerLabel(ownerDisplay: string | null | undefined) {
  const value = ownerDisplay?.trim();
  if (!value || /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i.test(value)) {
    return '未知账号';
  }
  return value;
}
