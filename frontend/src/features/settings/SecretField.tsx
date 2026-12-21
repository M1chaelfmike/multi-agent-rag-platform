import { useEffect, useState } from 'react';
import { Box, Button, Chip, IconButton, InputAdornment, Stack, TextField, Tooltip, Typography } from '@mui/material';
import { InfoTip } from './ServiceConfigCard';

/** Fixed-length visual mask; never reflects actual server secret length. */
export const FIXED_SECRET_MASK = '••••••••';

const FIXED_MASK_SENTINELS = new Set([
  '••••••••',
  '********',
  '••••••••••••',
  '************',
  '***',
]);
const MAX_SECRET_LENGTH = 4096;

export type CredentialFieldMeta = {
  logical_name: string;
  service: string;
  target: string;
  field_key: string;
  label: string;
  secret_ref: string;
  legacy_secret_ref: string;
  configured: boolean;
  source_kind: string;
  source_name: string;
  required: boolean;
  allow_clear: boolean;
  advanced: boolean;
  pair_group: string | null;
  storage_hint: string;
};

export type SecretDraft =
  | { action: 'unchanged'; editVersion: number }
  | { action: 'replace'; value: string; editVersion: number }
  | { action: 'clear'; confirmClear: boolean; editVersion: number };

export function defaultSecretDraft(): SecretDraft {
  return { action: 'unchanged', editVersion: 0 };
}

export function validateSecretDraft(field: CredentialFieldMeta, draft: SecretDraft): string | null {
  if (draft.action === 'unchanged') return null;
  if (draft.action === 'clear') {
    if (!field.allow_clear) return '该凭据为必填项，不允许清除。';
    if (!draft.confirmClear) return '请先确认清除操作。';
    return null;
  }
  const raw = draft.value;
  if (!raw || !raw.trim()) {
    return '请输入新凭据，或点击「取消」保留现有凭据（空输入不会清除已保存凭据）。';
  }
  if (raw.length > MAX_SECRET_LENGTH) {
    return `凭据长度不能超过 ${MAX_SECRET_LENGTH} 个字符。`;
  }
  if (raw.includes('\0') || raw.includes('\r') || raw.includes('\n')) {
    return '凭据不能包含换行符或空字符。';
  }
  if (FIXED_MASK_SENTINELS.has(raw.trim())) {
    return '不能提交固定掩码占位符，请输入真实新凭据。';
  }
  return null;
}

function EyeIcon({ visible }: { visible: boolean }) {
  return visible ? (
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
      <path d="M17.94 17.94A10.94 10.94 0 0 1 12 20C5 20 1 12 1 12a21.8 21.8 0 0 1 5.06-6.94" />
      <path d="M9.9 4.24A10.94 10.94 0 0 1 12 4c7 0 11 8 11 8a21.8 21.8 0 0 1-3.17 4.49" />
      <line x1="1" y1="1" x2="23" y2="23" />
    </svg>
  ) : (
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
      <path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z" />
      <circle cx="12" cy="12" r="3" />
    </svg>
  );
}

/**
 * Reusable secure credential editor.
 * - Never displays or fetches saved server plaintext.
 * - Keeps typed replacement value strictly in short-lived React memory.
 * - Explicitly distinguishes unchanged / replace / clear (confirmed).
 */
export function SecretField({
  field,
  draft,
  onChange,
  disabled = false,
  externalError = null,
}: {
  field: CredentialFieldMeta;
  draft: SecretDraft;
  onChange: (next: SecretDraft) => void;
  disabled?: boolean;
  externalError?: string | null;
}) {
  const [visible, setVisible] = useState(false);
  const [confirmingClear, setConfirmingClear] = useState(false);

  useEffect(() => {
    if (draft.action !== 'replace') setVisible(false);
    if (draft.action !== 'unchanged') setConfirmingClear(false);
  }, [draft.action]);

  const nextVersion = draft.editVersion + 1;
  const validationError = externalError ?? validateSecretDraft(field, draft);
  const tipLines = [
    `凭据引用：${field.secret_ref}`,
    field.legacy_secret_ref ? `兼容旧引用：${field.legacy_secret_ref}` : '',
    `当前来源：${field.storage_hint}`,
    field.required ? '必填凭据（不可清除）' : '可选凭据（可经确认后清除）',
  ].filter(Boolean).join('\n');

  const handleStartReplace = () => {
    setVisible(false);
    setConfirmingClear(false);
    onChange({ action: 'replace', value: '', editVersion: nextVersion });
  };

  const handleCancel = () => {
    setVisible(false);
    setConfirmingClear(false);
    onChange({ action: 'unchanged', editVersion: nextVersion });
  };

  const handleConfirmClear = () => {
    setVisible(false);
    setConfirmingClear(false);
    onChange({ action: 'clear', confirmClear: true, editVersion: nextVersion });
  };

  return (
    <Box
      data-secret-field={field.logical_name}
      sx={{
        gridColumn: '1 / -1',
        border: '1px solid',
        borderColor: validationError ? 'error.main' : 'divider',
        borderRadius: 1,
        px: 1.5,
        py: 1,
      }}
    >
      <Stack gap={0.75}>
        <Stack direction="row" gap={1} alignItems="center" flexWrap="wrap">
          <Typography variant="body2" fontWeight={600}>{field.label}</Typography>
          <InfoTip text={tipLines} />
          <Chip
            size="small"
            variant="outlined"
            color={field.configured ? 'success' : (field.required ? 'warning' : 'default')}
            label={field.configured ? '已配置' : '未配置'}
          />
          {draft.action === 'replace' && (
            <Chip size="small" color="warning" label="待更新（未应用）" />
          )}
          {draft.action === 'clear' && (
            <Chip size="small" color="error" label="待清除（未应用）" />
          )}
          {draft.action === 'unchanged' && field.configured && (
            <Typography
              component="span"
              variant="body2"
              color="text.secondary"
              aria-label={`${field.label} 已脱敏`}
              sx={{ fontFamily: 'monospace', letterSpacing: 1 }}
            >
              {FIXED_SECRET_MASK}
            </Typography>
          )}
          <Box sx={{ ml: 'auto', display: 'flex', gap: 0.75, flexWrap: 'wrap' }}>
            {draft.action === 'unchanged' ? (
              <>
                <Button size="small" variant="outlined" disabled={disabled} onClick={handleStartReplace}>
                  {field.configured ? '更换' : '设置'}
                </Button>
                {field.allow_clear && field.configured && !confirmingClear && (
                  <Button
                    size="small"
                    color="warning"
                    disabled={disabled}
                    onClick={() => setConfirmingClear(true)}
                  >
                    清除
                  </Button>
                )}
              </>
            ) : (
              <Button size="small" disabled={disabled} onClick={handleCancel}>
                取消
              </Button>
            )}
          </Box>
        </Stack>

        <Typography variant="caption" color="text.secondary">
          凭据引用 {field.secret_ref} · 来源：{field.storage_hint}
        </Typography>

        {draft.action === 'unchanged' && confirmingClear && (
          <Stack
            direction="row"
            gap={1}
            alignItems="center"
            flexWrap="wrap"
            sx={{ pt: 0.5, borderTop: '1px dashed', borderColor: 'divider' }}
          >
            <Typography variant="caption" color="warning.main">
              确认清除 {field.label}？仅在目标服务允许无认证时适用，需宿主机应用并重启后生效。
            </Typography>
            <Button size="small" color="error" variant="contained" disabled={disabled} onClick={handleConfirmClear}>
              确认清除
            </Button>
            <Button size="small" disabled={disabled} onClick={() => setConfirmingClear(false)}>
              取消清除
            </Button>
          </Stack>
        )}

        {draft.action === 'replace' && (
          <TextField
            fullWidth
            size="small"
            disabled={disabled}
            type={visible ? 'text' : 'password'}
            label={`新 ${field.label}`}
            placeholder={`输入新的 ${field.label}（仅用于本次测试，不保存在浏览器）`}
            value={draft.value}
            error={Boolean(validationError)}
            helperText={
              validationError
              ?? '此新凭据仅保存在当前页面内存中用于连接测试，不会写入浏览器本地存储或导出文件。'
            }
            onChange={(event) =>
              onChange({ action: 'replace', value: event.target.value, editVersion: nextVersion })
            }
            slotProps={{
              htmlInput: {
                'aria-label': `${field.label} 新凭据`,
                autoComplete: 'new-password',
                spellCheck: false,
                maxLength: MAX_SECRET_LENGTH,
              },
              input: {
                endAdornment: (
                  <InputAdornment position="end">
                    <Tooltip title={visible ? '隐藏新凭据' : '显示新凭据'} arrow enterTouchDelay={0}>
                      <Box component="span" sx={{ display: 'inline-flex' }}>
                        <IconButton
                          size="small"
                          edge="end"
                          disabled={disabled}
                          aria-label={visible ? '隐藏新凭据' : '显示新凭据'}
                          onClick={() => setVisible((current) => !current)}
                        >
                          <EyeIcon visible={visible} />
                        </IconButton>
                      </Box>
                    </Tooltip>
                  </InputAdornment>
                ),
              },
            }}
          />
        )}

        {draft.action === 'clear' && (
          <Typography variant="caption" color="warning.main">
            已确认标记清除 {field.label}（{field.secret_ref}）。点击「测试连接」将按无该凭据进行测试；实际清除需宿主机应用并重启服务。
          </Typography>
        )}

        {draft.action === 'unchanged' && externalError && (
          <Typography variant="caption" color="error.main">{externalError}</Typography>
        )}
      </Stack>
    </Box>
  );
}
