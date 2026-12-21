import { useRef } from 'react';
import { useMutation, useQueryClient } from '@tanstack/react-query';
import { Button, Stack, Typography } from '@mui/material';
import { modelsApi } from '../../api/models';
import type { ModelFeature, ModelVerifyResponse, RegisteredModel } from '../../api/types';
import { ErrorState } from '../../components/ui';
import { scope } from '../../hooks/useQueries';

export function createRequestId(): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID();
  }
  const bytes = new Uint8Array(16);
  for (let i = 0; i < bytes.length; i += 1) bytes[i] = Math.floor(Math.random() * 256);
  bytes[6] = (bytes[6] & 0x0f) | 0x40;
  bytes[8] = (bytes[8] & 0x3f) | 0x80;
  const hex = Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('');
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`;
}

export function ModelVerifyButton({
  model,
  canManage,
  providerEnabled = true,
  feature,
  onVerified,
}: {
  model: RegisteredModel;
  canManage: boolean;
  providerEnabled?: boolean;
  feature?: { name: ModelFeature; label: string };
  onVerified?: (response: ModelVerifyResponse) => void;
}) {
  const client = useQueryClient();
  // Guard against double-click races before React re-renders disabled state.
  const inflightRequestRef = useRef<string | null>(null);

  const mutation = useMutation({
    mutationFn: async (requestId: string) => {
      if (!model.id) {
        throw new Error('当前模型缺少目录 ID，请升级至模型目录版本后验证。');
      }
      return modelsApi.verify(model.id, requestId, feature?.name);
    },
    retry: false,
    onSuccess: (result) => {
      onVerified?.(result);
    },
    onSettled: () => {
      inflightRequestRef.current = null;
      void client.invalidateQueries({ queryKey: scope.models });
      if (model.id) {
        void client.invalidateQueries({ queryKey: scope.modelEvents(model.id) });
      }
    },
  });

  const verifying = mutation.isPending || (feature ? model.verifying_feature === feature.name
    : model.verification_status === 'verifying');
  const busy = verifying || Boolean(model.verifying_feature) || model.verification_status === 'verifying';
  const disabled = !canManage || !providerEnabled || !model.id || busy || Boolean(model.provider_error);
  const disabledHint = !providerEnabled
    ? '该 Provider 已禁用'
    : model.provider_error
      ? `Provider 不可用：${model.provider_error}`
      : !canManage
        ? '需先解锁管理会话'
        : busy
          ? '正在执行验证'
          : undefined;

  const handleClick = () => {
    if (disabled || inflightRequestRef.current) return;
    if (feature && !window.confirm(`验证 ${feature.label} 将发出一次模型请求，云端可能收费。继续？`)) return;
    const requestId = createRequestId();
    inflightRequestRef.current = requestId;
    mutation.mutate(requestId);
  };

  return (
    <Stack gap={0.5} alignItems="flex-start">
      <Button
        size="small"
        variant="outlined"
        onClick={handleClick}
        disabled={disabled}
        title={disabledHint}
        aria-label={feature ? `验证 ${feature.label}` : undefined}
      >
        {verifying ? '正在验证…' : feature ? '验证' : '验证模型'}
      </Button>
      {mutation.isError && <ErrorState error={mutation.error} />}
      {mutation.data?.attempt.error && (!feature || mutation.data.attempt.status !== 'failed') && (
        <Typography color="error" variant="caption" className="wrap">
          {mutation.data.attempt.error}
        </Typography>
      )}
    </Stack>
  );
}
