import {
  Alert,
  Box,
  Button,
  Dialog,
  DialogActions,
  DialogContent,
  DialogTitle,
  Stack,
  Typography,
} from '@mui/material';
import type { DocumentFreshness } from '../../api/v5Retrieval';

export function EmbeddingRefreshDialog({
  open,
  freshness,
  pending,
  error,
  onClose,
  onConfirm,
}: {
  open: boolean;
  freshness?: DocumentFreshness | null;
  pending: boolean;
  error: unknown;
  onClose: () => void;
  onConfirm: () => void;
}) {
  if (!freshness) return null;
  const pendingRows = freshness.builds.filter((item) => item.state !== 'CURRENT');
  return (
    <Dialog
      open={open}
      onClose={pending ? undefined : onClose}
      fullWidth
      maxWidth="sm"
      data-testid="embedding-refresh-dialog"
    >
      <DialogTitle>更新 Embedding</DialogTitle>
      <DialogContent dividers>
        <Stack gap={2}>
          <Alert severity="info">
            本次只补齐缺失的 Embedding 与 Milvus 资源，不会重新上传原始文件，
            也不会重新执行 MinerU、Markdown 或 Chunker。历史 Embedding、历史 Milvus 资源和完成索引均会保留。
          </Alert>
          <Box
            sx={{
              p: 1.5,
              borderRadius: 2,
              bgcolor: '#F8FAFC',
              border: '1px solid #E2E8F0',
            }}
          >
            <Typography variant="body2" fontWeight={700}>
              目标 Embedding Profile
            </Typography>
            {freshness.default_profile ? (
              <Typography variant="body2" color="text.secondary" mt={0.5}>
                {freshness.default_profile.provider_display_name} · {freshness.default_profile.model} ·{' '}
                {freshness.default_profile.dimension} 维 · {freshness.default_profile.metric.toUpperCase()}
              </Typography>
            ) : (
              <Typography variant="body2" color="error.main" mt={0.5}>
                {freshness.default_profile_error || '当前没有可用的默认 Embedding Profile'}
              </Typography>
            )}
            <Stack direction="row" gap={2} flexWrap="wrap" mt={1.25}>
              <Typography variant="body2">
                有效 ChunkBuild：<strong>{freshness.effective_build_count}</strong>
              </Typography>
              <Typography variant="body2">
                已有覆盖：<strong>{freshness.covered_build_count}</strong>
              </Typography>
              <Typography variant="body2" color="#B45309">
                待补齐：<strong>{pendingRows.length}</strong>
              </Typography>
            </Stack>
          </Box>
          {pendingRows.length > 0 && (
            <Stack gap={0.75}>
              <Typography variant="body2" fontWeight={700}>
                待处理 ChunkBuild
              </Typography>
              {pendingRows.map((build) => (
                <Box
                  key={build.build_id}
                  sx={{
                    px: 1.25,
                    py: 0.85,
                    borderRadius: 1.5,
                    border: '1px solid #FDE68A',
                    bgcolor: '#FFFBEB',
                    display: 'flex',
                    justifyContent: 'space-between',
                    gap: 1,
                    flexWrap: 'wrap',
                  }}
                >
                  <Typography variant="body2" fontWeight={650}>
                    {build.label}
                  </Typography>
                  <Typography variant="caption" color="#92400E">
                    {build.reason === 'EMBEDDING_MISSING'
                      ? '缺少 Embedding'
                      : build.reason === 'MILVUS_RESOURCE_MISSING'
                        ? 'Milvus 资源缺失'
                        : build.reason === 'INDEX_NOT_CURRENT'
                          ? 'IndexVersion 尚未发布到当前指针'
                          : build.reason || '需要补齐'}
                  </Typography>
                </Box>
              ))}
            </Stack>
          )}
          {Boolean(error) && (
            <Alert severity="error">
              {error instanceof Error ? error.message : '创建 Embedding 更新任务失败。'}
            </Alert>
          )}
        </Stack>
      </DialogContent>
      <DialogActions>
        <Button onClick={onClose} disabled={pending}>
          取消
        </Button>
        <Button
          variant="contained"
          onClick={onConfirm}
          disabled={pending || !freshness.default_profile}
        >
          {pending ? '提交中…' : '开始更新'}
        </Button>
      </DialogActions>
    </Dialog>
  );
}
