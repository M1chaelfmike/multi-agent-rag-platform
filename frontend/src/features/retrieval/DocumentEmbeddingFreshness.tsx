import { useEffect, useRef, useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import {
  Alert,
  Box,
  Button,
  Chip,
  Stack,
  Tooltip,
  Typography,
} from '@mui/material';
import { Link } from 'react-router-dom';
import {
  v5RetrievalApi,
  type FreshnessStatus,
} from '../../api/v5Retrieval';
import { formatDate } from '../../components/ui';
import { DocumentEmbeddingMatrix } from './DocumentEmbeddingMatrix';
import { EmbeddingRefreshDialog } from './EmbeddingRefreshDialog';

const STATUS_META: Record<
  FreshnessStatus,
  { label: string; color: string; bg: string; border: string }
> = {
  CURRENT: { label: '已是最新', color: '#047857', bg: '#ECFDF5', border: '#A7F3D0' },
  OUTDATED: { label: '已过时', color: '#B45309', bg: '#FFFBEB', border: '#FDE68A' },
  UPDATING: { label: '更新中', color: '#3730A3', bg: '#EEF2FF', border: '#C7D2FE' },
  PARTIAL: { label: '部分完成', color: '#B45309', bg: '#FFFBEB', border: '#FDE68A' },
  FAILED: { label: '更新失败', color: '#B91C1C', bg: '#FEF2F2', border: '#FECACA' },
  NO_CHUNK_BUILD: { label: '尚无 ChunkBuild', color: '#475569', bg: '#F8FAFC', border: '#CBD5E1' },
};

export function DocumentEmbeddingFreshness({
  documentId,
  kbId,
  canManage,
  onNotice,
}: {
  documentId: string;
  kbId?: string;
  canManage: boolean;
  onNotice?: (notice: { severity: 'success' | 'warning' | 'error'; text: string }) => void;
}) {
  const client = useQueryClient();
  const [dialogOpen, setDialogOpen] = useState(false);
  const [notice, setNotice] = useState<{
    severity: 'success' | 'warning' | 'error';
    text: string;
    runId?: string;
  } | null>(null);
  const previousStatus = useRef<FreshnessStatus | undefined>(undefined);

  const freshness = useQuery({
    queryKey: ['v5-embedding-freshness', documentId, kbId ?? null],
    queryFn: ({ signal }) => v5RetrievalApi.freshness(documentId, kbId, signal),
    enabled: Boolean(documentId),
    retry: false,
    refetchOnMount: 'always',
    refetchInterval: (query) => {
      const state = query.state.data;
      return state && (
        state.status === 'UPDATING'
        || (state.active_refresh_run_number !== null && state.active_refresh_run_number !== undefined)
      ) ? 3000 : 30000;
    },
  });

  const invalidate = async () => {
    await Promise.all([
      client.invalidateQueries({ queryKey: ['v5-embedding-freshness', documentId] }),
      client.invalidateQueries({ queryKey: ['v5-document-retrieval-options', documentId] }),
      client.invalidateQueries({ queryKey: ['phase3-document-history', documentId] }),
      client.invalidateQueries({ queryKey: ['v5-task-chains'] }),
    ]);
  };

  const refresh = useMutation({
    mutationFn: () => v5RetrievalApi.startEmbeddingRefresh(documentId, kbId),
    onSuccess: async (result) => {
      setDialogOpen(false);
      const next = {
        severity: 'success' as const,
        text: result.message || (
          result.run
            ? `已创建 Embedding 补充任务（${result.run.run_label}）。`
            : '当前 Embedding 已是最新。'
        ),
        runId: result.run?.run_id,
      };
      setNotice(next);
      onNotice?.({ severity: next.severity, text: next.text });
      await invalidate();
    },
    onError: (error) => {
      const message = error instanceof Error ? error.message : '创建 Embedding 更新任务失败。';
      setNotice({ severity: 'error', text: message });
      onNotice?.({ severity: 'error', text: message });
    },
  });

  useEffect(() => {
    const current = freshness.data?.status;
    if (previousStatus.current === 'UPDATING' && current && current !== 'UPDATING') {
      void client.invalidateQueries({
        queryKey: ['v5-document-retrieval-options', documentId],
      });
      void client.invalidateQueries({
        queryKey: ['v5-document-retrieval-embeddings', documentId],
      });
      void client.invalidateQueries({
        queryKey: ['phase3-document-history', documentId],
      });
    }
    previousStatus.current = current;
  }, [client, documentId, freshness.data?.status]);

  const data = freshness.data;
  const meta = data ? STATUS_META[data.status] : null;
  const updating = Boolean(
    data && (data.status === 'UPDATING' || data.active_refresh_run_number),
  );
  const canRefresh = Boolean(
    canManage
    && data
    && !updating
    && data.status !== 'CURRENT'
    && data.status !== 'NO_CHUNK_BUILD'
    && data.default_profile,
  );

  return (
    <Box
      data-testid="document-embedding-freshness"
      sx={{ minWidth: 0, overflowWrap: 'anywhere' }}
    >
      <Stack direction="row" alignItems="center" justifyContent="space-between" flexWrap="wrap" gap={1}>
        <Typography fontSize={15} fontWeight={750}>Embedding 状态</Typography>
        {freshness.isError && (
          <Alert
            severity="error"
            action={(
              <Button size="small" color="inherit" onClick={() => void freshness.refetch()}>
                重试
              </Button>
            )}
          >
            {freshness.error instanceof Error ? freshness.error.message : 'Embedding 状态加载失败。'}
          </Alert>
        )}
        {!freshness.isError && !data && (
          <Typography variant="body2" color="text.secondary">
            正在核验 Embedding 覆盖状态…
          </Typography>
        )}
        {data && meta && (
          <Stack direction="row" alignItems="center" gap={1} flexWrap="wrap">
            <Tooltip title={[
              data.default_profile?.model.split('/').pop() ?? data.default_profile_error,
              data.last_updated_at && `最后更新 ${formatDate(data.last_updated_at)}`,
            ].filter(Boolean).join(' · ')}>
              <Chip
                size="small"
                label={meta.label}
                sx={{
                  height: 23,
                  bgcolor: meta.bg,
                  color: meta.color,
                  border: `1px solid ${meta.border}`,
                  fontWeight: 750,
                  fontSize: 11.5,
                }}
              />
            </Tooltip>
            <Typography variant="body2" color="text.secondary">
              默认模型覆盖 {data.covered_build_count}/{data.effective_build_count}
            </Typography>
            {canRefresh && (
              <Button
                size="small"
                variant="contained"
                disabled={refresh.isPending || updating}
                onClick={() => {
                  setNotice(null);
                  setDialogOpen(true);
                }}
                sx={{ whiteSpace: 'nowrap', bgcolor: '#4F46E5', '&:hover': { bgcolor: '#4338CA' } }}
              >
                更新 Embedding
              </Button>
            )}
            {canManage && updating && (
              <Button
                component={Link}
                to="/tasks"
                size="small"
                variant="outlined"
                sx={{ whiteSpace: 'nowrap', fontSize: 12 }}
              >
                在任务中心查看
              </Button>
            )}
          </Stack>
        )}
      </Stack>
      {data && !freshness.isError && data.builds.length > 0 && (
        <DocumentEmbeddingMatrix data={data} kbId={kbId} />
      )}
      {data && (
        <Stack gap={1}>
          {data.latest_refresh_run_number && data.latest_refresh_state === 'failed' && (
            <Typography variant="caption" color="error.main">
              最近一次更新 R{data.latest_refresh_run_number} 失败
              {data.latest_refresh_error ? `：${data.latest_refresh_error}` : ''}
            </Typography>
          )}
          {notice && (
            <Alert
              severity={notice.severity}
              onClose={() => setNotice(null)}
              action={notice.runId ? (
                <Button
                  component={Link}
                  to={`/tasks?run=${encodeURIComponent(notice.runId)}`}
                  size="small"
                  color="inherit"
                >
                  查看任务
                </Button>
              ) : undefined}
            >
              {notice.text}
            </Alert>
          )}
        </Stack>
      )}
      <EmbeddingRefreshDialog
        open={dialogOpen}
        freshness={data}
        pending={refresh.isPending}
        error={refresh.error}
        onClose={() => setDialogOpen(false)}
        onConfirm={() => refresh.mutate()}
      />
    </Box>
  );
}
