import { useEffect, useRef, useState } from 'react';
import {
  Alert,
  Box,
  Button,
  Chip,
  Dialog,
  DialogActions,
  DialogContent,
  DialogTitle,
  LinearProgress,
  Stack,
  Tooltip,
  Typography,
} from '@mui/material';
import type { UploadKBOption, UploadResult } from '../../api/documentManagement';
import { taskStageLabel } from '../../api/taskCenter';
import { ActionIconButton, Icon, fileSize } from '../../components/ui';
import type {
  UploadItemStatus,
  UploadQueueItem,
  UploadSubmissionConfig,
} from './uploadQueue';

type DialogPhase = 'confirm' | 'progress' | 'result';

const STATUS_UI: Record<
  UploadItemStatus,
  { label: string; color: 'default' | 'info' | 'success' | 'error' | 'warning' }
> = {
  PENDING: { label: '等待中', color: 'default' },
  UPLOADING: { label: '上传中', color: 'info' },
  SUCCESS: { label: '成功', color: 'success' },
  FAILED: { label: '失败', color: 'error' },
  UNKNOWN: { label: '状态不明', color: 'warning' },
};

function isRunnable(item: UploadQueueItem) {
  return item.status === 'PENDING' || (item.status === 'FAILED' && !item.duplicate);
}

function totalBytes(items: UploadQueueItem[]) {
  return items.reduce((sum, item) => sum + item.file.size, 0);
}

function formatMegabytes(bytes: number) {
  return `${(bytes / 1024 / 1024).toFixed(2)} MB`;
}

function FileTypeBadge({ file }: { file: File }) {
  const extension = file.name.toLowerCase().endsWith('.pdf') ? 'PDF' : 'MD';
  return (
    <Box
      component="span"
      sx={{
        display: 'inline-flex',
        alignItems: 'center',
        justifyContent: 'center',
        minWidth: 37,
        height: 23,
        px: 0.75,
        border: '1px solid #CBD5E1',
        borderRadius: 1.25,
        bgcolor: '#F8FAFC',
        color: '#475569',
        fontFamily: 'ui-monospace, SFMono-Regular, Menlo, Consolas, monospace',
        fontSize: 11,
        fontWeight: 750,
        flexShrink: 0,
      }}
    >
      {extension}
    </Box>
  );
}

function FileSummaryRow({
  item,
  children,
}: {
  item: UploadQueueItem;
  children?: React.ReactNode;
}) {
  return (
    <Stack
      direction="row"
      alignItems="center"
      gap={1.25}
      sx={{
        px: 1.5,
        py: 1.15,
        borderBottom: '1px solid #EEF2F6',
        '&:last-of-type': { borderBottom: 0 },
      }}
    >
      <FileTypeBadge file={item.file} />
      <Box minWidth={0} flex={1}>
        <Tooltip title={item.file.name} arrow>
          <Typography variant="body2" fontWeight={650} noWrap>
            {item.file.name}
          </Typography>
        </Tooltip>
        <Typography variant="caption" color="text.secondary">
          {fileSize(item.file.size)}
        </Typography>
      </Box>
      {children}
    </Stack>
  );
}

function SummaryRow({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <Stack
      direction={{ xs: 'column', sm: 'row' }}
      justifyContent="space-between"
      alignItems={{ xs: 'flex-start', sm: 'center' }}
      gap={{ xs: 0.75, sm: 2 }}
      sx={{ px: 1.75, py: 1.35, borderBottom: '1px solid #EEF2F6', '&:last-of-type': { borderBottom: 0 } }}
    >
      <Typography variant="body2" color="text.secondary" flexShrink={0}>
        {label}
      </Typography>
      <Box minWidth={0} maxWidth="100%">{children}</Box>
    </Stack>
  );
}

export interface UploadConfirmDialogProps {
  open: boolean;
  items: UploadQueueItem[];
  config: UploadSubmissionConfig;
  classificationLabel: string;
  confidentialityLocked: boolean;
  selectedKbs: UploadKBOption[];
  isRunning: boolean;
  onClose: () => void;
  onStartUpload: (ids: string[], config: UploadSubmissionConfig) => Promise<boolean>;
  onRetryFailed: (config: UploadSubmissionConfig) => Promise<boolean>;
  onContinue: () => void;
  onOpenDocument: (result: UploadResult) => void;
}

export function UploadConfirmDialog({
  open,
  items,
  config,
  classificationLabel,
  confidentialityLocked,
  selectedKbs,
  isRunning,
  onClose,
  onStartUpload,
  onRetryFailed,
  onContinue,
  onOpenDocument,
}: UploadConfirmDialogProps) {
  const [phase, setPhase] = useState<DialogPhase>('confirm');
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  useEffect(() => {
    if (open) setPhase('confirm');
  }, [open]);

  const runnableItems = items.filter(isRunnable);
  const succeededItems = items.filter((item) => item.status === 'SUCCESS');
  const failedItems = items.filter((item) => item.status === 'FAILED');
  const retryableFailedItems = failedItems.filter((item) => !item.duplicate);
  const unknownItems = items.filter((item) => item.status === 'UNKNOWN');
  const completedCount = items.filter((item) =>
    item.status === 'SUCCESS' || item.status === 'FAILED' || item.status === 'UNKNOWN').length;
  const autoStarted = succeededItems.some((item) => item.result?.auto_started);
  const transferredBytes = items.reduce((sum, item) => {
    if (item.status === 'SUCCESS') return sum + item.file.size;
    if (item.progress !== null) return sum + item.file.size * item.progress / 100;
    return sum;
  }, 0);
  const overallBytes = totalBytes(items);
  const overallProgress = overallBytes
    ? Math.min(100, Math.max(0, Math.round(transferredBytes / overallBytes * 100)))
    : 0;
  const closeLocked = phase === 'progress' || isRunning;

  const startUpload = async () => {
    if (closeLocked || !runnableItems.length) return;
    setPhase('progress');
    try {
      const started = await onStartUpload(runnableItems.map((item) => item.id), config);
      if (!mountedRef.current) return;
      setPhase(started ? 'result' : 'confirm');
    } catch {
      if (mountedRef.current) setPhase('result');
    }
  };

  const retryFailed = async () => {
    if (closeLocked || !retryableFailedItems.length) return;
    setPhase('progress');
    try {
      const started = await onRetryFailed(config);
      if (!mountedRef.current) return;
      setPhase(started ? 'result' : 'confirm');
    } catch {
      if (mountedRef.current) setPhase('result');
    }
  };

  const title = phase === 'confirm'
    ? '入库配置确认'
    : phase === 'progress'
      ? '正在上传原始文件'
      : '上传结果';

  return (
    <Dialog
      open={open}
      fullWidth
      maxWidth="md"
      onClose={closeLocked ? undefined : onClose}
      aria-labelledby="upload-confirm-title"
      PaperProps={{ sx: { borderRadius: '16px', border: '1px solid #E2E8F0' } }}
    >
      <DialogTitle id="upload-confirm-title" sx={{ position: 'relative', pr: 6 }}>
        {title}
        {!closeLocked && (
          <Box component="span" sx={{ position: 'absolute', right: 10, top: 9 }}>
            <ActionIconButton icon="close" label="关闭上传窗口" onClick={onClose} />
          </Box>
        )}
      </DialogTitle>

      {phase === 'confirm' && (
        <>
          <DialogContent dividers>
            <Stack gap={2}>
              <Box>
                <Stack direction={{ xs: 'column', sm: 'row' }} justifyContent="space-between" gap={0.5} mb={1}>
                  <Typography fontWeight={720}>文件汇总</Typography>
                  <Typography variant="body2" color="text.secondary">
                    {items.length} 个文件 · 共 {formatMegabytes(overallBytes)}
                    {runnableItems.length !== items.length ? ` · 本次待上传 ${runnableItems.length} 个` : ''}
                  </Typography>
                </Stack>
                <Box
                  sx={{
                    maxHeight: 210,
                    overflowY: 'auto',
                    border: '1px solid #E2E8F0',
                    borderRadius: 2,
                    bgcolor: '#FFFFFF',
                  }}
                >
                  {items.map((item) => (
                    <FileSummaryRow key={item.id} item={item}>
                      {item.status !== 'PENDING' && (
                        <Chip
                          size="small"
                          color={STATUS_UI[item.status].color}
                          variant={item.status === 'SUCCESS' ? 'filled' : 'outlined'}
                          label={item.status === 'SUCCESS'
                            ? '已成功 · 不重复提交'
                            : item.status === 'UNKNOWN'
                              ? '状态不明 · 不重复提交'
                              : item.duplicate
                                ? '重复内容 · 不重复提交'
                                : STATUS_UI[item.status].label}
                        />
                      )}
                    </FileSummaryRow>
                  ))}
                </Box>
              </Box>

              {succeededItems.length > 0 && (
                <Alert severity="info">
                  已成功的文件会保留结果，确认上传时不会再次提交。
                </Alert>
              )}
              {unknownItems.length > 0 && (
                <Alert severity="warning">
                  存在状态不明的文件，系统不会自动重试；请先人工核验是否已入库。
                </Alert>
              )}

              <Box>
                <Typography fontWeight={720} mb={1}>配置摘要</Typography>
                <Box sx={{ border: '1px solid #E2E8F0', borderRadius: 2, overflow: 'hidden' }}>
                  <SummaryRow label="Document 保密级别">
                    <Stack direction="row" alignItems="center" gap={0.75} justifyContent="flex-end">
                      {confidentialityLocked && <Icon name="lock" size={15} />}
                      <Chip
                        size="small"
                        label={classificationLabel}
                        sx={classificationLabel.includes('Confidential')
                          ? {
                            bgcolor: '#FFFBEB',
                            color: '#B45309',
                            border: '1px solid #FDE68A',
                            fontWeight: 700,
                          }
                          : { bgcolor: '#F1F5F9', color: '#475569', fontWeight: 700 }}
                      />
                      {confidentialityLocked && (
                        <Typography variant="caption" color="text.secondary">
                          已自动锁定为普通级别
                        </Typography>
                      )}
                    </Stack>
                  </SummaryRow>
                  <SummaryRow label="目标知识库">
                    <Stack direction="row" gap={0.65} flexWrap="wrap" justifyContent="flex-end">
                      {selectedKbs.map((kb) => (
                        <Tooltip key={kb.kb_id} title={kb.kb_id} arrow>
                          <Chip
                            size="small"
                            label={kb.name}
                            sx={{
                              bgcolor: '#F8FAFC',
                              border: '1px solid #CBD5E1',
                              color: '#334155',
                              fontWeight: 650,
                            }}
                          />
                        </Tooltip>
                      ))}
                    </Stack>
                  </SummaryRow>
                  <SummaryRow label="处理目标阶段">
                    <Typography variant="body2" fontWeight={700}>
                      {taskStageLabel(config.targetStage)}
                    </Typography>
                  </SummaryRow>
                </Box>
                <Typography variant="caption" color="text.secondary" component="p" sx={{ mt: 1, mb: 0 }}>
                  {config.targetStage === 'UPLOAD'
                    ? '仅保存原始文件，不会自动启动后续处理任务。'
                    : `上传成功后将自动创建处理任务并进入队列，目标阶段：${taskStageLabel(config.targetStage)}。${config.targetStage === 'PUBLISHED' ? '向量索引会自动完成入库与发布。' : ''}${['CHUNK', 'PUBLISHED'].includes(config.targetStage) && config.analyzeImages === false ? '本次跳过图片分析。' : ''}`}
                </Typography>
              </Box>
            </Stack>
          </DialogContent>
          <DialogActions sx={{ px: 3, py: 2 }}>
            <Button onClick={onClose}>返回修改</Button>
            <Button
              variant="contained"
              startIcon={<Icon name="upload" size={16} />}
              disabled={!runnableItems.length || isRunning}
              onClick={() => void startUpload()}
            >
              确认并上传
            </Button>
          </DialogActions>
        </>
      )}

      {phase === 'progress' && (
        <DialogContent dividers>
          <Stack gap={2}>
            <Box
              sx={{
                p: 2,
                border: '1px solid #E2E8F0',
                borderRadius: 2,
                bgcolor: '#F8FAFC',
              }}
            >
              <Stack direction={{ xs: 'column', sm: 'row' }} justifyContent="space-between" gap={0.75} mb={1}>
                <Typography fontWeight={720}>
                  已完成文件数量：{completedCount} / {items.length}
                </Typography>
                <Typography variant="body2" fontWeight={700} color="primary.main">
                  真实总体传输进度：{overallProgress}%
                </Typography>
              </Stack>
              <LinearProgress
                variant="determinate"
                value={overallProgress}
                aria-label="真实总体传输进度"
                sx={{ height: 8, borderRadius: 99, bgcolor: '#E2E8F0' }}
              />
              <Typography variant="caption" color="text.secondary" component="p" sx={{ mt: 1, mb: 0 }}>
                文件按顺序逐个上传；百分比来自浏览器真实上传事件，不模拟进度。
              </Typography>
            </Box>

            <Box
              sx={{
                maxHeight: 390,
                overflowY: 'auto',
                border: '1px solid #E2E8F0',
                borderRadius: 2,
              }}
            >
              {items.map((item) => {
                const status = STATUS_UI[item.status];
                const hasNumericProgress = item.progress !== null;
                const waitingServerConfirm = item.status === 'UPLOADING'
                  && hasNumericProgress
                  && Math.round(item.progress ?? 0) >= 100;
                return (
                  <Box
                    key={item.id}
                    sx={{
                      px: 1.5,
                      py: 1.35,
                      borderBottom: '1px solid #EEF2F6',
                      '&:last-of-type': { borderBottom: 0 },
                    }}
                  >
                    <Stack direction="row" alignItems="center" gap={1.25}>
                      <FileTypeBadge file={item.file} />
                      <Box minWidth={0} flex={1}>
                        <Tooltip title={item.file.name} arrow>
                          <Typography variant="body2" fontWeight={650} noWrap>
                            {item.file.name}
                          </Typography>
                        </Tooltip>
                        <Typography variant="caption" color="text.secondary">
                          {fileSize(item.file.size)}
                        </Typography>
                      </Box>
                      <Chip
                        size="small"
                        color={status.color}
                        label={waitingServerConfirm ? '服务端保存中' : status.label}
                      />
                    </Stack>
                    {(item.status === 'UPLOADING' || item.status === 'SUCCESS') && (
                      <LinearProgress
                        variant={
                          item.status === 'SUCCESS'
                            ? 'determinate'
                            : waitingServerConfirm || !hasNumericProgress
                              ? 'indeterminate'
                              : 'determinate'
                        }
                        value={item.status === 'SUCCESS' ? 100 : item.progress ?? 0}
                        sx={{ mt: 1, height: 5, borderRadius: 99 }}
                      />
                    )}
                    {item.status === 'UPLOADING' && hasNumericProgress && (
                      <Typography variant="caption" color="text.secondary" component="p" sx={{ mt: 0.5, mb: 0 }}>
                        {waitingServerConfirm
                          ? '文件已传输 100%，服务端正在保存至对象存储并关联知识库，请等待确认…'
                          : `文件传输中：${Math.round(item.progress ?? 0)}%`}
                      </Typography>
                    )}
                    {item.status === 'FAILED' && item.error && (
                      <Typography variant="caption" color="error.main" component="p" sx={{ mt: 0.65, mb: 0 }}>
                        失败原因：{item.error}
                      </Typography>
                    )}
                    {item.status === 'UNKNOWN' && (
                      <Typography variant="caption" color="warning.dark" component="p" sx={{ mt: 0.65, mb: 0 }}>
                        服务端结果不明确，等待人工核验。
                      </Typography>
                    )}
                  </Box>
                );
              })}
            </Box>
            <Typography variant="caption" color="text.secondary">
              上传进行中，窗口将在全部文件返回结果后自动切换到结果视图。
            </Typography>
          </Stack>
        </DialogContent>
      )}

      {phase === 'result' && (
        <>
          <DialogContent dividers>
            <Stack gap={2}>
              <Box
                sx={{
                  display: 'grid',
                  gridTemplateColumns: { xs: '1fr', sm: 'repeat(3, minmax(0, 1fr))' },
                  gap: 1.25,
                }}
              >
                {[
                  { label: '成功', value: succeededItems.length, color: '#17764E', bg: '#E7F5ED' },
                  { label: '失败', value: failedItems.length, color: '#B53448', bg: '#FBE9ED' },
                  { label: '状态不明', value: unknownItems.length, color: '#A15E14', bg: '#FFF0DC' },
                ].map((summary) => (
                  <Box
                    key={summary.label}
                    sx={{
                      px: 1.75,
                      py: 1.35,
                      border: '1px solid #E2E8F0',
                      borderRadius: 2,
                      bgcolor: summary.bg,
                    }}
                  >
                    <Typography variant="caption" color="text.secondary">{summary.label}</Typography>
                    <Typography component="div" fontSize={24} fontWeight={780} color={summary.color}>
                      {summary.value}
                    </Typography>
                  </Box>
                ))}
              </Box>

              {succeededItems.length > 0 && (
                <Alert severity="success">
                  {autoStarted
                    ? '原始文件已上传，处理任务已自动进入队列，可在任务中心查看进度。'
                    : '原始文件已上传，Document 已登记，等待后续处理。未自动启动后台处理任务。'}
                </Alert>
              )}
              {failedItems.length > 0 && succeededItems.length > 0 && (
                <Alert severity="info">
                  本次为部分成功：已成功文件已保留，重试只会处理明确失败的文件。
                </Alert>
              )}
              {unknownItems.length > 0 && (
                <Alert severity="warning">
                  有 {unknownItems.length} 个文件状态不明。请先人工核验是否已入库；系统不会盲目重试，也不会自动生成幂等键或调用新查询接口。
                </Alert>
              )}

              <Box
                sx={{
                  maxHeight: 360,
                  overflowY: 'auto',
                  border: '1px solid #E2E8F0',
                  borderRadius: 2,
                }}
              >
                {items.map((item) => {
                  const status = STATUS_UI[item.status];
                  return (
                    <Box
                      key={item.id}
                      sx={{
                        px: 1.5,
                        py: 1.4,
                        borderBottom: '1px solid #EEF2F6',
                        '&:last-of-type': { borderBottom: 0 },
                      }}
                    >
                      <Stack direction="row" alignItems="flex-start" gap={1.25}>
                        <FileTypeBadge file={item.file} />
                        <Box minWidth={0} flex={1}>
                          <Tooltip title={item.file.name} arrow>
                            <Typography variant="body2" fontWeight={700} noWrap>
                              {item.file.name}
                            </Typography>
                          </Tooltip>
                          <Typography variant="caption" color="text.secondary">
                            {fileSize(item.file.size)}
                          </Typography>
                        </Box>
                        <Chip size="small" color={status.color} label={status.label} />
                      </Stack>

                      {item.status === 'SUCCESS' && item.result && (
                        <Box
                          sx={{
                            mt: 1,
                            p: 1.15,
                            borderRadius: 1.5,
                            bgcolor: '#F8FAFC',
                            border: '1px solid #E2E8F0',
                          }}
                        >
                          <Typography variant="caption" component="p" sx={{ m: 0, overflowWrap: 'anywhere' }}>
                            <strong>Document ID：</strong>
                            <code>{item.result.document_id}</code>
                          </Typography>
                          <Typography variant="caption" component="p" sx={{ m: '4px 0 0', overflowWrap: 'anywhere' }}>
                            <strong>SourceVersion：</strong>
                            <code>{item.result.source_version_id}</code>
                          </Typography>
                          <Typography variant="caption" color="text.secondary" component="p" sx={{ mt: 0.65, mb: 0 }}>
                            {item.result.upload_status} · 目标阶段 {taskStageLabel(item.result.target_stage)} · 关联 {item.result.kb_ids.length} 个 KB
                            {item.result.auto_started && item.result.run_number
                              ? ` · 自动任务 R${item.result.run_number}`
                              : ''}
                          </Typography>
                          <Button
                            size="small"
                            sx={{ mt: 0.75, minHeight: 28 }}
                            onClick={() => onOpenDocument(item.result!)}
                          >
                            查看文档
                          </Button>
                        </Box>
                      )}
                      {item.status === 'FAILED' && (
                        <Typography variant="body2" color="error.main" component="p" sx={{ mt: 0.85, mb: 0 }}>
                          {item.duplicate ? '重复拒绝' : '明确失败'}：{item.error || '服务端返回失败，请检查后重试。'}
                        </Typography>
                      )}
                      {item.status === 'UNKNOWN' && (
                        <Typography variant="body2" color="warning.dark" component="p" sx={{ mt: 0.85, mb: 0 }}>
                          状态不明：{item.error || '请求超时或响应中断，请先人工核验是否已入库。'}
                        </Typography>
                      )}
                    </Box>
                  );
                })}
              </Box>
            </Stack>
          </DialogContent>
          <DialogActions sx={{ px: 3, py: 2, flexWrap: 'wrap', gap: 1 }}>
            <Button onClick={onContinue} sx={{ mr: 'auto' }}>继续上传</Button>
            <Button onClick={onClose}>返回修改</Button>
            {retryableFailedItems.length > 0 && (
              <Button
                variant="contained"
                color="warning"
                disabled={isRunning}
                onClick={() => void retryFailed()}
              >
                重试失败项
              </Button>
            )}
            <Button variant={failedItems.length ? 'outlined' : 'contained'} onClick={onClose}>
              关闭
            </Button>
          </DialogActions>
        </>
      )}
    </Dialog>
  );
}
