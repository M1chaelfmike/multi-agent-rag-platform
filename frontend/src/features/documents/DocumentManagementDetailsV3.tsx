import { useEffect, useRef, useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import {
  Alert,
  Box,
  Button,
  Chip,
  Dialog,
  DialogActions,
  DialogContent,
  DialogTitle,
  Divider,
  FormControl,
  InputLabel,
  MenuItem,
  Paper,
  Select,
  Skeleton,
  Stack,
  Switch,
  Tab,
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableRow,
  Tabs,
  TextField,
  Tooltip,
  Typography,
  IconButton,
  SvgIcon,
} from '@mui/material';
import { v5RetrievalApi, type DocumentFreshness } from '../../api/v5Retrieval';
import { Link, useParams, useSearchParams } from 'react-router-dom';
import { ApiError } from '../../api/client';
import {
  documentManagementApi,
  type HistoryEvent,
  type KBLink,
} from '../../api/documentManagement';
import { VECTOR_SUBSTAGE_LABELS, taskStageLabel } from '../../api/taskCenter';
import { DocumentChunkTab } from './DocumentChunkTab';
import { DocumentAiSection } from './DocumentAiInfo';
import { DocumentTitle, documentTitle } from './DocumentTitle';
import { structureSummary } from '../processing/history';
import { formatResourceTime } from '../../components/ResourceList';
import { DocumentHistoryTimeline } from './DocumentHistoryTimeline';
import { knowledgeApi } from '../../api/v5Knowledge';
import { EmptyState, Icon, QueryStatus, fileSize } from '../../components/ui';
import { useAuth } from '../../hooks/useAuth';
import { MarkdownPreview } from '../../components/MarkdownPreview';
import { DocumentEmbeddingFreshness } from '../retrieval/DocumentEmbeddingFreshness';
import { DocumentRetrievalPanel } from '../retrieval/DocumentRetrievalPanel';

const TAB_NAMES = ['文档信息', '原文与 Markdown', 'Chunk', '处理历史', '检索'] as const;
const MONO_FONT = 'ui-monospace, SFMono-Regular, Menlo, Consolas, monospace';
const READER_HEIGHT = { xs: 520, md: 'clamp(680px, calc(100vh - 300px), 820px)' };

function SourcePreview({
  documentId,
  sourceVersionId,
  extension,
  kbId,
}: {
  documentId: string;
  sourceVersionId: string;
  extension: 'pdf' | 'md';
  kbId?: string;
}) {
  const query = useQuery({
    queryKey: ['phase3-source-content', documentId, sourceVersionId, kbId],
    gcTime: 0,
    queryFn: async ({ signal }) => {
      const response = await documentManagementApi.sourceContent(
        documentId, sourceVersionId, kbId, signal,
      );
      return extension === 'pdf' ? response.blob() : response.text();
    },
  });
  const [url, setUrl] = useState<string | null>(null);
  useEffect(() => {
    if (query.isError || !(query.data instanceof Blob)) {
      setUrl(null);
      return;
    }
    const next = URL.createObjectURL(query.data);
    setUrl(next);
    return () => URL.revokeObjectURL(next);
  }, [query.data, query.isError]);
  return (
    <Box sx={{ width: '100%', minWidth: 0 }}>
      <QueryStatus query={query} />
      {!query.isError && extension === 'pdf' && url && (
        <Box
          component="iframe"
          title="原始 PDF"
          src={`${url}#view=FitH`}
          sx={{
            display: 'block',
            width: '100%',
            height: READER_HEIGHT,
            border: '1px solid #E2E8F0',
            borderRadius: 2,
            bgcolor: '#F8FAFC',
          }}
        />
      )}
      {!query.isError && extension === 'md' && typeof query.data === 'string' && (
        <Box
          component="pre"
          data-testid="raw-markdown-preview"
          sx={{
            m: 0,
            p: 2.5,
            width: '100%',
            height: READER_HEIGHT,
            boxSizing: 'border-box',
            whiteSpace: 'pre-wrap',
            wordBreak: 'break-word',
            overflow: 'auto',
            bgcolor: '#F8FAFC',
            border: '1px solid #E2E8F0',
            borderRadius: 2,
            fontFamily: 'inherit',
            fontSize: 14,
            lineHeight: 1.75,
          }}
        >
          {query.data}
        </Box>
      )}
    </Box>
  );
}

function MarkdownArtifactPreview({
  documentId,
  markdownId,
  raw,
  kbId,
}: {
  documentId: string;
  markdownId: string;
  raw: boolean;
  kbId?: string;
}) {
  const query = useQuery({
    queryKey: ['phase3-markdown-content', documentId, markdownId, kbId, raw],
    gcTime: 0,
    queryFn: ({ signal }) => documentManagementApi.markdownContent(
      documentId, markdownId, kbId, signal, raw,
    ),
    retry: false,
  });

  if (query.isLoading) {
    return (
      <Stack
        gap={1.25}
        data-testid="markdown-artifact-skeleton"
        sx={{
          p: 2.5,
          height: READER_HEIGHT,
          boxSizing: 'border-box',
          border: '1px solid #E2E8F0',
          borderRadius: 2,
          bgcolor: '#FFFFFF',
        }}
      >
        <Skeleton variant="text" width="45%" height={28} />
        <Skeleton variant="text" width="100%" />
        <Skeleton variant="text" width="92%" />
        <Skeleton variant="text" width="84%" />
        <Skeleton variant="rounded" width="100%" height={120} sx={{ mt: 1 }} />
      </Stack>
    );
  }

  if (query.isError) {
    return (
      <Box
        sx={{
          p: 2.5,
          border: '1px solid #FECDD3',
          borderRadius: 2,
          bgcolor: '#FFF1F2',
        }}
      >
        <Typography variant="body2" color="#9F1239" fontWeight={600}>
          Markdown 内容加载失败
        </Typography>
        <Typography variant="caption" color="#881337" component="p" sx={{ mt: 0.5, mb: 0 }}>
          {query.error instanceof Error ? query.error.message : '请稍后重试，左侧原始文件阅读不受影响。'}
        </Typography>
        <Button size="small" onClick={() => void query.refetch()}>重试</Button>
      </Box>
    );
  }

  return (
    <Box
      data-testid="markdown-artifact-content"
      sx={{
        p: 2.5,
        width: '100%',
        height: READER_HEIGHT,
        boxSizing: 'border-box',
        overflow: 'auto',
        border: '1px solid #E2E8F0',
        borderRadius: 2,
        bgcolor: '#FFFFFF',
        color: '#1E293B',
      }}
    >
      <MarkdownPreview markdown={query.data ?? ''} showSource scope={{ documentId, markdownId, kbId }} />
    </Box>
  );
}

function RegenerateCaptionsBar({
  documentId,
  kbId,
  onNotice,
}: {
  documentId: string;
  kbId?: string;
  onNotice: (n: { severity: 'success' | 'error'; text: string }) => void;
}) {
  const [selectedVlmId, setSelectedVlmId] = useState<string>('');
  const configs = useQuery({
    queryKey: ['v5-doc-configurations'],
    queryFn: ({ signal }) => documentManagementApi.configurations(signal),
    staleTime: 60_000,
    retry: false,
  });
  const vlmModels = configs.data?.vlm_models ?? [];
  const activeVlmId = selectedVlmId || vlmModels[0]?.id || '';

  const regen = useMutation({
    mutationFn: () =>
      documentManagementApi.regenerateCaptions(
        documentId,
        { vlm_model_id: activeVlmId || null, target_stage: 'VLM_CAPTION' },
        kbId,
      ),
    onSuccess: (res) => {
      onNotice({
        severity: 'success',
        text: `已创建图片描述生成任务（R${res.run.run_number}），请在任务中心查看进度，完成后刷新即可查看新版本 Markdown。`,
      });
    },
    onError: (err) => {
      onNotice({
        severity: 'error',
        text: err instanceof Error ? err.message : '发起重新生成图片描述失败',
      });
    },
  });

  if (vlmModels.length === 0) return null;

  return (
    <Stack direction="row" alignItems="center" gap={1} flexWrap="wrap">
      <TextField
        select
        size="small"
        label="VLM 模型"
        value={activeVlmId}
        onChange={(e) => setSelectedVlmId(e.target.value)}
        sx={{ minWidth: 160, '& .MuiInputBase-root': { height: 30, fontSize: 12 } }}
        slotProps={{ inputLabel: { shrink: true } }}
      >
        {vlmModels.map((m) => (
          <MenuItem key={m.id} value={m.id} sx={{ fontSize: 12.5 }}>
            {m.display_name}
          </MenuItem>
        ))}
      </TextField>
      <Button
        size="small"
        variant="outlined"
        disabled={regen.isPending || !activeVlmId}
        onClick={() => regen.mutate()}
        sx={{ height: 30, fontSize: 12, whiteSpace: 'nowrap' }}
      >
        {regen.isPending ? '提交中…' : '重新生成图片描述'}
      </Button>
    </Stack>
  );
}

export function DocumentManagementDetailsV3() {
  const { documentId = '' } = useParams();
  const [search] = useSearchParams();
  const auth = useAuth();
  const client = useQueryClient();
  const kbId = search.get('kb_id') ?? undefined;
  const contextMissing = auth.role !== 'SUPER_ADMIN' && !kbId;
  const [tab, setTab] = useState(0);
  const [sourceId, setSourceId] = useState('');
  const [kbToAdd, setKbToAdd] = useState('');
  const [notice, setNotice] = useState<{ severity: 'success' | 'error'; text: string } | null>(null);
  const [unlinkTarget, setUnlinkTarget] = useState<KBLink | null>(null);
  const replaceInput = useRef<HTMLInputElement>(null);

  const detail = useQuery({
    queryKey: ['phase3-document', documentId, kbId],
    queryFn: ({ signal }) => documentManagementApi.get(documentId, kbId, signal),
    enabled: Boolean(documentId) && !contextMissing,
    refetchInterval: query => !query.state.error &&
      ['queued', 'running'].includes(query.state.data?.ai_info?.status ?? '') ? 4000 : false,
  });
  // Observe the matrix query without issuing a second freshness request.
  const freshness = useQuery<DocumentFreshness>({
    queryKey: ['v5-embedding-freshness', documentId, kbId ?? null],
    queryFn: ({ signal }) => v5RetrievalApi.freshness(documentId, kbId, signal),
    enabled: false,
  });
  const sources = useQuery({
    queryKey: ['phase3-document-sources', documentId, kbId],
    queryFn: ({ signal }) => documentManagementApi.sourceVersions(documentId, kbId, signal),
    enabled: Boolean(documentId) && !contextMissing && tab === 1,
  });
  const history = useQuery<HistoryEvent[]>({
    queryKey: ['phase3-document-history', documentId, kbId, auth.principal_id, detail.data?.current_source?.source_version_id],
    staleTime: 0,
    refetchInterval: query => query.state.status !== 'error' && query.state.data?.some(event =>
      event.kind === 'processing_job' && ['queued', 'running', 'cancelling'].includes(event.state),
    ) ? 10000 : false,
    queryFn: ({ signal }) => documentManagementApi.history(documentId, kbId, signal),
    enabled: Boolean(documentId) && !contextMissing && tab === 3,
  });
  const libraries = useQuery({
    queryKey: ['phase3-all-kbs', auth.principal_id],
    queryFn: ({ signal }) => knowledgeApi.list({ limit: 100, lifecycle_status: 'active' }, signal),
    enabled: auth.role === 'SUPER_ADMIN' && Boolean(detail.data) && tab === 0,
  });

  useEffect(() => {
    setSourceId('');
    setKbToAdd('');
    setUnlinkTarget(null);
  }, [documentId]);

  useEffect(() => {
    if (!sourceId && detail.data?.current_source) {
      setSourceId(detail.data.current_source.source_version_id);
    }
  }, [detail.data, sourceId]);

  const selectedSource = sources.data?.find((item) => item.source_version_id === sourceId)
    ?? detail.data?.current_source
    ?? undefined;
  const markdownVersions = useQuery({
    queryKey: ['phase3-markdown-versions', documentId, selectedSource?.source_version_id, kbId],
    queryFn: async ({ signal }) => {
      try {
        return await documentManagementApi.markdownVersions(
          documentId, selectedSource?.source_version_id, kbId, signal,
        );
      } catch (error) {
        if (error instanceof ApiError && error.status === 409) return [];
        throw error;
      }
    },
    enabled: Boolean(documentId) && !contextMissing && tab === 1 && Boolean(selectedSource),
    retry: false,
  });
  const [markdownKey, setMarkdownKey] = useState('');
  const versions = (markdownVersions.isError ? [] : markdownVersions.data ?? [])
    .filter(item => item.source_version_id === selectedSource?.source_version_id)
    .flatMap(item => {
      const enhanced = item.enhanced || item.kind === 'vlm_captioned';
      const label = enhanced ? '图片增强' : item.kind === 'direct_md' ? '直接导入' :
        item.structure ? '结构修复' : '原始解析';
      return [
        { item, key: item.markdown_id, raw: false, label },
        ...(item.structure && !enhanced && item.kind === 'mineru'
          ? [{ item, key: item.markdown_id + '/raw', raw: true, label: '原始解析' }] : []),
      ];
    });
  const selection = versions.find(v => v.key === markdownKey) ?? versions[0];
  const activeMarkdown = selection?.item;
  const refresh = async () => {
    await client.invalidateQueries({ queryKey: ['phase3-document', documentId] });
    await client.invalidateQueries({ queryKey: ['v5-embedding-freshness', documentId] });
    await client.invalidateQueries({ queryKey: ['phase3-document-history', documentId] });
    await client.invalidateQueries({ queryKey: ['phase3-document-sources', documentId] });
  };

  const replace = useMutation({
    mutationFn: (file: File) => documentManagementApi.replace(
      documentId, file, 'UPLOAD', kbId, () => undefined,
    ),
    onSuccess: async () => {
      setNotice({ severity: 'success', text: '已保存新版本，原有关联保持不变。' });
      await refresh();
    },
    onError: (error) => setNotice({ severity: 'error', text: error instanceof Error ? error.message : '替换失败。' }),
  });
  const link = useMutation({
    mutationFn: () => documentManagementApi.linkKb(documentId, kbToAdd),
    onSuccess: async () => {
      setKbToAdd('');
      setNotice({ severity: 'success', text: '已关联知识库。' });
      await refresh();
    },
    onError: (error) => setNotice({ severity: 'error', text: error instanceof Error ? error.message : '关联失败。' }),
  });
  const unlink = useMutation({
    mutationFn: (target: string) => documentManagementApi.unlinkKb(documentId, target),
    onSuccess: async () => {
      setUnlinkTarget(null);
      setNotice({ severity: 'success', text: '已解除关联，文档及其他关联均保留。' });
      await refresh();
    },
    onError: (error) => setNotice({ severity: 'error', text: error instanceof Error ? error.message : '解除关联失败。' }),
  });
  const retrieval = useMutation({
    mutationFn: (input: { kbId: string; enabled: boolean }) =>
      documentManagementApi.setRetrievalEnabled(documentId, input.kbId, input.enabled),
    onSuccess: async (_, input) => {
      setNotice({
        severity: 'success',
        text: input.enabled
          ? '该文档已重新参与知识库检索，无需重新处理。'
          : '该文档仍保留在知识库中，但检索结果已排除该文档。',
      });
      await refresh();
    },
    onError: (error) => setNotice({
      severity: 'error',
      text: error instanceof Error ? error.message : '检索状态更新失败。',
    }),
  });
  const confidentiality = useMutation({
    mutationFn: (value: boolean) => documentManagementApi.updateConfidentiality(documentId, value, kbId),
    onSuccess: async () => {
      setNotice({ severity: 'success', text: '文档保密级别已更新。' });
      await refresh();
    },
    onError: (error) => setNotice({ severity: 'error', text: error instanceof Error ? error.message : '保密级别更新失败。' }),
  });

  if (contextMissing) {
    return (
      <EmptyState
        title="需要知识库上下文"
        detail="ADMIN 与 USER 只能从有权访问的知识库进入文档详情，必须携带 document_id 与 kb_id。"
        action={<Button component={Link} to="/knowledge-bases" variant="outlined">返回知识库</Button>}
      />
    );
  }

  if (detail.isError) return <QueryStatus query={detail} />;

  const availableKbs = (libraries.data?.items ?? []).filter(
    (kb) => !detail.data?.knowledge_bases.some((item) => item.kb_id === kb.kb_id),
  );
  const title = detail.data ? documentTitle(detail.data) : '文档详情';
  const filename = detail.data?.current_source?.filename;
  const completedStage = !freshness.isError && detail.data?.current_source
    && freshness.data?.current_source_version_id === detail.data.current_source.source_version_id
    ? freshness.data?.completed_stage : null;

  const targetStage = detail.data?.current_source?.target_stage;
  const completedLabel = completedStage === 'EMBEDDING' || completedStage === 'MILVUS'
    ? VECTOR_SUBSTAGE_LABELS[completedStage]
    : completedStage ? taskStageLabel(completedStage) : null;

  return (
    <Stack
      gap={2.25}
      data-testid="document-detail-container"
      sx={{
        width: '100%',
        maxWidth: tab === 1 || tab === 2 ? 1440 : 960,
        mx: 'auto',
        minWidth: 0,
        transition: 'max-width 180ms ease',
      }}
    >
      <Stack
        direction={{ xs: 'column', sm: 'row' }}
        justifyContent="space-between"
        alignItems={{ xs: 'flex-start', sm: 'flex-start' }}
        gap={2}
      >
        <DocumentTitle title={title} original={detail.data?.name} heading />
        {detail.data?.permissions.can_manage && (
          <Button
            variant="outlined"
            startIcon={<Icon name="upload" size={16} />}
            disabled={replace.isPending}
            onClick={() => replaceInput.current?.click()}
            sx={{ flexShrink: 0, whiteSpace: 'nowrap' }}
          >
            {replace.isPending ? '正在替换…' : '替换原始文件'}
          </Button>
        )}
      </Stack>

      <input
        ref={replaceInput}
        hidden
        type="file"
        accept=".pdf,.md,application/pdf,text/markdown"
        onChange={(event) => {
          const file = event.target.files?.[0];
          if (file) replace.mutate(file);
          event.currentTarget.value = '';
        }}
      />
      {notice && <Alert severity={notice.severity} onClose={() => setNotice(null)}>{notice.text}</Alert>}
      <QueryStatus query={detail} />

      {detail.data && (
        <Paper
          elevation={0}
          sx={{
            borderRadius: '14px',
            border: '1px solid #E2E8F0',
            bgcolor: '#FFFFFF',
            boxShadow: '0 1px 3px rgba(15, 23, 42, 0.04)',
            overflow: 'hidden',
          }}
        >
          <Tabs
            value={tab}
            onChange={(_, next) => setTab(next)}
            variant="scrollable"
            scrollButtons="auto"
            sx={{
              px: { xs: 1.5, sm: 2.5 },
              borderBottom: '1px solid #F1F5F9',
              minHeight: 48,
              '& .MuiTab-root': {
                minHeight: 48,
                fontWeight: 550,
                color: '#64748B',
                textTransform: 'none',
                '&:hover': { color: '#0F172A' },
                '&.Mui-selected': { color: 'primary.main', fontWeight: 700 },
              },
              '& .MuiTabs-indicator': {
                height: 2,
                borderRadius: 99,
              },
            }}
          >
            {TAB_NAMES.map((name) => <Tab key={name} label={name} />)}
          </Tabs>

          <Box sx={{ p: { xs: 2, sm: 3 } }}>
            {tab === 0 && (
              <Stack divider={<Divider sx={{ borderColor: '#F1F5F9' }} />} gap={3}>
                {/* 区块一：基础属性与阶段信息 */}
                <Box>
                  <Box
                    data-testid="document-meta-grid"
                    sx={{
                      display: 'grid',
                      gridTemplateColumns: {
                        xs: '1fr',
                        sm: 'repeat(2, minmax(0, 1fr))',
                        md: 'repeat(3, minmax(0, 1fr))',
                      },
                      gap: 1.5,
                    }}
                  >
                    {[
                      {
                        label: '类型',
                        value: (
                          <Typography fontSize={13.5} fontWeight={650} sx={{ fontFamily: MONO_FONT }}>
                            {detail.data.extension.toUpperCase()}
                          </Typography>
                        ),
                      },
                      {
                        label: '文件大小',
                        value: (
                          <Typography fontSize={13.5} fontWeight={650} sx={{ fontFamily: MONO_FONT }}>
                            {fileSize(detail.data.size_bytes)}
                          </Typography>
                        ),
                      },
                      {
                        label: '文档版本',
                        value: (
                          <Typography fontSize={13.5} fontWeight={650} sx={{ fontFamily: MONO_FONT }}>
                            V{detail.data.latest_source_revision}
                          </Typography>
                        ),
                      },
                      {
                        label: '上传状态',
                        value: (
                          <Stack direction="row" alignItems="center" gap={0.85}>
                            <Box
                              component="span"
                              sx={{
                                width: 8,
                                height: 8,
                                borderRadius: '50%',
                                bgcolor: detail.data.upload_state === 'uploaded' ? 'success.main' : 'text.secondary',
                                flexShrink: 0,
                              }}
                            />
                            <Typography fontSize={13} fontWeight={600} color="text.primary">
                              {detail.data.upload_state === 'uploaded' ? '已上传' : detail.data.upload_status}
                            </Typography>
                          </Stack>
                        ),
                      },
                      {
                        label: '目标阶段',
                        value: (
                          <Typography fontSize={13.5} fontWeight={700} sx={{ fontFamily: MONO_FONT }}>
                            {targetStage ? taskStageLabel(targetStage) : '未设置'}
                          </Typography>
                        ),
                      },
                      {
                        label: '实际完成阶段',
                        value: (
                          <Chip size="small" variant="outlined" color={completedStage ? 'success' : freshness.isError ? 'error' : 'default'}
                            label={completedLabel ?? (freshness.isPending ? '加载中' : '阶段获取失败')} />
                        ),
                      },
                    ].map((field) => (
                      <Box
                        key={field.label}
                        sx={{
                          p: 1.75,
                          borderRadius: 2,
                          bgcolor: 'rgba(248, 250, 252, 0.85)',
                          border: '1px solid #E2E8F0',
                          minWidth: 0,
                          display: 'flex',
                          flexDirection: 'column',
                          justifyContent: 'space-between',
                          gap: 0.75,
                        }}
                      >
                        <Typography fontSize={11} fontWeight={600} color="#64748B" letterSpacing="0.02em">
                          {field.label}
                        </Typography>
                        <Box sx={{ display: 'flex', alignItems: 'center', minHeight: 24 }}>{field.value}</Box>
                      </Box>
                    ))}
                  </Box>
                </Box>

                {filename && filename !== detail.data.name && filename !== title &&
                  <Typography variant="body2" sx={{ overflowWrap: 'anywhere' }}>原始文件名 · {filename}</Typography>}
                <DocumentAiSection key={JSON.stringify([documentId, kbId])} document={detail.data} kbId={kbId}
                  canViewTasks={auth.role !== 'USER'} />
                {/* 区块三：文档保密级别 */}
                <Stack
                  direction={{ xs: 'column', sm: 'row' }}
                  justifyContent="space-between"
                  alignItems={{ xs: 'flex-start', sm: 'center' }}
                  gap={1.5}
                  data-testid="document-confidentiality-section"
                >
                  <Typography fontSize={15} fontWeight={750} color="text.primary">
                    文档保密级别
                  </Typography>
                  {detail.data.permissions.can_manage_confidentiality ? (
                    <Stack direction="row" alignItems="center" gap={1} flexWrap="wrap">
                      <Button
                        size="small"
                        variant={!detail.data.confidential ? 'contained' : 'outlined'}
                        aria-pressed={!detail.data.confidential}
                        disabled={confidentiality.isPending}
                        onClick={() => {
                          if (detail.data?.confidential) confidentiality.mutate(false);
                        }}
                        sx={!detail.data.confidential
                          ? {
                            bgcolor: '#334155',
                            color: '#FFFFFF',
                            '&:hover': { bgcolor: '#1E293B' },
                          }
                          : {
                            borderColor: '#CBD5E1',
                            color: '#475569',
                            '&:hover': { borderColor: '#94A3B8', bgcolor: '#F8FAFC' },
                          }}
                      >
                        普通
                      </Button>
                      <Button
                        size="small"
                        variant={detail.data.confidential ? 'contained' : 'outlined'}
                        aria-pressed={detail.data.confidential}
                        disabled={confidentiality.isPending}
                        startIcon={<Icon name="lock" size={13} />}
                        onClick={() => {
                          if (detail.data && !detail.data.confidential) confidentiality.mutate(true);
                        }}
                        sx={detail.data.confidential
                          ? {
                            bgcolor: '#FEF3C7',
                            color: '#92400E',
                            border: '1px solid #F59E0B',
                            boxShadow: 'none',
                            fontWeight: 700,
                            '&:hover': { bgcolor: '#FDE68A', boxShadow: 'none' },
                          }
                          : {
                            borderColor: '#CBD5E1',
                            color: '#475569',
                            '&:hover': { borderColor: '#F59E0B', color: '#92400E', bgcolor: '#FFFBEB' },
                          }}
                      >
                        保密
                      </Button>
                    </Stack>
                  ) : (
                    <Chip
                      size="small"
                      icon={detail.data.confidential ? <Icon name="lock" size={12} /> : undefined}
                      label={detail.data.confidential ? '保密' : '普通'}
                      sx={detail.data.confidential
                        ? {
                          height: 26,
                          bgcolor: '#FEF3C7',
                          color: '#92400E',
                          border: '1px solid #FDE68A',
                          fontWeight: 700,
                          '& .MuiChip-icon': { color: '#92400E', ml: 0.75, mr: -0.25 },
                        }
                        : {
                          height: 26,
                          bgcolor: '#F1F5F9',
                          color: '#475569',
                          fontWeight: 680,
                        }}
                    />
                  )}
                </Stack>

                <DocumentEmbeddingFreshness
                  documentId={documentId}
                  kbId={kbId}
                  canManage={detail.data.permissions.can_update_embedding === true}
                />

                {/* 区块五：知识库归属（仅 SUPER_ADMIN 可见） */}
                {auth.role === 'SUPER_ADMIN' && (
                  <Box data-testid="document-kb-membership-section">
                    <Stack
                      direction={{ xs: 'column', sm: 'row' }}
                      justifyContent="space-between"
                      alignItems={{ xs: 'flex-start', sm: 'center' }}
                      gap={1.5}
                      mb={1.75}
                    >
                      <Stack direction="row" alignItems="center" gap={1}>
                        <Typography fontSize={15} fontWeight={750} color="text.primary">
                          知识库归属
                        </Typography>
                        <Chip
                          size="small"
                          label={detail.data.knowledge_bases.length}
                          sx={{
                            height: 22,
                            minWidth: 26,
                            bgcolor: '#F1F5F9',
                            color: '#334155',
                            fontWeight: 700,
                            fontSize: 12,
                          }}
                        />
                      </Stack>
                      <Stack direction="row" alignItems="center" gap={1} flexWrap="wrap">
                        <TextField
                          select
                          size="small"
                          label="选择知识库"
                          value={kbToAdd}
                          disabled={!availableKbs.length || link.isPending}
                          onChange={(event) => setKbToAdd(event.target.value)}
                          sx={{ minWidth: 240 }}
                        >
                          {availableKbs.map((kb) => (
                            <MenuItem key={kb.kb_id} value={kb.kb_id}>{kb.name}</MenuItem>
                          ))}
                        </TextField>
                        <Tooltip title="关联知识库">
                          <span>
                            <IconButton color="primary" aria-label="关联知识库"
                              disabled={!kbToAdd || !availableKbs.length || link.isPending}
                              onClick={() => link.mutate()}>
                              <Icon name="plus" size={20} />
                            </IconButton>
                          </span>
                        </Tooltip>
                      </Stack>
                    </Stack>

                    {detail.data.knowledge_bases.length === 0 ? (
                      <Box
                        sx={{
                          py: 3,
                          px: 2,
                          textAlign: 'center',
                          border: '1px dashed #CBD5E1',
                          borderRadius: 2,
                          bgcolor: '#F8FAFC',
                        }}
                      >
                        <Typography variant="body2" color="text.secondary">
                          暂未关联知识库
                        </Typography>
                      </Box>
                    ) : (
                      <TableContainer
                        sx={{
                          border: '1px solid #E2E8F0',
                          borderRadius: 2,
                          overflowX: 'auto',
                        }}
                      >
                        <Table size="small" sx={{
                          tableLayout: 'fixed', minWidth: 420,
                          '& th, & td': { px: 1.5, py: 1, borderColor: '#F1F5F9' },
                          '& thead th': { bgcolor: '#F8FAFC', fontWeight: 700, fontSize: 12.5, color: '#475569' },
                        }}>
                          <TableHead>
                            <TableRow>
                              <TableCell>知识库</TableCell>
                              <TableCell width={100}>保密级别</TableCell>
                              <TableCell width={100} align="center">参与检索</TableCell>
                              <TableCell width={72} align="right">操作</TableCell>
                            </TableRow>
                          </TableHead>
                          <TableBody>
                            {detail.data.knowledge_bases.map((kb) => (
                              <TableRow
                                key={kb.kb_id}
                                sx={{ '&:hover': { bgcolor: '#F8FAFC' }, '&:last-child td': { borderBottom: 0 } }}
                              >
                                <TableCell>
                                  <Stack direction="row" alignItems="center" gap={1}>
                                    <Tooltip title={kb.visibility === 'public' ? '公开知识库' : '私有知识库'}>
                                      <Box component="span" tabIndex={0} sx={{ display: 'flex', color: 'text.secondary' }}>
                                        <Icon name={kb.visibility === 'public' ? 'globe' : 'lock'} size={16} />
                                      </Box>
                                    </Tooltip>
                                    <Typography noWrap variant="body2" fontWeight={600} title={kb.name}>{kb.name}</Typography>
                                  </Stack>
                                </TableCell>
                                <TableCell>
                                  <Chip size="small" variant="outlined" color={kb.kb_confidential ? 'warning' : 'default'}
                                    label={kb.kb_confidential ? '保密' : '普通'} />
                                </TableCell>
                                <TableCell align="center">
                                  <Tooltip title={kb.retrieval_enabled !== false ? '已参与检索' : '未参与检索'}>
                                    <span>
                                    <Switch
                                      size="small"
                                      checked={kb.retrieval_enabled !== false}
                                      disabled={retrieval.isPending}
                                      onChange={(event) => retrieval.mutate({
                                        kbId: kb.kb_id,
                                        enabled: event.target.checked,
                                      })}
                                      slotProps={{
                                        input: {
                                          'aria-label': `${kb.retrieval_enabled !== false ? '停用' : '启用'}检索 ${kb.name}`,
                                        },
                                      }}
                                    />
                                    </span>
                                  </Tooltip>
                                </TableCell>
                                <TableCell align="right">
                                  <Tooltip title="解除关联">
                                    <span>
                                      <IconButton size="small" color="error" disabled={unlink.isPending}
                                        aria-label={`解除关联 ${kb.name}`} onClick={() => setUnlinkTarget(kb)}>
                                        <SvgIcon fontSize="small">
                                          <path fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round"
                                            d="M3 3l18 18M9 7H7a5 5 0 0 0 0 10h3M14 7h3a5 5 0 0 1 3 9M8 12h5" />
                                        </SvgIcon>
                                      </IconButton>
                                    </span>
                                  </Tooltip>
                                </TableCell>
                              </TableRow>
                            ))}
                          </TableBody>
                        </Table>
                      </TableContainer>
                    )}
                  </Box>
                )}
              </Stack>
            )}
            {tab === 1 && selectedSource && (
              <Stack gap={2} data-testid="source-markdown-workspace">
                {sources.isError && <QueryStatus query={sources} />}
                <Stack
                  direction={{ xs: 'column', md: 'row' }}
                  alignItems={{ xs: 'stretch', md: 'center' }}
                  justifyContent="space-between"
                  gap={1.5}
                  sx={{
                    p: 1.5,
                    borderRadius: 2,
                    bgcolor: '#F8FAFC',
                    border: '1px solid #E2E8F0',
                  }}
                >
                  <FormControl size="small" sx={{ minWidth: { xs: '100%', sm: 280 }, maxWidth: 460 }}>
                    <InputLabel>原始文件版本</InputLabel>
                    <Select
                      label="原始文件版本"
                      value={selectedSource.source_version_id}
                      onChange={(event) => setSourceId(event.target.value)}
                    >
                      {(sources.data ?? [selectedSource]).map((source) => (
                        <MenuItem key={source.source_version_id} value={source.source_version_id}>
                          V{source.revision} · {source.filename} · {taskStageLabel(source.target_stage)}
                        </MenuItem>
                      ))}
                    </Select>
                  </FormControl>
                  <Typography
                    variant="caption"
                    color="text.secondary"
                    sx={{ fontFamily: MONO_FONT, wordBreak: 'break-all' }}
                  >
                    V{selectedSource.revision} · {selectedSource.extension.toUpperCase()} · {fileSize(selectedSource.size_bytes)} · 目标 {taskStageLabel(selectedSource.target_stage)}
                  </Typography>
                </Stack>

                <Box
                  data-testid="source-markdown-layout"
                  data-layout="split"
                  sx={{
                    display: 'grid',
                    gridTemplateColumns: {
                      xs: '1fr',
                      lg: 'minmax(0, 3fr) minmax(0, 2fr)',
                    },
                    gap: 2.5,
                    alignItems: 'start',
                  }}
                >
                  <Stack gap={1} minWidth={0}>
                    <Stack direction="row" alignItems="center" justifyContent="space-between" minHeight={28}>
                      <Typography fontSize={15} fontWeight={750} color="text.primary">
                        {selectedSource.extension === 'md' ? '原始文件（Markdown 原件）' : '原始文件'}
                      </Typography>
                      <Button component="a" size="small" download={selectedSource.filename}
                        href={documentManagementApi.sourceContentUrl(documentId, selectedSource.source_version_id, kbId)}>
                        下载原件
                      </Button>
                    </Stack>
                    <SourcePreview
                      documentId={documentId}
                      sourceVersionId={selectedSource.source_version_id}
                      extension={selectedSource.extension}
                      kbId={kbId}
                    />
                  </Stack>
                  <Stack gap={1} minWidth={0}>
                    <Stack direction="row" alignItems="center" justifyContent="space-between" minHeight={28} gap={1} flexWrap="wrap">
                      <Stack direction="row" alignItems="center" gap={1}>
                        <Typography fontSize={15} fontWeight={750} color="text.primary">
                          Markdown
                        </Typography>
                        {activeMarkdown ? (
                          <Chip
                            size="small"
                            label={
                              activeMarkdown.kind === 'direct_md'
                                ? 'Artifact · direct_md'
                                : activeMarkdown.enhanced || activeMarkdown.kind === 'vlm_captioned'
                                  ? 'Artifact · 含图片描述'
                                  : 'Artifact · MinerU'
                            }
                            sx={{ height: 22, bgcolor: '#ECFDF5', color: '#047857', fontSize: 11, fontWeight: 650 }}
                          />
                        ) : (
                          <Chip
                            size="small"
                            label={markdownVersions.isLoading ? '检查中…' : '尚未生成'}
                            sx={{ height: 22, bgcolor: '#E2E8F0', color: '#475569', fontSize: 11, fontWeight: 650 }}
                          />
                        )}
                      </Stack>
                      {activeMarkdown && selectedSource.extension === 'pdf' && (
                        <RegenerateCaptionsBar
                          documentId={documentId}
                          kbId={kbId}
                          onNotice={setNotice}
                        />
                      )}
                    </Stack>
                    {markdownVersions.isError && <QueryStatus query={markdownVersions} />}
                    {versions.length > 1 && <TextField select size="small" label="Markdown 版本" fullWidth
                      value={selection.key} onChange={event => setMarkdownKey(event.target.value)}>
                      {versions.map(({ key, label, item }) => <MenuItem key={key} value={key}>
                        {label} · {formatResourceTime(item.created_at)}
                      </MenuItem>)}
                    </TextField>}
                    {activeMarkdown?.structure && !selection.raw &&
                      <Alert severity={activeMarkdown.structure.warnings.length ? 'warning' : 'info'}
                        sx={{ overflowWrap: 'anywhere' }}>
                        {structureSummary(activeMarkdown.structure)} · 规则 {activeMarkdown.structure.version}
                      </Alert>}
                    {activeMarkdown ? (
                      <MarkdownArtifactPreview
                        key={selection.key}
                        raw={selection.raw}
                        documentId={documentId}
                        markdownId={activeMarkdown.markdown_id}
                        kbId={kbId}
                      />
                    ) : (
                      <Stack
                        alignItems="center"
                        justifyContent="center"
                        textAlign="center"
                        gap={1}
                        data-testid="markdown-empty-status"
                        sx={{
                          px: 3,
                          py: 5,
                          height: { xs: 'auto', lg: 'clamp(680px, calc(100vh - 300px), 820px)' },
                          minHeight: 160,
                          boxSizing: 'border-box',
                          borderRadius: 2,
                          bgcolor: '#F8FAFC',
                          border: '1px dashed #CBD5E1',
                        }}
                      >
                        <Box component="span" sx={{ color: '#64748B', display: 'inline-flex' }}>
                          <Icon name="info" size={20} />
                        </Box>
                        <Typography fontSize={14} fontWeight={700} color="text.primary">
                          Markdown 尚未生成
                        </Typography>
                        <Typography variant="caption" color="#64748B" sx={{ maxWidth: 320, lineHeight: 1.6 }}>
                          {selectedSource.extension === 'md'
                            ? '当前仅保存原始上传的 Markdown 文件，尚未开放 Markdown Artifact 处理阶段。'
                            : '当前仅保存原始文件，尚未开放 Markdown 处理阶段。'}
                        </Typography>
                      </Stack>
                    )}
                  </Stack>
                </Box>
              </Stack>
            )}
            {tab === 2 && (
              <DocumentChunkTab key={JSON.stringify([documentId, kbId])} documentId={documentId} kbId={kbId} />
            )}
            {tab === 3 && (
              <Stack gap={1.5} data-testid="document-history-section">
                {history.isError ? (
                  <Alert severity="error" action={<Button color="inherit" onClick={() => void history.refetch()}>重试</Button>}>
                    {history.error instanceof ApiError && history.error.status === 403
                      ? '无权查看处理历史' : '无法加载处理历史，请稍后重试'}
                  </Alert>
                ) : <QueryStatus query={history} />}
                {history.isSuccess && !history.isFetching && history.data.length === 0 && (
                  <EmptyState title="暂无处理历史" detail="当前文档尚未记录操作事件。" />
                )}
                {history.isFetching && !history.isLoading && <Typography variant="caption">正在刷新处理历史…</Typography>}
                {!history.isError && (history.data ?? []).length > 0 && (
                  <DocumentHistoryTimeline
                    key={documentId}
                    events={history.data ?? []}
                    canOpenTaskCenter={auth.role === 'ADMIN' || auth.role === 'SUPER_ADMIN'}
                  />
                )}
              </Stack>
            )}
            {tab === 4 && (
              <DocumentRetrievalPanel
                documentId={documentId}
                kbId={kbId}
                key={JSON.stringify([documentId, kbId])}
              />
            )}
          </Box>
        </Paper>
      )}
      <Dialog open={Boolean(unlinkTarget)} onClose={() => setUnlinkTarget(null)}>
        <DialogTitle>确认解除知识库关联</DialogTitle>
        <DialogContent>
          <Typography pt={0.5}>
            确认解除当前文档与知识库「<strong>{unlinkTarget?.name}</strong>」的关联？文档、历史版本及原始文件均保留，不影响其他知识库。
          </Typography>
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setUnlinkTarget(null)}>取消</Button>
          <Button
            variant="contained"
            color="error"
            disabled={!unlinkTarget || unlink.isPending}
            onClick={() => unlinkTarget && unlink.mutate(unlinkTarget.kb_id)}
          >
            确认解除关联
          </Button>
        </DialogActions>
      </Dialog>
    </Stack>
  );
}

export const DocumentManagementDetails = DocumentManagementDetailsV3;
