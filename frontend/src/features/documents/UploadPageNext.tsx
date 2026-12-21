import {
  useEffect,
  useMemo,
  useRef,
  useState,
  type DragEvent,
} from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import {
  Alert,
  Box,
  Button,
  Checkbox, FormControlLabel, Switch,
  Chip,
  InputAdornment,
  Paper,
  Radio,
  Snackbar,
  Stack,
  TextField,
  Tooltip,
  Typography,
} from '@mui/material';
import { Link, Navigate, useNavigate } from 'react-router-dom';
import {
  documentManagementApi,
  type UploadKBOption,
  type UploadResult,
} from '../../api/documentManagement';
import {
  ALL_TASK_SLIDER_STAGES,
  ALL_TASK_STAGES,
  TASK_SLIDER_LABELS,
  fromTaskStage,
  maximumTaskStage,
  toTaskStage,
  type TaskDisplayStage,
} from '../../api/taskCenter';
import type { AuthSession } from '../../api/users';
import {
  ActionIconButton,
  EmptyState,
  Icon,
  PageHeader,
  QueryStatus,
  fileSize,
} from '../../components/ui';
import { useAuth } from '../../hooks/useAuth';
import { useUrlState } from '../../hooks/useUrlState';
import { UploadConfirmDialog } from './UploadConfirmDialog';
import { UploadTargetStageSlider } from './UploadTargetStageSlider';
import {
  useUploadQueue,
  type UploadQueueItem,
  type UploadSubmissionConfig,
} from './uploadQueue';

const MAX_UPLOAD_BYTES = 64 * 1024 * 1024;
const ACCEPTED_EXTENSIONS = new Set(['pdf', 'md']);

type Classification = 'ORDINARY' | 'CONFIDENTIAL' | null;

interface UploadNotice {
  severity: 'success' | 'info' | 'warning' | 'error';
  message: string;
}

function canChooseConfidential(auth: AuthSession) {
  return auth.role === 'SUPER_ADMIN' || auth.can_view_confidential === true;
}

function fileExtension(filename: string) {
  const dot = filename.lastIndexOf('.');
  return dot >= 0 ? filename.slice(dot + 1).toLowerCase() : '';
}

function selectedMegabytes(items: UploadQueueItem[]) {
  const bytes = items.reduce((sum, item) => sum + item.file.size, 0);
  return `${(bytes / 1024 / 1024).toFixed(2)} MB`;
}

function summarizedNames(names: string[]) {
  if (!names.length) return '';
  const clean = (value: string) => value.length > 32 ? `${value.slice(0, 29)}…` : value;
  return names.length === 1
    ? clean(names[0])
    : `${clean(names[0])} 等 ${names.length} 个文件`;
}

function sameIds(left: string[], right: string[]) {
  return left.length === right.length && left.every((value, index) => value === right[index]);
}

function StepHeading({
  number,
  title,
  required = false,
  aside,
}: {
  number: number;
  title: string;
  required?: boolean;
  aside?: React.ReactNode;
}) {
  return (
    <Stack direction="row" alignItems="center" justifyContent="space-between" gap={1.5} flexWrap="wrap">
      <Stack direction="row" alignItems="center" gap={1.1} minWidth={0}>
        <Box
          component="span"
          aria-hidden
          sx={{
            width: 22,
            height: 22,
            borderRadius: '50%',
            bgcolor: 'primary.main',
            color: '#FFFFFF',
            display: 'inline-grid',
            placeItems: 'center',
            fontSize: 12,
            fontWeight: 760,
            flexShrink: 0,
          }}
        >
          {number}
        </Box>
        <Typography component="h2" fontSize={15} fontWeight={750} color="text.primary">
          {title}
        </Typography>
        {required && (
          <Chip
            size="small"
            label="必选"
            sx={{ height: 21, bgcolor: '#EEECFF', color: '#403AB5', fontWeight: 700, fontSize: 11 }}
          />
        )}
      </Stack>
      {aside && (
        <Typography variant="caption" color="text.secondary" flexShrink={0}>
          {aside}
        </Typography>
      )}
    </Stack>
  );
}

function UploadFileBadge({ file }: { file: File }) {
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
      {fileExtension(file.name).toUpperCase()}
    </Box>
  );
}

export function UploadPage() {
  const auth = useAuth();
  const { params } = useUrlState();
  if (auth.role === 'USER') return <Navigate to="/" replace />;
  const initialKb = params.get('kb') ?? '';
  return <UploadPageContent auth={auth} initialKb={initialKb} />;
}

function UploadPageContent({
  auth,
  initialKb,
}: {
  auth: AuthSession;
  initialKb: string;
}) {
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const fileInput = useRef<HTMLInputElement>(null);
  const qualified = canChooseConfidential(auth);
  const previousQualification = useRef(qualified);
  const stageSelected = useRef(false);
  const contextInitialized = useRef<string | null>(null);
  const queue = useUploadQueue();
  const [classification, setClassification] = useState<Classification>(
    qualified ? null : 'ORDINARY',
  );
  const [selectedKbs, setSelectedKbs] = useState<string[]>(
    () => initialKb ? [initialKb] : [],
  );
  const [images, setImages] = useState<boolean>();
  const [targetStage, setTargetStage] = useState<TaskDisplayStage>('UPLOAD');
  const [kbSearch, setKbSearch] = useState('');
  const [dragging, setDragging] = useState(false);
  const [dialogOpen, setDialogOpen] = useState(false);
  const [notice, setNotice] = useState<UploadNotice | null>(null);

  const options = useQuery({
    queryKey: ['phase3-document-upload-options', auth.principal_id],
    queryFn: ({ signal }) => documentManagementApi.uploadOptions(signal),
  });

  const legalKbs = useMemo<UploadKBOption[]>(() => {
    if (!options.data) return [];
    return options.data.knowledge_bases.filter((kb) =>
      qualified || !kb.confidential);
  }, [options.data, qualified]);
  const legalKbIds = useMemo(
    () => new Set(legalKbs.map((kb) => kb.kb_id)),
    [legalKbs],
  );
  const selectedLegalKbs = useMemo(
    () => legalKbs.filter((kb) => selectedKbs.includes(kb.kb_id)),
    [selectedKbs, legalKbs],
  );
  const selectedLegalKbIds = useMemo(
    () => selectedLegalKbs.map((kb) => kb.kb_id),
    [selectedLegalKbs],
  );
  const filteredKbs = useMemo(() => {
    const term = kbSearch.trim().toLowerCase();
    if (!term) return legalKbs;
    return legalKbs.filter((kb) => kb.name.toLowerCase().includes(term));
  }, [kbSearch, legalKbs]);
  const serverMaximum = options.data?.maximum_open_stage;
  const maximumTaskDisplayStage = maximumTaskStage(serverMaximum ?? 'UPLOAD');
  const invalidRequestedContext = Boolean(
    initialKb && options.data && !legalKbIds.has(initialKb),
  );
  const effectiveClassification: Classification = qualified ? classification : 'ORDINARY';
  const effectiveLabel = effectiveClassification === 'CONFIDENTIAL'
    ? 'Confidential（保密）'
    : 'Ordinary（普通）';

  useEffect(() => {
    if (previousQualification.current !== qualified) {
      previousQualification.current = qualified;
      setClassification(qualified ? null : 'ORDINARY');
    } else if (!qualified) {
      setClassification((current) => current === 'ORDINARY' ? current : 'ORDINARY');
    }
  }, [qualified]);

  useEffect(() => {
    if (!options.data) return;
    setSelectedKbs((current) => {
      let next = current.filter((id) => legalKbIds.has(id));
      if (contextInitialized.current !== initialKb) {
        contextInitialized.current = initialKb;
        if (initialKb && legalKbIds.has(initialKb) && !next.includes(initialKb)) {
          next = [...next, initialKb];
        }
      }
      return sameIds(current, next) ? current : next;
    });
  }, [options.data, legalKbIds, initialKb]);

  useEffect(() => {
    if (!options.data) return;
    const maximum = maximumTaskStage(options.data.maximum_open_stage);
    if (!stageSelected.current) {
      const policy = options.data.processing_defaults;
      setTargetStage(policy ? toTaskStage(policy.target_stage) : maximum);
      return;
    }
    const maximumIndex = ALL_TASK_STAGES.indexOf(maximum);
    setTargetStage((current) => {
      const currentIndex = ALL_TASK_STAGES.indexOf(current);
      return currentIndex < 0 || currentIndex > maximumIndex ? maximum : current;
    });
  }, [options.data]);

  const showNotice = (severity: UploadNotice['severity'], message: string) => {
    setNotice({ severity, message });
  };

  const addIncomingFiles = (incoming: File[]) => {
    if (queue.isRunning || !incoming.length) return;
    const valid: File[] = [];
    const unsupported: string[] = [];
    const invalidSize: string[] = [];
    for (const file of incoming) {
      if (!ACCEPTED_EXTENSIONS.has(fileExtension(file.name))) {
        unsupported.push(file.name);
      } else if (file.size <= 0 || file.size > MAX_UPLOAD_BYTES) {
        invalidSize.push(file.name);
      } else {
        valid.push(file);
      }
    }
    const { duplicateCount } = queue.addFiles(valid);
    const messages: string[] = [];
    if (unsupported.length) {
      messages.push(`已跳过不支持的文件：${summarizedNames(unsupported)}（仅支持 PDF / MD）。`);
    }
    if (invalidSize.length) {
      messages.push(`已跳过空文件或超过 64 MB 的文件：${summarizedNames(invalidSize)}。`);
    }
    if (duplicateCount) messages.push(`已忽略 ${duplicateCount} 个重复文件。`);
    if (messages.length) showNotice('warning', messages.join(' '));
  };

  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setDragging(false);
    addIncomingFiles(Array.from(event.dataTransfer.files));
  };

  const toggleKb = (kbId: string, checked: boolean) => {
    if (!legalKbIds.has(kbId)) return;
    setSelectedKbs((current) => checked
      ? Array.from(new Set([...current, kbId]))
      : current.filter((id) => id !== kbId));
  };

  const returnPath = initialKb
    ? `/knowledge-bases/${encodeURIComponent(initialKb)}`
    : '/documents';
  const runnableItems = queue.items.filter((item) =>
    item.status === 'PENDING' || item.status === 'FAILED');
  const missing: string[] = [];
  if (!queue.items.length) missing.push('尚未选择文件');
  if (!effectiveClassification) missing.push('尚未选择 Document 保密级别');
  if (!selectedLegalKbs.length) missing.push('尚未选择目标知识库');
  const nothingRunnable = queue.items.length > 0 && runnableItems.length === 0;
  const requirementText = missing.length
    ? missing.join(' · ')
    : nothingRunnable
      ? '所选文件均已处理，不会重复提交。'
      : '配置完整，可以提交。';
  const canSubmit = Boolean(
    options.data
    && !missing.length
    && !nothingRunnable
    && !queue.isRunning
    && effectiveClassification
    && selectedLegalKbs.length
  );

  const submissionConfig: UploadSubmissionConfig = {
    kbIds: selectedLegalKbIds,
    confidential: effectiveClassification === 'CONFIDENTIAL',
    targetStage: fromTaskStage(targetStage),
    analyzeImages: images ?? options.data?.processing_defaults?.analyze_images,
  };

  const invalidateDocumentQueries = () => {
    void queryClient.invalidateQueries({ queryKey: ['phase3-documents'] });
    void queryClient.invalidateQueries({ queryKey: ['phase3-kb-documents'] });
    void queryClient.invalidateQueries({ queryKey: ['phase3-kb-document-count'] });
  };

  const startUpload = async (ids: string[], config: UploadSubmissionConfig) => {
    const started = await queue.run(ids, config);
    if (started) invalidateDocumentQueries();
    return started;
  };

  const retryFailed = async (config: UploadSubmissionConfig) => {
    const failedIds = queue.items
      .filter((item) => item.status === 'FAILED' && !item.duplicate)
      .map((item) => item.id);
    if (!failedIds.length) return false;
    const started = await queue.run(failedIds, config);
    if (started) invalidateDocumentQueries();
    return started;
  };

  const continueUpload = () => {
    queue.clearAll();
    setClassification(qualified ? null : 'ORDINARY');
    setSelectedKbs(initialKb && legalKbIds.has(initialKb) ? [initialKb] : []);
    stageSelected.current = false;
    setImages(undefined);
    const policy = options.data?.processing_defaults;
    setTargetStage(policy ? toTaskStage(policy.target_stage) : maximumTaskStage(serverMaximum ?? 'UPLOAD'));
    void options.refetch();
    setKbSearch('');
    setDialogOpen(false);
  };

  const openDocument = (result: UploadResult) => {
    setDialogOpen(false);
    if (auth.role === 'SUPER_ADMIN') {
      navigate(`/documents/${encodeURIComponent(result.document_id)}`);
      return;
    }
    const contextKb = result.kb_ids.includes(initialKb) ? initialKb : result.kb_ids[0];
    navigate(
      `/documents/${encodeURIComponent(result.document_id)}`
      + (contextKb ? `?kb_id=${encodeURIComponent(contextKb)}` : ''),
    );
  };

  const pageHeader = (
    <PageHeader
      title="上传原始文件"
      description="本轮仅保存 PDF / MD 原始文件并建立共享文档关系，不会自动启动 MinerU、Chunk、Embedding 或任何发布任务。"
    />
  );

  return (
    <Stack gap={2.5} sx={{ width: '100%', maxWidth: 1100, mx: 'auto', minWidth: 0 }}>
      {pageHeader}
      <QueryStatus query={options} />

      {invalidRequestedContext && (
        <Alert severity="warning">
          当前知识库不在你的有效授权范围内，已清除该 KB 上下文，请从下方重新选择可管理的目标知识库。
        </Alert>
      )}

      {options.data && (
        <Paper
          elevation={0}
          sx={{
            border: '1px solid #E2E8F0',
            borderRadius: '16px',
            bgcolor: '#FFFFFF',
            boxShadow: '0 1px 3px rgba(15, 23, 42, 0.06)',
            overflow: 'visible',
          }}
        >
          <Box sx={{ p: { xs: 2.25, sm: 3 }, borderBottom: '1px solid #E2E8F0' }}>
            <StepHeading
              number={1}
              title="选择原始文件"
              required
              aside="支持多选 · PDF / MD"
            />
            <input
              ref={fileInput}
              hidden
              type="file"
              multiple
              accept=".pdf,.md,application/pdf,text/markdown"
              onChange={(event) => {
                addIncomingFiles(Array.from(event.target.files ?? []));
                event.target.value = '';
              }}
            />
            <Box
              role="button"
              tabIndex={0}
              aria-label="选择或拖放 PDF、Markdown 原始文件"
              onClick={() => !queue.isRunning && fileInput.current?.click()}
              onKeyDown={(event) => {
                if (event.key === 'Enter' || event.key === ' ') {
                  event.preventDefault();
                  if (!queue.isRunning) fileInput.current?.click();
                }
              }}
              onDragOver={(event) => {
                event.preventDefault();
                if (!queue.isRunning) setDragging(true);
              }}
              onDragLeave={() => setDragging(false)}
              onDrop={handleDrop}
              sx={{
                mt: 1.5,
                p: { xs: 2.25, sm: 3 },
                border: '1.5px dashed',
                borderColor: dragging ? 'primary.main' : '#CBD5E1',
                borderRadius: 2.5,
                bgcolor: dragging ? '#F5F3FF' : '#F8FAFC',
                textAlign: 'center',
                cursor: queue.isRunning ? 'default' : 'pointer',
                transition: 'border-color 140ms ease, background-color 140ms ease',
                '&:hover': {
                  borderColor: queue.isRunning ? '#CBD5E1' : '#8B85DF',
                  bgcolor: queue.isRunning ? '#F8FAFC' : '#F7F6FF',
                },
                '&:focus-visible': {
                  outline: '2px solid #4D46C8',
                  outlineOffset: 2,
                },
              }}
            >
              <Box
                sx={{
                  width: 42,
                  height: 42,
                  mx: 'auto',
                  mb: 1,
                  borderRadius: 2,
                  display: 'grid',
                  placeItems: 'center',
                  bgcolor: '#EEECFF',
                  color: '#4D46C8',
                }}
              >
                <Icon name="upload" size={22} />
              </Box>
              <Typography fontWeight={700} color="text.primary">
                拖放文件到此处，或点击选择
              </Typography>
              <Typography variant="caption" color="text.secondary" component="p" sx={{ mt: 0.5, mb: 0 }}>
                仅支持 PDF / MD，可多选；单文件不超过 64 MB
              </Typography>
            </Box>

            {queue.items.length > 0 && (
              <Box mt={1.75}>
                <Stack direction="row" alignItems="center" justifyContent="space-between" gap={1} mb={1}>
                  <Typography variant="body2" fontWeight={680}>
                    已选择 {queue.items.length} 个文件（共 {selectedMegabytes(queue.items)}）
                  </Typography>
                  <Button
                    size="small"
                    onClick={queue.clearAll}
                    disabled={queue.isRunning}
                    sx={{ minWidth: 0, px: 1 }}
                  >
                    清空全部
                  </Button>
                </Stack>
                <Box
                  sx={{
                    maxHeight: 220,
                    overflowY: 'auto',
                    border: '1px solid #E2E8F0',
                    borderRadius: 2,
                    bgcolor: '#FFFFFF',
                  }}
                >
                  {queue.items.map((item) => (
                    <Stack
                      key={item.id}
                      data-testid={`selected-file-${item.id}`}
                      direction="row"
                      alignItems="center"
                      gap={1.15}
                      sx={{
                        px: 1.4,
                        py: 1.05,
                        borderBottom: '1px solid #EEF2F6',
                        '&:last-of-type': { borderBottom: 0 },
                      }}
                    >
                      <UploadFileBadge file={item.file} />
                      <Box minWidth={0} flex={1}>
                        <Tooltip title={item.file.name} arrow>
                          <Typography variant="body2" fontWeight={640} noWrap>
                            {item.file.name}
                          </Typography>
                        </Tooltip>
                      </Box>
                      {item.status === 'SUCCESS' && (
                        <Chip size="small" color="success" label="已成功" />
                      )}
                      {item.status === 'FAILED' && (
                        <Chip size="small" color="error" variant="outlined" label="失败" />
                      )}
                      {item.status === 'UNKNOWN' && (
                        <Chip size="small" color="warning" variant="outlined" label="状态不明" />
                      )}
                      <Typography variant="caption" color="text.secondary" flexShrink={0}>
                        {fileSize(item.file.size)}
                      </Typography>
                      <ActionIconButton
                        icon="close"
                        iconSize={16}
                        label={`移除文件 ${item.file.name}`}
                        tooltip="移除"
                        disabled={queue.isRunning}
                        onClick={() => queue.removeFile(item.id)}
                      />
                    </Stack>
                  ))}
                </Box>
              </Box>
            )}
          </Box>

          <Box
            sx={{
              display: 'grid',
              gridTemplateColumns: { xs: '1fr', md: 'repeat(2, minmax(0, 1fr))' },
              borderBottom: '1px solid #E2E8F0',
            }}
          >
            <Box
              sx={{
                p: { xs: 2.25, sm: 3 },
                borderBottom: { xs: '1px solid #E2E8F0', md: 0 },
                borderRight: { md: '1px solid #E2E8F0' },
              }}
            >
              <StepHeading
                number={2}
                title="选择 Document 保密级别"
                required={qualified}
                aside={qualified ? undefined : '只读'}
              />
              {qualified ? (
                <>
                  <Typography variant="body2" color="text.secondary" mt={0.75}>
                    该级别全局生效，不继承知识库分类，适用于全部历史版本。
                  </Typography>
                  <Box
                    sx={{
                      display: 'grid',
                      gridTemplateColumns: { xs: '1fr', sm: 'repeat(2, minmax(0, 1fr))' },
                      gap: 1.25,
                      mt: 1.5,
                    }}
                  >
                    {([
                      { value: 'ORDINARY' as const, label: 'Ordinary（普通）' },
                      { value: 'CONFIDENTIAL' as const, label: 'Confidential（保密）' },
                    ]).map((option) => {
                      const selected = classification === option.value;
                      const confidential = option.value === 'CONFIDENTIAL';
                      const amber = confidential && selected;
                      return (
                        <Box
                          component="label"
                          key={option.value}
                          sx={{
                            display: 'flex',
                            alignItems: 'center',
                            justifyContent: 'space-between',
                            gap: 0.75,
                            minHeight: 54,
                            px: 1.35,
                            py: 1,
                            border: '1.5px solid',
                            borderColor: amber
                              ? '#D97706'
                              : selected
                                ? 'primary.main'
                                : '#E2E8F0',
                            borderRadius: 2,
                            bgcolor: amber
                              ? '#FFFBEB'
                              : selected
                                ? '#F7F6FF'
                                : '#FFFFFF',
                            color: amber ? '#B45309' : selected ? 'primary.main' : '#334155',
                            cursor: 'pointer',
                            transition: 'border-color 140ms ease, background-color 140ms ease',
                            '&:hover': {
                              borderColor: amber ? '#D97706' : selected ? 'primary.main' : '#94A3B8',
                            },
                            '&:focus-within': {
                              boxShadow: '0 0 0 2px rgba(77, 70, 200, 0.18)',
                            },
                          }}
                        >
                          <Stack direction="row" alignItems="center" gap={0.65} minWidth={0}>
                            <Radio
                              value={option.value}
                              checked={selected}
                              onChange={() => setClassification(option.value)}
                              sx={{
                                p: 0.5,
                                color: amber ? '#B45309' : undefined,
                                '&.Mui-checked': { color: amber ? '#B45309' : 'primary.main' },
                              }}
                            />
                            <Typography fontSize={13} fontWeight={selected ? 720 : 620} noWrap>
                              {option.label}
                            </Typography>
                          </Stack>
                          {amber && <Icon name="lock" size={15} />}
                        </Box>
                      );
                    })}
                  </Box>
                </>
              ) : (
                <Box
                  data-testid="ordinary-locked"
                  sx={{
                    mt: 1.5,
                    display: 'flex',
                    alignItems: 'center',
                    gap: 1.1,
                    px: 1.5,
                    py: 1.35,
                    border: '1px solid #E2E8F0',
                    borderRadius: 2,
                    bgcolor: '#F8FAFC',
                    color: '#475569',
                  }}
                >
                  <Icon name="lock" size={18} />
                  <Box minWidth={0} flex={1}>
                    <Typography fontSize={13} fontWeight={720}>
                      Ordinary（普通）
                    </Typography>
                    <Typography variant="caption" color="text.secondary">
                      已自动锁定为普通级别
                    </Typography>
                  </Box>
                  <Chip size="small" label="只读" />
                </Box>
              )}
            </Box>

            <Box sx={{ p: { xs: 2.25, sm: 3 } }}>
              <StepHeading
                number={3}
                title="选择目标知识库"
                aside={`已选 ${selectedLegalKbs.length} 个`}
              />
              <Typography variant="body2" color="text.secondary" mt={0.75}>
                每个文件创建独立 Document，多选知识库仅建立共享关联。
              </Typography>

              {legalKbs.length === 0 ? (
                <EmptyState
                  title="没有可管理的目标知识库"
                  detail="请先从具备文档管理权限的知识库进入，或联系 SUPER_ADMIN 分配 KB 管理权限。"
                />
              ) : (
                <>
                  <TextField
                    fullWidth
                    label="搜索知识库"
                    placeholder="按知识库标识或名称搜索"
                    value={kbSearch}
                    onChange={(event) => setKbSearch(event.target.value)}
                    sx={{ mt: 1.5 }}
                    slotProps={{
                      input: {
                        startAdornment: (
                          <InputAdornment position="start">
                            <Icon name="search" size={16} />
                          </InputAdornment>
                        ),
                        endAdornment: kbSearch ? (
                          <InputAdornment position="end">
                            <ActionIconButton
                              icon="close"
                              label="清空搜索"
                              onClick={() => setKbSearch('')}
                            />
                          </InputAdornment>
                        ) : undefined,
                      },
                    }}
                  />
                  {filteredKbs.length === 0 ? (
                    <Box
                      sx={{
                        mt: 1.5,
                        py: 3,
                        px: 2,
                        textAlign: 'center',
                        border: '1px dashed #CBD5E1',
                        borderRadius: 2,
                        bgcolor: '#F8FAFC',
                      }}
                    >
                      <Typography variant="body2" color="text.secondary">
                        没有匹配的知识库。
                      </Typography>
                      <Button size="small" sx={{ mt: 1 }} onClick={() => setKbSearch('')}>
                        清空搜索
                      </Button>
                    </Box>
                  ) : (
                    <Box
                      sx={{
                        mt: 1.5,
                        maxHeight: 312,
                        overflowY: 'auto',
                        pr: 0.35,
                        display: 'grid',
                        gridTemplateColumns: {
                          xs: '1fr',
                          sm: 'repeat(2, minmax(0, 1fr))',
                          xl: 'repeat(auto-fit, minmax(215px, 1fr))',
                        },
                        gap: 1.25,
                      }}
                    >
                      {filteredKbs.map((kb) => {
                        const selected = selectedLegalKbIds.includes(kb.kb_id);
                        return (
                          <Box
                            component="label"
                            key={kb.kb_id}
                            data-testid={`kb-card-${kb.name}`}
                            data-selected={selected ? 'true' : 'false'}
                            sx={{
                              display: 'flex',
                              alignItems: 'flex-start',
                              gap: 1,
                              height: 92,
                              px: 1.5,
                              py: 1.35,
                              boxSizing: 'border-box',
                              border: '1px solid',
                              borderColor: selected ? 'primary.main' : '#E2E8F0',
                              boxShadow: selected ? 'inset 0 0 0 0.5px #4F46E5' : 'none',
                              borderRadius: 2,
                              bgcolor: selected ? '#F5F3FF' : '#FFFFFF',
                              cursor: 'pointer',
                              minWidth: 0,
                              transition: 'border-color 140ms ease, background-color 140ms ease',
                              '&:hover': {
                                borderColor: selected ? 'primary.main' : '#94A3B8',
                                bgcolor: selected ? '#F5F3FF' : '#F8FAFC',
                              },
                            }}
                          >
                            <Checkbox
                              size="small"
                              color="primary"
                              checked={selected}
                              onChange={(event) => toggleKb(kb.kb_id, event.target.checked)}
                              sx={{ p: 0.25, mt: -0.15, flexShrink: 0 }}
                            />
                            <Box
                              sx={{
                                minWidth: 0,
                                flex: 1,
                                height: '100%',
                                display: 'flex',
                                flexDirection: 'column',
                                justifyContent: 'space-between',
                              }}
                            >
                              <Tooltip title={kb.name} arrow>
                                <Typography
                                  fontSize={14}
                                  fontWeight={750}
                                  lineHeight={1.3}
                                  color="text.primary"
                                  sx={{
                                    display: '-webkit-box',
                                    WebkitLineClamp: 2,
                                    WebkitBoxOrient: 'vertical',
                                    overflow: 'hidden',
                                    wordBreak: 'break-word',
                                  }}
                                >
                                  {kb.name}
                                </Typography>
                              </Tooltip>
                              <Stack direction="row" gap={0.75} alignItems="center" flexWrap="nowrap">
                                <Chip
                                  size="small"
                                  label={kb.visibility === 'public' ? '公开' : '私有'}
                                  sx={{
                                    height: 22,
                                    bgcolor: '#F1F5F9',
                                    color: '#475569',
                                    fontSize: 11,
                                    fontWeight: 650,
                                  }}
                                />
                                <Chip
                                  size="small"
                                  icon={kb.confidential ? <Icon name="lock" size={11} /> : undefined}
                                  label={kb.confidential ? '保密' : '普通'}
                                  sx={kb.confidential
                                    ? {
                                      height: 22,
                                      bgcolor: '#FEF3C7',
                                      color: '#92400E',
                                      border: '1px solid #FDE68A',
                                      fontSize: 11,
                                      fontWeight: 700,
                                      '& .MuiChip-icon': { color: '#92400E', ml: 0.65, mr: -0.35 },
                                    }
                                    : {
                                      height: 22,
                                      bgcolor: '#F1F5F9',
                                      color: '#475569',
                                      fontSize: 11,
                                      fontWeight: 650,
                                    }}
                                />
                              </Stack>
                            </Box>
                          </Box>
                        );
                      })}
                    </Box>
                  )}
                </>
              )}
            </Box>
          </Box>

          <Box sx={{ p: { xs: 2.25, sm: 3 } }}>
            <StepHeading number={4} title="设置处理目标阶段" />
            <Box mt={1.5}>
              {serverMaximum && (
                <UploadTargetStageSlider
                  stages={ALL_TASK_SLIDER_STAGES}
                  maximumOpenStage={fromTaskStage(maximumTaskDisplayStage)}
                  value={fromTaskStage(targetStage)}
                  onChange={(stage) => { stageSelected.current = true; setTargetStage(toTaskStage(stage)); }}
                  stageLabels={TASK_SLIDER_LABELS}
                  onLockedAttempt={(message) => showNotice('warning', message)}
                />
              )}
              {['CHUNK', 'VECTOR_INDEX'].includes(targetStage) && <FormControlLabel label="本次分析图片"
                control={<Switch checked={images ?? options.data?.processing_defaults?.analyze_images ?? true}
                  onChange={e => setImages(e.target.checked)} />} />}
            </Box>
          </Box>

          <Stack
            direction={{ xs: 'column', md: 'row' }}
            alignItems={{ xs: 'stretch', md: 'center' }}
            justifyContent="space-between"
            gap={1.5}
            sx={{
              px: { xs: 2.25, sm: 3 },
              py: 2,
              borderTop: '1px solid #E2E8F0',
              bgcolor: '#F8FAFC',
              borderRadius: '0 0 16px 16px',
            }}
          >
            <Typography
              variant="body2"
              color={missing.length ? 'text.secondary' : 'success.dark'}
              fontWeight={missing.length ? 550 : 680}
              aria-live="polite"
            >
              {requirementText}
            </Typography>
            <Stack direction="row" gap={1} justifyContent={{ xs: 'flex-end', md: 'center' }} flexWrap="wrap">
              <Button component={Link} to={returnPath} disabled={queue.isRunning}>
                返回
              </Button>
              <Button
                variant="contained"
                startIcon={<Icon name="upload" size={16} />}
                disabled={!canSubmit}
                onClick={() => setDialogOpen(true)}
              >
                上传原始文件
              </Button>
            </Stack>
          </Stack>
        </Paper>
      )}

      {dialogOpen && options.data && (
        <UploadConfirmDialog
          open={dialogOpen}
          items={queue.items}
          config={submissionConfig}
          classificationLabel={effectiveLabel}
          confidentialityLocked={!qualified}
          selectedKbs={selectedLegalKbs}
          isRunning={queue.isRunning}
          onClose={() => setDialogOpen(false)}
          onStartUpload={startUpload}
          onRetryFailed={retryFailed}
          onContinue={continueUpload}
          onOpenDocument={openDocument}
        />
      )}

      <Snackbar
        open={Boolean(notice)}
        autoHideDuration={5000}
        onClose={(_, reason) => {
          if (reason !== 'clickaway') setNotice(null);
        }}
        anchorOrigin={{ vertical: 'top', horizontal: 'center' }}
        sx={{ mt: { xs: 6, sm: 7 } }}
      >
        <Alert
          severity={notice?.severity ?? 'warning'}
          variant="filled"
          onClose={() => setNotice(null)}
          sx={{ minWidth: 280, maxWidth: 620 }}
        >
          {notice?.message}
        </Alert>
      </Snackbar>
    </Stack>
  );
}
