import { useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import {
  Alert,
  Box,
  Button,
  Checkbox,
  Chip,
  CircularProgress,
  Dialog,
  DialogActions,
  DialogContent,
  DialogTitle,
  MenuItem,
  Paper,
  Popover,
  Stack,
  TextField,
  Tooltip,
  Typography,
} from '@mui/material';
import { ApiError } from '../../api/client';
import { DocumentTitle, documentTitle } from '../documents/DocumentTitle';
import {
  documentManagementApi,
  type DocumentCandidate,
} from '../../api/documentManagement';
import {
  knowledgeApi,
  type KnowledgeLibrary,
  type KnowledgeVisibility,
} from '../../api/v5Knowledge';
import {
  ConfirmDialog,
  EmptyState,
  ErrorState,
  Icon,
  Pagination,
  QueryStatus,
  fileSize,
  formatDate,
} from '../../components/ui';
import { useAuth } from '../../hooks/useAuth';
import {
  confidentialityLabel,
  DetailRow,
  KnowledgeStateChip,
  knowledgeKeys,
  ownerLabel,
  visibilityLabels,
} from './knowledgeBaseUi';

const CANDIDATE_PAGE_SIZE = 20;

function hasControlCharacters(value: string) {
  return Array.from(value).some((character) => {
    const code = character.charCodeAt(0);
    return code <= 31 || code === 127;
  });
}

export function KnowledgeBaseDialog({
  kb,
  onClose,
  onSaved,
  onError,
}: {
  kb?: KnowledgeLibrary;
  onClose: () => void;
  onSaved?: (kb: KnowledgeLibrary) => void;
  onError?: (error: unknown) => void;
}) {
  const auth = useAuth();
  const client = useQueryClient();
  const editing = Boolean(kb);
  const isSuperAdmin = auth.role === 'SUPER_ADMIN';
  const canCreateConfidential = isSuperAdmin
    || (auth.role === 'ADMIN' && Boolean(auth.can_view_confidential));
  const canChooseVisibility = isSuperAdmin;
  const canChooseConfidentiality = isSuperAdmin || (
    auth.role === 'ADMIN'
    && Boolean(auth.can_view_confidential)
    && (!editing || kb?.visibility === 'private')
  );
  const [name, setName] = useState(kb?.name ?? kb?.slug ?? '');
  const [description, setDescription] = useState(kb?.description ?? '');
  const [visibility, setVisibility] = useState<KnowledgeVisibility>(kb?.visibility ?? 'private');
  const [confidentiality, setConfidentiality] = useState(
    kb?.confidentiality ?? kb?.confidential ?? false,
  );
  const [localError, setLocalError] = useState('');
  const canEdit = !kb || kb.state === 'active';
  const unchanged = Boolean(
    kb
    && name.trim() === (kb.name || kb.slug)
    && (description.trim() || null) === kb.description
    && visibility === kb.visibility
    && confidentiality === kb.confidentiality,
  );
  const upgradingConfidential = Boolean(
    kb && kb.visibility === 'private' && !kb.confidential && confidentiality,
  );
  const downgradingConfidential = Boolean(
    kb && kb.visibility === 'private' && kb.confidential && !confidentiality,
  );
  const makingPublic = Boolean(
    kb && kb.visibility === 'private' && visibility === 'public',
  );
  const makingPrivate = Boolean(
    kb && kb.visibility === 'public' && visibility === 'private',
  );

  const save = useMutation({
    mutationFn: () => {
      setLocalError('');
      const normalizedName = name.trim();
      if (!normalizedName || normalizedName.length > 255 || hasControlCharacters(normalizedName)) {
        throw new Error('知识库名称必填，不超过 255 个字符，且不能包含控制字符。');
      }
      const normalizedDescription = description.trim() || null;
      if (normalizedDescription && normalizedDescription.length > 5000) {
        throw new Error('知识库描述不能超过 5000 个字符。');
      }
      if (!kb) {
        return knowledgeApi.create({
          name: normalizedName,
          description: normalizedDescription,
          visibility: isSuperAdmin ? visibility : 'private',
          confidentiality: canCreateConfidential ? confidentiality : false,
        });
      }
      if (kb.state !== 'active') {
        throw new Error('停用状态的知识库需先重新启用后再编辑。');
      }
      if (unchanged) {
        throw new Error('请先修改知识库信息。');
      }
      return knowledgeApi.update(kb.kb_id, {
        rev: kb.rev,
        name: normalizedName,
        description: normalizedDescription,
        ...(isSuperAdmin ? { visibility } : {}),
        ...(canChooseConfidentiality ? { confidentiality } : {}),
      });
    },
    onSuccess: (saved) => {
      client.setQueryData(knowledgeKeys.library(auth.principal_id, saved.kb_id), saved);
      void client.invalidateQueries({ queryKey: knowledgeKeys.root(auth.principal_id) });
      onSaved?.(saved);
      onClose();
    },
    onError: (error) => {
      onError?.(error);
      if (!(error instanceof ApiError) && error instanceof Error) setLocalError(error.message);
    },
  });

  const clearState = () => {
    setLocalError('');
    save.reset();
  };

  return <Dialog open onClose={save.isPending ? undefined : onClose} fullWidth maxWidth="sm">
    <DialogTitle>{editing ? '编辑知识库' : '创建知识库'}</DialogTitle>
    <Stack component="form" onSubmit={(event) => {
      event.preventDefault();
      if (!save.isPending) save.mutate();
    }}>
      <DialogContent>
        <Stack gap={1.7}>
          <TextField
            autoFocus
            required
            label="知识库名称"
            value={name}
            onChange={(event) => { setName(event.target.value); clearState(); }}
            disabled={save.isPending || !canEdit}
            inputProps={{ maxLength: 255 }}
            helperText={!canEdit ? '停用状态下信息不可编辑，请先重新启用。' : undefined}
          />
          <TextField
            label="知识库描述"
            multiline
            minRows={3}
            disabled={save.isPending || !canEdit}
            value={description}
            onChange={(event) => { setDescription(event.target.value); clearState(); }}
            inputProps={{ maxLength: 5000 }}
            helperText="最多 5000 个字符。"
          />
          <TextField
            label="归属人（创建人）"
            disabled
            value={kb ? ownerLabel(kb.owner_display) : auth.name}
            helperText="由服务端可信会话自动确定，客户端不可指定或修改。"
          />
          <TextField
            select
            label="可见性"
            value={visibility}
            disabled={save.isPending || !canEdit || !canChooseVisibility}
            onChange={(event) => {
              setVisibility(event.target.value as KnowledgeVisibility);
              clearState();
            }}
            helperText={isSuperAdmin
              ? '公开知识库面向系统内有效登录用户；私有知识库仅成员可访问。'
              : '管理员创建的知识库固定为私有。'}
          >
            <MenuItem value="private">{visibilityLabels.private}</MenuItem>
            {canChooseVisibility && <MenuItem value="public">{visibilityLabels.public}</MenuItem>}
          </TextField>
          <TextField
            select
            label="保密属性"
            value={String(confidentiality)}
            disabled={save.isPending || !canEdit || !canChooseConfidentiality}
            onChange={(event) => {
              setConfidentiality(event.target.value === 'true');
              clearState();
            }}
          >
            <MenuItem value="false">普通</MenuItem>
            {(canChooseConfidentiality || confidentiality) && <MenuItem value="true">保密</MenuItem>}
          </TextField>
          {upgradingConfidential && <Alert severity="warning">
            升级为保密后，将同时移除所有不具备全局保密资格的有效成员；具备资格的成员和 SUPER_ADMIN 会保留。
          </Alert>}
          {downgradingConfidential && <Alert severity="info">
            降级为普通不会自动恢复此前因保密限制被移除的成员，如需访问请重新邀请。
          </Alert>}
          {makingPublic && <Alert severity="warning">
            转为公开后，将解除该知识库全部 Private 成员关系；KB-Document 关联、Document 及处理产物不会删除。
          </Alert>}
          {makingPrivate && <Alert severity="info">
            转为私有后不会自动恢复历史成员，SUPER_ADMIN 保留全局管理权，其他成员需重新邀请。
          </Alert>}
          {editing && <Box>
            <Tooltip title="本轮仅作 UI 占位，尚未接入模型或 Mock 数据" arrow>
              <span>
                <Button variant="outlined" disabled startIcon={<Icon name="info" size={16} />}>
                  AI 生成知识库描述
                </Button>
              </span>
            </Tooltip>
          </Box>}
          {kb?.state === 'archived' && <Alert severity="info">停用知识库保留现有文档关联；重新启用后可继续编辑和管理。</Alert>}
          {localError && <Alert severity="error">{localError}</Alert>}
          {save.isError && !localError && <ErrorState error={save.error} />}
        </Stack>
      </DialogContent>
      <DialogActions>
        <Button onClick={onClose} disabled={save.isPending}>取消</Button>
        <Button
          type="submit"
          variant="contained"
          loading={save.isPending}
            disabled={!name.trim() || !canEdit || Boolean(kb && unchanged)}
        >
          {editing ? '保存修改' : '创建知识库'}
        </Button>
      </DialogActions>
    </Stack>
  </Dialog>;
}

export function KnowledgeBaseDetailsDialog({
  kb,
  onClose,
}: {
  kb: KnowledgeLibrary;
  onClose: () => void;
}) {
  const auth = useAuth();
  const active = kb.state === 'active';
  const count = useQuery({
    queryKey: knowledgeKeys.documentCount(auth.principal_id, kb.kb_id),
    queryFn: ({ signal }) => knowledgeApi.listDocuments(kb.kb_id, { limit: 1, offset: 0 }, signal),
    enabled: active,
  });

  const associatedCount = count.isPending
    ? <Stack direction="row" gap={0.75} alignItems="center"><CircularProgress size={14} /><span>正在统计…</span></Stack>
    : count.isError
      ? <ErrorState error={count.error} retry={() => void count.refetch()} />
      : active && count.data
        ? `${count.data.total} 个`
        : '停用期间不提供统计';

  return <Dialog open onClose={onClose} fullWidth maxWidth="md">
    <DialogTitle>知识库详情</DialogTitle>
    <DialogContent>
      <Box sx={{ display: 'grid', gridTemplateColumns: { xs: '1fr', md: '1fr 1fr' }, gap: 2 }}>
        <Paper variant="outlined" sx={{ p: 2 }}>
          <Typography component="h3" variant="h6" mb={1.5}>基本信息</Typography>
          <Stack gap={1.2}>
            <DetailRow label="知识库名称">{kb.name}</DetailRow>
            <DetailRow label="知识库描述">{kb.description || '暂无描述'}</DetailRow>
          </Stack>
        </Paper>
        <Paper variant="outlined" sx={{ p: 2 }}>
          <Typography component="h3" variant="h6" mb={1.5}>创建信息</Typography>
          <Stack gap={1.2}>
            <DetailRow label="归属人（创建人）">{ownerLabel(kb.owner_display)}</DetailRow>
            <DetailRow label="创建时间">{formatDate(kb.created_at)}</DetailRow>
            <DetailRow label="更新时间">{formatDate(kb.updated_at)}</DetailRow>
          </Stack>
        </Paper>
        <Paper variant="outlined" sx={{ p: 2 }}>
          <Typography component="h3" variant="h6" mb={1.5}>管理信息</Typography>
          <Stack gap={1.2}>
            <DetailRow label="生命周期状态"><KnowledgeStateChip state={kb.state} /></DetailRow>
            <DetailRow label="可见性">{visibilityLabels[kb.visibility]}</DetailRow>
            <DetailRow label="保密属性">{confidentialityLabel(kb.confidentiality)}</DetailRow>
          </Stack>
        </Paper>
        <Paper variant="outlined" sx={{ p: 2 }}>
          <Typography component="h3" variant="h6" mb={1.5}>关联信息</Typography>
          <Stack gap={1.2}>
            <DetailRow label="有权访问的已关联文档">{associatedCount}</DetailRow>
            <Typography variant="caption" color="text.secondary">
              统计由服务端按当前账号授权范围返回，不包含无权访问的文档。
            </Typography>
          </Stack>
        </Paper>
      </Box>
    </DialogContent>
    <DialogActions><Button onClick={onClose}>关闭</Button></DialogActions>
  </Dialog>;
}

export function DeleteKnowledgeBasePopover({
  kb,
  anchorEl,
  onClose,
  onDeleted,
  onError,
}: {
  kb: KnowledgeLibrary;
  anchorEl: HTMLElement | null;
  onClose: () => void;
  onDeleted?: (kb: KnowledgeLibrary) => void;
  onError?: (error: unknown) => void;
}) {
  const auth = useAuth();
  const client = useQueryClient();
  const remove = useMutation({
    mutationFn: () => knowledgeApi.remove(kb.kb_id, kb.rev),
    onSuccess: (deleted) => {
      client.removeQueries({ queryKey: knowledgeKeys.library(auth.principal_id, kb.kb_id) });
      void client.invalidateQueries({ queryKey: knowledgeKeys.root(auth.principal_id) });
      onDeleted?.(deleted);
      onClose();
    },
    onError: (error) => onError?.(error),
  });

  return <Popover
    open={Boolean(anchorEl)}
    anchorEl={anchorEl}
    onClose={remove.isPending ? undefined : onClose}
    anchorOrigin={{ vertical: 'top', horizontal: 'right' }}
    transformOrigin={{ vertical: 'bottom', horizontal: 'right' }}
    marginThreshold={8}
  >
    <Stack gap={1.25} sx={{ minWidth: 240, p: 1.5 }}>
      <Typography fontWeight={640} className="wrap">
        确认删除「{kb.name}」？
      </Typography>
      {remove.isError && <Typography variant="caption" color="error.main">
        {remove.error instanceof Error ? remove.error.message : '删除失败，请重试。'}
      </Typography>}
      <Stack direction="row" justifyContent="flex-end" gap={0.75}>
        <Button size="small" onClick={onClose} disabled={remove.isPending}>取消</Button>
        <Button
          size="small"
          color="error"
          variant="contained"
          loading={remove.isPending}
          onClick={() => remove.mutate()}
        >确认删除</Button>
      </Stack>
    </Stack>
  </Popover>;
}

interface AssociateAttempt {
  linked: number;
  alreadyLinked: number;
  failures: { document: DocumentCandidate; error: unknown }[];
}

export function AssociateExistingDocumentsDialog({
  kbId,
  kbName,
  onClose,
  onAssociated,
  onError,
}: {
  kbId: string;
  kbName: string;
  onClose: () => void;
  onAssociated: (result: { linked: number; alreadyLinked: number }) => void;
  onError?: (error: unknown) => void;
}) {
  const auth = useAuth();
  const client = useQueryClient();
  const [page, setPage] = useState(1);
  const [query, setQuery] = useState('');
  const [term, setTerm] = useState('');
  const [extension, setExtension] = useState<'' | 'pdf' | 'md'>('');
  const [selected, setSelected] = useState<Map<string, DocumentCandidate>>(() => new Map());
  const [attempt, setAttempt] = useState<AssociateAttempt | null>(null);

  const candidates = useQuery({
    queryKey: [
      'phase3-document-candidates',
      auth.principal_id,
      kbId,
      page,
      query,
      extension,
    ],
    queryFn: ({ signal }) => documentManagementApi.documentCandidates(kbId, {
      limit: CANDIDATE_PAGE_SIZE,
      offset: (page - 1) * CANDIDATE_PAGE_SIZE,
      q: query || undefined,
      extension: extension || undefined,
    }, signal),
  });

  const associate = useMutation({
    mutationFn: async (): Promise<AssociateAttempt> => {
      setAttempt(null);
      let linked = 0;
      let alreadyLinked = 0;
      const failures: AssociateAttempt['failures'] = [];
      for (const document of selected.values()) {
        try {
          const result = await documentManagementApi.linkKb(document.document_id, kbId);
          if (result.state === 'already_linked') alreadyLinked += 1;
          else linked += 1;
        } catch (error) {
          failures.push({ document, error });
        }
      }
      return { linked, alreadyLinked, failures };
    },
    onSuccess: (result) => {
      const processed = result.linked + result.alreadyLinked;
      if (processed > 0) {
        void client.invalidateQueries({
          queryKey: ['phase3-kb-documents', kbId],
        });
        void client.invalidateQueries({
          queryKey: ['phase3-kb-document-count'],
        });
        void client.invalidateQueries({
          queryKey: ['v5-knowledge', auth.principal_id, 'documents', kbId],
        });
        void client.invalidateQueries({
          queryKey: knowledgeKeys.documentCount(auth.principal_id, kbId),
        });
        onAssociated({
          linked: result.linked,
          alreadyLinked: result.alreadyLinked,
        });
      }
      if (!result.failures.length) {
        onClose();
        return;
      }
      onError?.(result.failures[0].error);
      const failedIds = new Set(
        result.failures.map((item) => item.document.document_id),
      );
      setSelected((current) => new Map(
        [...current].filter(([documentId]) => failedIds.has(documentId)),
      ));
      setAttempt(result);
    },
    onError: (error) => onError?.(error),
  });

  const toggle = (document: DocumentCandidate, checked: boolean) => {
    setAttempt(null);
    associate.reset();
    setSelected((current) => {
      const next = new Map(current);
      if (checked) next.set(document.document_id, document);
      else next.delete(document.document_id);
      return next;
    });
  };

  const resetFilters = () => {
    setTerm('');
    setQuery('');
    setExtension('');
    setPage(1);
    setAttempt(null);
    associate.reset();
  };

  return <Dialog open onClose={associate.isPending ? undefined : onClose} fullWidth maxWidth="md">
    <DialogTitle>关联已有文档 · {kbName}</DialogTitle>
    <DialogContent>
      <Stack gap={1.6}>
        <Alert severity="info">
          仅显示你有权管理的已有 Document。关联只建立共享关系，不会上传文件、创建新版本或启动后台处理。
        </Alert>
        <Stack component="form" direction={{ xs: 'column', sm: 'row' }} gap={1} onSubmit={(event) => {
          event.preventDefault();
          setPage(1);
          setQuery(term.trim());
          setAttempt(null);
          associate.reset();
        }}>
          <TextField
            fullWidth
            label="搜索已有文档"
            placeholder="输入文件名称"
            value={term}
            onChange={(event) => setTerm(event.target.value)}
            inputProps={{ maxLength: 255 }}
          />
          <TextField
            select
            label="文件类型"
            value={extension}
            onChange={(event) => {
              setExtension(event.target.value as '' | 'pdf' | 'md');
              setPage(1);
              setAttempt(null);
              associate.reset();
            }}
            sx={{ minWidth: { sm: 150 } }}
          >
            <MenuItem value="">全部类型</MenuItem>
            <MenuItem value="pdf">PDF</MenuItem>
            <MenuItem value="md">Markdown</MenuItem>
          </TextField>
          <Button type="submit" variant="outlined" sx={{ flexShrink: 0 }}>搜索</Button>
          {(query || extension) && (
            <Button type="button" onClick={resetFilters} sx={{ flexShrink: 0 }}>重置</Button>
          )}
        </Stack>
        <QueryStatus query={candidates} />
        {candidates.data && <>
          <Paper variant="outlined" sx={{ maxHeight: 390, overflowY: 'auto' }}>
            {candidates.data.items.length ? candidates.data.items.map((document, index) => {
              const checked = selected.has(document.document_id);
              return <Box
                key={document.document_id}
                sx={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: 1,
                  px: 1.5,
                  py: 1.1,
                  borderBottom: index === candidates.data!.items.length - 1 ? 0 : '1px solid',
                  borderColor: 'divider',
                }}
              >
                <Checkbox
                  checked={checked}
                  disabled={associate.isPending}
                  inputProps={{ 'aria-label': `选择已有文档 ${documentTitle(document)}` }}
                  onChange={(event) => toggle(document, event.target.checked)}
                />
                <Box flex={1} minWidth={0}>
                  <DocumentTitle title={documentTitle(document)} original={document.name} />
                  <Typography variant="caption" color="text.secondary">
                    文件大小 {fileSize(document.size_bytes)} · 当前版本 V{document.latest_source_revision}
                  </Typography>
                </Box>
                <Stack direction="row" gap={0.6} alignItems="center" flexShrink={0}>
                  <Chip
                    size="small"
                    label={document.extension.toUpperCase()}
                    sx={{ bgcolor: '#F1F5F9', color: '#475569', fontWeight: 700 }}
                  />
                  <Chip
                    size="small"
                    label={document.confidential ? 'Confidential' : 'Ordinary'}
                    sx={document.confidential
                      ? { bgcolor: '#FEF3C7', color: '#92400E', fontWeight: 700 }
                      : { bgcolor: '#F1F5F9', color: '#475569', fontWeight: 680 }}
                  />
                </Stack>
              </Box>;
            }) : <EmptyState
              title={query || extension ? '没有符合筛选条件的文档' : '没有可关联的已有文档'}
              detail={query || extension
                ? '请调整文件名称或类型后重试。'
                : '仅显示当前管理范围内、尚未关联当前知识库的 Document。'}
            />}
          </Paper>
          {candidates.data.total > CANDIDATE_PAGE_SIZE && <Pagination
            page={page}
            size={CANDIDATE_PAGE_SIZE}
            total={candidates.data.total}
            onChange={(next) => {
              setPage(next);
              setAttempt(null);
              associate.reset();
            }}
          />}
        </>}
        {attempt?.failures.length ? <Stack gap={1}>
          <Alert severity="error">
            已处理 {attempt.linked + attempt.alreadyLinked} 个文档，{attempt.failures.length} 个失败并保留选中，可重试。
          </Alert>
          <ErrorState error={attempt.failures[0].error} />
          <Typography variant="caption" color="text.secondary" className="wrap">
            失败项：{attempt.failures.map((item) => item.document.name).join('、')}
          </Typography>
        </Stack> : null}
      </Stack>
    </DialogContent>
    <DialogActions>
      <Stack direction="row" gap={1} alignItems="center" sx={{ mr: 'auto' }}>
        <Typography variant="caption" color="text.secondary">已选择 {selected.size} 项</Typography>
        {selected.size > 0 && (
          <Button
            size="small"
            onClick={() => {
              setSelected(new Map());
              setAttempt(null);
              associate.reset();
            }}
            disabled={associate.isPending}
          >
            清空选择
          </Button>
        )}
      </Stack>
      <Button onClick={onClose} disabled={associate.isPending}>取消</Button>
      <Button
        variant="contained"
        loading={associate.isPending}
        disabled={!selected.size}
        onClick={() => associate.mutate()}
      >
        关联所选文档{selected.size ? `（${selected.size}）` : ''}
      </Button>
    </DialogActions>
  </Dialog>;
}

export function RemoveDocumentDialog({
  kbId,
  document,
  onClose,
  onRemoved,
  onError,
}: {
  kbId: string;
  document: { document_id: string; name: string };
  onClose: () => void;
  onRemoved: () => void;
  onError?: (error: unknown) => void;
}) {
  const auth = useAuth();
  const client = useQueryClient();
  const remove = useMutation({
    mutationFn: () => documentManagementApi.unlinkKb(document.document_id, kbId),
    onSuccess: () => {
      void client.invalidateQueries({
        queryKey: ['v5-knowledge', auth.principal_id, 'documents', kbId],
      });
      void client.invalidateQueries({
        queryKey: knowledgeKeys.documentCount(auth.principal_id, kbId),
      });
      void client.invalidateQueries({ queryKey: ['phase3-kb-documents', kbId] });
      void client.invalidateQueries({ queryKey: ['phase3-kb-document-count'] });
      onRemoved();
      onClose();
    },
    onError: (error) => onError?.(error),
  });

  return <ConfirmDialog
    title="从知识库移除文档"
    danger
    confirm="确认移除"
    pending={remove.isPending}
    error={remove.error}
    onClose={onClose}
    onConfirm={() => remove.mutate()}
    detail={<Stack gap={1.2}>
      <Typography className="wrap">确定将“{document.name}”从当前知识库移除吗？</Typography>
      <Stack component="ul" gap={0.8} sx={{ m: 0, pl: 2.2 }}>
        <Typography component="li">仅解除当前知识库与文档之间的关联。</Typography>
        <Typography component="li">
          不删除全局 Document、原始文件、历史版本、Markdown、ChunkBuild、Embedding、Milvus 向量或 MinIO 处理产物。
        </Typography>
        <Typography component="li">不影响该文档与其他知识库的关联。</Typography>
      </Stack>
    </Stack>}
  />;
}
