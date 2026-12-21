import { useCallback, useEffect, useRef, useState } from 'react';
import { isDocumentDuplicateError, isUploadOutcomeUnknownError } from '../../api/client';
import {
  documentManagementApi,
  type TargetStage,
  type UploadResult,
} from '../../api/documentManagement';

export type UploadItemStatus = 'PENDING' | 'UPLOADING' | 'SUCCESS' | 'FAILED' | 'UNKNOWN';

export interface UploadQueueItem {
  id: string;
  file: File;
  status: UploadItemStatus;
  progress: number | null;
  duplicate?: boolean;
  result?: UploadResult;
  error?: string;
}

export interface UploadSubmissionConfig {
  kbIds: string[];
  confidential: boolean;
  targetStage: TargetStage;
  analyzeImages?: boolean;
}

let fallbackSequence = 0;

function localFileId() {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID();
  }
  fallbackSequence += 1;
  return `upload-file-${Date.now()}-${fallbackSequence}`;
}

function sameLocalFile(left: File, right: File) {
  return left.name === right.name
    && left.size === right.size
    && left.lastModified === right.lastModified;
}

function errorMessage(cause: unknown) {
  return cause instanceof Error && cause.message
    ? cause.message
    : '原始文件上传失败。';
}

export function useUploadQueue() {
  const [items, setItems] = useState<UploadQueueItem[]>([]);
  const [isRunning, setIsRunning] = useState(false);
  const itemsRef = useRef<UploadQueueItem[]>([]);
  const runningRef = useRef(false);
  const mountedRef = useRef(true);
  const runTokenRef = useRef(0);
  const abortRef = useRef<AbortController | null>(null);

  const commit = useCallback((updater: (current: UploadQueueItem[]) => UploadQueueItem[]) => {
    const next = updater(itemsRef.current);
    itemsRef.current = next;
    setItems(next);
    return next;
  }, []);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      runTokenRef.current += 1;
      abortRef.current?.abort();
      runningRef.current = false;
    };
  }, []);

  const addFiles = useCallback((files: File[]) => {
    if (runningRef.current) return { added: 0, duplicateCount: 0 };
    let duplicateCount = 0;
    const next = [...itemsRef.current];
    for (const file of files) {
      if (next.some((item) => sameLocalFile(item.file, file))) {
        duplicateCount += 1;
        continue;
      }
      next.push({
        id: localFileId(),
        file,
        status: 'PENDING',
        progress: null,
      });
    }
    commit(() => next);
    return { added: files.length - duplicateCount, duplicateCount };
  }, [commit]);

  const removeFile = useCallback((id: string) => {
    if (runningRef.current) return;
    commit((current) => current.filter((item) => item.id !== id));
  }, [commit]);

  const clearAll = useCallback(() => {
    if (runningRef.current) return;
    commit(() => []);
  }, [commit]);

  const run = useCallback(async (
    requestedIds: string[],
    config: UploadSubmissionConfig,
  ) => {
    if (runningRef.current) return false;
    const requested = new Set(requestedIds);
    const targets = itemsRef.current.filter((item) =>
      requested.has(item.id)
      && (item.status === 'PENDING' || (item.status === 'FAILED' && !item.duplicate)));
    if (!targets.length) return false;

    runningRef.current = true;
    setIsRunning(true);
    const controller = new AbortController();
    abortRef.current = controller;
    const token = runTokenRef.current + 1;
    runTokenRef.current = token;
    const targetIds = new Set(targets.map((item) => item.id));
    const frozenConfig: UploadSubmissionConfig = {
      kbIds: [...config.kbIds],
      confidential: config.confidential,
      targetStage: config.targetStage,
      analyzeImages: config.analyzeImages,
    };

    commit((current) => current.map((item) =>
      targetIds.has(item.id)
        ? { ...item, status: 'PENDING', progress: null, result: undefined, error: undefined }
        : item));

    try {
      for (const target of targets) {
        if (controller.signal.aborted || !mountedRef.current || runTokenRef.current !== token) {
          break;
        }
        commit((current) => current.map((item) =>
          item.id === target.id
            ? { ...item, status: 'UPLOADING', progress: null, error: undefined }
            : item));

        try {
          const result = await documentManagementApi.upload(
            target.file,
            frozenConfig,
            (reportedProgress) => {
              if (
                controller.signal.aborted
                || !mountedRef.current
                || runTokenRef.current !== token
              ) {
                return;
              }
              const progress = Math.min(100, Math.max(0, reportedProgress));
              commit((current) => current.map((item) =>
                item.id === target.id && item.status === 'UPLOADING'
                  ? { ...item, progress }
                  : item));
            },
            controller.signal,
          );
          if (!mountedRef.current || runTokenRef.current !== token) return false;
          commit((current) => current.map((item) =>
            item.id === target.id
              ? {
                ...item,
                status: 'SUCCESS',
                progress: 100,
                result,
                error: undefined,
              }
              : item));
        } catch (cause) {
          if (
            controller.signal.aborted
            || !mountedRef.current
            || runTokenRef.current !== token
          ) {
            break;
          }
          if (cause instanceof DOMException && cause.name === 'AbortError') break;
          const unknown = isUploadOutcomeUnknownError(cause);
          const duplicate = !unknown && isDocumentDuplicateError(cause);
          commit((current) => current.map((item) =>
            item.id === target.id
              ? {
                ...item,
                status: unknown ? 'UNKNOWN' : 'FAILED',
                duplicate,
                error: unknown
                  ? (errorMessage(cause)
                    || '上传结果不明确，请先人工核验该文件是否已入库，不要直接重试。')
                  : errorMessage(cause),
              }
              : item));
        }
      }
      return true;
    } finally {
      if (mountedRef.current && runTokenRef.current === token) {
        runningRef.current = false;
        setIsRunning(false);
        abortRef.current = null;
      }
    }
  }, [commit]);

  return {
    items,
    isRunning,
    addFiles,
    removeFile,
    clearAll,
    run,
  };
}
