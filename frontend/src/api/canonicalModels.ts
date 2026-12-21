import { api } from './client';
import { modelsApi } from './models';
import type {
  CanonicalDeleteImpact, CanonicalDeleteInput, CanonicalDefaultsResponse, CanonicalDisableImpact, CanonicalLifecycleInput, CanonicalModelDraftInput,
  CanonicalModelEditInput, CanonicalModelProjection, CanonicalRegistryResponse, CanonicalVerifyInput,
  CanonicalVerifyResponse, CanonicalVisionImpact, CanonicalVisionRemovalInput,
} from './canonicalModelTypes';
import type { GlobalDefaultModelsResponse, GlobalSingleDefaultInput } from './types';

const registry = '/models/registry';
const modelPath = (modelId: string) => `${registry}/${encodeURIComponent(modelId)}`;

// The older Chat/KB setters accept missing IDs as null. Fail locally instead of
// accidentally clearing a binding when a form has not initialized its value.
function requireExplicitId(value: string | null): string | null {
  if (value === null || (typeof value === 'string' && value.trim().length > 0)) return value;
  throw new Error('请选择模型，或明确清空默认绑定。');
}
function singleDefault(body: GlobalSingleDefaultInput): GlobalSingleDefaultInput {
  return { row_version: body.row_version, model_id: requireExplicitId(body.model_id) };
}

export const canonicalModelsApi = {
  catalog: async (provider: string, signal?: AbortSignal) => {
    const result = await api<{ models: string[] }>(registry + '/catalog/' + encodeURIComponent(provider), { signal });
    if (!Array.isArray(result?.models) || result.models.some(id => typeof id !== 'string' || !id.trim())) {
      throw new Error('模型目录格式异常。');
    }
    return [...new Set(result.models)];
  },
  // Audit is intentionally a read of the original registry record; no migration or probe.
  auditEvents: (sourceRegistryId: string, signal?: AbortSignal) => modelsApi.events(sourceRegistryId, 50, signal),
  list: async (signal?: AbortSignal) => {
    const result = await api<CanonicalRegistryResponse>(registry, { signal });
    if (result?.schema_version !== 1 || result.preview_only !== false || !Array.isArray(result.models)) {
      throw new Error('统一模型目录响应不兼容，请检查后端版本。');
    }
    return result;
  },
  create: (body: CanonicalModelDraftInput) =>
    api<CanonicalModelProjection>(registry, { method: 'POST', body }),
  edit: (modelId: string, body: CanonicalModelEditInput) =>
    api<CanonicalModelProjection>(modelPath(modelId), { method: 'PATCH', body }),
  deleteImpact: (modelId: string, signal?: AbortSignal) =>
    api<CanonicalDeleteImpact>(modelPath(modelId) + '/delete-impact', { signal }),
  deleteModel: (modelId: string, body: CanonicalDeleteInput) =>
    api<{ deleted: true; model_id: string }>(modelPath(modelId), { method: 'DELETE', body }),
  disableImpact: (modelId: string, signal?: AbortSignal) =>
    api<CanonicalDisableImpact>(modelPath(modelId) + '/disable-impact', { signal }),
  setLifecycle: (modelId: string, body: CanonicalLifecycleInput) =>
    api<CanonicalModelProjection>(modelPath(modelId) + '/lifecycle', { method: 'PUT', body }),
  visionImpact: (modelId: string, signal?: AbortSignal) =>
    api<CanonicalVisionImpact>(modelPath(modelId) + '/vision/disable-impact', { signal }),
  removeVision: (modelId: string, body: CanonicalVisionRemovalInput) =>
    api<CanonicalModelProjection>(modelPath(modelId) + '/vision/remove', { method: 'POST', body }),
  // Caller owns the request ID. Never retry automatically or create a fresh ID
  // when replaying an uncertain request. No combination capability probes.
  verify: (modelId: string, body: CanonicalVerifyInput) =>
    api<CanonicalVerifyResponse>(modelPath(modelId) + '/verify', { method: 'POST', body, timeout: 310000 }),
  defaults: (signal?: AbortSignal) => api<CanonicalDefaultsResponse>(registry + '/defaults', { signal }),
  setCaptionDefault: (body: GlobalSingleDefaultInput) =>
    api<CanonicalDefaultsResponse>(registry + '/defaults/vlm-caption', { method: 'PUT', body: singleDefault(body) }),
  // These two existing routes already accept public canonical IDs. They return
  // the legacy defaults view, so refresh the canonical defaults after success.
  setChatDefault: (body: GlobalSingleDefaultInput) =>
    api<GlobalDefaultModelsResponse>('/models/defaults/chat', { method: 'PUT', body: singleDefault(body) }),
  setKnowledgeBaseDefault: (body: { row_version: number; embedding_model_id?: string | null; reranker_model_id?: string | null }) => {
    if (!('embedding_model_id' in body || 'reranker_model_id' in body)) throw new Error('请选择业务用途。');
    return api<GlobalDefaultModelsResponse>('/models/defaults/knowledge-base', {
      method: 'PUT', body: {
        row_version: body.row_version,
        ...('embedding_model_id' in body && { embedding_model_id: requireExplicitId(body.embedding_model_id!) }),
        ...('reranker_model_id' in body && { reranker_model_id: requireExplicitId(body.reranker_model_id!) }),
      },
    });
  },
};
