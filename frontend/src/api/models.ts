import { api, pathWith } from './client';
import type {
  AdminSessionStatus,
  GlobalDefaultModelsResponse,
  GlobalKnowledgeBaseDefaultInput,
  GlobalSingleDefaultInput,
  ModelDefaultInput,
  ModelDisableImpact,
  ModelDraftInput,
  ModelFeature,
  ModelPatchInput,
  ModelRegistryEvent,
  ModelSelection,
  ModelVerifyResponse,
  ProviderInfo,
  Purpose,
  RegisteredModel,
} from './types';

export const modelsApi = {
  choices: (signal?: AbortSignal) => api<{ models: RegisteredModel[] }>('/models/choices', { signal }),
  providers: (signal?: AbortSignal) => api<{ providers: ProviderInfo[] }>('/providers', { signal }),
  list: (options?: AbortSignal | { provider?: string; purpose?: Purpose; include_hidden?: boolean; signal?: AbortSignal }) => {
    if (options instanceof AbortSignal) return api<{ models: RegisteredModel[] }>('/models', { signal: options });
    const path = pathWith('/models', {
      provider: options?.provider,
      purpose: options?.purpose,
      include_hidden: options?.include_hidden ? 'true' : undefined,
    });
    return api<{ models: RegisteredModel[] }>(path, { signal: options?.signal });
  },
  get: (modelId: string, signal?: AbortSignal) =>
    api<RegisteredModel>('/models/' + encodeURIComponent(modelId), { signal }),
  create: (body: ModelDraftInput) =>
    api<RegisteredModel>('/models', { method: 'POST', body }),
  patch: (modelId: string, body: ModelPatchInput) =>
    api<RegisteredModel>('/models/' + encodeURIComponent(modelId), { method: 'PATCH', body }),
  setDefault: (modelId: string, body: ModelDefaultInput) =>
    api<RegisteredModel>('/models/' + encodeURIComponent(modelId) + '/default', { method: 'PUT', body }),
  globalDefaults: (signal?: AbortSignal) =>
    api<GlobalDefaultModelsResponse>('/models/defaults', { signal }),
  setChatDefault: (body: GlobalSingleDefaultInput) =>
    api<GlobalDefaultModelsResponse>('/models/defaults/chat', { method: 'PUT', body }),
  setVlmCaptionDefault: (body: GlobalSingleDefaultInput) =>
    api<GlobalDefaultModelsResponse>('/models/defaults/vlm-caption', { method: 'PUT', body }),
  setKnowledgeBaseDefault: (body: GlobalKnowledgeBaseDefaultInput) =>
    api<GlobalDefaultModelsResponse>('/models/defaults/knowledge-base', { method: 'PUT', body }),
  verify: (modelId: string, requestId: string, feature?: ModelFeature) =>
    api<ModelVerifyResponse>('/models/' + encodeURIComponent(modelId) + '/verify', {
      method: 'POST',
      body: { request_id: requestId, ...(feature ? { feature } : {}) },
      timeout: 310000,
    }),
  events: (modelId: string, limit = 50, signal?: AbortSignal) =>
    api<{ events: ModelRegistryEvent[] }>(
      pathWith('/models/' + encodeURIComponent(modelId) + '/events', { limit }),
      { signal },
    ),
  disableImpact: (modelId: string, signal?: AbortSignal) =>
    api<ModelDisableImpact>('/models/' + encodeURIComponent(modelId) + '/disable-impact', { signal }),
  adminSession: (signal?: AbortSignal) =>
    api<AdminSessionStatus>('/models/admin/session', { signal }),
  unlockAdmin: (token: string) =>
    api<AdminSessionStatus>('/models/admin/session', { method: 'POST', body: { token } }),
  lockAdmin: () =>
    api<AdminSessionStatus>('/models/admin/session', { method: 'DELETE' }),
  probe: (body: ModelSelection & { purpose: Purpose }) =>
    api<Pick<RegisteredModel, 'status' | 'error'>>('/models/probe', { body, timeout: 180000 }),
};
