import { canonicalChatFeatures, type CanonicalCapability, type CanonicalEvidence, type CanonicalManagedModel } from '../../api/canonicalModelTypes';
import type { ProviderInfo } from '../../api/types';

export const canonicalCapabilityLabels: Record<CanonicalCapability, string> = {
  chat: 'Chat', embedding: 'Embedding', reranker: 'Reranker', vision: 'Vision',
  reasoning: 'Thinking', tool_calling: 'Tool Calling', json_object: 'JSON Object', streaming: 'Streaming',
};
export const capabilityNames: Record<CanonicalCapability, string> = {
  chat: '文本对话', embedding: '文本向量化', reranker: '文本重排', vision: '视觉理解',
  reasoning: '深度思考', tool_calling: '工具调用', json_object: 'JSON 输出', streaming: '流式输出',
};
export function declaredCapabilities(model: CanonicalManagedModel) {
  return capabilityEntries(model).filter(({ capability, evidence }) => capability === model.model_type
    || !['unknown', 'unsupported', 'removed'].includes(evidence.status));
}
export function modelKind(model: CanonicalManagedModel) {
  if (model.model_type !== 'chat') return canonicalCapabilityLabels[model.model_type];
  return declaredCapabilities(model).some(entry => entry.capability === 'vision') ? '多模态生成模型' : '生成模型';
}
const evidenceStates: Record<string, { label: string; color: 'default' | 'success' | 'warning' | 'error' }> = {
  verified: { label: '验证通过', color: 'success' },
  declared: { label: '已声明 · 待验证', color: 'warning' },
  pending: { label: '待验证', color: 'warning' },
  unverified: { label: '未验证', color: 'warning' },
  unchecked: { label: '未验证', color: 'warning' },
  verifying: { label: '正在验证', color: 'warning' },
  failed: { label: '验证失败', color: 'error' },
  unavailable: { label: '验证不可用', color: 'error' },
  uncertain: { label: '验证中断', color: 'warning' },
  stale: { label: '验证已失效', color: 'warning' },
  migration_pending: { label: '历史证据待确认', color: 'warning' },
  conflict: { label: '身份或能力冲突', color: 'error' },
  removed: { label: '已移除', color: 'default' },
  unsupported: { label: '不支持', color: 'default' },
  unknown: { label: '未确认', color: 'default' },
};
export function evidencePresentation(evidence: CanonicalEvidence) {
  const state = evidence.requires_reverification && evidence.status === 'verified' ? 'stale' : evidence.status;
  return Object.prototype.hasOwnProperty.call(evidenceStates, state) ? evidenceStates[state] : { label: `未知状态：${state}`, color: 'default' as const };
}
export function capabilityEntries(model: CanonicalManagedModel) {
  const base = { capability: model.model_type as CanonicalCapability, evidence: model.base_verification };
  if (model.model_type !== 'chat') return [base];
  const features = model.features;
  return [base, ...canonicalChatFeatures.map((capability) => ({ capability, evidence: features[capability] }))];
}
export const canonicalRowKey = (model: CanonicalManagedModel) => `${model.identity_id}:${model.model_type}`;
export interface RegistryFilters { provider: string; modelType: string; status: string; search: string }
export function filterRegistry(models: CanonicalManagedModel[], filters: RegistryFilters) {
  const search = filters.search.trim().toLowerCase();
  return models.filter((model) => {
    const statusMatches = !filters.status || (filters.status === 'conflict' ? model.migration_issues.length > 0
      : filters.status === 'pending' ? capabilityEntries(model).some(({ evidence }) => ['pending', 'declared', 'unverified', 'unchecked', 'stale', 'migration_pending'].includes(evidence.status) || evidence.requires_reverification)
        : model.lifecycle_state === filters.status);
    return (!filters.provider || filters.provider === model.provider_id)
      && (!filters.modelType || filters.modelType === model.model_type)
      && statusMatches && (!search || `${model.display_name} ${model.api_model_name}`.toLowerCase().includes(search));
  });
}
export function groupRegistry(models: CanonicalManagedModel[], providers: ProviderInfo[], providerFilter: string) {
  const ids = [...new Set([...providers.map(({ id }) => id), ...models.map(({ provider_id }) => provider_id)])];
  return ids.filter((id) => !providerFilter || id === providerFilter).map((id) => ({
    id, provider: providers.find((provider) => provider.id === id), models: models.filter((model) => model.provider_id === id),
  }));
}

// Audit sources are actual persisted registry IDs, never inferred from model names.
// Removed Vision and orphan Caption records still have readable history.
export function auditSources(model: CanonicalManagedModel): { id: string; label: string }[] {
  const sources: { id: string; label: string }[] = [];
  if (model.id) sources.push({ id: model.id, label: canonicalCapabilityLabels[model.model_type] });
  if (model.model_type === 'chat' && model.legacy_caption_registry_id && model.legacy_caption_registry_id !== model.id) {
    sources.push({ id: model.legacy_caption_registry_id, label: 'Vision（历史 Caption 记录）' });
  }
  return sources;
}
