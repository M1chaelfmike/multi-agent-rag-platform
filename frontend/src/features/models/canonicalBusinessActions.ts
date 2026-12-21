import type { CanonicalDefaultCandidate, CanonicalDisableImpact, CanonicalLifecycleState, CanonicalManagedModel } from '../../api/canonicalModelTypes';
import { canManageModel } from './canonicalRegistryActions';

export type BusinessAction = CanonicalLifecycleState;
export const clearSelection = '__clear__';
export function lifecycleActions(model: CanonicalManagedModel): BusinessAction[] {
  if (!canManageModel(model)) return [];
  const actions: BusinessAction[] = [];
  if (model.configured_enabled) {
    actions.push(model.visible ? 'hidden' : 'enabled', 'disabled');
  } else if (model.base_verification.status === 'verified' && !model.base_verification.requires_reverification && !model.provider_error) {
    actions.push('enabled');
  }
  return actions;
}
export function validImpact(value: unknown, modelId: string, action: BusinessAction): value is CanonicalDisableImpact {
  if (!value || typeof value !== 'object') return false;
  const impact = value as CanonicalDisableImpact;
  return impact.dry_run === true && impact.model_id === modelId && action === 'disabled' && ['chat', 'embedding', 'reranker'].includes(impact.capability) && Number.isSafeInteger(impact.row_version) && impact.row_version >= 1 && /^[a-f0-9]{64}$/i.test(impact.impact_digest) && Boolean(impact.counts && Array.isArray(impact.bound_knowledge_bases) && Array.isArray(impact.warnings) && Array.isArray(impact.preserved_capabilities) && Array.isArray(impact.blocked_capabilities));
}
export function singleDefaultSelection(candidates: CanonicalDefaultCandidate[], selection: string) {
  if (selection === clearSelection) return null;
  if (!selection || !candidates.some((candidate) => candidate.model_id === selection)) throw new Error('请选择当前可用模型，或明确清空绑定。');
  return selection;
}
