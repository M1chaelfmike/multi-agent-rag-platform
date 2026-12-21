import { canonicalChatFeatures, canonicalModelTypes, type CanonicalCapability, type CanonicalChatFeature, type CanonicalConfiguration, type CanonicalManagedModel, type CanonicalModelDraftInput, type CanonicalModelType, type CanonicalTextFeature } from '../../api/canonicalModelTypes';
import type { ProviderInfo } from '../../api/types';

export function supportedModelTypes(provider?: ProviderInfo) {
  return provider?.enabled ? canonicalModelTypes.filter((type) => provider.capabilities.includes(type)) : [];
}
export function draftFeatures(provider?: ProviderInfo): CanonicalChatFeature[] {
  if (!supportedModelTypes(provider).includes('chat')) return [];
  return canonicalChatFeatures.filter((feature) => feature !== 'vision' || provider?.capabilities.includes('vlm_caption'));
}
export function draftInput(provider: ProviderInfo, type: CanonicalModelType, name: string, apiName: string, selected: CanonicalChatFeature[]): CanonicalModelDraftInput {
  const display_name = name.trim(), api_model_name = apiName.trim();
  if (!supportedModelTypes(provider).includes(type) || !display_name || !api_model_name || display_name.length > 200 || api_model_name.length > 200 || [...api_model_name].some((char) => char.charCodeAt(0) < 32 || char.charCodeAt(0) === 127)) throw new Error('请检查 Provider、模型类型及名称。');
  const base = { provider_id: provider.id, display_name, api_model_name };
  if (type !== 'chat') return { ...base, model_type: type };
  if (selected.some((feature) => !draftFeatures(provider).includes(feature))) throw new Error('Provider 不支持该能力声明。');
  const features: Partial<Record<CanonicalTextFeature, 'declared'>> = {};
  for (const feature of selected) if (feature !== 'vision') features[feature] = 'declared';
  return { ...base, model_type: 'chat', model_metadata: { ...(selected.includes('vision') ? { input_modalities: ['text', 'image'] } : {}), features } };
}
export function canManageModel(model: CanonicalManagedModel) {
  return Boolean(model.id && model.row_version != null && !model.migration_issues.length && model.base_verification.status !== 'verifying' && (model.model_type !== 'chat' || !Object.values(model.features).some((e) => e.status === 'verifying')));
}
export function verifyCapabilities(model: CanonicalManagedModel): CanonicalCapability[] {
  if (!canManageModel(model) || model.provider_error) return [];
  const capabilities: CanonicalCapability[] = [model.model_type];
  if (model.model_type === 'chat') {
    if (model.features.vision.source_registry_id && !['removed', 'unsupported', 'conflict'].includes(model.features.vision.status)) capabilities.push('vision');
    for (const feature of canonicalChatFeatures) if (feature !== 'vision' && model.features[feature].can_verify && model.features[feature].status !== 'unsupported') capabilities.push(feature);
  }
  return capabilities;
}
export function probeRequestCount(capability: CanonicalCapability) { return capability === 'tool_calling' ? 2 : 1; }
export type ConfigField = keyof CanonicalConfiguration;
const chatFields: ConfigField[] = ['context_tokens', 'model_revision', 'max_output_tokens', 'reasoning_efforts', 'generation_parameters'];
export function configFields(model: CanonicalManagedModel, vision: boolean): ConfigField[] {
  if (vision) return model.model_type === 'chat' && model.features.vision.source_registry_id && model.features.vision.status !== 'removed' ? ['context_tokens', 'max_output_tokens', 'generation_parameters'] : [];
  return model.model_type === 'chat' ? chatFields : model.model_type === 'embedding' ? ['context_tokens', 'model_revision', 'vector_contract', 'embedding_metric'] : ['context_tokens', 'model_revision'];
}
export function configPatch(field: ConfigField, raw: string): CanonicalConfiguration {
  const value = raw.trim();
  if (!value) return { [field]: null };
  if (field === 'embedding_metric') {
    if (!['cosine', 'l2', 'ip'].includes(value)) throw new Error('Invalid embedding metric.');
    return { embedding_metric: value as CanonicalConfiguration['embedding_metric'] };
  }
  if (field === 'context_tokens' || field === 'max_output_tokens') {
    const number = Number(value);
    if (!/^\d+$/.test(value) || !Number.isSafeInteger(number) || number < 1 || number > (field === 'context_tokens' ? 10_000_000 : 1_000_000)) throw new Error('请输入有效的正整数。');
    return { [field]: number };
  }
  if (field === 'reasoning_efforts' || field === 'generation_parameters') {
    const entries = value === '[]' ? [] : value.split(',').map((entry) => entry.trim());
    const allowed = field === 'reasoning_efforts' ? ['low', 'high', 'max'] : ['temperature', 'max_tokens', 'timeout_seconds', 'thinking', 'reasoning_effort', 'response_format', 'streaming'];
    if (entries.some((entry) => !allowed.includes(entry)) || new Set(entries).size !== entries.length) throw new Error('配置列表包含无效或重复值。');
    return { [field]: entries } as CanonicalConfiguration;
  }
  if (!/^[A-Za-z0-9_.:/-]{1,100}$/.test(value)) throw new Error('请输入合法的语义标识（最多100字符）。');
  return { [field]: value };
}

export const registryActionSx = {
  width: 32, height: 32, borderRadius: 1.5,
  '&:hover': { bgcolor: 'action.hover' },
  '&.Mui-focusVisible': { bgcolor: 'action.focus', outline: '2px solid', outlineColor: 'primary.main', outlineOffset: 1 },
};
