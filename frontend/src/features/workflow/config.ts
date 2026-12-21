import type { ChatOptions, PromptKey, Scheme, Trial } from '../../api/workflows';
import type { Catalog, FieldIssue, SchemeDraft, Settings } from './view';

export const emptySlot: ChatOptions = { model_id: null, temperature: null, max_tokens: null, prompt: null, streaming: null,
  thinking: 'inherit', reasoning_effort: 'inherit' };

export function resolved(settings: Settings, catalog: Catalog, key: PromptKey) {
  const parent = catalog.inherits[key] ?? key;
  const base = settings.nodes[parent];
  const own = settings.nodes[key];
  const defaults = catalog.generation_defaults[parent];
  const model_id = own?.model_id ?? base?.model_id ?? settings.chat_model_id ?? catalog.default_chat_model_id ?? null;
  const model = catalog.models.find(m => m.id === model_id);
  const capabilities = model?.generation_capabilities;
  const layers = [own, base, settings];
  const thinking = layers.map(x => x?.thinking).find(x => x && x !== 'inherit')
    ?? (parent !== 'direct' && capabilities?.can_disable ? 'disabled' : 'provider_default');
  const reasoning_effort = layers.map(x => x?.reasoning_effort).find(x => x && x !== 'inherit') ?? 'provider_default';
  const omitTemp = capabilities?.temperature_conflict && (thinking === 'enabled'
    || (thinking === 'provider_default' && capabilities.thinking_on_by_default));
  return {
    model_id, model, capabilities, thinking, reasoning_effort, omitTemp,
    temperature: own?.temperature ?? base?.temperature ?? (omitTemp ? undefined : defaults?.[0]),
    max_tokens: own?.max_tokens ?? base?.max_tokens ?? defaults?.[1],
    streaming: own?.streaming ?? base?.streaming ?? (['generation', 'direct'].includes(parent) && settings.streaming),
    prompt: own?.prompt ?? catalog.prompts[key],
  };
}

export function fromScheme(item: Scheme): SchemeDraft {
  return { id: item.scheme_id, name: item.name, description: item.description, version: item.row_version, settings: item.config };
}

export const modeNames = { workflow: '知识问答', agents: '多智能体分析' };
export type WorkbenchMode = keyof typeof modeNames;

export function officialDraft(mode: WorkbenchMode, schemes: Scheme[], defaults: Settings): SchemeDraft {
  const name = modeNames[mode];
  const saved = schemes.find(item => item.name === name && item.config.mode === mode);
  return saved ? fromScheme(saved) : { name, settings: { ...defaults, mode } };
}

export function trial(draft: SchemeDraft): Trial {
  if (!draft.id) return { overrides: draft.settings };
  if (draft.version == null) throw Error('方案缺少版本，请重新加载');
  return { scheme_id: draft.id, expected_row_version: draft.version, overrides: draft.settings };
}

export function issuesFrom(detail: unknown): FieldIssue[] {
  if (!detail || typeof detail !== 'object') return [];
  const items = Array.isArray(detail) ? detail : 'errors' in detail ? detail.errors : 'fields' in detail ? detail.fields : [];
  if (!Array.isArray(items)) return [];
  return items.map(item => ({
    field: String(typeof item === 'string' ? item : item?.field ?? item?.loc?.join('.') ?? '')
      .replace(/^(body\.)?(config\.|overrides\.)?/, ''),
    code: String(item?.code ?? item?.type ?? 'CONFIG_INVALID'),
  }));
}
