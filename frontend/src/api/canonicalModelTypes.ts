import type {
  GlobalDefaultModelsResponse, GlobalKbComponentStatus, GlobalSingleDefaultSlot, ModelDisableImpact,
} from './types';

// Public model types are intentionally separate from legacy business purposes.
export const canonicalModelTypes = ['chat', 'embedding', 'reranker'] as const;
export const canonicalChatFeatures = ['vision', 'reasoning', 'tool_calling', 'json_object', 'streaming'] as const;
export type CanonicalModelType = typeof canonicalModelTypes[number];
export type CanonicalChatFeature = typeof canonicalChatFeatures[number];
export type CanonicalTextFeature = Exclude<CanonicalChatFeature, 'vision'>;
export type CanonicalCapability = CanonicalModelType | CanonicalChatFeature;
export type CanonicalLifecycleState = 'enabled' | 'hidden' | 'disabled';
export type CanonicalGenerationParameter = 'temperature' | 'max_tokens' | 'timeout_seconds' | 'thinking'
  | 'reasoning_effort' | 'response_format' | 'streaming';
export type CanonicalReasoningEffort = 'low' | 'high' | 'max';

export interface CanonicalConfiguration {
  context_tokens?: number | null;
  model_revision?: string | null;
  vector_contract?: string | null;
  embedding_metric?: 'cosine' | 'l2' | 'ip' | null;
  max_output_tokens?: number | null;
  reasoning_efforts?: CanonicalReasoningEffort[] | null;
  generation_parameters?: CanonicalGenerationParameter[] | null;
}
export interface CanonicalReadConfiguration extends CanonicalConfiguration {
  input_modalities?: ('text' | 'image')[] | null;
  dimension?: number | null;
}
// Only declaration states can be written, never verification results.
export interface CanonicalChatDraftMetadata extends Omit<CanonicalConfiguration, 'vector_contract'> {
  input_modalities?: ('text' | 'image')[] | null;
  features?: Partial<Record<CanonicalTextFeature, 'declared' | 'unknown' | 'unsupported'>> | null;
}
type VectorDraftMetadata = Pick<CanonicalConfiguration, 'context_tokens' | 'model_revision' | 'max_output_tokens' | 'embedding_metric'>;
type DraftBase = { provider_id: string; api_model_name: string; display_name: string };
export type CanonicalModelDraftInput = DraftBase & (
  | { model_type: 'chat'; model_metadata?: CanonicalChatDraftMetadata }
  | { model_type: 'embedding'; dimension?: number; model_metadata?: VectorDraftMetadata & Pick<CanonicalConfiguration, 'vector_contract'> }
  | { model_type: 'reranker'; model_metadata?: VectorDraftMetadata }
);

export interface CanonicalEvidence {
  // Unknown future status codes must remain visible, not be coerced to verified.
  status: string;
  source_registry_id: string | null;
  checked_at?: string | null;
  method?: string | null;
  probe_version?: string | null;
  requires_reverification?: boolean;
}
export interface CanonicalTextEvidence extends CanonicalEvidence {
  scope: 'text_input';
  can_verify?: boolean;
  error?: string | null;
}
export interface CanonicalVisionEvidence extends CanonicalEvidence {
  scope: 'image_input';
  source_status: string;
  migration_required: boolean;
  evidence_contract: string | null;
  source_usable_for_existing: boolean;
}
export interface CanonicalVisionManagementEvidence extends CanonicalVisionEvidence {
  configuration: CanonicalReadConfiguration;
  usable_for_existing: boolean;
  selectable: boolean;
  availability_code?: string;
}
export type CanonicalChatEvidence = Record<CanonicalTextFeature, CanonicalTextEvidence> & { vision: CanonicalVisionEvidence };
export type CanonicalChatManagementEvidence = Record<CanonicalTextFeature, CanonicalTextEvidence> & { vision: CanonicalVisionManagementEvidence };
interface CanonicalProjectionBase {
  // A legacy Caption-only identity has no canonical ID or row version.
  id: string | null;
  identity_id: string;
  provider_id: string;
  api_model_name: string;
  display_name: string;
  visible: boolean;
  lifecycle_state: CanonicalLifecycleState | 'legacy' | null;
  row_version: number | null;
  base_verification: CanonicalEvidence;
  legacy_caption_registry_id: string | null;
  migration_issues: string[];
}
export type CanonicalModelProjection = CanonicalProjectionBase & (
  | { model_type: 'chat'; features: CanonicalChatEvidence }
  | { model_type: 'embedding' | 'reranker'; features: Record<string, never> }
);
interface CanonicalManagementFields {
  configuration: CanonicalReadConfiguration;
  origin: string | null;
  configured_enabled: boolean;
  selectable: boolean;
  usable_for_existing: boolean;
  provider_error: string | null;
  addable_features: CanonicalChatFeature[];
}
// Mutations return a projection, not this enriched management view. Refetch list.
export type CanonicalManagedModel = CanonicalProjectionBase & CanonicalManagementFields & (
  | { model_type: 'chat'; features: CanonicalChatManagementEvidence }
  | { model_type: 'embedding' | 'reranker'; features: Record<string, never> }
);
export interface CanonicalRegistryResponse {
  schema_version: 1;
  preview_only: false;
  models: CanonicalManagedModel[];
}

type ExactlyOne<T> = { [K in keyof T]: Required<Pick<T, K>> & Partial<Record<Exclude<keyof T, K>, never>> }[keyof T];
export type CanonicalModelEditInput = { row_version: number } & ExactlyOne<{
  display_name: string;
  add_feature: CanonicalChatFeature;
  model_metadata: CanonicalConfiguration;
  vision_metadata: Pick<CanonicalConfiguration, 'context_tokens' | 'max_output_tokens' | 'generation_parameters'>;
}>;
export type CanonicalLifecycleInput = { row_version: number } & (
  | { state: 'enabled' | 'hidden'; confirm_disable?: never; expected_impact_digest?: never }
  | { state: 'disabled'; confirm_disable: true; expected_impact_digest: string }
);
export interface CanonicalVisionRemovalInput {
  row_version: number;
  confirm_remove: true;
  expected_impact_digest: string;
}
export type CanonicalDisableImpact = ModelDisableImpact & { references?: Record<string, number>; affected_capabilities?: string[] };
export type CanonicalVisionImpact = Omit<ModelDisableImpact, 'capability' | 'counts'> & {
  capability: 'vision';
  vision_removed: boolean;
  counts: ModelDisableImpact['counts'] & { potential_chat_vision_profiles: number };
};
export interface CanonicalVerifyInput { request_id: string; capability: CanonicalCapability }
export interface CanonicalVerifyResponse {
  model_id: string;
  capability: CanonicalCapability;
  source_registry_id: string;
  request_id: string;
  attempt: {
    status: string;
    error: string | null;
    feature?: CanonicalTextFeature | null;
    dimension?: number | null;
    default_cleared?: boolean;
  };
}
export interface CanonicalDefaultCandidate {
  model_id: string;
  identity_id: string;
  model_type: CanonicalModelType;
  provider_id: string;
  api_model_name: string;
  display_name: string;
}
interface CanonicalDefaultBinding {
  canonical_model_id: string | null;
  canonical_selectable: boolean;
  canonical_selection_code: string | null;
}
export type CanonicalDefaultSlot = GlobalSingleDefaultSlot & CanonicalDefaultBinding;
export type CanonicalKbDefaultComponent = GlobalKbComponentStatus & CanonicalDefaultBinding;
export type CanonicalDefaultsResponse = Omit<GlobalDefaultModelsResponse, 'chat' | 'vlm_caption' | 'knowledge_base'> & {
  chat: CanonicalDefaultSlot;
  vlm_caption: CanonicalDefaultSlot;
  knowledge_base: Omit<GlobalDefaultModelsResponse['knowledge_base'], 'embedding' | 'reranker'> & {
    embedding: CanonicalKbDefaultComponent | null;
    reranker: CanonicalKbDefaultComponent | null;
  };
  candidates: {
    chat: (CanonicalDefaultCandidate & { model_type: 'chat' })[];
    vlm_caption: (CanonicalDefaultCandidate & { model_type: 'chat' })[];
    embedding: (CanonicalDefaultCandidate & { model_type: 'embedding' })[];
    reranker: (CanonicalDefaultCandidate & { model_type: 'reranker' })[];
  };
};

export type CanonicalDeleteImpact = {
  model_id: string; row_version: number; impact_digest: string;
  blockers: Record<string, number>; can_delete: boolean; includes_vision: boolean;
};
export type CanonicalDeleteInput = { row_version: number; confirm_delete: true; expected_impact_digest: string };
