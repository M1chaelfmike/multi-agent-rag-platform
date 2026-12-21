import type {
  CanonicalModelDraftInput, CanonicalModelEditInput, CanonicalLifecycleInput,
  CanonicalVerifyInput, CanonicalVisionRemovalInput, CanonicalManagedModel, CanonicalModelProjection,
} from '../../src/api/canonicalModelTypes';

// Compile-time contract assertions: expected errors must stay errors.
const draft = { provider_id: 'local', api_model_name: 'test', display_name: 'Test' };
export const validDraft: CanonicalModelDraftInput = { ...draft, model_type: 'chat', model_metadata: {
  input_modalities: ['text', 'image'], features: { reasoning: 'declared' },
} };
// @ts-expect-error Caption is a business purpose, not a public model type.
export const captionDraft: CanonicalModelDraftInput = { ...draft, model_type: 'vlm_caption' };
// @ts-expect-error JSON Schema is not a separate model feature.
export const schemaDraft: CanonicalModelDraftInput = { ...draft, model_type: 'chat', model_metadata: { features: { json_schema: 'declared' } } };
// @ts-expect-error Verification state is server-owned.
export const verifiedDraft: CanonicalModelDraftInput = { ...draft, model_type: 'chat', model_metadata: { features: { reasoning: 'verified' } } };
// @ts-expect-error Vision declaration uses input_modalities, not features.
export const visionFlagDraft: CanonicalModelDraftInput = { ...draft, model_type: 'chat', model_metadata: { features: { vision: 'declared' } } };
// @ts-expect-error Vector registration cannot declare text extensions.
export const vectorDraft: CanonicalModelDraftInput = { ...draft, model_type: 'embedding', model_metadata: { features: { reasoning: 'declared' } } };
export const validEdit: CanonicalModelEditInput = { row_version: 1, vision_metadata: { max_output_tokens: null } };
// @ts-expect-error No multi-scope edits.
export const mixedEdit: CanonicalModelEditInput = { row_version: 1, display_name: 'Test', add_feature: 'vision' };
// @ts-expect-error Edits must specify a scope.
export const emptyEdit: CanonicalModelEditInput = { row_version: 1 };
// @ts-expect-error Vision edits cannot change semantic identity.
export const revisionEdit: CanonicalModelEditInput = { row_version: 1, vision_metadata: { model_revision: 'v2' } };
// @ts-expect-error Input modalities are not directly editable.
export const modalityEdit: CanonicalModelEditInput = { row_version: 1, model_metadata: { input_modalities: ['image'] } };
// @ts-expect-error Disable requires explicit confirmation and digest.
export const unconfirmedDisable: CanonicalLifecycleInput = { row_version: 1, state: 'disabled' };
// @ts-expect-error Enable cannot include disable consent.
export const confirmedEnable: CanonicalLifecycleInput = { row_version: 1, state: 'enabled', confirm_disable: true, expected_impact_digest: 'digest' };
// @ts-expect-error Vision removal needs explicit confirmation.
export const unconfirmedRemove: CanonicalVisionRemovalInput = { row_version: 1, confirm_remove: false, expected_impact_digest: 'digest' };
// @ts-expect-error No composite probes.
export const composite: CanonicalVerifyInput = { request_id: 'uuid', capability: 'vision+reasoning' };
// @ts-expect-error Legacy Caption is not a public verification target.
export const captionProbe: CanonicalVerifyInput = { request_id: 'uuid', capability: 'vlm_caption' };
// @ts-expect-error JSON Schema is not an independent verification target.
export const schemaProbe: CanonicalVerifyInput = { request_id: 'uuid', capability: 'json_schema' };
export function requiresRefetch(projection: CanonicalModelProjection): CanonicalManagedModel {
  // @ts-expect-error Mutation results are not complete list items.
  return projection;
}
