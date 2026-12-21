// Standalone wire/type contract test; no browser or model provider required.
// Run through npm run test:canonical-api (uses the project's TypeScript).
import { after, afterEach, test } from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, rmSync } from 'node:fs';
import { createRequire } from 'node:module';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import process from 'node:process';
import { fileURLToPath, URL } from 'node:url';

const loadModule = createRequire(import.meta.url);
const root = fileURLToPath(new URL('../../', import.meta.url));
const output = mkdtempSync(join(tmpdir(), 'cdp-canonical-api-'));
after(() => rmSync(output, { recursive: true, force: true }));
try {
  const emptyTypes = join(output, 'empty-types');
  mkdirSync(emptyTypes);
  execFileSync(process.execPath, [loadModule.resolve('typescript/bin/tsc'),
    '--strict', '--noEmitOnError', '--skipLibCheck', '--target', 'ES2022', '--module', 'commonjs',
    '--moduleResolution', 'node', '--lib', 'ES2022,DOM', '--typeRoots', emptyTypes,
    '--rootDir', root, '--outDir', output,
    join(root, 'src/api/canonicalModels.ts'), join(root, 'tests/contract/canonicalModelTypes.contract.ts'),
    join(root, 'src/features/models/canonicalRegistryView.ts'), join(root, 'src/features/models/canonicalRegistryActions.ts'), join(root, 'src/features/models/canonicalBusinessActions.ts'),
  ], { stdio: 'inherit' });
} catch (error) {
  rmSync(output, { recursive: true, force: true });
  throw error;
}
const { canonicalModelsApi: api } = loadModule(join(output, 'src/api/canonicalModels.js'));
const { canonicalModelTypes, canonicalChatFeatures } = loadModule(join(output, 'src/api/canonicalModelTypes.js'));
const { ApiError } = loadModule(join(output, 'src/api/client.js'));
const originalFetch = globalThis.fetch;
afterEach(() => { globalThis.fetch = originalFetch; });
const modelId = '11111111-1111-4111-8111-111111111111';
const captionId = '22222222-2222-4222-8222-222222222222';
const requestId = '33333333-3333-4333-8333-333333333333';
const prefix = '/api/v1/models/registry';
const modelPath = `${prefix}/${modelId}`;
const digest = 'a'.repeat(64);
const base = { row_version: 7 };
function mockFetch(response = { ok: true }, status = 200) {
  const calls = [];
  globalThis.fetch = async (url, init) => {
    calls.push({ url, method: init.method, body: init.body === undefined ? undefined : JSON.parse(init.body),
      credentials: init.credentials, signal: init.signal });
    return new globalThis.Response(JSON.stringify(response), { status });
  };
  return calls;
}
function assertCall(calls, url, method, body) {
  assert.equal(calls.length, 1);
  assert.equal(calls[0].url, url);
  assert.equal(calls[0].method, method);
  assert.deepEqual(calls[0].body, body);
  assert.equal(calls[0].credentials, 'same-origin');
  assert.ok(calls[0].signal instanceof globalThis.AbortSignal);
}

test('only three public types and five independent extensions', () => {
  assert.deepEqual(canonicalModelTypes, ['chat', 'embedding', 'reranker']);
  assert.deepEqual(canonicalChatFeatures, ['vision', 'reasoning', 'tool_calling', 'json_object', 'streaming']);
});
test('registry list preserves orphan and conflicting identities without legacy fallback', async () => {
  const response = { schema_version: 1, preview_only: false, models: [
    { id: null, identity_id: 'orphan', model_type: 'chat', row_version: null, migration_issues: ['CHAT_RECORD_REQUIRED'] },
    { id: modelId, model_type: 'chat', features: { vision: { status: 'verified', selectable: false } } },
  ] };
  const calls = mockFetch(response);
  assert.deepEqual(await api.list(), response);
  assertCall(calls, prefix, 'GET', undefined);
});
test('a preview or legacy registry response cannot masquerade as the management view', async () => {
  const calls = mockFetch({ schema_version: 1, preview_only: true, models: [] });
  await assert.rejects(api.list(), /统一模型目录响应不兼容/);
  assertCall(calls, prefix, 'GET', undefined);
});
test('create declares Vision via input modalities and text features via declarations', async () => {
  const body = { provider_id: 'local', model_type: 'chat', api_model_name: 'qwen', display_name: 'Qwen',
    model_metadata: { input_modalities: ['text', 'image'], features: { reasoning: 'declared' } } };
  const response = { id: modelId, legacy_caption_registry_id: captionId };
  const calls = mockFetch(response, 201);
  assert.deepEqual(await api.create(body), response);
  assertCall(calls, prefix, 'POST', body);
});
for (const body of [
  { ...base, display_name: 'New name' }, { ...base, add_feature: 'vision' },
  { ...base, add_feature: 'reasoning' }, { ...base, model_metadata: { context_tokens: null } },
  { ...base, vision_metadata: { max_output_tokens: 96 } },
]) {
  test(`edit sends exactly one scope: ${Object.keys(body)[1]} ${body.add_feature ?? ''}`, async () => {
    const calls = mockFetch();
    await api.edit(modelId, body);
    assertCall(calls, modelPath, 'PATCH', body);
  });
}
test('lifecycle impact uses canonical ID; URL path is encoded', async () => {
  const calls = mockFetch({ model_id: modelId, impact_digest: digest });
  await api.disableImpact('a/b?c');
  assertCall(calls, `${prefix}/a%2Fb%3Fc/disable-impact`, 'GET', undefined);
});
for (const body of [
  { ...base, state: 'enabled' }, { ...base, state: 'hidden' },
  { ...base, state: 'disabled', confirm_disable: true, expected_impact_digest: digest },
]) {
  test(`lifecycle ${body.state} preserves row version and confirmation`, async () => {
    const calls = mockFetch();
    await api.setLifecycle(modelId, body);
    assertCall(calls, `${modelPath}/lifecycle`, 'PUT', body);
  });
}
test('Vision impact is separate from whole-model disable', async () => {
  const response = { model_id: modelId, capability: 'vision', counts: { potential_chat_vision_profiles: 3 }, impact_digest: digest };
  const calls = mockFetch(response);
  assert.deepEqual(await api.visionImpact(modelId), response);
  assertCall(calls, `${modelPath}/vision/disable-impact`, 'GET', undefined);
});
test('Vision removal passes impact digest and explicit consent', async () => {
  const calls = mockFetch();
  const body = { ...base, confirm_remove: true, expected_impact_digest: digest };
  await api.removeVision(modelId, body);
  assertCall(calls, `${modelPath}/vision/remove`, 'POST', body);
});
for (const capability of [...canonicalModelTypes, ...canonicalChatFeatures]) {
  test(`verify ${capability} uses one explicit request ID and capability`, async () => {
    const response = { model_id: modelId, source_registry_id: capability === 'vision' ? captionId : modelId,
      request_id: requestId, capability, attempt: { status: 'verified', error: null } };
    const calls = mockFetch(response);
    const body = { request_id: requestId, capability };
    assert.deepEqual(await api.verify(modelId, body), response);
    assertCall(calls, `${modelPath}/verify`, 'POST', body);
  });
}
test('canonical defaults preserve unavailable bindings and separate candidates', async () => {
  const response = { row_version: 7, vlm_caption: { canonical_model_id: modelId, canonical_selectable: false,
    model: { id: captionId }, canonical_selection_code: 'MODEL_NOT_SELECTABLE' }, candidates: { vlm_caption: [] } };
  const calls = mockFetch(response);
  assert.deepEqual(await api.defaults(), response);
  assertCall(calls, `${prefix}/defaults`, 'GET', undefined);
});
for (const [method, path] of [['setCaptionDefault', `${prefix}/defaults/vlm-caption`], ['setChatDefault', '/api/v1/models/defaults/chat']]) {
  for (const model_id of [modelId, null]) {
    test(`${method} ${model_id === null ? 'explicit clear' : 'canonical selection'}`, async () => {
      const calls = mockFetch();
      const body = { ...base, model_id };
      await api[method](body);
      assertCall(calls, path, 'PUT', body);
    });
  }
  test(`${method} rejects missing ID before network`, () => {
    const calls = mockFetch();
    assert.throws(() => api[method](base));
    assert.throws(() => api[method]({ ...base, model_id: '' }));
    assert.equal(calls.length, 0);
  });
}
for (const [embedding_model_id, reranker_model_id] of [[modelId, requestId], [null, null]]) {
  test(`KB default ${embedding_model_id === null ? 'clear' : 'pair'}`, async () => {
    const calls = mockFetch();
    const body = { ...base, embedding_model_id, reranker_model_id };
    await api.setKnowledgeBaseDefault(body);
    assertCall(calls, '/api/v1/models/defaults/knowledge-base', 'PUT', body);
  });
}
test('KB default rejects empty patches without network', () => {
  const calls = mockFetch();
  assert.throws(() => api.setKnowledgeBaseDefault(base));
  assert.throws(() => api.setKnowledgeBaseDefault({ ...base, embedding_model_id: undefined }));
  assert.equal(calls.length, 0);
});
for (const patch of [{ embedding_model_id: null }, { embedding_model_id: modelId, reranker_model_id: null }, { reranker_model_id: requestId }]) {
  test('KB default independent patch ' + JSON.stringify(patch), async () => {
    const calls = mockFetch();
    const body = { ...base, ...patch };
    await api.setKnowledgeBaseDefault(body);
    assertCall(calls, '/api/v1/models/defaults/knowledge-base', 'PUT', body);
  });
}
for (const status of [401, 403, 404, 412, 503]) {
  test(`HTTP ${status} fails closed without fallback or automatic retry`, async () => {
    const calls = mockFetch({ detail: status === 412 ? 'MODEL_ROW_VERSION_MISMATCH' : 'MODEL_ADMIN_AUTH_REQUIRED' }, status);
    await assert.rejects(api.list(), error => error instanceof ApiError && error.status === status);
    assertCall(calls, prefix, 'GET', undefined);
  });
}
test('409 impact conflict preserves server-provided latest impact for explicit reconfirmation', async () => {
  const detail = { code: 'MODEL_DISABLE_IMPACT_CHANGED', impact: { model_id: modelId, impact_digest: 'b'.repeat(64) } };
  const calls = mockFetch({ detail }, 409);
  const body = { ...base, state: 'disabled', confirm_disable: true, expected_impact_digest: digest };
  await assert.rejects(api.setLifecycle(modelId, body), error => error.status === 409 &&
    assert.deepEqual(error.detail, detail) === undefined);
  assertCall(calls, `${modelPath}/lifecycle`, 'PUT', body);
});
test('verification failure returns original request ID and never retries', async () => {
  const calls = mockFetch({ detail: 'MODEL_VERIFICATION_IN_PROGRESS' }, 409);
  const body = { request_id: requestId, capability: 'vision' };
  await assert.rejects(api.verify(modelId, body), error => error.status === 409);
  assertCall(calls, `${modelPath}/verify`, 'POST', body);
});
test('registry reads forward cancellation', async () => {
  const controller = new globalThis.AbortController();
  globalThis.fetch = (_url, init) => new Promise((_resolve, reject) => {
    init.signal.addEventListener('abort', () => reject(init.signal.reason), { once: true });
  });
  const pending = api.list(controller.signal);
  controller.abort(new globalThis.DOMException('cancelled', 'AbortError'));
  await assert.rejects(pending, /cancelled/);
});

// Presentation rules shared by the real Model Center component.
const { auditSources, capabilityEntries, evidencePresentation, canonicalRowKey, filterRegistry, groupRegistry } =
  loadModule(join(output, 'src/features/models/canonicalRegistryView.js'));
const evidence = (status, extra = {}) => ({ status, source_registry_id: null, ...extra });
const chat = (extra = {}) => ({ id: modelId, identity_id: 'identity-a', model_type: 'chat', provider_id: 'local',
  api_model_name: 'qwen', display_name: 'Qwen', lifecycle_state: 'enabled', migration_issues: [],
  base_verification: evidence('verified'), features: { vision: evidence('removed'), reasoning: evidence('verified'),
    tool_calling: evidence('declared'), json_object: evidence('unknown'), streaming: evidence('stale') }, ...extra });
const filters = { provider: '', modelType: '', status: '', search: '' };

test('registry renders one base and exactly five independent Chat extensions', () => {
  assert.deepEqual(capabilityEntries(chat()).map((entry) => entry.capability),
    ['chat', 'vision', 'reasoning', 'tool_calling', 'json_object', 'streaming']);
});
for (const model_type of ['embedding', 'reranker']) {
  test(`${model_type} never renders Chat extensions`, () => {
    assert.deepEqual(capabilityEntries(chat({ model_type })).map((entry) => entry.capability), [model_type]);
  });
}
test('verified history requiring reverification is never rendered as green', () => {
  assert.equal(evidencePresentation(evidence('verified', { requires_reverification: true })).color, 'warning');
  assert.equal(evidencePresentation(evidence('verified')).color, 'success');
});
for (const status of ['removed', 'unsupported', 'unknown', 'migration_pending', 'conflict', 'future_state', '__proto__']) {
  test(`${status} is not presented as verified`, () => {
    assert.notEqual(evidencePresentation(evidence(status)).color, 'success');
  });
}
test('same-name and orphan identities retain separate keys and conflict diagnostics', () => {
  const rows = [chat(), chat({ id: null, identity_id: 'orphan', migration_issues: ['CHAT_RECORD_REQUIRED'] })];
  assert.equal(new Set(rows.map(canonicalRowKey)).size, 2);
  assert.deepEqual(filterRegistry(rows, { ...filters, status: 'conflict' }), [rows[1]]);
  assert.deepEqual(filterRegistry(rows, { ...filters, search: ' QWEN ' }), rows);
});
test('status and type filters remain separate from capability evidence', () => {
  const rows = [chat(), chat({ model_type: 'embedding', identity_id: 'vector', lifecycle_state: 'hidden' })];
  assert.deepEqual(filterRegistry(rows, { ...filters, status: 'pending' }), [rows[0]]);
  assert.deepEqual(filterRegistry(rows, { ...filters, status: 'hidden', modelType: 'embedding' }), [rows[1]]);
  assert.deepEqual(filterRegistry(rows, { ...filters, modelType: 'vlm_caption' }), []);
});
test('provider grouping preserves disabled and missing providers without merging rows', () => {
  const rows = [chat(), chat({ provider_id: 'missing', identity_id: 'b' })];
  const groups = groupRegistry(rows, [{ id: 'local', enabled: true }, { id: 'deepseek', enabled: false }], '');
  assert.deepEqual(groups.map(({ id, models }) => [id, models.length]), [['local', 1], ['deepseek', 0], ['missing', 1]]);
  assert.equal(groups[1].provider.enabled, false);
  assert.equal(groups[2].provider, undefined);
});

const { supportedModelTypes, draftFeatures, draftInput, canManageModel, verifyCapabilities, probeRequestCount, configFields, configPatch } =
  loadModule(join(output, 'src/features/models/canonicalRegistryActions.js'));
const provider = { id: 'local', enabled: true, capabilities: ['chat', 'vlm_caption', 'embedding', 'reranker'] };
test('registration options hide internal Caption and exclude disabled providers', () => {
  assert.deepEqual(supportedModelTypes(provider), ['chat', 'embedding', 'reranker']);
  assert.deepEqual(supportedModelTypes({ ...provider, enabled: false }), []);
  assert.deepEqual(draftFeatures({ ...provider, capabilities: ['chat'] }), ['reasoning', 'tool_calling', 'json_object', 'streaming']);
});
test('Chat draft declares five independent capabilities without verification or Caption type', () => {
  assert.deepEqual(draftInput(provider, 'chat', ' Qwen ', ' qwen ', canonicalChatFeatures), {
    provider_id: 'local', model_type: 'chat', display_name: 'Qwen', api_model_name: 'qwen',
    model_metadata: { input_modalities: ['text', 'image'], features: { reasoning: 'declared', tool_calling: 'declared', json_object: 'declared', streaming: 'declared' } },
  });
});
test('text-only registration leaves modality unspecified rather than prohibiting future Vision', () => {
  assert.deepEqual(draftInput(provider, 'chat', 'Qwen', 'qwen', []).model_metadata, { features: {} });
});
test('vector draft never sends Chat metadata', () => {
  assert.deepEqual(draftInput(provider, 'embedding', 'Embed', 'embed', canonicalChatFeatures), { provider_id: 'local', model_type: 'embedding', display_name: 'Embed', api_model_name: 'embed' });
});
test('reject invalid provider and invalid name before sending', () => {
  assert.throws(() => draftInput({ ...provider, enabled: false }, 'chat', 'x', 'x', []));
  assert.throws(() => draftInput(provider, 'chat', '', 'x', []));
  assert.throws(() => draftInput(provider, 'chat', 'x', 'x\n1', []));
  assert.throws(() => draftInput({ ...provider, capabilities: ['chat'] }, 'chat', 'x', 'x', ['vision']));
});
const actionable = () => chat({ row_version: 7, provider_error: null, features: { vision: evidence('removed', { source_registry_id: captionId }), reasoning: evidence('verified', { can_verify: true }), tool_calling: evidence('declared', { can_verify: true }), json_object: evidence('unknown', { can_verify: false }), streaming: evidence('stale', { can_verify: true }) } });
test('orphan, conflict and active verification cannot enter management actions', () => {
  assert.equal(canManageModel(actionable()), true);
  assert.equal(canManageModel({ ...actionable(), id: null }), false);
  assert.equal(canManageModel({ ...actionable(), migration_issues: ['conflict'] }), false);
  assert.equal(canManageModel({ ...actionable(), base_verification: evidence('verifying') }), false);
  const model = actionable(); model.features.streaming.status = 'verifying';
  assert.equal(canManageModel(model), false);
});
test('probe choices are independent and exclude removed and undeclared capabilities', () => {
  const model = actionable();
  assert.deepEqual(verifyCapabilities(model), ['chat', 'reasoning', 'tool_calling', 'streaming']);
  model.features.vision.status = 'pending';
  assert.deepEqual(verifyCapabilities(model), ['chat', 'vision', 'reasoning', 'tool_calling', 'streaming']);
  assert.deepEqual(verifyCapabilities({ ...model, provider_error: 'PROVIDER_DISABLED' }), []);
});
test('tool calling confirmation counts two requests, every other probe one', () => {
  for (const cap of [...canonicalModelTypes, ...canonicalChatFeatures]) assert.equal(probeRequestCount(cap), cap === 'tool_calling' ? 2 : 1);
});
test('configuration scopes respect model type and removed Vision', () => {
  const model = actionable();
  assert.deepEqual(configFields(model, true), []);
  model.features.vision.status = 'verified';
  assert.deepEqual(configFields(model, true), ['context_tokens', 'max_output_tokens', 'generation_parameters']);
  assert.deepEqual(configFields({ ...model, model_type: 'embedding' }, false), ['context_tokens', 'model_revision', 'vector_contract', 'embedding_metric']);
  assert.deepEqual(configFields({ ...model, model_type: 'reranker' }, false), ['context_tokens', 'model_revision']);
});
test('configuration changes use single field, explicit null, and distinct empty list', () => {
  assert.deepEqual(configPatch('context_tokens', '32768'), { context_tokens: 32768 });
  assert.deepEqual(configPatch('max_output_tokens', ''), { max_output_tokens: null });
  assert.deepEqual(configPatch('reasoning_efforts', 'high,max'), { reasoning_efforts: ['high', 'max'] });
  assert.deepEqual(configPatch('generation_parameters', '[]'), { generation_parameters: [] });
  assert.deepEqual(configPatch('vector_contract', 'a:b/v1'), { vector_contract: 'a:b/v1' });
});
test('configuration rejects out-of-range tokens, invalid semantic IDs and invalid lists', () => {
  for (const value of ['0', '1e2', '1.5', '10000001']) assert.throws(() => configPatch('context_tokens', value));
  assert.throws(() => configPatch('model_revision', 'bad value'));
  assert.throws(() => configPatch('reasoning_efforts', 'max,max'));
  assert.throws(() => configPatch('generation_parameters', 'json_schema'));
});

const { lifecycleActions, validImpact, clearSelection, singleDefaultSelection } = loadModule(join(output, 'src/features/models/canonicalBusinessActions.js'));
test('enabled, hidden and disabled actions are distinct and never resurrect removed Vision', () => {
  const model = { ...actionable(), configured_enabled: true, visible: true };
  assert.deepEqual(lifecycleActions(model), ['hidden', 'disabled']);
  assert.deepEqual(lifecycleActions({ ...model, visible: false }), ['enabled', 'disabled']);
  assert.deepEqual(lifecycleActions({ ...model, configured_enabled: false }), ['enabled']);
  assert.deepEqual(lifecycleActions({ ...model, configured_enabled: false, base_verification: evidence('pending') }), []);
});
test('Vision capability never adds a separate removal action', () => {
  const model = { ...actionable(), configured_enabled: true, visible: true };
  model.features.vision.status = 'verified';
  assert.deepEqual(lifecycleActions(model), ['hidden', 'disabled']);
  assert.deepEqual(lifecycleActions({ ...model, configured_enabled: false }), ['enabled']);
  assert.deepEqual(lifecycleActions({ ...model, id: null }), []);
  assert.deepEqual(lifecycleActions({ ...model, model_type: 'embedding' }), ['hidden', 'disabled']);
});
const impactFixture = { dry_run: true, model_id: modelId, capability: 'chat', row_version: 7, impact_digest: digest, counts: {}, bound_knowledge_bases: [], warnings: [], blocked_capabilities: [], preserved_capabilities: [] };
test('impact confirmation accepts only current operation and canonical identity', () => {
  assert.equal(validImpact(impactFixture, modelId, 'disabled'), true);
  assert.equal(validImpact(impactFixture, modelId, 'hidden'), false);
  assert.equal(validImpact(impactFixture, modelId, 'enabled'), false);
  assert.equal(validImpact({ ...impactFixture, capability: 'vision' }, modelId, 'disabled'), false);
  assert.equal(validImpact(impactFixture, captionId, 'disabled'), false);
});
test('invalid or missing preflight cannot authorize mutation', () => {
  for (const changed of [{ dry_run: false }, { row_version: null }, { impact_digest: '' }, { warnings: null }, { counts: null }]) assert.equal(validImpact({ ...impactFixture, ...changed }, modelId, 'disabled'), false);
  assert.equal(validImpact(null, modelId, 'disabled'), false);
});
const candidates = { chat: [{ model_id: modelId, provider_id: 'local' }], vlm_caption: [{ model_id: modelId, provider_id: 'local' }], embedding: [{model_id:'embed-local',provider_id:'local'}, {model_id:'embed-cloud',provider_id:'cloud'}], reranker: [{model_id:'rank-local',provider_id:'local'}, {model_id:'rank-cloud',provider_id:'cloud'}] };
test('default choice must be explicit and cannot use an internal Caption ID', () => {
  assert.equal(singleDefaultSelection(candidates.vlm_caption, modelId), modelId);
  assert.equal(singleDefaultSelection(candidates.vlm_caption, clearSelection), null);
  assert.throws(() => singleDefaultSelection(candidates.vlm_caption, captionId));
  assert.throws(() => singleDefaultSelection(candidates.vlm_caption, ''));
  assert.throws(() => singleDefaultSelection([], modelId));
});
test('reranker and embedding selections are independently validated across providers', () => {
  assert.equal(singleDefaultSelection(candidates.embedding, 'embed-local'), 'embed-local');
  assert.equal(singleDefaultSelection(candidates.reranker, 'rank-cloud'), 'rank-cloud');
  assert.equal(singleDefaultSelection(candidates.reranker, clearSelection), null);
  assert.throws(() => singleDefaultSelection(candidates.reranker, 'embed-local'));
  assert.throws(() => singleDefaultSelection(candidates.embedding, ''));
});

// Audit reads persisted source IDs without creating a verification or changing lifecycle.
test('audit requests use the original source ID and preserve read-only semantics', async () => {
  const calls = mockFetch({ events: [] });
  assert.deepEqual(await api.auditEvents('caption/legacy'), { events: [] });
  assertCall(calls, '/api/v1/models/caption%2Flegacy/events?limit=50', 'GET', undefined);
});
test('audit access errors do not retry or fall back to another source', async () => {
  const calls = mockFetch({ detail: 'MODEL_ADMIN_AUTH_REQUIRED' }, 403);
  await assert.rejects(api.auditEvents(captionId), (error) => error instanceof ApiError && error.status === 403);
  assertCall(calls, `/api/v1/models/${captionId}/events?limit=50`, 'GET', undefined);
});
test('removed Vision preserves both audit sources without treating Caption as a public model', () => {
  assert.deepEqual(auditSources(chat({ legacy_caption_registry_id: captionId })).map(({ id }) => id), [modelId, captionId]);
});
test('orphan Caption audit reads only its own historical ID', () => {
  assert.deepEqual(auditSources(chat({ id: null, legacy_caption_registry_id: captionId })).map(({ id }) => id), [captionId]);
  assert.deepEqual(auditSources(chat({ id: null, legacy_caption_registry_id: null })), []);
});
test('vector and duplicate ID records do not fabricate a second audit source', () => {
  assert.deepEqual(auditSources(chat({ model_type: 'embedding', legacy_caption_registry_id: captionId })).map(({ id }) => id), [modelId]);
  assert.deepEqual(auditSources(chat({ legacy_caption_registry_id: modelId })).map(({ id }) => id), [modelId]);
});

test('delete impact is read-only and uses canonical id', async () => {
  const calls = mockFetch({ model_id: modelId, row_version: 7, impact_digest: digest, blockers: {}, can_delete: true, includes_vision: true });
  await api.deleteImpact(modelId);
  assertCall(calls, modelPath + '/delete-impact', 'GET', undefined);
});
test('delete requires explicit confirmation and exact impact version', async () => {
  const calls = mockFetch({ deleted: true, model_id: modelId });
  const body = { row_version: 7, confirm_delete: true, expected_impact_digest: digest };
  await api.deleteModel(modelId, body);
  assertCall(calls, modelPath, 'DELETE', body);
});
