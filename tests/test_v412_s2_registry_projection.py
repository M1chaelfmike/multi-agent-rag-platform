"""V4.1.2 S2.1 contract tests; no DB, credentials or Provider calls."""
from copy import deepcopy
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api import model_management
from app.services.model_capability_projection import project_registry

CHAT_ID = UUID(int=1)
CAPTION_ID = UUID(int=2)


def row(purpose='chat', **overrides):
    return dict({
        'id': CHAT_ID if purpose == 'chat' else CAPTION_ID,
        'identity_id': CHAT_ID, 'provider_id': 'local', 'api_model_name': 'qwen3.5-4b',
        'display_name': 'qwen3.5-4b', 'capability': purpose, 'visible': True,
        'global_enabled': True, 'lifecycle_state': 'enabled', 'row_version': 20,
        'verification_status': 'verified',
        'verification': {'status': 'verified', 'method': f'{purpose}_probe', 'probe_version': f'{purpose}_v2'},
        'feature_verification': {'reasoning': {'status': 'verified', 'probe_version': 'reasoning_v2_arithmetic'}},
        'model_metadata': {'features': {'reasoning': 'verified'}},
    }, **overrides)


def test_actual_production_shape_keeps_chat_authority_and_caption_id():
    rows = [row(), row('vlm_caption', feature_verification={'reasoning': {'status': 'failed'}})]
    before = deepcopy(rows)
    out = project_registry(rows)
    assert rows == before and out['preview_only'] is True
    assert len(out['models']) == 1
    model = out['models'][0]
    assert model['id'] == CHAT_ID and model['legacy_caption_registry_id'] == CAPTION_ID
    assert model['model_type'] == 'chat' and not model['migration_issues']
    assert model['features']['vision']['status'] == 'migration_pending'
    assert model['features']['vision']['source_status'] == 'verified'
    assert model['features']['reasoning']['source_registry_id'] == CHAT_ID
    assert model['features']['reasoning']['status'] == 'verified'
    assert model['features']['reasoning']['scope'] == 'text_input'
    assert set(model['features']) == {'vision', 'reasoning', 'tool_calling', 'json_object', 'streaming'}


def test_caption_only_is_not_promoted_to_verified_chat():
    model = project_registry([row('vlm_caption')])['models'][0]
    assert model['id'] is None and model['base_verification']['status'] == 'unknown'
    assert 'CHAT_RECORD_REQUIRED' in model['migration_issues']
    assert model['features']['reasoning']['status'] == 'unknown'


def test_separate_identities_never_merged_by_model_name():
    models = project_registry([row(), row('vlm_caption', identity_id=CAPTION_ID)])['models']
    assert len(models) == 2
    assert all('GENERATION_IDENTITY_CONFLICT' in m['migration_issues'] for m in models)


def test_missing_vision_not_inferred_from_model_name_or_adapter():
    model = project_registry([row()])['models'][0]
    assert model['features']['vision']['status'] == 'unknown'


def test_explicit_text_only_and_existing_caption_is_conflict():
    model = project_registry([row(model_metadata={'input_modalities': ['text']}), row('vlm_caption')])['models'][0]
    assert 'VISION_DECLARATION_CONFLICT' in model['migration_issues']
    assert model['features']['vision']['status'] == 'conflict'


def test_revision_conflict_and_stale_evidence_preserved():
    model = project_registry([row(model_metadata={'model_revision': 'r1'},
                                  feature_verification={'reasoning': {'status': 'stale'}}),
                              row('vlm_caption', model_metadata={'model_revision': 'r2'})])['models'][0]
    assert 'MODEL_REVISION_CONFLICT' in model['migration_issues']
    assert model['features']['reasoning']['status'] == 'stale'


def test_no_verified_state_from_bare_metadata_or_old_success():
    model = project_registry([row(verification_status='failed', feature_verification={})])['models'][0]
    assert model['base_verification']['status'] == 'failed'
    assert model['features']['reasoning']['status'] == 'declared'


def test_vector_types_stay_separate_and_no_chat_features():
    models = project_registry([row(), row('embedding', id=UUID(int=3), identity_id=UUID(int=3)),
                               row('reranker', id=UUID(int=4), identity_id=UUID(int=4))])['models']
    assert {m['model_type'] for m in models} == {'chat', 'embedding', 'reranker'}
    assert all(not m['features'] for m in models if m['model_type'] != 'chat')


def test_admin_route_and_no_store():
    app = FastAPI()
    app.include_router(model_management.router, prefix='/api/v1')
    app.dependency_overrides[model_management.get_settings] = lambda: object()
    app.dependency_overrides[model_management.require_model_admin] = lambda: 'test-operator'
    db = MagicMock()
    db.engine.connect.return_value.__aenter__ = AsyncMock(return_value=object())
    db.engine.connect.return_value.__aexit__ = AsyncMock(return_value=None)
    with patch.object(model_management, 'get_database_manager', return_value=db), \
         patch.object(model_management.directory, 'require_identities', new_callable=AsyncMock), \
         patch.object(model_management.directory, 'list_models', new_callable=AsyncMock, return_value=[row()]) as listing:
        response = TestClient(app).get('/api/v1/models/registry-preview')
        assert response.status_code == 200, response.text
        assert response.headers['cache-control'] == 'no-store'
        assert response.json()['models'][0]['model_type'] == 'chat'
        assert listing.await_args.kwargs == {'include_hidden': True}
        db.engine.begin.assert_not_called()
    app.dependency_overrides.pop(model_management.require_model_admin)
    from tests.release_identity_fixture import human_client, sign_in
    with human_client(app, role="ADMIN") as client, patch.object(model_management, 'get_database_manager') as forbidden:
        sign_in(client)
        response = client.get('/api/v1/models/registry-preview')
        assert response.status_code == 403
        assert response.headers['cache-control'] == 'no-store'
        forbidden.assert_not_called()


def test_explicit_image_declaration_is_not_verified():
    model = project_registry([row(model_metadata={'input_modalities': ['text', 'image']})])['models'][0]
    assert model['features']['vision']['status'] == 'declared'


def test_projection_does_not_expose_raw_metadata_or_transport():
    model = project_registry([row(endpoint='https://private.example', token='SECRET',
                                  model_metadata={'private_field': 'SECRET'})])['models'][0]
    assert 'endpoint' not in model and 'token' not in model and 'model_metadata' not in model
    assert 'SECRET' not in str(model)
