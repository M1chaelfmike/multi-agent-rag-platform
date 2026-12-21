"""Canonical management read/configuration and legacy registration boundary."""
import asyncio
from copy import deepcopy
from unittest.mock import AsyncMock, patch

import pytest
from pydantic import ValidationError
from fastapi.testclient import TestClient

from app.api import model_management as api
from app.schemas.model_dispatch import CanonicalModelEdit, ModelDraft
from app.services import canonical_model_management as service, default_models, model_directory as directory
from app.services.model_availability import DirectoryError
from tests.test_v412_s2_canonical_registration import client_fixture, BASE, IDENTITY, CAPTION as LEGACY_CAPTION, returned_row
from tests.test_v412_s4_canonical_lifecycle import Store, CHAT, CAPTION


@pytest.mark.parametrize('metadata', [{}, {'features': {}}, {'input_modalities': ['text']},
    {'vision_removed': True}, {'capability_verification': {}}, {'context_tokens': 0},
    {'generation_parameters': ['thinking', 'thinking']}])
def test_configuration_contract_rejects_nonconfiguration_and_invalid_values(metadata):
    with pytest.raises(ValidationError):
        CanonicalModelEdit(row_version=20, model_metadata=metadata)


def test_edit_one_configuration_scope_only():
    with pytest.raises(ValidationError):
        CanonicalModelEdit(row_version=20, model_metadata={'context_tokens': 4096},
                           vision_metadata={'context_tokens': 4096})


def edit(s, **kwargs):
    return asyncio.run(service.edit(s.conn, s.settings, CHAT, 'operator', CanonicalModelEdit(row_version=20, **kwargs)))


def test_chat_configuration_edit_uses_real_patch_without_touching_caption():
    with Store() as s:
        before = deepcopy(s.rows)
        edit(s, model_metadata={'context_tokens': 4096})
        assert s.rows[CHAT]['model_metadata']['context_tokens'] == 4096
        assert s.rows[CHAT]['row_version'] == 21
        assert s.rows[CAPTION] == before[CAPTION]
        assert s.identity['row_version'] == 4


def test_vision_configuration_edit_preserves_evidence_and_advances_public_version():
    with Store() as s:
        before = deepcopy(s.rows)
        edit(s, vision_metadata={'max_output_tokens': 48})
        assert s.rows[CAPTION]['model_metadata']['max_output_tokens'] == 48
        assert s.rows[CAPTION]['model_metadata']['capability_verification'] == before[CAPTION]['model_metadata']['capability_verification']
        assert s.rows[CHAT]['model_metadata'] == before[CHAT]['model_metadata']
        assert s.rows[CHAT]['row_version'] == s.rows[CAPTION]['row_version'] == 21
        assert s.identity['row_version'] == 4
        assert not directory.canonical_caption_can_enable(s.settings, s.rows[CHAT], s.rows[CAPTION])


def test_configuration_explicit_null_clears_but_noop_does_not_write():
    with Store() as s:
        s.rows[CHAT]['model_metadata']['context_tokens'] = 8192
        edit(s, model_metadata={'context_tokens': None})
        assert 'context_tokens' not in s.rows[CHAT]['model_metadata']
    with Store() as s:
        edit(s, model_metadata={'context_tokens': None})
        s.update.assert_not_awaited()


@pytest.mark.parametrize('key', ['model_revision', 'vector_contract', 'reasoning_efforts'])
def test_vision_config_cannot_modify_semantic_identity_or_text_contract(key):
    value = ['high'] if key == 'reasoning_efforts' else 'r1'
    with Store() as s, pytest.raises(DirectoryError, match='MODEL_METADATA_CAPABILITY_MISMATCH'):
        edit(s, vision_metadata={key: value})
    s.update.assert_not_awaited()


def test_removed_vision_cannot_be_edited_as_active_configuration():
    with Store() as s:
        s.rows[CAPTION]['model_metadata']['vision_removed'] = True
        with pytest.raises(DirectoryError, match='MODEL_FEATURE_NOT_DECLARED'):
            edit(s, vision_metadata={'context_tokens': 4096})
        s.update.assert_not_awaited()


def test_legacy_create_cannot_make_orphan_or_claim_foreign_identity():
    for kwargs in ({'capability': 'vlm_caption'}, {'capability': 'chat', 'identity_id': IDENTITY}):
        with patch.object(service, 'register', new_callable=AsyncMock) as reg:
            with pytest.raises(DirectoryError, match='MODEL_CANONICAL_REGISTRATION_REQUIRED'):
                asyncio.run(service.register_legacy(None, None, 'operator', ModelDraft(**BASE, **kwargs)))
            reg.assert_not_awaited()


def test_legacy_create_routes_through_canonical_registration_and_preserves_response():
    payload = ModelDraft(**BASE, capability='chat', model_metadata={'input_modalities': ['text', 'image']})
    result = returned_row(payload)
    with patch.object(service, 'register', new_callable=AsyncMock, return_value={'id': IDENTITY}) as reg, \
         patch.object(directory, 'get_model', new_callable=AsyncMock, return_value=result), \
         patch.object(directory, 'public_model', return_value=result):
        out = asyncio.run(service.register_legacy(None, None, 'operator', payload))
    assert out == result
    assert reg.await_args.args[-1].model_type == 'chat'
    assert reg.await_args.args[-1].model_metadata.input_modalities == ['text', 'image']


def test_legacy_chat_registration_rejects_json_schema_even_if_declared():
    payload = ModelDraft(**BASE, capability='chat', model_metadata={'features': {'json_schema': 'unsupported'}})
    with pytest.raises(DirectoryError, match='MODEL_CANONICAL_REGISTRATION_REQUIRED'):
        asyncio.run(service.register_legacy(None, None, 'operator', payload))


def test_legacy_caption_add_delegates_only_to_existing_identity():
    payload = ModelDraft(**BASE, capability='vlm_caption', identity_id=IDENTITY)
    primary = {'id': IDENTITY, 'identity_id': IDENTITY, 'row_version': 20}
    caption = returned_row(payload)
    with patch.object(directory, 'find_model', new_callable=AsyncMock, side_effect=[primary, caption]), \
         patch.object(service, '_locked_canonical', new_callable=AsyncMock, return_value=({'enabled': True}, primary, None)), \
         patch.object(service, '_declare_vision', new_callable=AsyncMock) as add, \
         patch.object(directory, 'get_model', new_callable=AsyncMock, return_value=caption), \
         patch.object(directory, 'public_model', return_value=caption):
        out = asyncio.run(service.register_legacy(None, None, 'operator', payload))
    assert out['id'] == LEGACY_CAPTION
    add.assert_awaited_once()


def test_legacy_caption_add_never_adopts_different_identity():
    payload = ModelDraft(**BASE, capability='vlm_caption', identity_id=IDENTITY)
    with patch.object(directory, 'find_model', new_callable=AsyncMock, return_value={'identity_id': CAPTION}):
        with pytest.raises(DirectoryError, match='MODEL_CANONICAL_ADOPTION_REQUIRED'):
            asyncio.run(service.register_legacy(None, None, 'operator', payload))


def test_legacy_registration_route_cannot_bypass_canonical_service():
    app, db, conn = client_fixture()
    with patch.object(api, 'get_database_manager', return_value=db), \
         patch.object(directory, 'require_registry', new_callable=AsyncMock), \
         patch.object(directory, 'require_identities', new_callable=AsyncMock), \
         patch.object(directory, 'create_model', new_callable=AsyncMock) as create:
        response = TestClient(app).post('/api/v1/models', json={**BASE, 'capability': 'vlm_caption'})
    assert response.status_code == 422 and response.json()['detail'] == 'MODEL_CANONICAL_REGISTRATION_REQUIRED'
    create.assert_not_awaited()


def test_canonical_list_uses_actual_vision_pair_check_and_does_not_leak_metadata():
    with Store() as s:
        s.rows[CHAT]['model_metadata']['context_tokens'] = 4096
        s.rows[CHAT]['model_metadata']['private_key'] = 'DO-NOT-LEAK'
        s.rows[CAPTION]['model_metadata']['context_tokens'] = 8192
        def public(settings, row):
            return {**row, 'selectable': True, 'usable_for_existing': True,
                    'configured_enabled': True, 'vision_evidence_current': True,
                    'addable_features': ['reasoning', 'json_schema']}
        with patch.object(default_models, '_canonical_rows', new_callable=AsyncMock, return_value=list(s.rows.values())), \
             patch.object(directory, 'public_model', side_effect=public):
            view = asyncio.run(service.list_registry(s.conn, s.settings))
            assert view['preview_only'] is False
            model = view['models'][0]
            assert model['configuration'] == {'context_tokens': 4096}
            assert model['features']['vision']['configuration'] == {'context_tokens': 8192}
            assert model['features']['vision']['selectable'] is True
            assert model['addable_features'] == ['reasoning']
            assert 'DO-NOT-LEAK' not in str(view) and 'success_digest' not in str(view)
            s.rows[CAPTION]['model_metadata']['max_output_tokens'] = 48
            view = asyncio.run(service.list_registry(s.conn, s.settings))
            assert view['models'][0]['features']['vision']['selectable'] is False
            assert view['models'][0]['selectable'] is True


def test_canonical_list_is_admin_only_and_no_store():
    app, db, conn = client_fixture()
    db.engine.connect.return_value.__aenter__ = AsyncMock(return_value=conn)
    db.engine.connect.return_value.__aexit__ = AsyncMock(return_value=False)
    with patch.object(api, 'get_database_manager', return_value=db), \
         patch.object(directory, 'require_registry', new_callable=AsyncMock), \
         patch.object(service, 'list_registry', new_callable=AsyncMock, return_value={'models': [], 'preview_only': False}):
        response = TestClient(app, base_url='https://testserver').get('/api/v1/models/registry')
    assert response.status_code == 200 and response.headers['cache-control'] == 'no-store'
    app.dependency_overrides.pop(api.require_model_admin)
    from tests.release_identity_fixture import human_client, sign_in
    with human_client(app, role="ADMIN") as client, patch.object(api, 'get_database_manager') as manager:
        response = client.get('/api/v1/models/registry')
        assert response.status_code == 401 and response.headers['cache-control'] == 'no-store'
        sign_in(client)
        response = client.get('/api/v1/models/registry')
        assert response.status_code == 403 and response.headers['cache-control'] == 'no-store'
        assert response.json()['detail'] == 'SUPER_ADMIN_REQUIRED'
    manager.assert_not_called()
