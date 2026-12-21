"""S3.3: one text verification authority, with legacy image/attempt compatibility.
All database operations and upstream I/O are mocked.
"""
import asyncio
from copy import deepcopy
from datetime import timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api import model_management as api
from app.schemas.model_dispatch import ModelDraft, ModelPatch
from app.services import model_directory as directory, chat_gateway as gateway
from app.services.model_availability import DirectoryError
from tests.test_v412_s3_canonical_verification import CHAT, VISION, REQUEST, NOW, row, vision_fixture


TEXT_FEATURES = ('reasoning', 'tool_calling', 'json_object', 'streaming', 'json_schema')


def caption_row(**overrides):
    return row('vlm_caption', db_now=NOW, attempt_deadline=None,
               model_metadata={'features': {name: 'verified' for name in TEXT_FEATURES},
                               'feature_verification': {'reasoning': {'digest': 'old-evidence'}}},
               **overrides)


def connection(previous=None):
    conn = MagicMock()
    result = MagicMock()
    result.mappings.return_value.one_or_none.return_value = previous
    conn.execute = AsyncMock(return_value=result)
    return conn


@pytest.mark.parametrize('feature', TEXT_FEATURES)
def test_new_caption_text_probe_rejected_before_provider_or_write(feature):
    raw = caption_row()
    before = deepcopy(raw)
    conn = connection()
    with patch.object(directory, 'get_model', new_callable=AsyncMock, return_value=raw), \
         patch.object(directory, 'to_model') as resolve, \
         patch.object(directory, 'update_row', new_callable=AsyncMock) as update, \
         patch.object(directory, 'record_event', new_callable=AsyncMock) as audit:
        with pytest.raises(DirectoryError, match='MODEL_TEXT_FEATURE_REQUIRES_CHAT') as exc:
            asyncio.run(directory.start_verification(conn, object(), VISION, 'tester', REQUEST, feature))
        assert exc.value.status == 422
        resolve.assert_not_called()
        update.assert_not_awaited()
        audit.assert_not_awaited()
    assert raw == before
    assert conn.execute.await_count == 1


@pytest.mark.parametrize('status', ['verified', 'failed', 'verifying', 'uncertain'])
def test_historical_caption_request_can_replay_without_a_new_probe(status):
    details = {'status': status, 'feature': 'reasoning', 'error': None}
    conn = connection({'details': details})
    raw = caption_row()
    with patch.object(directory, 'get_model', new_callable=AsyncMock, return_value=raw), \
         patch.object(directory, 'to_model') as resolve, \
         patch.object(directory, 'update_row', new_callable=AsyncMock) as update:
        assert asyncio.run(directory.start_verification(conn, object(), VISION, 'tester', REQUEST, 'reasoning')) == (None, details, None)
        resolve.assert_not_called()
        update.assert_not_awaited()


def test_historical_request_id_cannot_be_reused_for_another_target():
    conn = connection({'details': {'status': 'verified', 'feature': 'reasoning'}})
    with patch.object(directory, 'get_model', new_callable=AsyncMock, return_value=caption_row()):
        with pytest.raises(DirectoryError, match='VERIFY_REQUEST_TARGET_MISMATCH'):
            asyncio.run(directory.start_verification(conn, object(), VISION, 'tester', REQUEST, None))


@pytest.mark.parametrize("model_id,other_id", [(CHAT, VISION), (VISION, CHAT)])
def test_shared_identity_request_id_conflicts_with_other_registry_source(model_id, other_id):
    conn = connection({"model_id": other_id, "details": {"status": "verified", "error": None}})
    raw = row(db_now=NOW) if model_id == CHAT else caption_row()
    with patch.object(directory, "get_model", new_callable=AsyncMock, return_value=raw), \
         patch.object(directory, "to_model") as resolve:
        with pytest.raises(DirectoryError, match="VERIFY_REQUEST_TARGET_MISMATCH") as error:
            asyncio.run(directory.start_verification(
                conn, object(), model_id, "tester", REQUEST, scope_to_identity=True,
            ))
    assert error.value.status == 409
    assert conn.execute.await_args.args[1]["identity_id"] == raw["identity_id"]
    resolve.assert_not_called()


def test_caption_base_image_probe_still_starts_original_attempt():
    raw, model = vision_fixture()
    raw.update(db_now=NOW, attempt_deadline=None, row_version=20)
    with patch.object(directory, 'get_model', new_callable=AsyncMock, return_value=raw), \
         patch.object(directory, 'to_model', return_value=model), \
         patch.object(directory, 'update_row', new_callable=AsyncMock) as update, \
         patch.object(directory, 'record_event', new_callable=AsyncMock) as audit:
        started, previous, version = asyncio.run(directory.start_verification(connection(), object(), VISION, 'tester', REQUEST))
    assert started.purpose == 'vlm_caption' and previous is None and version == 21
    assert update.await_args.kwargs['verification_status'] == 'verifying'
    assert audit.await_args.kwargs['details'] == {'status': 'verifying', 'error': None}


def test_chat_text_probe_still_starts_original_attempt():
    from dataclasses import replace
    _, model = vision_fixture()
    metadata = {'features': {'reasoning': 'declared'}}
    model = replace(model, purpose='chat', registry_id=CHAT, metadata=metadata)
    raw = row(db_now=NOW, attempt_deadline=None, model_metadata=metadata)
    with patch.object(directory, 'get_model', new_callable=AsyncMock, return_value=raw), \
         patch.object(directory, 'to_model', return_value=model), \
         patch.object(directory, 'update_row', new_callable=AsyncMock) as update, \
         patch.object(directory, 'record_event', new_callable=AsyncMock):
        started, result, version = asyncio.run(directory.start_verification(connection(), object(), CHAT, 'tester', REQUEST, 'reasoning'))
    assert started.purpose == 'chat' and result is None and version is None
    assert update.await_args.kwargs['model_metadata']['feature_attempt']['feature'] == 'reasoning'


@pytest.mark.parametrize('active', [False, True])
def test_caption_public_features_hide_duplicates_but_keep_active_attempt(active):
    raw = caption_row()
    if active:
        raw['model_metadata']['feature_attempt'] = {'feature': 'reasoning', 'deadline': (NOW + timedelta(seconds=20)).isoformat()}
    before = deepcopy(raw)
    with patch.object(directory, 'capability_adapter') as adapter:
        assert directory.public_features(object(), raw, None) == ([], {}, 'reasoning' if active else None, {})
        adapter.assert_not_called()
    assert raw == before


def test_public_caption_model_preserves_vision_evidence_without_text_flags():
    raw, model = vision_fixture()
    raw.update(db_now=NOW, attempt_deadline=None, row_version=20, legacy_dimensions=[],
               enabled=True, is_default=False, origin='user', verification_error=None)
    raw['model_metadata']['features'] = {'reasoning': 'verified'}
    raw['model_metadata']['feature_verification'] = {'reasoning': {'digest': 'old-evidence'}}
    before = deepcopy(raw)
    with patch.object(directory, 'to_model', return_value=model):
        public = directory.public_model(object(), raw)
    assert public['vision_evidence_current'] is True
    assert public['feature_verification'] == {} and public['addable_features'] == []
    assert 'features' not in public['model_metadata']
    assert public['verification']['status'] == 'verified'
    assert raw == before


@pytest.mark.parametrize('updates,add_feature', [({}, 'reasoning'), ({'features': {}}, None),
                                                  ({'features': {'streaming': 'declared'}}, None)])
def test_legacy_caption_feature_patch_rejected_without_deleting_history(updates, add_feature):
    raw = caption_row()
    metadata = deepcopy(raw['model_metadata'])
    payload = ModelPatch(row_version=20, **({'add_feature': add_feature} if add_feature else {}))
    with pytest.raises(DirectoryError, match='MODEL_TEXT_FEATURE_REQUIRES_CHAT'):
        asyncio.run(directory.patch_features(object(), object(), raw, payload, metadata, updates))
    assert metadata == raw['model_metadata']


def test_unrelated_caption_edit_keeps_legacy_evidence():
    raw = caption_row()
    metadata = deepcopy(raw['model_metadata'])
    metadata['context_tokens'] = 8192
    asyncio.run(directory.patch_features(object(), object(), raw, ModelPatch(row_version=20), metadata, {'context_tokens': 8192}))
    assert metadata['features'] == raw['model_metadata']['features']
    assert metadata['feature_verification'] == raw['model_metadata']['feature_verification']


def test_legacy_caption_registration_cannot_declare_text_features():
    draft = ModelDraft(provider_id='local', capability='vlm_caption', api_model_name='fixture',
                       display_name='fixture', model_metadata={'features': {'reasoning': 'declared'}})
    with patch.object(directory, 'capability_adapter', return_value=(None, 'llama_cpp')):
        with pytest.raises(DirectoryError, match='MODEL_TEXT_FEATURE_REQUIRES_CHAT'):
            asyncio.run(directory.create_model(object(), object(), 'tester', draft))


def test_old_authenticated_verify_route_rejects_new_caption_text_probe():
    app = FastAPI()
    app.include_router(api.router, prefix='/api/v1')
    app.dependency_overrides[api.get_settings] = lambda: object()
    app.dependency_overrides[api.require_model_admin] = lambda: 'tester'
    db = MagicMock()
    db.engine.begin.return_value.__aenter__ = AsyncMock(return_value=connection())
    db.engine.begin.return_value.__aexit__ = AsyncMock(return_value=None)
    with patch.object(api, 'get_database_manager', return_value=db), \
         patch.object(directory, 'require_registry', new_callable=AsyncMock), \
         patch.object(directory, 'get_model', new_callable=AsyncMock, return_value=caption_row()), \
         patch.object(gateway, 'verify_feature', new_callable=AsyncMock) as upstream:
        response = TestClient(app).post(f'/api/v1/models/{VISION}/verify', json={'request_id': str(REQUEST), 'feature': 'reasoning'})
    assert response.status_code == 422 and response.json()['detail'] == 'MODEL_TEXT_FEATURE_REQUIRES_CHAT'
    assert response.headers['cache-control'] == 'no-store'
    upstream.assert_not_awaited()


def test_inflight_legacy_probe_finishes_under_original_contract_only():
    from dataclasses import replace
    _, model = vision_fixture()
    metadata = {'features': {'reasoning': 'declared'}}
    model = replace(model, metadata=metadata)
    metadata['feature_attempt'] = dict(request_id=str(REQUEST), feature='reasoning',
        deadline=(NOW + timedelta(seconds=60)).isoformat(), digest=gateway.feature_verification_digest(model, 'reasoning'))
    raw = caption_row()
    raw['model_metadata'] = metadata
    before = deepcopy(raw)
    with patch.object(directory, 'to_model', return_value=model), \
         patch.object(directory, 'update_row', new_callable=AsyncMock) as update, \
         patch.object(directory, 'record_event', new_callable=AsyncMock) as audit:
        result = asyncio.run(directory.finish_feature_verification(object(), object(), raw, 'tester', REQUEST,
            'reasoning', None, telemetry={'request_count': 1, 'probe_version': 'reasoning_v2_arithmetic'}))
    assert result == {'status': 'verified', 'feature': 'reasoning', 'error': None}
    persisted = update.await_args.kwargs['model_metadata']
    assert persisted['features']['reasoning'] == 'verified' and 'feature_attempt' not in persisted
    assert persisted['feature_verification']['reasoning']['digest'] == before['model_metadata']['feature_attempt']['digest']
    assert audit.await_args.args[1] == VISION
    assert raw == before
    assert directory.public_features(object(), {**raw, 'model_metadata': persisted}, model) == ([], {}, None, {})
