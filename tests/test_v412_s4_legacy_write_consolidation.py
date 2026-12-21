"""Legacy management boundary; real services with mock persistence and transport."""
import asyncio
from copy import deepcopy
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from app.api import model_management as api
from app.schemas.model_dispatch import ModelPatch
from app.services import canonical_model_management as service, default_models as defaults, model_directory as directory
from app.services.model_availability import DirectoryError
from tests.test_v412_s4_canonical_lifecycle import Store, CHAT, CAPTION, DIGEST
from tests.test_v412_s4_canonical_defaults import Models, setter_mocks
from tests.test_v412_s2_canonical_registration import client_fixture
from tests.test_v412_s3_verification_compatibility import caption_row, connection, VISION, REQUEST, NOW, vision_fixture


def legacy_patch(s, mid=CHAT, version=20, **values):
    return asyncio.run(service.patch_legacy(s.conn, s.settings, mid, 'operator',
                                            ModelPatch(row_version=version, **values)))


@pytest.mark.parametrize('values', [
    {'model_metadata': {'input_modalities': ['text']}},
    {'model_metadata': {'features': {'reasoning': 'declared'}}},
    {'add_feature': 'json_schema'},
    {'display_name': 'new', 'model_metadata': {'context_tokens': 4096}},
    {'enabled': True, 'visible': False},
    {'visible': False, 'confirm_disable': True},
    {},
])
def test_legacy_patch_rejects_noncanonical_scope_without_writes(values):
    with Store() as s:
        before = deepcopy(s.rows)
        with pytest.raises(DirectoryError):
            legacy_patch(s, **values)
        assert s.rows == before
        s.update.assert_not_awaited()
        s.audit.assert_not_awaited()


def test_legacy_primary_config_and_name_keep_old_response_shape():
    with Store() as s:
        result = legacy_patch(s, model_metadata={'context_tokens': 4096})
        assert result['id'] == CHAT and result['capability'] == 'chat'
        assert s.rows[CHAT]['row_version'] == 21
        assert s.rows[CHAT]['model_metadata']['context_tokens'] == 4096
        assert s.rows[CAPTION]['row_version'] == 20
        result = legacy_patch(s, version=21, display_name='new name')
        assert result['display_name'] == 'new name'
        assert s.rows[CAPTION]['display_name'] == s.identity['display_name'] == 'new name'


@pytest.mark.parametrize('values', [{'enabled': True}, {'visible': False},
                                    {'model_metadata': {'context_tokens': 4096}}])
def test_old_caption_patch_requires_canonical_id(values):
    with Store() as s:
        with pytest.raises(DirectoryError, match='MODEL_CANONICAL_ID_REQUIRED'):
            legacy_patch(s, mid=CAPTION, **values)
        s.update.assert_not_awaited()


def test_legacy_patch_version_and_verification_guard():
    with Store() as s:
        with pytest.raises(DirectoryError, match='MODEL_ROW_VERSION_MISMATCH'):
            legacy_patch(s, version=19, display_name='new')
        s.rows[CAPTION]['attempt_id'] = REQUEST
        with pytest.raises(DirectoryError, match='MODEL_VERIFICATION_IN_PROGRESS'):
            legacy_patch(s, display_name='new')
        s.update.assert_not_awaited()


def test_legacy_lifecycle_does_not_restore_stale_vision():
    with Store() as s:
        s.set_disabled()
        s.rows[CAPTION]['verified_policy'] = 'stale'
        out = legacy_patch(s, enabled=True, visible=True)
        assert out['enabled'] and s.identity['enabled']
        assert not s.rows[CAPTION]['enabled']


def test_legacy_visibility_only_never_reactivates_disabled_model():
    with Store() as s:
        s.set_disabled()
        with pytest.raises(DirectoryError, match='MODEL_ENABLE_BEFORE_HIDE'):
            legacy_patch(s, visible=True)
        s.update.assert_not_awaited()


def test_legacy_disable_requires_confirmation_and_uses_identity_impact():
    with Store() as s:
        with pytest.raises(DirectoryError, match='MODEL_DISABLE_CONFIRMATION_REQUIRED'):
            legacy_patch(s, enabled=False)
        s.update.assert_not_awaited()
        legacy_patch(s, enabled=False, confirm_disable=True, expected_impact_digest=DIGEST)
        assert not s.rows[CHAT]['enabled'] and not s.rows[CAPTION]['enabled']
        assert not s.identity['enabled']


@pytest.mark.parametrize('change', [{'enabled': False}, {'verified_policy': 'stale'},
                                    {'model_metadata': {'vision_removed': True}}])
def test_legacy_global_caption_setter_cannot_bypass_pair_validation(change):
    with Models() as m:
        m.rows[1].update(change)
        conn, _, select, event = setter_mocks(m)
        with pytest.raises(DirectoryError):
            asyncio.run(defaults.set_vlm_caption_default(conn, object(), 'operator', model_id=CAPTION, row_version=7))
        select.assert_not_awaited()
        event.assert_not_awaited()
        conn.execute.assert_not_awaited()


def test_legacy_global_caption_clear_never_resolves_or_replaces_model():
    with Models() as m:
        conn, _, select, event = setter_mocks(m)
        asyncio.run(defaults.set_vlm_caption_default(conn, object(), 'operator', model_id=None, row_version=7))
        m.identity.assert_not_awaited()
        select.assert_not_awaited()
        assert event.await_args.kwargs['next_binding']['model_id'] is None


def test_legacy_provider_caption_default_uses_pair_guard_before_mutation():
    raw = {'id': CAPTION, 'capability': 'vlm_caption', 'provider_id': 'local', 'row_version': 20}
    conn = connection()
    with patch.object(directory, 'get_model', new_callable=AsyncMock, return_value=raw), \
         patch.object(defaults, 'resolve_canonical_caption_default', new_callable=AsyncMock,
                      side_effect=DirectoryError('MODEL_VISION_REMOVED')) as guard, \
         patch.object(directory, 'update_row', new_callable=AsyncMock) as update:
        with pytest.raises(DirectoryError, match='MODEL_VISION_REMOVED'):
            asyncio.run(directory.set_default(conn, object(), CAPTION, 'operator', value=True, row_version=20))
        guard.assert_awaited_once_with(conn, guard.await_args.args[1], CAPTION, legacy_caption_id=True)
        update.assert_not_awaited()


def test_legacy_base_probe_replay_precedes_orphan_rejection():
    details = {'status': 'verified', 'error': None}
    with patch.object(directory, 'get_model', new_callable=AsyncMock, return_value=caption_row()), \
         patch.object(directory, 'update_row', new_callable=AsyncMock) as update:
        out = asyncio.run(directory.start_verification(connection({'details': details}), object(), VISION,
                          'operator', REQUEST, legacy_target=(None, "vision")))
        assert out == (None, details, None)
        with pytest.raises(DirectoryError, match='MODEL_CANONICAL_ADOPTION_REQUIRED'):
            asyncio.run(directory.start_verification(connection(), object(), VISION, 'operator', REQUEST,
                                                    legacy_target=(None, "vision")))
        update.assert_not_awaited()


def test_legacy_base_probe_uses_canonical_target_and_preserves_attempt_contract():
    raw, model = vision_fixture()
    raw.update(db_now=NOW, attempt_deadline=None, row_version=20)
    conn = connection()
    with patch.object(directory, 'get_model', new_callable=AsyncMock, return_value=raw), \
         patch.object(directory, 'canonical_verification_target', new_callable=AsyncMock,
                      return_value=(VISION, None)) as target, \
         patch.object(directory, 'to_model', return_value=model), \
         patch.object(directory, 'update_row', new_callable=AsyncMock) as update, \
         patch.object(directory, 'record_event', new_callable=AsyncMock):
        result = asyncio.run(directory.start_verification(conn, object(), VISION, 'operator', REQUEST,
                                                          legacy_target=(CHAT, "vision")))
        assert result[0].purpose == 'vlm_caption' and result[2] == 21
        assert target.await_args.args[-2:] == (CHAT, 'vision')
        assert update.await_args.kwargs['verification_status'] == 'verifying'


def test_old_routes_use_guarded_service_and_explicit_clear():
    app, db, conn = client_fixture()
    with patch.object(api, 'get_database_manager', return_value=db), \
         patch.object(directory, 'require_registry', new_callable=AsyncMock), \
         patch.object(directory, 'require_identities', new_callable=AsyncMock), \
         patch.object(service, 'patch_legacy', new_callable=AsyncMock, return_value={'id': CHAT}) as edit, \
         patch.object(defaults, 'set_vlm_caption_default', new_callable=AsyncMock, return_value={}) as setter, \
         patch.object(directory, 'verify', new_callable=AsyncMock, return_value={'attempt': {}}) as verify:
        client = TestClient(app)
        response = client.patch(f'/api/v1/models/{CHAT}', json={'row_version': 20, 'display_name': 'new'})
        assert response.status_code == 200 and response.headers['cache-control'] == 'no-store'
        edit.assert_awaited_once()
        response = client.put('/api/v1/models/defaults/vlm-caption', json={'row_version': 7})
        assert response.status_code == 422
        setter.assert_not_awaited()
        response = client.put('/api/v1/models/defaults/vlm-caption', json={'row_version': 7, 'model_id': None})
        assert response.status_code == 200 and setter.await_args.kwargs['model_id'] is None
        response = client.post(f'/api/v1/models/{CAPTION}/verify', json={'request_id': str(REQUEST)})
        assert response.status_code == 200 and verify.await_args.kwargs['legacy_management'] is True


@pytest.mark.parametrize('kind,feature,expected', [('chat', None, (CHAT, 'chat')),
    ('chat', 'reasoning', (CHAT, 'reasoning')), ('vlm_caption', None, (CHAT, 'vision')),
    ('vlm_caption', 'reasoning', None)])
def test_legacy_verify_locks_identity_before_start_and_preserves_replay(kind, feature, expected):
    from unittest.mock import MagicMock
    from tests.test_v412_s3_canonical_verification import row
    mid = CHAT if kind == 'chat' else VISION
    initial = row(kind)
    conn = connection()
    db = MagicMock()
    for context in (db.engine.begin, db.engine.connect):
        context.return_value.__aenter__ = AsyncMock(return_value=conn)
        context.return_value.__aexit__ = AsyncMock(return_value=False)
    calls = []
    async def lock_identity(*args, **kw):
        assert kw == {'lock': True}
        calls.append('identity')
        return {'id': CHAT}
    async def lock_siblings(*args, **kw):
        assert kw == {'lock': True}
        calls.append('siblings')
        return [row(), row('vlm_caption')]
    async def start(*args, **kw):
        calls.append('start')
        assert kw.get('legacy_target') == expected
        return None, {'status': 'verified'}, None
    with patch.object(directory, 'require_registry', new_callable=AsyncMock), \
         patch.object(directory, 'require_identities', new_callable=AsyncMock), \
         patch.object(directory, 'get_model', new_callable=AsyncMock, return_value=initial), \
         patch.object(directory, 'identity_row', side_effect=lock_identity), \
         patch.object(directory, 'identity_capabilities', side_effect=lock_siblings), \
         patch.object(directory, 'start_verification', side_effect=start), \
         patch.object(directory, 'public_model', return_value={'id': mid}), \
         patch.object(directory, 'verify_capability', new_callable=AsyncMock) as upstream:
        out = asyncio.run(directory.verify(db, object(), mid, 'operator', REQUEST, feature,
                                           legacy_management=True))
        assert out['model']['id'] == mid and out['attempt']['status'] == 'verified'
        assert calls == (['identity', 'siblings', 'start'] if expected else ['start'])
        upstream.assert_not_awaited()


def test_legacy_provider_default_clear_does_not_require_current_vision():
    raw = {'id': CAPTION, 'capability': 'vlm_caption', 'provider_id': 'local',
           'row_version': 20, 'is_default': True}
    conn = connection()
    with patch.object(directory, 'get_model', new_callable=AsyncMock, return_value=raw), \
         patch.object(defaults, 'resolve_canonical_caption_default', new_callable=AsyncMock) as guard, \
         patch.object(directory, 'update_row', new_callable=AsyncMock) as update, \
         patch.object(directory, 'record_event', new_callable=AsyncMock), \
         patch.object(directory, 'public_model', return_value={}):
        asyncio.run(directory.set_default(conn, object(), CAPTION, 'operator', value=False, row_version=20))
        guard.assert_not_awaited()
        update.assert_awaited_once_with(conn, CAPTION, is_default=False)
