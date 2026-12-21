"""Independent Vision removal/restore. Real services, mocked SQL and upstream."""
import asyncio
from copy import deepcopy
from dataclasses import replace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.api import model_management as api
from app.schemas.model_dispatch import CanonicalModelEdit, CanonicalVisionRemoval, ModelPatch
from app.services import canonical_model_management as service, model_directory as directory, chat_gateway as gateway
from app.services.model_availability import DirectoryError, ModelDisableImpactChangedError, is_row_disabled_for_locked_use
from app.services.model_capability_projection import project_registry
from tests.test_v412_s4_canonical_lifecycle import Store
from tests.test_v412_s3_gateway_vision_admission import CHAT, CAPTION, fixture, admit
from tests.test_v412_s3_verification_compatibility import connection, caption_row, VISION, REQUEST


def run(coro):
    return asyncio.run(coro)


class VisionStore(Store):
    def __enter__(self):
        super().__enter__()
        self.profiles = [(UUID(int=9), 2, 'vlm_caption'), (UUID(int=10), 1, 'chat')]
        self.conn.execute.side_effect = self.execute_vision
        self.caption_impact = {'model_id': str(CAPTION), 'row_version': 20, 'impact_digest': 'a'*64,
                               'counts': {'active_processing_runs': 3}, 'global_default_slots': ['vlm_caption'],
                               'preserved_capabilities': ['existing_captions_and_markdown'],
                               'blocked_capabilities': ['new_caption', 'recaption'], 'warnings': []}
        self.compute = self.stack.enter_context(patch.object(directory, 'compute_disable_impact', new_callable=AsyncMock,
            side_effect=lambda conn, row: {**self.caption_impact, 'impact_digest': directory.fingerprint(
                {'version': row['row_version'], 'impact': self.caption_impact['impact_digest']})}))
        self.stack.enter_context(patch.object(directory, 'capability_adapter', return_value=(None, 'llama_cpp')))
        self.stack.enter_context(patch.object(directory, 'public_model', side_effect=lambda settings, row: {
            **row, 'vision_removed': bool(row['model_metadata'].get('vision_removed')),
            'vision_evidence_current': directory.current_vision_evidence(row, directory.to_model(settings, row)),
            'usable_for_existing': row['enabled'],
            'lifecycle_state': 'disabled' if not row['enabled'] else 'enabled' if row['visible'] else 'hidden'}))
        return self

    async def execute_vision(self, sql, params):
        if str(sql).lstrip().startswith('SELECT DISTINCT p.id'):
            assert params['chat_id'] == CHAT and params['caption_id'] == CAPTION
            result = MagicMock()
            result.all.return_value = self.profiles
            return result
        return await super().execute(sql, params)

    def preflight(self):
        return run(service.vision_removal_impact(self.conn, CHAT))

    def remove(self, digest=None, version=None):
        digest = digest if digest is not None else self.preflight()['impact_digest']
        version = self.rows[CHAT]['row_version'] if version is None else version
        return run(service.remove_vision(self.conn, self.settings, CHAT, 'operator', CanonicalVisionRemoval(
            row_version=version, confirm_remove=True, expected_impact_digest=digest)))

    def restore(self):
        return run(service.edit(self.conn, self.settings, CHAT, 'operator', CanonicalModelEdit(
            row_version=self.rows[CHAT]['row_version'], add_feature='vision')))


@pytest.mark.parametrize('data', [dict(confirm_remove=False, expected_impact_digest='a'*64),
                                 dict(confirm_remove=1, expected_impact_digest='a'*64),
                                 dict(confirm_remove=True, expected_impact_digest='bad'),
                                 dict(expected_impact_digest='a'*64),
                                 dict(confirm_remove=True, expected_impact_digest='a'*64, enabled=False)])
def test_removal_requires_explicit_confirmation_and_digest(data):
    with pytest.raises(ValidationError):
        CanonicalVisionRemoval(row_version=20, **data)


def test_preflight_scopes_caption_and_reports_potential_chat_profiles():
    with VisionStore() as s:
        impact = s.preflight()
        assert impact['model_id'] == str(CHAT) and impact['capability'] == 'vision'
        assert impact['global_default_slots'] == ['vlm_caption']
        assert impact['counts'] == {'active_processing_runs': 3, 'agent_node_profiles': 1,
                                    'potential_chat_vision_profiles': 1}
        assert 'chat' in impact['preserved_capabilities']
        assert s.compute.await_args.args[1]['id'] == CAPTION
        s.update.assert_not_awaited()


def test_remove_preserves_identity_chat_and_original_caption_evidence():
    with VisionStore() as s:
        before = deepcopy(s.rows)
        identity = deepcopy(s.identity)
        view = s.remove()
        assert view['features']['vision']['status'] == 'removed'
        assert not view['features']['vision']['source_usable_for_existing']
        assert view['legacy_caption_registry_id'] == CAPTION
        assert s.identity == identity
        assert s.rows[CHAT] == {**before[CHAT], 'row_version': 21}
        assert s.rows[CAPTION] == {**before[CAPTION], 'row_version': 21, 'enabled': False, 'is_default': False,
            'model_metadata': {**before[CAPTION]['model_metadata'], 'vision_removed': True, 'admin_disabled': True}}
        assert s.audit.await_count == 2
        assert not any('UPDATE' in str(c.args[0]) for c in s.conn.execute.await_args_list)
        assert directory.to_model(s.settings, s.rows[CAPTION]).task_snapshot() == s.models[CAPTION].task_snapshot()


@pytest.mark.parametrize('change', ['run', 'profile', 'caption_version', 'identity_version'])
def test_changed_impact_rejected_before_writes(change):
    with VisionStore() as s:
        digest = s.preflight()['impact_digest']
        if change == 'run':
            s.caption_impact['impact_digest'] = 'b'*64
        elif change == 'profile':
            s.profiles[0] = (UUID(int=9), 3, 'vlm_caption')
        elif change == 'caption_version':
            s.rows[CAPTION]['row_version'] += 1
        else:
            s.identity['row_version'] += 1
        with pytest.raises(ModelDisableImpactChangedError):
            s.remove(digest)
        s.update.assert_not_awaited()
        s.audit.assert_not_awaited()


def test_stale_version_and_inflight_attempt_rejected():
    with VisionStore() as s:
        with pytest.raises(DirectoryError, match='MODEL_ROW_VERSION_MISMATCH'):
            s.remove('a'*64, version=19)
        s.rows[CAPTION]['attempt_id'] = UUID(int=44)
        with pytest.raises(DirectoryError, match='MODEL_VERIFICATION_IN_PROGRESS'):
            s.remove('a'*64)
        s.update.assert_not_awaited()
        s.compute.assert_not_awaited()


def test_repeat_removal_does_not_change_versions_or_write_events():
    with VisionStore() as s:
        s.remove()
        before = deepcopy(s.rows)
        s.update.reset_mock()
        s.audit.reset_mock()
        s.remove()
        assert s.rows == before
        s.update.assert_not_awaited()
        s.audit.assert_not_awaited()


def test_restore_valid_evidence_reuses_original_id_without_default_or_probe():
    with VisionStore() as s:
        before = deepcopy(s.rows)
        s.remove()
        view = s.restore()
        assert view['features']['vision']['status'] == 'verified'
        assert s.rows[CAPTION]['enabled'] and not s.rows[CAPTION]['is_default']
        assert s.rows[CAPTION]['model_metadata'] == before[CAPTION]['model_metadata']
        assert s.rows[CHAT]['row_version'] == 22
        assert directory.to_model(s.settings, s.rows[CHAT]).task_snapshot() == s.models[CHAT].task_snapshot()


@pytest.mark.parametrize('change', ['stale', 'failed', 'disabled_primary', 'disabled_identity'])
def test_restore_does_not_activate_invalid_or_disabled_pair(change):
    with VisionStore() as s:
        s.remove()
        if change == 'stale':
            s.rows[CAPTION]['verified_policy'] = 'wrong'
        elif change == 'failed':
            s.rows[CAPTION]['verification_status'] = 'failed'
        elif change == 'disabled_primary':
            s.rows[CHAT]['enabled'] = False
        else:
            s.identity['enabled'] = False
        s.restore()
        assert not s.rows[CAPTION]['enabled']
        assert 'vision_removed' not in s.rows[CAPTION]['model_metadata']
        assert not s.rows[CAPTION]['is_default']


@pytest.mark.parametrize('strict', [False, True])
def test_identity_reenable_cannot_resurrect_removed_vision(strict):
    with VisionStore() as s:
        s.remove()
        s.set_disabled()
        if strict:
            s.transition('enabled', version=s.rows[CHAT]['row_version'])
        else:
            run(directory.patch_model(s.conn, s.settings, CHAT, 'operator',
                ModelPatch(row_version=s.rows[CHAT]['row_version'], enabled=True)))
        assert s.rows[CHAT]['enabled'] and not s.rows[CAPTION]['enabled']
        assert s.rows[CAPTION]['model_metadata']['vision_removed']
        assert s.rows[CAPTION]['model_metadata']['admin_disabled']


def test_direct_legacy_caption_enable_rejected():
    with VisionStore() as s:
        s.remove()
        with pytest.raises(DirectoryError, match='MODEL_VISION_REMOVED'):
            run(directory.patch_model(s.conn, s.settings, CAPTION, 'operator',
                ModelPatch(row_version=s.rows[CAPTION]['row_version'], enabled=True)))
        assert not s.rows[CAPTION]['enabled']


def test_removed_marker_blocks_runtime_even_if_enabled_bit_is_inconsistent():
    chat, caption, rows = fixture()
    rows[1]['model_metadata'] = {**rows[1]['model_metadata'], 'vision_removed': True}
    assert is_row_disabled_for_locked_use(rows[1])
    assert not gateway.supports_vision_input(replace(caption, metadata=rows[1]['model_metadata']))
    with pytest.raises(DirectoryError, match='MODEL_VISION_REMOVED'):
        run(admit(chat, caption, rows))
    # Text request remains valid.
    assert gateway.build_payload(chat, [gateway.Message(role='user', content='hi')], gateway.GenerationOptions())


def test_legacy_probe_replay_still_possible_but_new_probe_rejected():
    raw = caption_row()
    raw['model_metadata']['vision_removed'] = True
    details = {'status': 'verified', 'error': None}
    with patch.object(directory, 'get_model', new_callable=AsyncMock, return_value=raw), \
         patch.object(directory, 'to_model') as resolve, \
         patch.object(directory, 'update_row', new_callable=AsyncMock) as update:
        assert run(directory.start_verification(connection({'details': details}), object(), VISION, 'operator', REQUEST)) == (None, details, None)
        with pytest.raises(DirectoryError, match='MODEL_VISION_REMOVED'):
            run(directory.start_verification(connection(), object(), VISION, 'operator', REQUEST))
        resolve.assert_not_called()
        update.assert_not_awaited()


def test_api_auth_no_store_and_transaction_boundary():
    app = FastAPI()
    app.include_router(api.router, prefix='/api/v1')
    app.dependency_overrides[api.get_settings] = lambda: object()
    app.dependency_overrides[api.require_model_admin] = lambda: 'operator'
    db = MagicMock()
    conn = object()
    for manager in (db.engine.begin, db.engine.connect):
        manager.return_value.__aenter__ = AsyncMock(return_value=conn)
        manager.return_value.__aexit__ = AsyncMock(return_value=False)
    root = f'/api/v1/models/registry/{CHAT}/vision'
    with patch.object(api, 'get_database_manager', return_value=db), \
         patch.object(directory, 'require_registry', new_callable=AsyncMock), \
         patch.object(directory, 'require_identities', new_callable=AsyncMock), \
         patch.object(service, 'vision_removal_impact', new_callable=AsyncMock, return_value={'dry_run': True}) as impact, \
         patch.object(service, 'remove_vision', new_callable=AsyncMock, return_value={'id': str(CHAT)}) as remove:
        client = TestClient(app)
        response = client.get(root+'/disable-impact')
        assert response.status_code == 200 and response.headers['cache-control'] == 'no-store'
        response = client.post(root+'/remove', json={'row_version':20,'confirm_remove':True,'expected_impact_digest':'a'*64})
        assert response.status_code == 200 and response.headers['cache-control'] == 'no-store'
        assert impact.await_args.args == (conn, CHAT)
        assert remove.await_args.args[0] is conn
        app.dependency_overrides.pop(api.require_model_admin)
        from tests.release_identity_fixture import human_client, sign_in
        with human_client(app, role="ADMIN") as denied:
            sign_in(denied)
            response = denied.post(root+'/remove', json={'row_version':20,'confirm_remove':True,'expected_impact_digest':'a'*64})
            assert response.status_code == 403 and response.json()['detail'] == 'SUPER_ADMIN_REQUIRED'
        assert remove.await_count == 1


def test_removed_caption_not_selectable_but_existing_global_binding_is_retained():
    from tests.test_v412_s4_canonical_defaults import Models, legacy
    with Models() as m:
        m.rows[1]['model_metadata'] = {**m.rows[1]['model_metadata'], 'vision_removed': True, 'admin_disabled': True}
        m.rows[1]['enabled'] = False
        old = legacy()
        before = deepcopy(old)
        view = m.view(old)
        assert view['candidates']['vlm_caption'] == []
        assert view['candidates']['chat'][0]['model_id'] == CHAT
        assert view['vlm_caption']['canonical_model_id'] == CHAT
        assert view['vlm_caption']['model']['id'] == CAPTION
        assert view['vlm_caption']['canonical_selectable'] is False
        assert old == before


def test_actual_public_projection_exposes_removed_not_verified_even_with_legacy_success():
    chat, caption, rows = fixture()
    raw = []
    for row in rows:
        raw.append({**row, 'legacy_dimensions': [], 'origin': 'user', 'row_version': 21,
                    'is_default': False, 'verification_error': None})
    raw[1]['enabled'] = False
    raw[1]['model_metadata'] = {**raw[1]['model_metadata'], 'vision_removed': True, 'admin_disabled': True}
    before = deepcopy(raw)
    with patch.object(directory, 'to_model', side_effect=lambda settings, row, **kwargs:
                      replace(chat if row['id'] == CHAT else caption, metadata=row['model_metadata'])), \
         patch.object(directory, 'capability_adapter', return_value=(None, 'llama_cpp')):
        public = [directory.public_model(object(), row) for row in raw]
    view = project_registry(public)['models'][0]
    assert public[1]['vision_removed'] and not public[1]['usable_for_existing']
    assert view['features']['vision']['status'] == 'removed'
    assert not view['features']['vision']['source_usable_for_existing']
    assert view['base_verification']['status'] == 'verified'
    assert 'vision_removed' not in public[1]['model_metadata']
    assert raw == before


def test_vector_and_caption_id_cannot_remove_vision():
    with VisionStore() as s:
        with pytest.raises(DirectoryError, match='MODEL_CANONICAL_ID_REQUIRED'):
            run(service.vision_removal_impact(s.conn, CAPTION))
        s.rows.pop(CAPTION)
        s.rows[CHAT]['capability'] = 'embedding'
        with pytest.raises(DirectoryError, match='MODEL_FEATURE_NOT_DECLARED'):
            s.preflight()
        s.update.assert_not_awaited()
        s.compute.assert_not_awaited()
