"""Identity lifecycle transitions; real service logic, mocked SQL and transport."""
import asyncio
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.api import model_management as api
from app.schemas.model_dispatch import CanonicalModelLifecycle
from app.services import canonical_model_management as service, model_directory as directory
from app.services.model_availability import DirectoryError, ModelDisableImpactChangedError
from tests.test_v412_s3_gateway_vision_admission import CHAT, CAPTION, fixture

DIGEST = 'a' * 64


def payload(state, version=20, **kw):
    if state == 'disabled':
        kw = {'confirm_disable': True, 'expected_impact_digest': DIGEST, **kw}
    return CanonicalModelLifecycle(row_version=version, state=state, **kw)


class Store:
    """Exercise the actual legacy patch service; simulate only database I/O."""
    def __init__(self):
        chat, caption, rows = fixture()
        self.models = {CHAT: chat, CAPTION: caption}
        self.rows = {r['id']: {**deepcopy(r), 'row_version': 20, 'is_default': True,
                              'verification': {'status': 'verified'}} for r in rows}
        self.identity = {'id': CHAT, 'enabled': True, 'visible': True,
                         'provider_id': chat.provider, 'api_model_name': chat.model,
                         'display_name': 'Qwen', 'row_version': 4}
        self.conn = MagicMock()
        self.conn.execute = AsyncMock(side_effect=self.execute)
        self.stack = ExitStack()
        self.settings = object()

    async def execute(self, sql, params):
        assert str(sql).startswith('UPDATE model_identities SET ')
        assert params['id'] == CHAT
        self.identity.update({k: v for k, v in params.items() if k != 'id'})
        self.identity['row_version'] += 1

    async def update_row(self, conn, mid, **kw):
        self.rows[mid].update(deepcopy(kw))
        self.rows[mid]['row_version'] += 1

    def __enter__(self):
        def mock(name, **kw):
            return self.stack.enter_context(patch.object(directory, name, new_callable=AsyncMock, **kw))
        self.get = mock('get_model', side_effect=lambda conn, mid, **kw: deepcopy(self.rows[mid]))
        self.ident = mock('identity_row', side_effect=lambda *a, **kw: deepcopy(self.identity))
        self.siblings = mock('identity_capabilities', side_effect=lambda *a, **kw: deepcopy(list(self.rows.values())))
        self.find = mock('find_model', side_effect=lambda *a, **kw: deepcopy(self.rows.get(CAPTION)))
        self.update = mock('update_row', side_effect=self.update_row)
        self.audit = mock('record_event')
        self.impact = mock('disable_impact', return_value={'impact_digest': DIGEST, 'counts': {'active_processing_runs': 1}})
        self.stack.enter_context(patch.object(directory, 'to_model', side_effect=lambda settings, row, **kw:
            replace(self.models[row['id']], metadata=row['model_metadata'])))
        self.stack.enter_context(patch.object(directory, 'public_model', side_effect=lambda settings, row: {
            **row, 'lifecycle_state': 'disabled' if not row['enabled'] else 'enabled' if row['visible'] else 'hidden'}))
        return self

    def __exit__(self, *args):
        self.stack.close()

    def transition(self, state, mid=CHAT, **kwargs):
        return asyncio.run(service.set_lifecycle(self.conn, self.settings, mid, 'operator',
                                                 payload(state, **kwargs)))

    def set_disabled(self):
        self.identity['enabled'] = False
        for row in self.rows.values():
            row.update(enabled=False, is_default=False)
            row['model_metadata']['admin_disabled'] = True


@pytest.mark.parametrize('data', [
    {'state': 'disabled'}, {'state': 'disabled', 'confirm_disable': False, 'expected_impact_digest': DIGEST},
    {'state': 'disabled', 'confirm_disable': True, 'expected_impact_digest': 'bad'},
    {'state': 'enabled', 'confirm_disable': True}, {'state': 'hidden', 'expected_impact_digest': None},
    {'state': 'removed'}, {'state': 'enabled', 'enabled': True},
])
def test_strict_lifecycle_contract(data):
    with pytest.raises(ValidationError):
        CanonicalModelLifecycle(row_version=20, **data)


def test_disable_covers_whole_identity_and_keeps_evidence_and_binding_ids():
    with Store() as s:
        before = deepcopy(s.rows)
        view = s.transition('disabled')
        assert view['id'] == CHAT and view['legacy_caption_registry_id'] == CAPTION
        assert not s.identity['enabled']
        for mid, r in s.rows.items():
            assert not r['enabled'] and not r['is_default']
            assert r['model_metadata'] == {**before[mid]['model_metadata'], 'admin_disabled': True}
            assert r['verified_policy'] == before[mid]['verified_policy']
            assert r['id'] == before[mid]['id']
        assert s.impact.await_count == 1 and s.audit.await_count == 2
        assert s.ident.await_args_list[0].kwargs == {'lock': True}
        assert s.siblings.await_args_list[0].kwargs == {'lock': True}
        # Only the identity row SQL is issued directly; no bindings/snapshots edited.
        assert s.conn.execute.await_count == 1


def test_changed_impact_returns_structured_conflict_before_mutation():
    with Store() as s:
        s.impact.return_value = {'impact_digest': 'b'*64, 'counts': {'active_processing_runs': 2}}
        before = deepcopy(s.rows)
        with pytest.raises(ModelDisableImpactChangedError) as exc:
            s.transition('disabled')
        assert exc.value.status == 409
        assert exc.value.to_detail()['impact']['counts']['active_processing_runs'] == 2
        assert s.rows == before
        s.update.assert_not_awaited()
        s.conn.execute.assert_not_awaited()
        s.audit.assert_not_awaited()


def test_hide_and_unhide_do_not_activate_pending_caption_or_restore_defaults():
    with Store() as s:
        s.rows[CAPTION].update(enabled=False, verification_status='pending', is_default=False)
        original = deepcopy(s.rows[CAPTION]['model_metadata'])
        view = s.transition('hidden')
        assert view['lifecycle_state'] == 'hidden' and s.identity['enabled']
        assert not s.rows[CAPTION]['visible'] and not s.rows[CAPTION]['enabled']
        assert s.rows[CHAT]['enabled'] and not s.rows[CHAT]['is_default']
        view = s.transition('enabled', version=s.rows[CHAT]['row_version'])
        assert view['lifecycle_state'] == 'enabled' and s.rows[CAPTION]['visible']
        assert not s.rows[CAPTION]['enabled'] and not s.rows[CHAT]['is_default']
        assert s.rows[CAPTION]['model_metadata'] == original
        s.impact.assert_not_awaited()


def test_hidden_requires_configured_enabled():
    with Store() as s:
        s.set_disabled()
        with pytest.raises(DirectoryError, match='MODEL_ENABLE_BEFORE_HIDE'):
            s.transition('hidden')
        s.update.assert_not_awaited()
        s.conn.execute.assert_not_awaited()


def test_reenable_restores_verified_pair_but_not_defaults():
    with Store() as s:
        s.set_disabled()
        s.identity['visible'] = False
        for r in s.rows.values():
            r['visible'] = False
        before = deepcopy(s.rows)
        s.transition('enabled')
        assert s.identity['enabled'] and s.identity['visible']
        for mid, row in s.rows.items():
            assert row['enabled'] and row['visible'] and not row['is_default']
            assert row['model_metadata'] == {k: v for k, v in before[mid]['model_metadata'].items() if k != 'admin_disabled'}
        s.impact.assert_not_awaited()


@pytest.mark.parametrize('change', ['failed', 'uncertain', 'weak_evidence', 'stale_policy', 'transport'])
def test_reenable_chat_without_resurrecting_invalid_vision(change):
    with Store() as s:
        s.set_disabled()
        if change in {'failed', 'uncertain'}:
            s.rows[CAPTION]['verification_status'] = change
        elif change == 'weak_evidence':
            s.rows[CAPTION]['model_metadata'].pop('capability_verification')
        elif change == 'stale_policy':
            s.rows[CAPTION]['verified_policy'] = 'old'
        else:
            s.models[CAPTION] = replace(s.models[CAPTION], endpoint='http://other.invalid/v1')
        s.transition('enabled')
        assert s.identity['enabled'] and s.rows[CHAT]['enabled']
        assert not s.rows[CAPTION]['enabled']
        assert not s.rows[CAPTION]['is_default']


@pytest.mark.parametrize('change,code', [
    ({'verification_status': 'failed'}, 'MODEL_VERIFICATION_REQUIRED'),
    ({'verified_policy': 'bad'}, 'MODEL_VERIFICATION_REQUIRED'),
    ({'attempt_id': UUID(int=99)}, 'MODEL_VERIFICATION_IN_PROGRESS'),
])
def test_invalid_primary_cannot_be_reenabled(change, code):
    with Store() as s:
        s.set_disabled()
        s.rows[CHAT].update(change)
        with pytest.raises(DirectoryError, match=code):
            s.transition('enabled')
        s.update.assert_not_awaited()
        s.conn.execute.assert_not_awaited()


def test_canonical_lifecycle_refuses_caption_id_and_stale_version():
    with Store() as s:
        with pytest.raises(DirectoryError, match='MODEL_CANONICAL_ID_REQUIRED'):
            s.transition('disabled', mid=CAPTION)
        with pytest.raises(DirectoryError, match='MODEL_ROW_VERSION_MISMATCH'):
            s.transition('disabled', version=19)
        s.update.assert_not_awaited()
        s.impact.assert_not_awaited()


def test_caption_attempt_blocks_identity_mutation():
    with Store() as s:
        s.rows[CAPTION]['attempt_id'] = UUID(int=99)
        with pytest.raises(DirectoryError, match='MODEL_VERIFICATION_IN_PROGRESS'):
            s.transition('disabled')
        s.update.assert_not_awaited()
        s.impact.assert_not_awaited()


def test_noop_visibility_does_not_mutate_or_increment_row_version():
    with Store() as s:
        s.transition('enabled')
        s.update.assert_not_awaited()
        s.conn.execute.assert_not_awaited()
        assert s.rows[CHAT]['row_version'] == 20


def test_identity_impact_includes_caption_default_slot_and_preserved_capabilities():
    _, _, rows = fixture()
    conn = MagicMock()
    result = MagicMock()
    result.all.return_value = [(UUID(int=55), 1)]
    conn.execute = AsyncMock(return_value=result)
    def impact(r):
        chat = r['id'] == CHAT
        return {'model_id': str(r['id']), 'impact_digest': str(r['id']),
                'counts': {'active_processing_runs': 0 if chat else 3},
                'global_default_slots': ['chat' if chat else 'vlm_caption'],
                'blocked_capabilities': ['chat' if chat else 'new_caption'],
                'preserved_capabilities': [] if chat else ['existing_captions_and_markdown'],
                'warnings': ['chat' if chat else 'caption']}
    with patch.object(directory, 'get_model', new_callable=AsyncMock, return_value=rows[0]), \
         patch.object(directory, 'identity_row', new_callable=AsyncMock, return_value={'enabled': True, 'row_version': 3}), \
         patch.object(directory, 'identity_capabilities', new_callable=AsyncMock, return_value=rows), \
         patch.object(directory, 'compute_disable_impact', new_callable=AsyncMock, side_effect=lambda c,r:impact(r)):
        result = asyncio.run(directory.disable_impact(conn, CHAT))
    assert result['global_default_slots'] == ['chat', 'vlm_caption']
    assert result['preserved_capabilities'] == ['existing_captions_and_markdown']
    assert result['counts'] == {'active_processing_runs': 3, 'agent_node_profiles': 1}
    assert result['blocked_capabilities'] == ['chat', 'new_caption']
    assert result['warnings'] == ['chat', 'caption']


def test_preflight_rejects_noncanonical_id():
    with Store() as s:
        with pytest.raises(DirectoryError, match='MODEL_CANONICAL_ID_REQUIRED'):
            asyncio.run(service.lifecycle_impact(s.conn, CAPTION))
        s.impact.assert_not_awaited()
        assert asyncio.run(service.lifecycle_impact(s.conn, CHAT))['impact_digest'] == DIGEST


def test_routes_require_admin_no_store_and_transaction_boundary():
    app = FastAPI()
    app.include_router(api.router, prefix='/api/v1')
    app.dependency_overrides[api.get_settings] = lambda: object()
    app.dependency_overrides[api.require_model_admin] = lambda: 'operator'
    db = MagicMock()
    conn = object()
    for manager in (db.engine.begin, db.engine.connect):
        manager.return_value.__aenter__ = AsyncMock(return_value=conn)
        manager.return_value.__aexit__ = AsyncMock(return_value=False)
    root = f'/api/v1/models/registry/{CHAT}'
    with patch.object(api, 'get_database_manager', return_value=db), \
         patch.object(directory, 'require_registry', new_callable=AsyncMock), \
         patch.object(directory, 'require_identities', new_callable=AsyncMock), \
         patch.object(service, 'lifecycle_impact', new_callable=AsyncMock, return_value={'impact_digest': DIGEST}) as read, \
         patch.object(service, 'set_lifecycle', new_callable=AsyncMock, return_value={'id': CHAT}) as write:
        client = TestClient(app)
        response = client.get(root+'/disable-impact')
        assert response.status_code == 200 and response.headers['cache-control'] == 'no-store'
        assert read.await_args.args == (conn, CHAT) and db.engine.begin.call_count == 0
        response = client.put(root+'/lifecycle', json=payload('disabled').model_dump(exclude_unset=True))
        assert response.status_code == 200 and response.headers['cache-control'] == 'no-store'
        assert write.await_args.args[0] is conn and db.engine.begin.call_count == 1
        write.side_effect = ModelDisableImpactChangedError({'impact_digest': 'b'*64})
        response = client.put(root+'/lifecycle', json=payload('disabled').model_dump(exclude_unset=True))
        assert response.status_code == 409 and response.json()['detail']['code'] == 'MODEL_DISABLE_IMPACT_CHANGED'
        assert db.engine.begin.return_value.__aexit__.await_args.args[0] is ModelDisableImpactChangedError
    app.dependency_overrides.pop(api.require_model_admin)
    from tests.release_identity_fixture import human_client, sign_in
    with human_client(app, role="ADMIN") as client, patch.object(api, 'get_database_manager') as forbidden:
        sign_in(client)
        assert client.get(root+'/disable-impact').status_code == 403
        assert client.put(root+'/lifecycle', json=payload('disabled').model_dump(exclude_unset=True)).status_code == 403
        forbidden.assert_not_called()


@pytest.mark.parametrize('kind', ['embedding', 'reranker'])
def test_vector_lifecycle_reuses_identity_contract_without_creating_caption(kind):
    from app.services.model_availability import model_policy_digest
    with Store() as s:
        del s.rows[CAPTION]
        s.models[CHAT] = replace(s.models[CHAT], purpose=kind)
        s.rows[CHAT].update(capability=kind, verified_policy=model_policy_digest(s.models[CHAT]))
        view = s.transition('disabled')
        assert view['model_type'] == kind and view['features'] == {}
        assert not s.rows[CHAT]['enabled'] and not s.identity['enabled']
        assert s.rows[CHAT]['model_metadata']['admin_disabled'] is True
        assert set(s.rows) == {CHAT}
        s.find.assert_not_awaited()
        view = s.transition('enabled', version=s.rows[CHAT]['row_version'])
        assert view['lifecycle_state'] == 'enabled' and s.rows[CHAT]['enabled']
        assert not s.rows[CHAT]['is_default']


def test_explicit_text_only_chat_does_not_reenable_caption():
    with Store() as s:
        s.set_disabled()
        s.rows[CHAT]['model_metadata']['input_modalities'] = ['text']
        s.transition('enabled')
        assert s.rows[CHAT]['enabled'] and not s.rows[CAPTION]['enabled']
