"""Canonical business selection, with mocked DB and provider transport (no network)."""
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
from app.schemas.model_dispatch import CanonicalCaptionDefaultUpdate
from app.services import default_models as defaults, model_directory as directory, model_availability as availability
from app.services.model_availability import DirectoryError, model_policy_digest
from tests.test_v412_s3_gateway_vision_admission import CHAT, CAPTION, fixture


def legacy(caption_id=CAPTION):
    return {'row_version': 7, 'chat': {'model': {'id': CHAT}, 'status': 'available'},
            'vlm_caption': {'model': {'id': caption_id} if caption_id else None, 'status': 'available'},
            'knowledge_base': {'embedding': None, 'reranker': None}}


class Models:
    def __init__(self):
        chat, caption, self.rows = fixture()
        self.models = {CHAT: chat, CAPTION: caption}
        self.stack = ExitStack()

    def __enter__(self):
        def build(settings, provider, purpose, name, *, registry_id, metadata, dimension=None, **kwargs):
            return replace(self.models[registry_id], metadata=metadata, dimension=dimension)
        self.stack.enter_context(patch.object(availability, 'provider_model', side_effect=build))
        self.stack.enter_context(patch.object(directory, 'provider_model', side_effect=build))
        return self

    def __exit__(self, *args):
        self.stack.close()

    def view(self, bound=None):
        return defaults.canonical_defaults_view(object(), bound or legacy(), self.rows)

    def add_vector(self, kind, provider):
        idx = UUID(int=len(self.rows)+1)
        model = replace(self.models[CHAT], purpose=kind, provider=provider, model=f'{kind}-{provider}', registry_id=idx,
                        adapter='openai_embedding' if kind == 'embedding' else 'siliconflow_rerank')
        self.models[idx] = model
        self.rows.append({**self.rows[0], 'id': idx, 'identity_id': idx, 'provider_id': provider,
                          'capability': kind, 'api_model_name': model.model, 'model_metadata': {},
                          'verified_policy': model_policy_digest(model)})
        return idx

    def mock_locked_rows(self):
        self.get = self.stack.enter_context(patch.object(defaults, 'get_model', new_callable=AsyncMock,
            side_effect=lambda conn, model_id, **kwargs: next(r for r in self.rows if r['id'] == model_id)))
        self.identity = self.stack.enter_context(patch.object(directory, 'identity_row', new_callable=AsyncMock,
            return_value={'id': CHAT, 'enabled': True, 'visible': True, 'display_name': 'Qwen'}))
        self.siblings = self.stack.enter_context(patch.object(directory, 'identity_capabilities', new_callable=AsyncMock,
            side_effect=lambda *args, **kwargs: [r for r in self.rows if r['identity_id'] == CHAT]))


def test_candidate_and_bound_caption_use_chat_id_without_mutation():
    with Models() as m:
        before = deepcopy(m.rows)
        old = legacy()
        view = m.view(old)
        assert m.rows == before and old == legacy()
        assert view['vlm_caption']['canonical_model_id'] == CHAT
        assert view['vlm_caption']['model']['id'] == CAPTION
        assert view['vlm_caption']['canonical_selectable'] is True
        assert view['candidates']['vlm_caption'] == view['candidates']['chat']
        assert view['candidates']['chat'][0]['model_type'] == 'chat'
        assert set(view['candidates']['chat'][0]) == {'model_id', 'identity_id', 'model_type', 'provider_id', 'api_model_name', 'display_name'}
        assert str(CAPTION) not in str(view['candidates'])
        assert 'fixture-key' not in str(view)


def test_vector_candidates_keep_canonical_ids_and_retrieval_provider_constraint():
    with Models() as m:
        embed = m.add_vector('embedding', 'local')
        rank = m.add_vector('reranker', 'cloud')
        m.add_vector('embedding', 'deepseek')
        view = m.view()
        assert [x['model_id'] for x in view['candidates']['embedding']] == [embed]
        assert [x['model_id'] for x in view['candidates']['reranker']] == [rank]
        assert view['knowledge_base']['embedding'] is None
        # This endpoint enumerates individual candidates; the existing atomic
        # pair setter still enforces the same-provider constraint.


@pytest.mark.parametrize('change', [{'enabled': False}, {'visible': False}, {'global_enabled': False},
    {'verification_status': 'failed'}, {'verification_status': 'verifying'}, {'attempt_id': UUID(int=99)},
    {'semantic_conflict': True}, {'verified_policy': 'wrong'}, {'model_metadata': {'input_modalities': ['text']}}])
def test_caption_not_selectable_but_binding_not_cleared(change):
    with Models() as m:
        m.rows[1].update(change)
        view = m.view()
        assert view['candidates']['vlm_caption'] == []
        assert view['vlm_caption']['model']['id'] == CAPTION
        assert view['vlm_caption']['canonical_model_id'] == CHAT
        assert view['vlm_caption']['canonical_selection_code'] == 'MODEL_NOT_SELECTABLE'
        assert view['candidates']['chat'][0]['model_id'] == CHAT


@pytest.mark.parametrize('change', [{'enabled': False}, {'visible': False}, {'identity_visible': False},
    {'verification_status': 'pending'}, {'model_metadata': {'input_modalities': ['text']}}])
def test_primary_must_be_eligible_and_image_compatible(change):
    with Models() as m:
        m.rows[0].update(change)
        view = m.view()
        assert view['candidates']['vlm_caption'] == []
        assert view['vlm_caption']['canonical_selectable'] is False


def test_legacy_orphan_never_adopted_by_name():
    with Models() as m:
        m.rows[1]['identity_id'] = CAPTION
        view = m.view()
        assert view['candidates']['vlm_caption'] == []
        assert view['vlm_caption']['canonical_model_id'] is None
        assert view['vlm_caption']['canonical_selection_code'] == 'MODEL_CANONICAL_ADOPTION_REQUIRED'
        assert view['vlm_caption']['model']['id'] == CAPTION


def test_unconfigured_slot_stays_unconfigured_even_with_candidates():
    with Models() as m:
        view = m.view(legacy(None))
        assert view['candidates']['vlm_caption'][0]['model_id'] == CHAT
        assert view['vlm_caption']['model'] is None
        assert view['vlm_caption']['canonical_model_id'] is None
        assert view['vlm_caption']['canonical_selection_code'] is None


def test_transport_mismatch_removes_vision_candidate():
    with Models() as m:
        m.models[CAPTION] = replace(m.models[CAPTION], endpoint='http://other.invalid/v1')
        assert m.view()['candidates']['vlm_caption'] == []


def test_resolver_locks_identity_then_siblings_and_returns_actual_caption_uuid():
    with Models() as m:
        m.mock_locked_rows()
        conn = object()
        out = asyncio.run(defaults.resolve_canonical_caption_default(conn, object(), CHAT))
        assert out == CAPTION
        m.identity.assert_awaited_once_with(conn, CHAT, lock=True)
        m.siblings.assert_awaited_once_with(conn, CHAT, lock=True)
        m.get.assert_awaited_once_with(conn, CHAT)


def test_legacy_caption_id_not_accepted_by_new_resolver():
    with Models() as m:
        m.mock_locked_rows()
        with pytest.raises(DirectoryError, match='MODEL_CANONICAL_ID_REQUIRED'):
            asyncio.run(defaults.resolve_canonical_caption_default(object(), object(), CAPTION))
        m.identity.assert_not_awaited()


@pytest.mark.parametrize('change', [{'enabled': False}, {'visible': False}, {'verification_status': 'failed'},
    {'model_metadata': {'input_modalities': ['text']}}, {'identity_id': CAPTION}])
def test_resolver_rejects_ineligible_caption(change):
    with Models() as m:
        m.rows[1].update(change)
        m.mock_locked_rows()
        with pytest.raises(DirectoryError):
            asyncio.run(defaults.resolve_canonical_caption_default(object(), object(), CHAT))


def setter_mocks(m, *, version=7):
    m.mock_locked_rows()
    stack = m.stack
    conn = MagicMock()
    conn.execute = AsyncMock()
    load = stack.enter_context(patch.object(defaults, '_load_row', new_callable=AsyncMock,
        return_value={'row_version': version, 'vlm_caption_model_id': CAPTION,
                      'vlm_caption_provider_id': 'local', 'vlm_caption_explicit': True}))
    select = stack.enter_context(patch.object(defaults, 'select_business', new_callable=AsyncMock,
        return_value=m.models[CAPTION]))
    event = stack.enter_context(patch.object(defaults, '_record_default_event', new_callable=AsyncMock))
    stack.enter_context(patch.object(defaults, 'read_global_defaults', new_callable=AsyncMock, return_value=legacy()))
    stack.enter_context(patch.object(defaults, '_canonical_rows', new_callable=AsyncMock, return_value=m.rows))
    return conn, load, select, event


def test_new_setter_writes_internal_id_and_preserves_original_audit_contract():
    with Models() as m:
        conn, load, select, event = setter_mocks(m)
        out = asyncio.run(defaults.set_canonical_caption_default(conn, object(), 'tester', model_id=CHAT, row_version=7))
        load.assert_awaited_once_with(conn, lock=True)
        assert select.await_args.kwargs['model_id'] == CAPTION
        assert select.await_args.args[2] == 'vlm_caption'
        stmt, params = conn.execute.await_args.args
        assert 'vlm_caption_model_id' in str(stmt) and 'chat_model_id' not in str(stmt)
        assert params['model_id'] == CAPTION and params['next_version'] == 8
        assert event.await_args.kwargs['next_binding'] == {'model_id': str(CAPTION), 'provider_id': 'local', 'explicit': True}
        assert out['vlm_caption']['canonical_model_id'] == CHAT


def test_stale_global_version_rejected_before_locking_model_or_writes():
    with Models() as m:
        conn, _, select, event = setter_mocks(m, version=8)
        with pytest.raises(DirectoryError, match='DEFAULT_MODELS_ROW_VERSION_MISMATCH') as e:
            asyncio.run(defaults.set_canonical_caption_default(conn, object(), 'tester', model_id=CHAT, row_version=7))
        assert e.value.status == 412
        m.get.assert_not_awaited()
        select.assert_not_awaited()
        conn.execute.assert_not_awaited()
        event.assert_not_awaited()


def test_invalid_vision_rejected_before_legacy_selection_and_writes():
    with Models() as m:
        m.rows[1]['verification_status'] = 'failed'
        conn, _, select, event = setter_mocks(m)
        with pytest.raises(DirectoryError):
            asyncio.run(defaults.set_canonical_caption_default(conn, object(), 'tester', model_id=CHAT, row_version=7))
        select.assert_not_awaited()
        conn.execute.assert_not_awaited()
        event.assert_not_awaited()


def test_explicit_clear_never_resolves_model_or_chooses_fallback():
    with Models() as m:
        conn, _, select, event = setter_mocks(m)
        asyncio.run(defaults.set_canonical_caption_default(conn, object(), 'tester', model_id=None, row_version=7))
        m.get.assert_not_awaited()
        select.assert_not_awaited()
        assert conn.execute.await_args.args[1]['model_id'] is None
        assert event.await_args.kwargs['next_binding'] == {'model_id': None, 'provider_id': None, 'explicit': True}


def test_legacy_setter_keeps_existing_id_contract():
    with Models() as m:
        conn, _, select, _ = setter_mocks(m)
        asyncio.run(defaults.set_vlm_caption_default(conn, object(), 'tester', model_id=CAPTION, row_version=7))
        m.identity.assert_awaited_once_with(conn, CHAT, lock=True)
        assert select.await_args.kwargs['model_id'] == CAPTION
        assert conn.execute.await_args.args[1]['model_id'] == CAPTION


def test_clear_requires_explicit_null_and_rejects_extra_fields():
    with pytest.raises(ValidationError):
        CanonicalCaptionDefaultUpdate(row_version=7)
    with pytest.raises(ValidationError):
        CanonicalCaptionDefaultUpdate(row_version=7, model_id=None, capability='vision')
    assert CanonicalCaptionDefaultUpdate(row_version=7, model_id=None).model_id is None


def test_new_routes_auth_transaction_and_no_store():
    app = FastAPI()
    app.include_router(api.router, prefix='/api/v1')
    settings = object()
    app.dependency_overrides[api.management_settings] = lambda: settings
    app.dependency_overrides[api.require_model_admin] = lambda: 'tester'
    conn = object()
    db = MagicMock()
    db.engine.begin.return_value.__aenter__ = AsyncMock(return_value=conn)
    db.engine.begin.return_value.__aexit__ = AsyncMock(return_value=None)
    path = '/api/v1/models/registry/defaults'
    with patch.object(api, 'get_database_manager', return_value=db), \
         patch.object(directory, 'require_registry', new_callable=AsyncMock), \
         patch.object(directory, 'require_identities', new_callable=AsyncMock), \
         patch.object(defaults, 'read_canonical_defaults', new_callable=AsyncMock, return_value={'row_version': 7}), \
         patch.object(defaults, 'set_canonical_caption_default', new_callable=AsyncMock, return_value={'row_version': 8}) as setter:
        client = TestClient(app)
        read = client.get(path)
        assert read.status_code == 200 and read.headers['cache-control'] == 'no-store'
        write = client.put(path+'/vlm-caption', json={'model_id': str(CHAT), 'row_version': 7})
        assert write.status_code == 200 and write.headers['cache-control'] == 'no-store'
        setter.assert_awaited_once_with(conn, settings, 'tester', model_id=CHAT, row_version=7)
        assert client.put(path+'/vlm-caption', json={'row_version': 7}).status_code == 422
        assert db.engine.begin.call_count == 2
    app.dependency_overrides.pop(api.require_model_admin)
    from tests.release_identity_fixture import human_client, sign_in
    with human_client(app, role="ADMIN") as client, patch.object(api, 'get_database_manager') as forbidden:
        sign_in(client)
        for response in (client.get(path), client.put(path+'/vlm-caption', json={'model_id': str(CHAT), 'row_version': 7})):
            assert response.status_code == 403
            assert response.headers['cache-control'] == 'no-store'
        forbidden.assert_not_called()
