"""Offline S3.1 tests. Real digest checks and a synthetic image wire probe.
No real PostgreSQL, Provider credentials or external network are used.
"""
import asyncio
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone
from base64 import b64decode
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import SecretStr, ValidationError

from app.api import model_management as api
from app.schemas.model_dispatch import CanonicalModelVerify
from app.services import model_directory as directory, chat_gateway
from app.services.model_availability import (
    DirectoryError, capability_verification_digest, model_policy_digest,
    verification_transport_digest,
)
from app.services.model_capability_projection import project_registry
from app.services.model_registry import Model

CHAT, VISION, REQUEST = UUID(int=1), UUID(int=2), UUID(int=3)
NOW = datetime(2026, 12, 12, tzinfo=timezone.utc)
COMMON = dict(provider_id='local', api_model_name='qwen3.5-4b', display_name='Qwen', visible=True)


def row(kind='chat', **overrides):
    return {**COMMON, 'id': CHAT if kind == 'chat' else VISION, 'identity_id': CHAT,
            'capability': kind, 'semantic_conflict': False, 'model_metadata': {},
            'verified_at': NOW, 'attempt_id': None, 'verification_status': 'verified',
            'global_enabled': True, 'verification': {'status': 'verified'}, **overrides}


def vision_fixture():
    model = Model('local', COMMON['api_model_name'], 'vlm_caption', 'llama_cpp',
                  'http://mock.invalid/v1', SecretStr('fixture'), registry_id=VISION, metadata={},
                  provider_revision=1)
    digest = capability_verification_digest(model)
    meta = {'capability_verification': dict(method='vlm_caption_probe', probe_version='vlm_caption_v2',
            checked_at=NOW.isoformat(), request_count=1, digest=digest, success_digest=digest,
            success_transport_digest=verification_transport_digest(model))}
    raw = row('vlm_caption', model_metadata=meta, verified_policy=model_policy_digest(model))
    return raw, replace(model, metadata=meta)


def test_original_vision_evidence_reused_without_mutation():
    raw, model = vision_fixture()
    before = deepcopy(raw)
    assert directory.current_vision_evidence(raw, model)
    assert raw == before
    projected = project_registry([row(), {**raw, 'vision_evidence_current': True,
                                  'usable_for_existing': True}])['models'][0]
    vision = projected['features']['vision']
    assert vision['status'] == 'verified' and vision['scope'] == 'image_input'
    assert vision['source_registry_id'] == VISION and not vision['migration_required']
    assert vision['evidence_contract'] == 'legacy_caption_v2'
    assert vision['source_usable_for_existing']
    assert projected['features']['reasoning']['status'] == 'unknown'
    assert 'success_digest' not in str(projected)


@pytest.mark.parametrize('field,value', [('method', 'chat_probe'), ('probe_version', 'old'),
    ('request_count', 2), ('request_count', True), ('checked_at', None), ('digest', 'wrong'),
    ('success_digest', None), ('success_transport_digest', 'wrong')])
def test_weak_or_mismatched_evidence_not_reused(field, value):
    raw, model = vision_fixture()
    raw['model_metadata']['capability_verification'][field] = value
    assert not directory.current_vision_evidence(raw, model)


@pytest.mark.parametrize('change', [{'endpoint': 'http://changed.invalid'}, {'registry_id': CHAT},
    {'purpose': 'chat'}, {'metadata': {'input_modalities': ['text']}}, {'adapter': 'invalid'}])
def test_transport_or_identity_change_invalidates_vision(change):
    raw, model = vision_fixture()
    assert not directory.current_vision_evidence(raw, replace(model, **change))


@pytest.mark.parametrize('change', [{'verification_status': 'failed'}, {'verification_status': 'uncertain'},
    {'verification_status': 'verifying'}, {'semantic_conflict': True}, {'attempt_id': REQUEST},
    {'verified_at': None}, {'verified_policy': 'wrong'}])
def test_non_current_row_cannot_promote_evidence(change):
    raw, model = vision_fixture()
    assert not directory.current_vision_evidence({**raw, **change}, model)


def test_verified_source_with_identity_conflict_remains_conflict():
    result = project_registry([row(model_metadata={'input_modalities': ['text']}),
        row('vlm_caption', vision_evidence_current=True, usable_for_existing=True)])['models'][0]
    assert result['features']['vision']['status'] == 'conflict'
    assert not result['features']['vision']['source_usable_for_existing']


@pytest.mark.parametrize('kind,capability', [('chat', 'vlm_caption'), ('chat', 'json_schema')])
def test_public_schema_rejects_legacy_and_composite(kind, capability):
    with pytest.raises(ValidationError):
        CanonicalModelVerify(request_id=REQUEST, capability=capability)
    with pytest.raises(ValidationError):
        CanonicalModelVerify(request_id=REQUEST, capability='vision+json_object')


def resolve(primary, caption, capability, foreign=None):
    ident = {**COMMON, 'id': CHAT}
    with patch.object(directory, 'get_model', new_callable=AsyncMock, return_value=primary), \
         patch.object(directory, 'identity_row', new_callable=AsyncMock, return_value=ident) as lock, \
         patch.object(directory, 'identity_capabilities', new_callable=AsyncMock,
                      return_value=[primary] + ([caption] if caption else [])) as siblings, \
         patch.object(directory, 'find_model', new_callable=AsyncMock, return_value=foreign):
        result = asyncio.run(directory.canonical_verification_target(object(), primary['id'], capability))
        assert lock.await_args.kwargs == {'lock': True}
        assert siblings.await_args.kwargs == {'lock': True}
        return result


@pytest.mark.parametrize('capability', ['chat', 'reasoning', 'tool_calling', 'json_object', 'streaming', 'vision'])
def test_verify_target_uses_canonical_text_or_internal_image(capability):
    assert resolve(row(), row('vlm_caption'), capability) == (
        VISION if capability == 'vision' else CHAT,
        None if capability in {'chat', 'vision'} else capability)


@pytest.mark.parametrize('kind', ['embedding', 'reranker'])
def test_vector_base_only(kind):
    primary = row(kind, id=CHAT)
    assert resolve(primary, None, kind) == (CHAT, None)
    with pytest.raises(DirectoryError, match='MODEL_METADATA_CAPABILITY_MISMATCH'):
        resolve(primary, None, 'vision')


@pytest.mark.parametrize('primary,caption,foreign,error', [
    (row('vlm_caption'), None, None, 'MODEL_CANONICAL_ID_REQUIRED'),
    (row(), None, None, 'MODEL_FEATURE_NOT_DECLARED'),
    (row(), None, row('vlm_caption', identity_id=VISION), 'MODEL_CANONICAL_ADOPTION_REQUIRED'),
    (row(), row('vlm_caption', model_metadata={'model_revision': 'r2'}), None, 'MODEL_SEMANTIC_IDENTITY_MISMATCH'),
    (row(model_metadata={'input_modalities': ['text']}), row('vlm_caption'), None, 'MODEL_VISION_DECLARATION_CONFLICT'),
    (row(), row('vlm_caption', model_metadata={'input_modalities': ['text']}), None, 'MODEL_VISION_DECLARATION_CONFLICT'),
])
def test_invalid_vision_target_rejected(primary, caption, foreign, error):
    with pytest.raises(DirectoryError, match=error):
        resolve(primary, caption, 'vision', foreign)


def fake_db():
    db = MagicMock()
    db.engine.begin.return_value.__aenter__ = AsyncMock(return_value=object())
    db.engine.begin.return_value.__aexit__ = AsyncMock(return_value=None)
    return db


@pytest.mark.parametrize("answer,expected_error", [("red", None), ("blue", "VISION_PROBE_COLOR_MISMATCH")])
def test_canonical_vision_runs_real_image_probe_and_original_finish_contract(answer, expected_error):
    raw, model = vision_fixture()
    # No managed configuration access in this synthetic transport test.
    model = replace(model, provider_revision=None)
    db = fake_db()
    sent = []
    async def post(m, endpoint, payload, timeout):
        sent.append(payload)
        assert m.registry_id == VISION and m.verify_once and m.max_retries == 0
        assert endpoint == 'chat/completions'
        content = payload['messages'][0]['content']
        image = next(part['image_url']['url'] for part in content if part['type'] == 'image_url')
        assert image.startswith('data:image/png;base64,')
        assert b64decode(image.split(',', 1)[1]).startswith(b'\x89PNG\r\n\x1a\n')
        return {'choices': [{'message': {'content': answer}, 'finish_reason': 'stop'}]}
    with ExitStack() as stack:
        for name in ('require_registry', 'require_identities'):
            stack.enter_context(patch.object(directory, name, new_callable=AsyncMock))
        target = stack.enter_context(patch.object(directory, 'canonical_verification_target', new_callable=AsyncMock, return_value=(VISION, None)))
        start = stack.enter_context(patch.object(directory, 'start_verification', new_callable=AsyncMock, return_value=(model, None, 21)))
        finish = stack.enter_context(patch.object(directory, 'finish_attempt', new_callable=AsyncMock, return_value={'status': 'verified' if expected_error is None else 'failed', 'error': expected_error}))
        stack.enter_context(patch.object(chat_gateway, 'post_model', side_effect=post))
        stack.enter_context(patch('app.services.model_registry.secrets.choice', return_value=('red', b'\xff\0\0')))
        result = asyncio.run(directory.verify(db, object(), CHAT, 'tester', REQUEST, canonical_capability='vision'))
        assert target.await_count == 1 and start.await_args.args[2:]==(VISION, 'tester', REQUEST, None)
        assert finish.await_args.args[2:]==(model, 'tester', REQUEST, 21, None, None, expected_error)
        assert finish.await_args.kwargs['telemetry']['request_count'] == 1
        assert finish.await_args.kwargs['telemetry']['probe_version'] == 'vlm_caption_v2'
        assert len(sent) == 1 and result['source_registry_id'] == VISION and result['model_id'] == CHAT
        assert result['attempt']['error'] == expected_error


def test_idempotent_replay_never_calls_probe_again():
    db = fake_db()
    with patch.object(directory, 'require_registry', new_callable=AsyncMock), \
         patch.object(directory, 'require_identities', new_callable=AsyncMock), \
         patch.object(directory, 'canonical_verification_target', new_callable=AsyncMock, return_value=(VISION, None)), \
         patch.object(directory, 'start_verification', new_callable=AsyncMock, return_value=(None, {'status': 'verified'}, None)), \
         patch.object(directory, 'verify_capability', new_callable=AsyncMock) as probe:
        result = asyncio.run(directory.verify(db, object(), CHAT, 'tester', REQUEST, canonical_capability='vision'))
        assert result['attempt']['status'] == 'verified'
        probe.assert_not_awaited()


def test_new_route_authenticated_and_no_store():
    app = FastAPI()
    app.include_router(api.router, prefix='/api/v1')
    app.dependency_overrides[api.get_settings] = lambda: object()
    app.dependency_overrides[api.require_model_admin] = lambda: 'tester'
    body = {'request_id': str(REQUEST), 'capability': 'vision'}
    path = f'/api/v1/models/registry/{CHAT}/verify'
    with patch.object(api, 'get_database_manager', return_value=object()), \
         patch.object(directory, 'verify', new_callable=AsyncMock, return_value={'attempt': {'status': 'verified'}}) as verify:
        response = TestClient(app).post(path, json=body)
        assert response.status_code == 200 and response.headers['cache-control'] == 'no-store'
        assert verify.await_args.kwargs == {'canonical_capability': 'vision'}
        assert verify.await_args.args[2:] == (CHAT, 'tester', REQUEST)
        assert TestClient(app).post(path, json={**body, 'capability': 'vision+streaming'}).status_code == 422
        assert verify.await_count == 1
    app.dependency_overrides.pop(api.require_model_admin)
    from tests.release_identity_fixture import human_client, sign_in
    with human_client(app, role="ADMIN") as client, patch.object(api, 'get_database_manager') as forbidden:
        sign_in(client)
        assert client.post(path, json=body).status_code == 403
        forbidden.assert_not_called()
