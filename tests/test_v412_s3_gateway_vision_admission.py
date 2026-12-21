"""Invocation-local Vision admission; all database and provider I/O mocked."""
import asyncio
from contextlib import asynccontextmanager
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID

import pytest
from pydantic import SecretStr

from app.schemas.chat import GenerationOptions, InvocationContext, Message
from app.services import chat_gateway as gateway, model_directory as directory, node_model_profiles as profiles
from app.services.model_availability import capability_verification_digest, model_policy_digest, verification_transport_digest
from app.services.model_registry import Model, ModelError, vision_probe_image

CHAT, CAPTION = UUID(int=1), UUID(int=2)
NOW = datetime(2026, 12, 12, tzinfo=timezone.utc)


def fixture():
    chat = Model('local', 'qwen3.5-4b', 'chat', 'llama_cpp', 'http://fixture.invalid/v1',
                 SecretStr('fixture-key'), registry_id=CHAT, metadata={}, provider_revision=1)
    caption = replace(chat, purpose='vlm_caption', registry_id=CAPTION)
    digest = capability_verification_digest(caption)
    caption = replace(caption, metadata={'capability_verification': dict(
        method='vlm_caption_probe', probe_version='vlm_caption_v2', request_count=1, checked_at=NOW.isoformat(),
        digest=digest, success_digest=digest, success_transport_digest=verification_transport_digest(caption),
        success_vision_request_digest=gateway.vision_request_digest(caption))})
    rows = [dict(id=m.registry_id, identity_id=CHAT, capability=m.purpose, provider_id=m.provider,
                 api_model_name=m.model, model_metadata=m.metadata, semantic_conflict=False, visible=True,
                 identity_visible=True, display_name='Qwen', identity_display_name='Qwen', enabled=True,
                 global_enabled=True, verification_status='verified', attempt_id=None, verified_at=NOW,
                 verified_policy=model_policy_digest(m)) for m in (chat, caption)]
    return chat, caption, rows


def messages():
    _, url = vision_probe_image()
    return [Message(role='user', content=[{'type': 'text', 'text': 'Describe'},
                                         {'type': 'image_url', 'image_url': {'url': url}}])]


def connection(rows):
    conn = MagicMock()
    result = MagicMock()
    result.mappings.return_value.all.return_value = rows
    conn.execute = AsyncMock(return_value=result)
    return conn


async def admit(chat, caption, rows, current=None):
    conn = connection(rows)
    with patch.object(directory, 'to_model', side_effect=lambda _, r: (current or chat) if r['id'] == CHAT else caption):
        result = await directory.admit_chat_vision(conn, object(), chat)
    assert conn.execute.await_count == 1
    return result


def test_valid_vision_admission_preserves_snapshot_and_original_evidence():
    chat, caption, rows = fixture()
    before = deepcopy(rows)
    admitted = asyncio.run(admit(chat, caption, rows))
    assert admitted.vision_admission and not chat.vision_admission
    assert admitted.task_snapshot() == chat.task_snapshot()
    assert rows == before
    assert admitted.vision_admission not in repr(admitted)
    assert admitted.vision_admission not in str(admitted.task_snapshot())
    payload = gateway.build_payload(admitted, messages(), GenerationOptions())
    assert payload['messages'][0]['content'][1]['type'] == 'image_url'
    assert payload['model'] == chat.model


@pytest.mark.parametrize('metadata', [{}, {'input_modalities': ['text', 'image']},
                                     {'features': {'vision': 'verified'}}, {'vision_admission': 'forged'}])
def test_no_image_admission_from_metadata_alone(metadata):
    chat, _, _ = fixture()
    chat = replace(chat, metadata=metadata)
    with pytest.raises(ModelError, match='MODEL_VISION_UNSUPPORTED'):
        gateway.build_payload(chat, messages(), GenerationOptions())
    assert gateway.build_payload(chat, [Message(role='user', content='Hello')], GenerationOptions())


@pytest.mark.parametrize('field,value', [('endpoint', 'http://else.invalid/v1'), ('provider_revision', 2),
    ('token', SecretStr('other')), ('registry_id', UUID(int=9)), ('metadata', {'model_revision': 'new'}),
    ('metadata', {'input_modalities': ['text']}), ('timeout_seconds', 30)])
def test_admission_cannot_be_reused_after_resolved_model_changes(field, value):
    chat, caption, rows = fixture()
    admitted = asyncio.run(admit(chat, caption, rows))
    with pytest.raises(ModelError, match='MODEL_VISION_UNSUPPORTED'):
        gateway.build_payload(replace(admitted, **{field: value}), messages(), GenerationOptions())


@pytest.mark.parametrize('change', [{'verification_status': 'failed'}, {'verification_status': 'pending'},
    {'attempt_id': UUID(int=3)}, {'verified_policy': 'wrong'}, {'enabled': False}, {'global_enabled': False},
    {'semantic_conflict': True}, {'identity_id': UUID(int=9)}, {'visible': False}])
def test_invalid_caption_evidence_or_lifecycle_rejects(change):
    chat, caption, rows = fixture()
    rows[1].update(change)
    with pytest.raises(ModelError):
        asyncio.run(admit(chat, caption, rows))


@pytest.mark.parametrize('change', [{'endpoint': 'http://other.invalid/v1'}, {'token': SecretStr('different')},
    {'provider_revision': 2}, {'adapter': 'openai_vision'}, {'metadata': {'model_revision': 'different'}}])
def test_vision_transport_mismatch_rejects(change):
    chat, caption, rows = fixture()
    with pytest.raises(ModelError, match='MODEL_VISION_TRANSPORT_MISMATCH'):
        asyncio.run(admit(chat, replace(caption, **change), rows))


def test_missing_caption_and_changed_primary_fail_closed():
    chat, caption, rows = fixture()
    with pytest.raises(ModelError, match='MODEL_VISION_VERIFICATION_REQUIRED'):
        asyncio.run(admit(chat, caption, rows[:1]))
    with pytest.raises(ModelError, match='MODEL_VERIFICATION_REQUIRED'):
        asyncio.run(admit(chat, caption, rows, current=replace(chat, provider_revision=2)))


def test_hidden_existing_model_and_separate_execution_budgets_are_allowed():
    chat, caption, rows = fixture()
    for row in rows:
        row.update(visible=False, identity_visible=False)
    # Chat budget is purpose-specific; the Caption evidence is unchanged.
    chat = replace(chat, timeout_seconds=45, max_retries=0)
    assert asyncio.run(admit(chat, caption, rows)).vision_admission


def test_legacy_caption_still_supports_first_probe():
    _, caption, _ = fixture()
    unverified = replace(caption, metadata={})
    assert gateway.build_payload(unverified, messages(), GenerationOptions())['messages'][0]['content'][1]['type'] == 'image_url'


def test_invoke_and_stream_reject_without_admission_before_io():
    chat, _, _ = fixture()
    async def run():
        with patch.object(gateway, 'post_model', new_callable=AsyncMock) as post, \
             patch.object(gateway, 'model_http_client') as client:
            with pytest.raises(ModelError, match='MODEL_VISION_UNSUPPORTED'):
                await gateway.invoke_chat(chat, messages())
            with pytest.raises(ModelError, match='MODEL_VISION_UNSUPPORTED'):
                async for _ in gateway.stream_chat(chat, messages()):
                    pytest.fail('unexpected chunk')
            post.assert_not_awaited()
            client.assert_not_called()
    asyncio.run(run())


@pytest.mark.parametrize('image', [False, True])
def test_node_invocation_rechecks_vision_only_for_image_messages(image):
    chat, caption, rows = fixture()
    conn = connection(rows)
    @asynccontextmanager
    async def connect():
        yield conn
    engine = MagicMock()
    engine.connect = connect
    settings = object()
    service = profiles.NodeModelService(engine, settings)
    profile = dict(graph_key='fixture', graph_version='legacy', node_key='node', profile_key='default',
                   binding_key='primary', id=UUID(int=4), config_version=1, identity_id=CHAT,
                   required_features=[], generation_options={})
    snapshot = profiles._profile_snapshot(profile, chat, 'legacy')
    history = messages() if image else [Message(role='user', content='Hello')]
    async def run():
        with patch.object(profiles, '_resolve_binding', new_callable=AsyncMock, return_value=(chat, CHAT)), \
             patch.object(directory, 'to_model', side_effect=lambda _, r: chat if r['id'] == CHAT else caption), \
             patch.object(gateway, 'invoke_chat', new_callable=AsyncMock) as invoke:
            await service.invoke_node_model(snapshot, history, InvocationContext())
            actual = invoke.await_args.args[0]
            assert bool(actual.vision_admission) == image
            assert conn.execute.await_count == int(image)
    asyncio.run(run())


def test_legacy_evidence_still_admits_image_without_rewriting_history():
    chat, caption, rows = fixture()
    caption.metadata['capability_verification'].pop('success_vision_request_digest')
    before = deepcopy(rows)
    assert asyncio.run(admit(chat, caption, rows)).vision_admission
    assert rows == before


def test_admitted_chat_sends_real_image_wire_and_parses_mock_response():
    chat, caption, rows = fixture()
    async def run():
        model = await admit(chat, caption, rows)
        response = {'choices': [{'message': {'content': 'image description'}, 'finish_reason': 'stop'}]}
        with patch.object(gateway, 'post_model', new_callable=AsyncMock, return_value=response) as post:
            result = await gateway.invoke_chat(model, messages())
            assert result.content == 'image description'
            assert post.await_args.args[2]['messages'][0]['content'][1]['type'] == 'image_url'
            assert post.await_args.args[0].purpose == 'chat'
    asyncio.run(run())


def test_streaming_image_invocation_uses_same_admission_gate():
    import json
    import httpx
    chat, caption, rows = fixture()
    conn = connection(rows)
    @asynccontextmanager
    async def connect():
        yield conn
    engine = MagicMock()
    engine.connect = connect
    service = profiles.NodeModelService(engine, object())
    profile = dict(graph_key='fixture', graph_version='legacy', node_key='node', profile_key='default',
                   binding_key='primary', id=UUID(int=4), config_version=1, identity_id=CHAT,
                   required_features=[], generation_options={'streaming': True})
    snapshot = profiles._profile_snapshot(profile, chat, 'legacy')
    calls = []
    def handle(request):
        calls.append(json.loads(request.content))
        data = {'choices': [{'index': 0, 'delta': {'content': 'image'}, 'finish_reason': 'stop'}]}
        return httpx.Response(200, headers={'Content-Type': 'text/event-stream'},
                              text='data: ' + json.dumps(data) + '\n\ndata: [DONE]\n\n')
    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            @asynccontextmanager
            async def mock_client():
                yield client
            with patch.object(profiles, '_resolve_binding', new_callable=AsyncMock, return_value=(chat, CHAT)), \
                 patch.object(directory, 'to_model', side_effect=lambda _, r: chat if r['id'] == CHAT else caption), \
                 patch.object(gateway, 'model_http_client', mock_client):
                events = [e async for e in service.stream_node_model(snapshot, messages())]
                assert events[-1]['result'].content == 'image'
                assert calls[0]['messages'][0]['content'][1]['type'] == 'image_url'
                # A subsequent invocation must not reuse the previous admission.
                rows[1]['verification_status'] = 'failed'
                with pytest.raises(ModelError, match='MODEL_VISION_VERIFICATION_REQUIRED'):
                    async for _ in service.stream_node_model(snapshot, messages()):
                        pytest.fail('unexpected event')
                assert len(calls) == 1 and conn.execute.await_count == 2
    asyncio.run(run())
