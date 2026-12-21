"""Workflow authority and pinned Caption execution, offline regression."""
import asyncio
from contextlib import asynccontextmanager, ExitStack
from copy import deepcopy
from dataclasses import replace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID

import pytest

from app.schemas.chat import GenerationOptions, Message, ToolDefinition
from app.services import chat_gateway as gateway, model_directory as directory
from app.services import node_model_profiles as profiles, model_availability as availability
from app.services import default_models as defaults
from app.services.model_registry import ModelError
from tests.test_v412_s3_gateway_vision_admission import CHAT, CAPTION, fixture, messages


def run(coro):
    return asyncio.run(coro)


def binding(model, *, required=(), options=None):
    return dict(graph_key='fixture', graph_version='legacy', node_key='node', profile_key='default',
                binding_key='primary', id=UUID(int=4), config_version=1, identity_id=CHAT,
                capability=model.purpose, model_id=model.registry_id, default_provider_id=None,
                required_features=list(required), generation_options=options or {}, lifecycle='active')


def with_features(model):
    features = {name: 'verified' for name in ('reasoning', 'tool_calling', 'json_object', 'streaming')}
    metadata = {**model.metadata, 'features': features}
    model = replace(model, metadata=metadata)
    metadata['feature_verification'] = {name: {'digest': gateway.feature_verification_digest(model, name)} for name in features}
    return model


@pytest.mark.parametrize('feature', ['reasoning', 'tool_calling', 'json_object', 'streaming', 'json_schema'])
def test_old_caption_feature_evidence_cannot_satisfy_workflow(feature):
    _, caption, _ = fixture()
    caption = with_features(caption)
    assert gateway.feature_states(caption)['reasoning'] == 'verified'
    conn = MagicMock()
    with patch.object(directory, 'select_business', new_callable=AsyncMock) as select:
        readiness = run(profiles.validate_profile(conn, object(), binding(caption, required=[feature])))
        assert readiness == {'ready': False, 'reason': 'PROFILE_TEXT_FEATURE_REQUIRES_CHAT'}
        select.assert_not_awaited()


@pytest.mark.parametrize('options', [{'thinking': 'enabled'}, {'reasoning_effort': 'high'},
    {'streaming': True}, {'response_format': {'type': 'json_object'}},
    {'response_format': {'type': 'json_schema', 'schema': {'type': 'object'}}}])
def test_caption_advanced_generation_options_rejected_without_feature_declaration(options):
    _, caption, _ = fixture()
    with patch.object(directory, 'get_model', new_callable=AsyncMock) as get:
        with pytest.raises(ModelError, match='PROFILE_TEXT_FEATURE_REQUIRES_CHAT'):
            run(profiles._resolve_binding(object(), object(), binding(caption, options=options)))
        get.assert_not_awaited()


def test_chat_text_feature_authority_and_plain_caption_binding_unchanged():
    chat, caption, rows = fixture()
    chat = with_features(chat)
    for model, row, required, options in [(chat, rows[0], ['reasoning'], {'thinking': 'enabled'}),
            (caption, rows[1], [], {'thinking': 'disabled', 'max_tokens': 48})]:
        with patch.object(directory, 'get_model', new_callable=AsyncMock, return_value=row), \
             patch.object(directory, 'select_business', new_callable=AsyncMock, return_value=model) as select:
            resolved, identity = run(profiles._resolve_binding(object(), object(), binding(model, required=required, options=options)))
            assert resolved is model and identity == CHAT
            assert select.await_args.kwargs['model_id'] == model.registry_id


def node_service(model, row):
    engine = MagicMock()
    @asynccontextmanager
    async def connect():
        yield object()
    engine.connect = connect
    stack = ExitStack()
    stack.enter_context(patch.object(directory, 'get_model', new_callable=AsyncMock, return_value=row))
    stack.enter_context(patch.object(directory, 'select_business', new_callable=AsyncMock, return_value=model))
    return profiles.NodeModelService(engine, object()), stack


def test_saved_caption_snapshot_stays_unchanged_but_advanced_requirement_fails_closed():
    _, caption, rows = fixture()
    caption = with_features(caption)
    snap = profiles._profile_snapshot(binding(caption, required=['reasoning']), caption, 'legacy')
    original = snap.model_dump(mode='json')
    service, stack = node_service(caption, rows[1])
    with stack, patch.object(gateway, 'invoke_chat', new_callable=AsyncMock) as invoke:
        with pytest.raises(ModelError, match='PROFILE_TEXT_FEATURE_REQUIRES_CHAT'):
            run(service.invoke_node_model(snap, messages()))
        invoke.assert_not_awaited()
    assert snap.model_dump(mode='json') == original
    assert snap.model_id == CAPTION


@pytest.mark.parametrize('kwargs', [{'tools': [ToolDefinition(name='lookup', parameters={'type': 'object'})]},
    {'tool_choice': 'auto'}, {'verify_reasoning': True}, {'_feature': 'reasoning'},
    {'_capture_ephemeral_reasoning': []}])
def test_invocation_time_caption_feature_options_rejected_before_gateway(kwargs):
    _, caption, rows = fixture()
    snap = profiles._profile_snapshot(binding(caption), caption, 'legacy')
    service, stack = node_service(caption, rows[1])
    with stack, patch.object(gateway, 'invoke_chat', new_callable=AsyncMock) as invoke:
        with pytest.raises(ModelError, match='PROFILE_TEXT_FEATURE_REQUIRES_CHAT'):
            run(service.invoke_node_model(snap, messages(), **kwargs))
        invoke.assert_not_awaited()


@pytest.mark.parametrize('message', [Message(role='tool', content='result', tool_call_id='call'),
    Message(role='assistant', content='ok', reasoning={'provider': 'local', 'model': 'fixture', 'content': 'hidden'}),
    Message(role='assistant', content=None, tool_calls=[{'id': 'call', 'function': {'name': 'lookup', 'arguments': '{}'}}])])
def test_caption_replayed_advanced_messages_rejected(message):
    _, caption, rows = fixture()
    snap = profiles._profile_snapshot(binding(caption), caption, 'legacy')
    service, stack = node_service(caption, rows[1])
    with stack, patch.object(gateway, 'invoke_chat', new_callable=AsyncMock) as invoke:
        with pytest.raises(ModelError, match='PROFILE_TEXT_FEATURE_REQUIRES_CHAT'):
            run(service.invoke_node_model(snap, [message]))
        invoke.assert_not_awaited()


def test_plain_caption_invocation_keeps_original_execution_model_and_options():
    _, caption, rows = fixture()
    options = {'thinking': 'disabled', 'max_tokens': 48}
    snap = profiles._profile_snapshot(binding(caption, options=options), caption, 'legacy')
    service, stack = node_service(caption, rows[1])
    history = messages()
    with stack, patch.object(gateway, 'invoke_chat', new_callable=AsyncMock) as invoke:
        run(service.invoke_node_model(snap, history))
        model, actual_messages, actual_options, _ = invoke.await_args.args
        assert model is caption and actual_messages == history
        assert actual_options == GenerationOptions(**options)
        assert model.registry_id == snap.model_id == CAPTION


def test_caption_stream_snapshot_cannot_reach_gateway():
    _, caption, rows = fixture()
    snap = profiles._profile_snapshot(binding(caption, options={'streaming': True}), caption, 'legacy')
    service, stack = node_service(caption, rows[1])
    async def consume():
        async for _ in service.stream_node_model(snap, messages()):
            pytest.fail('unexpected event')
    with stack, patch.object(gateway, 'stream_chat') as stream:
        with pytest.raises(ModelError, match='PROFILE_TEXT_FEATURE_REQUIRES_CHAT'):
            run(consume())
        stream.assert_not_called()


@pytest.mark.parametrize('operation', ['upload_caption', 'recaption'])
@pytest.mark.parametrize('state', ['hidden', 'removed', 'stale', 'wrong_id', 'missing'])
def test_pinned_caption_snapshot_rechecked_without_fallback(operation, state):
    _, caption, rows = fixture()
    snapshot = caption.task_snapshot()
    if operation == 'recaption':
        snapshot['regenerated_from_run_id'] = str(UUID(int=88))
    original = deepcopy(snapshot)
    row = deepcopy(rows[1])
    if state == 'hidden':
        row['visible'] = False
    elif state == 'removed':
        row['model_metadata']['vision_removed'] = True
    elif state == 'stale':
        row['model_metadata']['capability_verification']['success_vision_request_digest'] = 'stale'
    elif state == 'wrong_id':
        row['id'] = UUID(int=99)
    else:
        row = None
    with patch.object(directory, 'registry_ready', new_callable=AsyncMock, return_value=True), \
         patch.object(directory, 'find_model', new_callable=AsyncMock, return_value=row) as find, \
         patch.object(availability, 'provider_model', side_effect=lambda *args, **kw: replace(caption, metadata=kw['metadata'])), \
         patch.object(directory, 'resolve_snapshot') as fallback:
        call = directory.resolve_locked_model(object(), object(), snapshot, 'vlm_caption', lock=True,
                                              affected_operation=operation)
        if state == 'hidden':
            assert run(call).registry_id == CAPTION
        else:
            expected = {'removed': 'MODEL_DISABLED', 'stale': 'MODEL_VERIFICATION_REQUIRED',
                        'wrong_id': 'MODEL_SNAPSHOT_IDENTITY_MISMATCH', 'missing': 'MODEL_SNAPSHOT_IDENTITY_MISMATCH'}[state]
            with pytest.raises(ModelError, match=expected):
                run(call)
        find.assert_awaited_once()
        assert find.await_args.kwargs['lock'] is True
        fallback.assert_not_called()
    assert snapshot == original


def test_explicit_uuid_cannot_fall_back_when_registry_absent_but_legacy_name_can():
    _, caption, _ = fixture()
    with patch.object(directory, 'registry_ready', new_callable=AsyncMock, return_value=False), \
         patch.object(directory, 'select_model', return_value=caption) as legacy:
        with pytest.raises(ModelError, match='MODEL_REGISTRY_MIGRATION_REQUIRED'):
            run(directory.select_business(object(), object(), 'vlm_caption', provider='local', name=caption.model,
                                          model_id=CAPTION, legacy_if_unmigrated=True))
        legacy.assert_not_called()
        assert run(directory.select_business(object(), object(), 'vlm_caption', provider='local', name=caption.model,
                                             legacy_if_unmigrated=True)) is caption
        legacy.assert_called_once()


@pytest.mark.parametrize('explicit,model_id', [(True, None), (True, CAPTION), (False, CAPTION)])
def test_configured_caption_default_never_falls_back_when_unavailable(explicit, model_id):
    with patch.object(defaults, 'defaults_schema_ready', new_callable=AsyncMock, return_value=True), \
         patch.object(defaults, '_load_row', new_callable=AsyncMock,
                      return_value={'vlm_caption_model_id': model_id, 'vlm_caption_explicit': explicit}), \
         patch.object(defaults, 'select_business', new_callable=AsyncMock,
                      side_effect=directory.DirectoryError('MODEL_DISABLED')) as select, \
         patch.object(defaults, '_ambiguous_provider_defaults', new_callable=AsyncMock) as ambiguous:
        with pytest.raises(ModelError, match='MODEL_DISABLED' if model_id else 'MODEL_DEFAULT_REQUIRED'):
            run(defaults.resolve_global_default_vlm(object(), object(), lock=True))
        if model_id:
            select.assert_awaited_once()
            assert select.await_args.kwargs['model_id'] == CAPTION
        else:
            select.assert_not_awaited()
        ambiguous.assert_not_awaited()
