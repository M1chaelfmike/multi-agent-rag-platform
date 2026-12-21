"""Offline checks for selective invalidation of actual Vision probe options."""
import asyncio
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, patch
from uuid import UUID

import pytest
from pydantic import SecretStr

from app.services import chat_gateway as gateway, model_directory as directory
from app.services.model_availability import (
    capability_verification_digest, model_policy_digest, verification_is_current,
    verification_transport_digest,
)
from app.services.model_registry import Model

ID, REQ = UUID(int=10), UUID(int=11)
NOW = datetime(2026, 12, 12, tzinfo=timezone.utc)


def model(metadata=None, **kwargs):
    values = dict(provider='local', model='qwen3.5-4b', purpose='vlm_caption',
                  adapter='llama_cpp', endpoint='http://fixture.invalid/v1',
                  token=SecretStr('fixture-only'), registry_id=ID, provider_revision=1,
                  metadata=metadata or {})
    return Model(**{**values, **kwargs})


def verified(*, strengthened=True):
    m = model()
    digest = capability_verification_digest(m)
    evidence = dict(method='vlm_caption_probe', probe_version='vlm_caption_v2', request_count=1,
                    checked_at=NOW.isoformat(), digest=digest, success_digest=digest,
                    success_transport_digest=verification_transport_digest(m))
    if strengthened:
        evidence['success_vision_request_digest'] = gateway.vision_request_digest(m)
    m = replace(m, metadata={'capability_verification': evidence})
    row = dict(id=ID, capability='vlm_caption', verification_status='verified', semantic_conflict=False,
               verified_at=NOW, attempt_id=None, verified_policy=model_policy_digest(m), model_metadata=m.metadata)
    return m, row


@pytest.mark.parametrize('metadata', [
    {'max_output_tokens': 48},
    {'generation_parameters': ['max_tokens']},
    {'generation_parameters': ['temperature']},
    {'features': {'reasoning': 'declared'}},
    {'features': {'reasoning': 'verified'}},
])
def test_changed_wire_options_invalidate_new_evidence_only(metadata):
    m, row = verified()
    changed = replace(m, metadata={**m.metadata, **metadata})
    assert capability_verification_digest(m) == capability_verification_digest(changed)
    assert gateway.vision_request_digest(m) != gateway.vision_request_digest(changed)
    assert not verification_is_current(row, changed)
    assert not directory.current_vision_evidence({**row, 'model_metadata': changed.metadata}, changed)
    assert m.task_snapshot() == changed.task_snapshot()


@pytest.mark.parametrize('metadata', [
    {'max_output_tokens': 1024},
    {'input_modalities': ['text', 'image']},
    {'context_tokens': 10000},
    {'features': {'streaming': 'verified', 'json_object': 'declared'}},
    {'generation_parameters': ['temperature', 'max_tokens']},
])
def test_unrelated_changes_preserve_actual_wire_contract(metadata):
    m, row = verified()
    changed = replace(m, metadata={**m.metadata, **metadata})
    assert gateway.vision_request_digest(m) == gateway.vision_request_digest(changed)
    assert verification_is_current(row, changed)


def test_old_evidence_keeps_original_contract_and_is_not_upgraded():
    m, row = verified(strengthened=False)
    before = deepcopy(row)
    assert verification_is_current(row, m)
    assert directory.current_vision_evidence(row, m)
    assert row == before
    assert 'success_vision_request_digest' not in row['model_metadata']['capability_verification']


@pytest.mark.parametrize('changed', [{'timeout_seconds': 91}, {'endpoint': 'http://other.invalid/v1'}])
def test_transport_or_timeout_changes_invalidate_new_evidence(changed):
    m, row = verified()
    updated = replace(m, **changed)
    assert not verification_is_current(row, updated)


def test_text_only_rejected_even_for_legacy_evidence():
    m, row = verified(strengthened=False)
    changed = replace(m, metadata={**m.metadata, 'input_modalities': ['text']})
    assert not verification_is_current(row, changed)


def test_bad_new_digest_does_not_fall_back_to_legacy():
    m, row = verified()
    m.metadata['capability_verification']['success_vision_request_digest'] = None
    assert not verification_is_current(row, m)


def test_text_capability_and_feature_digests_unchanged():
    m = model(purpose='chat')
    modified = replace(m, metadata={'capability_verification': {'success_vision_request_digest': 'not-applicable'}})
    assert capability_verification_digest(m) == capability_verification_digest(modified)
    for feature in ('reasoning', 'streaming', 'tool_calling', 'json_object'):
        assert gateway.feature_verification_digest(m, feature) == gateway.feature_verification_digest(modified, feature)


def finish_fixture(m):
    return dict(id=ID, model_metadata=m.metadata, attempt_id=REQ, row_version=7,
                attempt_deadline=NOW + timedelta(seconds=30), db_now=NOW,
                legacy_dimensions=[], is_default=False, verified_policy=None)


def finish(m, row, current, *, error=None):
    with patch.object(directory, 'get_model', new_callable=AsyncMock, return_value=row), \
         patch.object(directory, 'to_model', return_value=current), \
         patch.object(directory, 'update_row', new_callable=AsyncMock) as update, \
         patch.object(directory, 'record_event', new_callable=AsyncMock), \
         patch.object(directory, 'interrupt', new_callable=AsyncMock) as interrupt:
        result = asyncio.run(directory.finish_verification(object(), m, 'tester', REQ, 7,
            settings=object(), error=error, telemetry={'probe_version': 'vlm_caption_v2', 'request_count': 1}))
        return result, update, interrupt


def test_probe_timeout_fingerprint_uses_the_same_cap_as_start_verification():
    configured = model(timeout_seconds=480.0)
    probe = replace(configured, timeout_seconds=300)
    result, update, interrupt = finish(probe, finish_fixture(probe), configured)
    assert result['status'] == 'verified'
    evidence = update.await_args.kwargs['model_metadata']['capability_verification']
    assert evidence['success_vision_request_digest'] == gateway.vision_request_digest(configured)
    assert gateway.vision_request_digest(probe) != gateway.vision_request_digest(model(timeout_seconds=299))
    interrupt.assert_not_awaited()


@pytest.mark.parametrize('limit, current', [(48, False), (1024, True)])
def test_legacy_edit_invalidates_only_changed_requests_without_replacing_evidence(limit, current):
    m, row = verified(strengthened=False)
    original = deepcopy(row)
    metadata = {**m.metadata, 'max_output_tokens': limit}
    with patch.object(directory, 'to_model', side_effect=lambda _, r: replace(m, metadata=r['model_metadata'])):
        directory.invalidate_legacy_vision(object(), row, metadata)
    assert row == original
    assert metadata['capability_verification'] == original['model_metadata']['capability_verification']
    changed = replace(m, metadata=metadata)
    assert directory.current_vision_evidence({**row, 'model_metadata': metadata}, changed) is current
    _, update, _ = finish(changed, finish_fixture(changed), changed)
    assert 'legacy_vision_stale' not in update.await_args.kwargs['model_metadata']


def test_successful_probe_persists_request_contract_without_changing_base_digest():
    m = model()
    result, update, interrupt = finish(m, finish_fixture(m), m)
    assert result['status'] == 'verified'
    evidence = update.await_args.kwargs['model_metadata']['capability_verification']
    assert evidence['success_vision_request_digest'] == gateway.vision_request_digest(m)
    assert evidence['success_digest'] == capability_verification_digest(m)
    assert evidence['probe_version'] == 'vlm_caption_v2'
    interrupt.assert_not_awaited()


def test_probe_config_changed_during_io_is_not_committed_as_success():
    m = model()
    current = replace(m, metadata={'max_output_tokens': 48})
    result, update, interrupt = finish(m, finish_fixture(m), current)
    assert result == {'status': 'uncertain', 'error': 'VERIFY_MODEL_CHANGED'}
    update.assert_not_awaited()
    interrupt.assert_awaited_once()


def test_failed_probe_does_not_create_new_success_contract():
    m = model()
    result, update, _ = finish(m, finish_fixture(m), m, error='VISION_PROBE_COLOR_MISMATCH')
    assert result['status'] == 'failed'
    evidence = update.await_args.kwargs['model_metadata']['capability_verification']
    assert 'success_vision_request_digest' not in evidence


@pytest.mark.parametrize('adapter', ['llama_cpp', 'openai_vision', 'deepseek_chat'])
def test_fingerprint_uses_same_options_as_wire(adapter):
    m = model({'features': {'reasoning': 'declared'}}, adapter=adapter)
    sent = []
    async def post(_, endpoint, payload, timeout):
        sent.append(payload)
        return {'choices': [{'message': {'content': 'red'}, 'finish_reason': 'stop'}]}
    with patch.object(gateway, 'post_model', side_effect=post):
        asyncio.run(gateway.invoke_vlm_probe(m, 'Identify color', 'data:image/png;base64,AAAA'))
    options = gateway.vision_probe_options(m, request_version=2)
    wire = {k: getattr(options, k) for k in ('temperature', 'max_tokens') if getattr(options, k) is not None}
    if options.thinking is not None:
        gateway.apply_thinking_wire(wire, adapter, options.thinking)
    assert all(sent[0][k] == v for k, v in wire.items())
    from app.services.model_registry import fingerprint
    assert gateway.vision_request_digest(m, request_version=2) == fingerprint(dict(version='vision_request_v2',
        transport=verification_transport_digest(m), model_revision=None,
        wire_options=wire, timeout_seconds=m.timeout_seconds))


def test_unsupported_probe_records_failure_not_concurrent_change():
    m = model({'input_modalities': ['text']})
    result, update, interrupt = finish(m, finish_fixture(m), m, error='MODEL_VISION_UNSUPPORTED')
    assert result == {'status': 'failed', 'error': 'MODEL_VISION_UNSUPPORTED'}
    update.assert_awaited_once()
    interrupt.assert_not_awaited()
