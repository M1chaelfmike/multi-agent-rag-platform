"""Focused service tests; no database or Provider is contacted."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.schemas.model_dispatch import CanonicalModelDelete
from app.services import canonical_model_deletion as service
from app.services.model_availability import DirectoryError


def run(coro):
    return asyncio.run(coro)


def records():
    identity = {'id': uuid4(), 'row_version': 3}
    row = {'id': uuid4(), 'row_version': 7, 'is_default': False}
    caption = {'id': uuid4(), 'row_version': 4, 'is_default': False}
    impact = {'counts': dict.fromkeys(service.BLOCKING_COUNTS, 0), 'global_default_slots': [], 'impact_digest': 'a' * 64}
    return identity, row, caption, impact


@pytest.mark.parametrize('confirmation', [False, 1, 'true', None])
def test_confirmation_requires_actual_true(confirmation):
    with pytest.raises(ValidationError):
        CanonicalModelDelete(row_version=7, confirm_delete=confirmation, expected_impact_digest='a' * 64)


def test_caption_defaults_block_whole_model():
    identity, row, caption, impact = records()
    caption['is_default'] = True
    impact['global_default_slots'] = ['vlm_caption']
    with patch.object(service.directory, 'disable_impact', AsyncMock(return_value=impact)):
        result = run(service._impact(None, identity, row, caption))
    assert result['includes_vision'] and not result['can_delete']
    assert result['blockers'] == {'default_bindings': 2}


@pytest.mark.parametrize('blockers,stale,code', [(True, False, 'MODEL_DELETE_REFERENCED'), (False, True, 'MODEL_DELETE_IMPACT_CHANGED')])
def test_refusal_precedes_any_deletion(blockers, stale, code):
    identity, row, caption, impact = records()
    if blockers:
        impact['counts']['active_processing_runs'] = 1
    conn = SimpleNamespace(execute=AsyncMock(return_value=SimpleNamespace(rowcount=1)))
    with patch.object(service, 'require_archive', AsyncMock()), patch.object(service.default_models, '_load_row', AsyncMock()), patch.object(service, '_locked_canonical', AsyncMock(return_value=(identity,row,caption))), patch.object(service.directory, 'disable_impact', AsyncMock(return_value=impact)), patch.object(service.directory, 'record_event', AsyncMock()) as events:
        preview = run(service._impact(conn, identity,row,caption))
        payload = CanonicalModelDelete(row_version=7,confirm_delete=True,expected_impact_digest='b'*64 if stale else preview['impact_digest'])
        with pytest.raises(DirectoryError, match=code):
            run(service.delete_model(conn,row['id'],'operator',payload))
        events.assert_not_awaited()
    assert len(conn.execute.await_args_list) == 1
    assert str(conn.execute.await_args.args[0]).startswith('LOCK TABLE ')


@pytest.mark.parametrize('vision', [False, True])
def test_archive_then_remove_live_records(vision):
    identity,row,caption,impact = records()
    if not vision:
        caption = None
    conn = SimpleNamespace(execute=AsyncMock(return_value=SimpleNamespace(rowcount=1)))
    with patch.object(service, 'require_archive', AsyncMock()), patch.object(service.default_models,'_load_row',AsyncMock()), patch.object(service,'_locked_canonical',AsyncMock(return_value=(identity,row,caption))), patch.object(service.directory,'disable_impact',AsyncMock(return_value=impact)), patch.object(service.directory,'record_event',AsyncMock()) as events:
        preview = run(service._impact(conn,identity,row,caption))
        payload = CanonicalModelDelete(row_version=7,confirm_delete=True,expected_impact_digest=preview['impact_digest'])
        result = run(service.delete_model(conn,row['id'],'operator',payload))
        assert events.await_count == (2 if vision else 1)
    assert result == {'deleted': True, 'model_id':str(row['id'])}
    statements = [str(c.args[0]) for c in conn.execute.await_args_list]
    assert statements[0].startswith('LOCK TABLE')
    assert statements[-1].startswith('DELETE FROM model_identities')
    for offset in range(1,len(statements)-1,3):
        assert statements[offset].startswith('INSERT INTO model_registry_archive')
        assert statements[offset+1].startswith('DELETE FROM model_registry_events')
        assert statements[offset+2].startswith('DELETE FROM model_registry WHERE')
