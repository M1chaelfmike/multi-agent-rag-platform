"""Caption selection and durable enqueue boundaries; no DB or Provider I/O."""
import asyncio
from contextlib import asynccontextmanager, ExitStack
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID

import pytest
from fastapi import HTTPException

from app.services import default_models as defaults, model_directory as directory
from app.services import p3_execution_switch as switch, p3_durable_queue as queue
from app.services.model_availability import DirectoryError, ModelUnavailableError
from app.services.model_registry import ModelError
from tests.test_v412_s3_gateway_vision_admission import CAPTION, fixture


class DefaultFixture:
    def __init__(self, *, explicit=False, model_id=None, ambiguous=False, configured=False,
                 schema=True, registry=True):
        self.stack = ExitStack()
        self.conn = MagicMock()
        result = MagicMock()
        result.scalar_one.return_value = configured
        self.conn.execute = AsyncMock(return_value=result)
        self.row = {'vlm_caption_model_id': model_id, 'vlm_caption_explicit': explicit}
        self.model = fixture()[1]
        self.schema = schema
        self.registry = registry
        self.ambiguous = ambiguous

    def __enter__(self):
        def mock(module, name, **kw):
            return self.stack.enter_context(patch.object(module, name, new_callable=AsyncMock, **kw))
        mock(defaults, 'defaults_schema_ready', return_value=self.schema)
        self.load = mock(defaults, '_load_row', return_value=self.row)
        self.ambiguity = mock(defaults, '_ambiguous_provider_defaults', return_value={'vlm_caption': self.ambiguous})
        mock(directory, 'registry_ready', return_value=self.registry)
        self.select = mock(defaults, 'select_business', return_value=self.model)
        mock(defaults, 'get_model', return_value={'id': CAPTION, 'enabled': True})
        return self

    def __exit__(self, *args):
        self.stack.close()

    def resolve(self, allow=True):
        return asyncio.run(defaults.resolve_global_default_vlm(self.conn, object(), lock=True,
                                                              allow_parser_only=allow))


def test_managed_unconfigured_can_defer_caption_without_model_selection():
    with DefaultFixture() as f:
        assert f.resolve() is None
        f.select.assert_not_awaited()
        f.load.assert_awaited_once_with(f.conn, lock=True)
        assert 'is_default' in str(f.conn.execute.await_args.args[0])
        assert 'enabled' not in str(f.conn.execute.await_args.args[0])


@pytest.mark.parametrize('kwargs,code', [({'explicit': True}, 'MODEL_DEFAULT_REQUIRED'),
    ({'ambiguous': True}, 'MODEL_DEFAULT_REQUIRED'),
    ({'schema': False}, 'GLOBAL_DEFAULTS_MIGRATION_REQUIRED'),
    ({'registry': False}, 'MODEL_REGISTRY_MIGRATION_REQUIRED')])
def test_managed_explicit_clear_ambiguous_or_missing_schema_never_defers(kwargs, code):
    with DefaultFixture(**kwargs) as f:
        with pytest.raises(DirectoryError, match=code):
            f.resolve()
        f.select.assert_not_awaited()
        f.conn.execute.assert_not_awaited()


@pytest.mark.parametrize('code', ['MODEL_DEFAULT_REQUIRED', 'MODEL_DISABLED', 'MODEL_NOT_SELECTABLE',
                                  'MODEL_VERIFICATION_REQUIRED', 'PROVIDER_DISABLED'])
def test_configured_legacy_default_error_never_defers(code):
    with DefaultFixture(configured=True) as f:
        f.select.side_effect = DirectoryError(code)
        with pytest.raises(DirectoryError, match=code):
            f.resolve()
        assert f.select.await_args.args[3] == 'cloud'
        assert f.select.await_args.kwargs['legacy_if_unmigrated'] is False


def test_configured_global_model_keeps_exact_id_and_does_not_check_legacy_defaults():
    with DefaultFixture(model_id=CAPTION, explicit=True) as f:
        assert f.resolve() is f.model
        assert f.select.await_args.kwargs['model_id'] == CAPTION
        f.ambiguity.assert_not_awaited()
        f.conn.execute.assert_not_awaited()


def test_nonmanaged_preserves_legacy_default_and_missing_default_error():
    with DefaultFixture() as f:
        assert f.resolve(False) is f.model
        assert f.select.await_args.kwargs['legacy_if_unmigrated'] is True
        f.conn.execute.assert_not_awaited()
        f.select.side_effect = DirectoryError('MODEL_DEFAULT_REQUIRED', 422)
        with pytest.raises(DirectoryError, match='MODEL_DEFAULT_REQUIRED'):
            f.resolve(False)


class QueueFixture:
    def __init__(self, *, managed=True, schema=True, registry=True, created=1, model=None):
        self.stack = ExitStack()
        self.session = MagicMock()
        self.events = []
        self.schema = schema
        self.registry = registry
        self.managed = managed
        self.model = model
        self.summary = SimpleNamespace(created=created, already_queued_or_running=1-created,
                                       already_completed=0, run_ids=(UUID(int=55),),
                                       created_run_ids=(UUID(int=55),) if created else ())
        self.snapshot = fixture()[1].task_snapshot()

    def __enter__(self):
        @asynccontextmanager
        async def session_factory():
            yield self.session

        @asynccontextmanager
        async def begin():
            self.events.append('begin')
            try:
                yield
            except BaseException:
                self.events.append('rollback')
                raise
            else:
                self.events.append('commit')

        self.session.begin = begin
        db = SimpleNamespace(session_factory=session_factory, probe=AsyncMock())
        self.stack.enter_context(patch.object(switch, 'get_database_manager', return_value=db))
        self.stack.enter_context(patch.object(switch, '_managed_infrastructure_active', return_value=self.managed))
        self.stack.enter_context(patch.object(switch, 'get_settings', return_value=object()))
        self.stack.enter_context(patch.object(switch, 'caption_snapshot', return_value=self.snapshot))
        def mock(name, **kw):
            return self.stack.enter_context(patch.object(switch, name, new_callable=AsyncMock, **kw))
        self.enqueue = mock('enqueue_registered_live_batch', return_value=self.summary)
        self.vector = mock('vector_schema_ready', return_value=self.schema)
        self.registry_check = mock('registry_ready', return_value=self.registry)
        self.select_default = mock('resolve_global_default_vlm', return_value=self.model)
        self.select_explicit = mock('select_business')
        self.resolve_snapshot = mock('resolve_locked_model')
        self.write = mock('write_caption_snapshots')
        self.register = mock('register_live_batch')
        self.attach = mock('attach_batch_documents')
        self.auto = mock('record_auto_index_requests')
        mock('embedding_schema_ready', return_value=False)
        return self

    def __exit__(self, *args):
        self.stack.close()

    def enqueue_run(self, **kwargs):
        return asyncio.run(switch._enqueue_durable('a'*32, **kwargs))


def test_managed_parser_only_queues_without_caption_snapshot():
    with QueueFixture() as f:
        assert f.enqueue_run()['created'] == 1
        assert f.events == ['begin', 'commit']
        assert f.select_default.await_args.kwargs['allow_parser_only'] is True
        f.write.assert_not_awaited()


@pytest.mark.parametrize('code', ['MODEL_DEFAULT_REQUIRED', 'MODEL_DISABLED', 'MODEL_VERIFICATION_REQUIRED',
                                  'PROVIDER_DISABLED', 'GLOBAL_DEFAULTS_MIGRATION_REQUIRED'])
def test_managed_default_error_rolls_back_instead_of_parser_only(code):
    with QueueFixture() as f:
        f.select_default.side_effect = DirectoryError(code)
        with pytest.raises(DirectoryError, match=code):
            f.enqueue_run(auto_index_upload=object(), kb_id=UUID(int=9))
        assert f.events == ['begin', 'rollback']
        f.write.assert_not_awaited()
        f.auto.assert_not_awaited()


def test_managed_valid_default_persists_internal_caption_snapshot():
    with QueueFixture(model=fixture()[1]) as f:
        f.enqueue_run()
        assert f.events == ['begin', 'commit']
        f.write.assert_awaited_once_with(f.session, f.summary.run_ids, f.snapshot)
        assert f.snapshot['registry_id'] == str(CAPTION)


@pytest.mark.parametrize('managed', [False, True])
def test_explicit_caption_requires_snapshot_schema(managed):
    with QueueFixture(managed=managed, schema=False) as f:
        with pytest.raises(DirectoryError, match='MODEL_DISPATCH_MIGRATION_REQUIRED'):
            f.enqueue_run(model_config=f.snapshot)
        assert f.events == ['begin', 'rollback']
        f.select_default.assert_not_awaited()
        f.write.assert_not_awaited()


def test_managed_missing_snapshot_schema_fails_even_without_selection():
    with QueueFixture(schema=False) as f:
        with pytest.raises(DirectoryError, match='MODEL_DISPATCH_MIGRATION_REQUIRED'):
            f.enqueue_run()
        assert f.events == ['begin', 'rollback']


def test_unmanaged_pre_dispatch_schema_legacy_compatibility_is_unchanged():
    with QueueFixture(managed=False, schema=False) as f:
        f.enqueue_run()
        assert f.events == ['begin', 'commit']
        f.select_default.assert_not_awaited()
        f.write.assert_not_awaited()


def test_explicit_snapshot_registry_absence_still_calls_pinned_resolver_and_rolls_back():
    with QueueFixture(registry=False) as f:
        f.resolve_snapshot.side_effect = ModelError('MODEL_REGISTRY_MIGRATION_REQUIRED')
        with pytest.raises(ModelError, match='MODEL_REGISTRY_MIGRATION_REQUIRED'):
            f.enqueue_run(model_config=f.snapshot)
        f.resolve_snapshot.assert_awaited_once_with(f.session, f.resolve_snapshot.await_args.args[1],
            f.snapshot, 'vlm_caption', lock=True, affected_operation='upload_caption')
        f.select_explicit.assert_not_awaited()
        f.select_default.assert_not_awaited()
        f.write.assert_not_awaited()
        assert f.events == ['begin', 'rollback']


def test_explicit_snapshot_is_rechecked_and_preserved_not_replaced():
    with QueueFixture() as f:
        original = deepcopy(f.snapshot)
        f.enqueue_run(model_config=f.snapshot)
        f.select_explicit.assert_awaited_once()
        f.resolve_snapshot.assert_awaited_once()
        f.select_default.assert_not_awaited()
        f.write.assert_awaited_once_with(f.session, f.summary.run_ids, original)
        assert f.snapshot == original and f.events == ['begin', 'commit']


def test_idempotent_enqueue_never_selects_or_rewrites_historical_snapshot():
    with QueueFixture(created=0) as f:
        assert f.enqueue_run(model_config=f.snapshot)['created'] == 0
        f.vector.assert_not_awaited()
        f.select_default.assert_not_awaited()
        f.resolve_snapshot.assert_not_awaited()
        f.write.assert_not_awaited()


@pytest.mark.parametrize('kwargs', [{'model_config': {'registry_id': str(CAPTION)}}, {'kb_id': UUID(int=9)}])
def test_legacy_scheduler_cannot_discard_explicit_business_binding(kwargs):
    with patch.object(switch, 'get_execution_mode', return_value='legacy'), \
         patch.object(switch, '_enqueue_durable', new_callable=AsyncMock) as enqueue:
        with pytest.raises(HTTPException) as exc:
            asyncio.run(switch.schedule_uploaded_batch(None, 'a'*32, **kwargs))
        assert exc.value.status_code == 409
        assert exc.value.detail == 'MODEL_SELECTION_REQUIRES_DURABLE_MODE'
        enqueue.assert_not_awaited()


def test_mixed_enqueue_never_backfills_an_existing_parser_only_run():
    with QueueFixture(model=fixture()[1]) as f:
        old_run = UUID(int=54)
        f.summary.run_ids = (old_run, *f.summary.created_run_ids)
        f.summary.already_queued_or_running = 1
        f.enqueue_run()
        f.write.assert_awaited_once_with(f.session, f.summary.created_run_ids, f.snapshot)
        assert old_run not in f.write.await_args.args[1]


def test_queue_summary_identifies_only_newly_inserted_runs():
    batch_id, doc_id, src_id = UUID(int=101), UUID(int=102), UUID(int=103)
    occurrences = [SimpleNamespace(id=UUID(int=110+i), position=i, status='local_registered',
                                   document_id=doc_id) for i in range(2)]
    ids = tuple(queue.stable_live_run_id(batch_id, o.id) for o in occurrences)
    session = MagicMock()
    batch_result = MagicMock()
    batch_result.scalar_one_or_none.return_value = SimpleNamespace(status='local_registered', total_documents=2)
    occurrences_result = MagicMock()
    occurrences_result.scalars.return_value.all.return_value = occurrences
    results = [batch_result, occurrences_result]
    for i, occ in enumerate(occurrences):
        insert = MagicMock(rowcount=i)
        selected = MagicMock()
        selected.scalar_one.return_value = SimpleNamespace(document_id=doc_id,
            processing_fingerprint=queue.UNPINNED_PREFIX + occ.id.hex, reuse_eligible=False,
            status='queued', pipeline_version=queue.PIPELINE_VERSION)
        results.extend([insert, selected])
    session.execute = AsyncMock(side_effect=results)
    session.get = AsyncMock(side_effect=[SimpleNamespace(id=doc_id, source_file_id=src_id), object()] * 2)
    session.flush = AsyncMock()
    result = asyncio.run(queue.enqueue_registered_live_batch(session, batch_id=batch_id, max_attempts=3))
    assert result.created == 1 and result.already_queued_or_running == 1
    assert result.run_ids == ids and result.created_run_ids == (ids[1],)


def test_legacy_configured_default_still_resolves_when_valid():
    with DefaultFixture(configured=True) as f:
        assert f.resolve() is f.model
        assert f.select.await_args.args[3] == 'cloud'


def test_structured_unavailable_error_is_not_downgraded_by_scheduler():
    with QueueFixture() as f, patch.object(switch, 'get_execution_mode', return_value='durable'):
        err = ModelUnavailableError('MODEL_DISABLED', model_id=CAPTION, provider_id='local',
            capability='vlm_caption', affected_operation='upload_caption')
        f.select_default.side_effect = err
        with pytest.raises(HTTPException) as exc:
            asyncio.run(switch.schedule_uploaded_batch(None, 'a'*32))
        assert exc.value.status_code == 409 and exc.value.detail == err.to_detail()
        assert f.events == ['begin', 'rollback']
        f.write.assert_not_awaited()
