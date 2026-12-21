from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock, patch

from scripts.p3_run_worker import acquire_gpu_guard, GPU_LOCK_KEY
from app.services.p3_schema_compatibility import revision_has_leases


class WorkerStandbyTests(IsolatedAsyncioTestCase):
    async def test_loop_waits_for_exclusive_guard_without_exiting(self):
        connection = SimpleNamespace(
            execute=AsyncMock(side_effect=[Mock(scalar_one=Mock(return_value=False)),
                                          Mock(scalar_one=Mock(return_value=True))]),
            commit=AsyncMock(),
        )
        with patch('scripts.p3_run_worker.asyncio.sleep', AsyncMock()) as pause:
            await acquire_gpu_guard(connection, SimpleNamespace(loop=True, poll_seconds=5))
        pause.assert_awaited_once_with(5)
        self.assertEqual(2, connection.commit.await_count)
        self.assertEqual({'key': GPU_LOCK_KEY}, connection.execute.call_args.args[1])

    async def test_once_refuses_overlapping_gpu_execution(self):
        connection = SimpleNamespace(execute=AsyncMock(return_value=Mock(
            scalar_one=Mock(return_value=False))), commit=AsyncMock())
        with self.assertRaisesRegex(RuntimeError, 'ALREADY_RUNNING'):
            await acquire_gpu_guard(connection, SimpleNamespace(loop=False, poll_seconds=5))

    async def test_known_additive_chunk_schema_remains_compatible(self):
        self.assertTrue(revision_has_leases('20261124_0002'))
        self.assertTrue(revision_has_leases('20261124_0003'))
        self.assertFalse(revision_has_leases('20261124_0001'))
