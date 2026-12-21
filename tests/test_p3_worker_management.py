import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock, patch

from app.core.process_identity import identity_alive, process_identity
from scripts import p3_manage_workers as management
from scripts.p3_run_worker import acquire_gpu_guard


class ManagementTests(TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.config = management.Config(runtime=Path(self.temp.name))

    def test_pid_creation_time_is_required(self):
        own = process_identity(os.getpid())
        self.assertTrue(identity_alive(own))
        self.assertFalse(identity_alive({**own, "created": "reused-pid"}))

    def test_status_does_not_create_runtime_files(self):
        self.config.runtime = self.config.runtime / "absent"
        result = management.status(self.config)
        self.assertFalse(result["supervisor_alive"])
        self.assertFalse(self.config.runtime.exists())

    def test_running_supervisor_is_reused_without_launching_children(self):
        identity = process_identity(os.getpid())
        management.write_json(self.config.state_path, {"state": "running", "supervisor": identity,
            "workers": {"A": {"launcher": identity, "phase": "active"},
                        "B": {"launcher": identity, "phase": "standby"}}})
        with patch.object(management.subprocess, "Popen") as spawn:
            result = management.start(self.config)
        self.assertTrue(result["already_running"])
        spawn.assert_not_called()

    def test_repeated_start_waits_for_a_dead_slot_to_recover_without_duplication(self):
        degraded = {"supervisor_alive": True, "state": "running", "workers": {
            "A": {"alive": False, "phase": "active"}, "B": {"alive": True, "phase": "standby"}}}
        recovered = {**degraded, "workers": {
            "A": {"alive": True, "phase": "standby"}, "B": {"alive": True, "phase": "active"}}}
        with patch.object(management, "status", side_effect=[degraded, recovered]), \
             patch.object(management.subprocess, "Popen") as spawn, \
             patch.object(management.time, "sleep"):
            self.assertTrue(management.start(self.config)["already_running"])
        spawn.assert_not_called()

    def test_active_jobs_refuse_stop_before_any_request_file_is_written(self):
        with self.assertRaisesRegex(RuntimeError, "ACTIVE_DURABLE_JOBS"):
            management.stop(self.config, probe=lambda: {"active_jobs": 1, "gpu_guard_held": False})
        self.assertFalse((self.config.runtime / "stop-request.json").exists())

    def test_unmanaged_worker_refuses_dependency_shutdown(self):
        with self.assertRaisesRegex(RuntimeError, "UNMANAGED_WORKER"):
            management.stop(self.config, force=True, probe=lambda: {"active_jobs": 0, "gpu_guard_held": True})

    def test_supervisor_singleton_lock_is_exclusive(self):
        with management.exclusive_file(self.config.runtime / "lock"):
            with self.assertRaisesRegex(RuntimeError, "ALREADY_LOCKED"):
                with management.exclusive_file(self.config.runtime / "lock"):
                    self.fail("Duplicate supervisor acquired the lock")

    def test_force_escalates_an_existing_drain_without_respawning(self):
        supervisor = management.Supervisor(self.config, preflight=lambda: None)
        supervisor.desired = False
        supervisor.state.update(state="stopping", force_stop=False)
        supervisor.state["workers"]["A"] = {"phase": "active", "phase_file": str(self.config.runtime/'phase.json')}
        supervisor.children["A"] = Mock(poll=Mock(return_value=None))
        management.write_json(self.config.runtime/'stop-request.json', {
            "generation": supervisor.generation, "force": True,
        })
        with patch.object(supervisor, "terminate") as terminate, patch.object(supervisor, "spawn") as spawn:
            supervisor.tick()
        terminate.assert_called_once_with("A")
        spawn.assert_not_called()
        self.assertTrue(supervisor.state["force_stop"])

    def test_force_can_stop_owned_workers_when_database_is_unavailable(self):
        initial = {"supervisor_alive": True, "generation": "fixture", "workers": {}}
        final = {"supervisor_alive": False, "workers": {}, "state": "stopped"}
        with patch.object(management, "status", side_effect=[initial, final]):
            result = management.stop(self.config, force=True, probe=Mock(side_effect=ConnectionError()))
        self.assertEqual("stopped", result["state"])
        self.assertTrue(management.read_json(self.config.runtime/'stop-request.json')["force"])


class PlannedStopTests(IsolatedAsyncioTestCase):
    async def test_standby_does_not_attempt_takeover_after_planned_stop(self):
        with TemporaryDirectory() as temp:
            stop_file = Path(temp) / "stop"
            async def pause(_): stop_file.touch()
            connection = SimpleNamespace(
                execute=AsyncMock(return_value=Mock(scalar_one=Mock(return_value=False))),
                commit=AsyncMock(),
            )
            args = SimpleNamespace(loop=True, poll_seconds=0.5, stop_file=stop_file)
            with patch("scripts.p3_run_worker.asyncio.sleep", side_effect=pause):
                acquired = await acquire_gpu_guard(connection, args)
            self.assertFalse(acquired)
            self.assertEqual(1, connection.execute.await_count)

    async def test_active_lock_is_released_if_stop_arrives_during_acquisition(self):
        with TemporaryDirectory() as temp:
            stop_file = Path(temp) / "stop"
            async def acquire(*_args, **_kwargs):
                stop_file.touch()
                return Mock(scalar_one=Mock(return_value=True))
            connection = SimpleNamespace(execute=AsyncMock(side_effect=acquire), commit=AsyncMock())
            args = SimpleNamespace(loop=True, poll_seconds=0.5, stop_file=stop_file)
            self.assertFalse(await acquire_gpu_guard(connection, args))
            self.assertEqual(2, connection.execute.await_count)
