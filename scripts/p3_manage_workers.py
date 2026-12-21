"""Manage one background supervisor and two lease-fenced P3 Workers.

Control/state files live under logs/runtime/p3-workers. Only the supervisor
terminates children it actually launched. Planned stop disables both slots
before either child exits; a crashed supervisor's children retire themselves.
"""
from __future__ import annotations

import argparse
import asyncio
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from app.core.process_identity import identity_alive, process_identity


def now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def write_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=True, indent=2), encoding="utf-8")
    for attempt in range(20):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.02)


@contextmanager
def exclusive_file(path, timeout=0):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        deadline = time.monotonic() + timeout
        while True:
            try:
                stream.seek(0)
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise RuntimeError("WORKER_MANAGER_ALREADY_LOCKED")
                time.sleep(0.1)
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_UN)


@dataclass
class Config:
    runtime: Path = ROOT / "logs/runtime/p3-workers"
    python: str = sys.executable
    lease_seconds: int = 90
    poll_seconds: float = 5.0
    restart_seconds: float = 2.0

    @property
    def state_path(self):
        return self.runtime / "state.json"


async def database_status(*, require_schema=False):
    from sqlalchemy import text
    from app.db.session import get_database_manager
    from scripts.p3_run_worker import GPU_LOCK_KEY
    from app.services.p3_schema_compatibility import require_lease_schema
    db = get_database_manager()
    try:
        await db.probe()
        async with db.session_factory() as session:
            await session.execute(text("SET TRANSACTION READ ONLY"))
            if require_schema:
                await require_lease_schema(session)
            active = (await session.execute(text(
                "SELECT count(*) FROM processing_runs WHERE status IN ('queued','running')"
            ))).scalar_one()
            held = (await session.execute(text(
                "SELECT EXISTS(SELECT 1 FROM pg_locks WHERE locktype='advisory' "
                "AND database=(SELECT oid FROM pg_database WHERE datname=current_database()) "
                "AND classid=:high AND objid=:low AND granted)"
            ), {"high": GPU_LOCK_KEY >> 32, "low": GPU_LOCK_KEY & 0xffffffff})).scalar_one()
            return {"active_jobs": active, "gpu_guard_held": held}
    finally:
        await db.dispose()


def status(config):
    state = read_json(config.state_path)
    alive = identity_alive(state.get("supervisor"))
    result = {**state, "supervisor_alive": alive, "runtime_directory": str(config.runtime)}
    result.setdefault("state", "stopped")
    for worker in result.get("workers", {}).values():
        worker["alive"] = identity_alive(worker.get("launcher"))
    return result


def group_ready(state):
    workers = list(state.get("workers", {}).values())
    return (state.get("supervisor_alive") and state.get("state") == "running"
            and len(workers) == 2 and all(worker.get("alive") for worker in workers)
            and sorted(worker["phase"] for worker in workers) == ["active", "standby"])


class Supervisor:
    def __init__(self, config, *, worker_command=None, preflight=None):
        self.config = config
        self.generation = uuid4().hex
        self.stop_file = config.runtime / (self.generation + ".stop")
        self.identity = process_identity(os.getpid())
        self.worker_command = worker_command or self.default_command
        self.preflight = preflight or self.default_preflight
        self.children = {}
        self.streams = {}
        self.failures = {slot: 0 for slot in ("A", "B")}
        self.restart_at = {slot: 0 for slot in ("A", "B")}
        self.desired = True
        self._last_payload = None
        self._last_save = 0
        self.state = {"version": 1, "generation": self.generation, "state": "starting",
                      "supervisor": self.identity, "started_at": now(), "workers": {},
                      "planned_stop": False, "events": []}

    @staticmethod
    def default_preflight():
        observed = asyncio.run(database_status(require_schema=True))
        if observed["gpu_guard_held"]:
            raise RuntimeError("UNMANAGED_WORKER: stop the existing manually launched Worker before migration")

    def default_command(self, slot, phase):
        return [self.config.python, "-u", str(ROOT / "scripts/p3_run_worker.py"),
                "--enable", "--loop", "--worker-id", f"cdp-managed-{slot}-{self.generation}",
                "--lease-seconds", str(self.config.lease_seconds),
                "--poll-seconds", str(self.config.poll_seconds),
                "--stop-file", str(self.stop_file), "--state-file", str(phase),
                "--supervisor-pid", str(self.identity["pid"]),
                "--supervisor-created", self.identity["created"]]

    def event(self, name, **details):
        item = {"event": name, "at": now(), **details}
        self.state["events"] = (self.state["events"] + [item])[-80:]
        print(json.dumps(item), flush=True)

    def save(self):
        payload = json.dumps({key: value for key, value in self.state.items() if key != "updated_at"}, sort_keys=True)
        if payload == self._last_payload and time.monotonic() - self._last_save < 5:
            return
        self.state["updated_at"] = now()
        write_json(self.config.state_path, self.state)
        self._last_payload, self._last_save = payload, time.monotonic()

    def spawn(self, slot):
        number = self.state["workers"].get(slot, {}).get("launch_count", 0) + 1
        prefix = self.config.runtime / f"{self.generation}-{slot}-{number}"
        phase = prefix.with_suffix(".phase.json")
        stdout, stderr = prefix.with_suffix(".stdout.log"), prefix.with_suffix(".stderr.log")
        streams = (stdout.open("wb"), stderr.open("wb"))
        env = os.environ.copy()
        if "CDP_EXECUTION_MODE" in env:
            env["CDP_EXECUTION_MODE"] = "durable"
        else:
            env["CDP_P3_EXECUTION_MODE"] = "durable"
        env.update(PYTHONUTF8="1", PYTHONUNBUFFERED="1")
        try:
            child = subprocess.Popen(self.worker_command(slot, phase), cwd=ROOT, env=env,
                                     stdin=subprocess.DEVNULL, stdout=streams[0], stderr=streams[1],
                                     creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        except BaseException:
            for stream in streams:
                stream.close()
            raise
        self.children[slot], self.streams[slot] = child, streams
        self.state["workers"][slot] = {
            "launcher": process_identity(child.pid), "phase": "starting", "launch_count": number,
            "restart_count": number - 1, "stdout": str(stdout), "stderr": str(stderr),
            "phase_file": str(phase), "started_at": now(),
        }
        self.event("worker_started", slot=slot, launcher_pid=child.pid, launch_count=number)

    def terminate(self, slot):
        child = self.children[slot]
        if child.poll() is not None:
            return
        # Popen's live process handle, plus its creation time, prevent PID reuse.
        if not identity_alive(self.state["workers"][slot]["launcher"]):
            raise RuntimeError("Worker process identity changed; refusing termination")
        if os.name == "nt":
            result = subprocess.run(["taskkill", "/PID", str(child.pid), "/T", "/F"],
                                    capture_output=True, timeout=20)
            if result.returncode and child.poll() is None:
                raise RuntimeError(f"Windows refused termination of managed slot {slot}")
        else:
            child.kill()
        child.wait(timeout=20)

    def begin_stop(self, force=False):
        self.desired = False
        self.stop_file.touch()
        self.state.update(state="stopping", planned_stop=True, force_stop=force)
        self.event("planned_stop_requested", force=force)
        self.save()
        if force:
            # Standby first; the common stop flag also prevents promotion.
            for slot in sorted(self.children, key=lambda key: self.state["workers"][key]["phase"] == "active"):
                self.terminate(slot)

    def tick(self):
        request = read_json(self.config.runtime / "stop-request.json")
        if (request.get("generation") == self.generation
                and (self.desired or (request.get("force") and not self.state.get("force_stop")))):
            self.begin_stop(bool(request.get("force")))
        for slot in ("A", "B"):
            child = self.children.get(slot)
            if child is not None and child.poll() is not None:
                entry = self.state["workers"][slot]
                entry.update(phase="stopped" if not self.desired else "exited", exit_code=child.returncode)
                self.event("worker_exited", slot=slot, exit_code=child.returncode, planned=not self.desired)
                for stream in self.streams.pop(slot):
                    stream.close()
                del self.children[slot]
                self.failures[slot] += 1
                delay = min(30, max(self.config.restart_seconds, self.config.poll_seconds + 1)
                            * 2 ** min(self.failures[slot] - 1, 4))
                self.restart_at[slot] = time.monotonic() + delay
                entry["restart_delay_seconds"] = delay
            if slot not in self.children and self.desired and time.monotonic() >= self.restart_at[slot]:
                self.spawn(slot)
            if slot in self.children:
                entry = self.state["workers"][slot]
                phase = read_json(Path(entry["phase_file"]))
                if phase.get("worker_id") == f"cdp-managed-{slot}-{self.generation}":
                    entry.update(phase=phase["phase"], worker_pid=phase["pid"])
        if self.desired:
            phases = [value["phase"] for value in self.state["workers"].values()]
            self.state["state"] = "running" if sorted(phases) == ["active", "standby"] else "starting"
        self.save()
        return self.desired or bool(self.children)

    def run(self):
        self.config.runtime.mkdir(parents=True, exist_ok=True)
        with exclusive_file(self.config.runtime / "supervisor.lock"):
            try:
                self.preflight()
                self.save()
                while self.tick():
                    time.sleep(0.25)
                self.state["state"] = "stopped"
                self.event("supervisor_stopped")
            except BaseException as exc:
                self.desired = False
                self.stop_file.touch()
                self.state.update(state="failed", error=f"{type(exc).__name__}: {exc}")
                for slot in list(self.children):
                    self.terminate(slot)
                raise
            finally:
                for streams in self.streams.values():
                    for stream in streams:
                        stream.close()
                self.save()


def start(config, *, timeout=60, supervisor_command=None):
    with exclusive_file(config.runtime / "launch.lock", timeout=timeout):
        existing = status(config)
        if existing["supervisor_alive"]:
            if existing["state"] == "stopping":
                raise RuntimeError("WORKERS_ARE_STOPPING")
            deadline = time.monotonic() + timeout
            while not group_ready(existing):
                if not existing["supervisor_alive"] or time.monotonic() >= deadline:
                    raise RuntimeError("WORKER_GROUP_NOT_READY: inspect supervisor and Worker logs")
                time.sleep(0.2)
                existing = status(config)
            return {**existing, "already_running": True}
        # A dead supervisor's workers watch its exact PID/creation time and exit.
        deadline = time.monotonic() + 6
        while any(identity_alive(worker.get("launcher")) for worker in existing.get("workers", {}).values()):
            if time.monotonic() >= deadline:
                raise RuntimeError("ORPHAN_WORKERS_STILL_RUNNING: refusing duplicate launch")
            time.sleep(0.2)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        out = config.runtime / f"supervisor-{stamp}.stdout.log"
        err = config.runtime / f"supervisor-{stamp}.stderr.log"
        command = supervisor_command or [config.python, "-u", str(Path(__file__).resolve()),
            "supervise", "--runtime-dir", str(config.runtime), "--python", config.python,
            "--lease-seconds", str(config.lease_seconds), "--poll-seconds", str(config.poll_seconds)]
        with out.open("wb") as stdout, err.open("wb") as stderr:
            child = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                                     creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            current = status(config)
            if group_ready(current):
                return {**current, "already_running": False, "supervisor_stdout": str(out), "supervisor_stderr": str(err)}
            if child.poll() is not None:
                raise RuntimeError(f"WORKER_SUPERVISOR_START_FAILED: {err}; {current.get('error', '')}")
            time.sleep(0.2)
        raise TimeoutError(f"Worker readiness timed out; inspect {out} and {err}")


def stop(config, *, force=False, timeout=30, probe=None):
    with exclusive_file(config.runtime / "launch.lock", timeout=timeout):
        current = status(config)
        try:
            observed = (probe or (lambda: asyncio.run(database_status())))()
        except Exception:
            if not force or not current["supervisor_alive"]:
                raise
            # Explicit force can always stop this supervisor's own children.
            observed = {"active_jobs": None, "gpu_guard_held": False}
        if not force and observed["active_jobs"]:
            raise RuntimeError("ACTIVE_DURABLE_JOBS: wait for completion or explicitly use --force")
        if not current["supervisor_alive"]:
            if observed["gpu_guard_held"]:
                raise RuntimeError("UNMANAGED_WORKER: stop the old project Worker before stopping dependencies")
            return {**current, "already_stopped": True}
        write_json(config.runtime / "stop-request.json", {
            "generation": current["generation"], "force": force, "requested_at": now(),
        })
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            current = status(config)
            if not current["supervisor_alive"] and not any(
                worker["alive"] for worker in current.get("workers", {}).values()):
                return {**current, "already_stopped": False}
            time.sleep(0.2)
        raise TimeoutError("Workers are draining; dependencies remain running. Inspect status or explicitly use --force")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["start", "supervise", "status", "stop", "check-stop"])
    parser.add_argument("--runtime-dir", type=Path, default=Config.runtime)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--lease-seconds", type=int, default=None)
    parser.add_argument("--poll-seconds", type=float, default=None)
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.lease_seconds is None or args.poll_seconds is None:
        from app.core.config import get_settings
        cfg_settings = get_settings()
        if args.lease_seconds is None:
            args.lease_seconds = cfg_settings.WORKER_LEASE_SECONDS
        if args.poll_seconds is None:
            args.poll_seconds = cfg_settings.WORKER_POLL_SECONDS
    if not 30 <= args.lease_seconds <= 3600 or not 0.5 <= args.poll_seconds <= 3600:
        parser.error("Invalid worker lease/poll interval")
    config = Config(args.runtime_dir.resolve(), args.python, args.lease_seconds, args.poll_seconds)
    try:
        if args.action == "supervise":
            Supervisor(config).run()
            return 0
        if args.action == "status":
            result = status(config)
        elif args.action == "start":
            result = start(config, timeout=args.timeout)
        elif args.action == "stop":
            result = stop(config, force=args.force, timeout=args.timeout)
        else:
            try:
                result = asyncio.run(database_status())
            except Exception:
                if not args.force or not status(config)["supervisor_alive"]:
                    raise
                result = {"active_jobs": None, "gpu_guard_held": False, "database_unavailable": True}
            if not args.force and result["active_jobs"]:
                raise RuntimeError("ACTIVE_DURABLE_JOBS: stopping is refused")
            if result["gpu_guard_held"] and not status(config)["supervisor_alive"]:
                raise RuntimeError("UNMANAGED_WORKER: migrate the manually launched Worker first")
        print(json.dumps(result), flush=True)
        return 0
    except Exception as exc:
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}), flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
