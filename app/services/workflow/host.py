"""Own only explicitly submitted, newly committed runs. No queue scanning or recovery retries."""
import asyncio
import json
from contextlib import asynccontextmanager, suppress
import logging
import os
import re

from fastapi import HTTPException

from app.schemas.dynamic_configuration import ConfigurationError
from app.services import model_egress
from app.services.private_assets import Unauthorized
from app.services.model_registry import ModelError
from .configuration import safe_error
from .interfaces import Halt
from .policies._model import OutputError
from .runtime import Runtime

log = logging.getLogger(__name__)


def public_code(exc):
    if isinstance(exc, TimeoutError):
        return "WORKFLOW_TIMEOUT"
    if isinstance(exc, ConfigurationError) and str(exc) == model_egress.DENIED:
        return model_egress.DENIED
    if isinstance(exc, ModelError):
        return safe_error(exc)
    if isinstance(exc, Halt) and re.fullmatch(r"[A-Z0-9_]{1,80}", str(exc)):
        return str(exc)
    if isinstance(exc, (HTTPException, Unauthorized)):
        return "ACCESS_OR_STATE_CHANGED"
    if isinstance(exc, OutputError):
        return "WORKFLOW_INVALID_OUTPUT"
    return "WORKFLOW_EXECUTION_FAILED"


async def execute(runtime, adapter):
    if getattr(runtime.snapshot, "graph_version", None) == "s8.2":
        from .agents.orchestrator import Orchestrator
        await Orchestrator(runtime).run()
    else:
        from .graph import Workflow
        await Workflow(runtime, adapter).run()


class Host:
    def __init__(self, adapter, *, concurrency=2, timeout=600, heartbeat=30, factory=Runtime):
        if concurrency < 1 or timeout <= 0 or not 0 < heartbeat < 900:
            raise ValueError("INVALID_WORKFLOW_LIMITS")
        self.adapter = adapter
        self.factory = factory
        self.timeout, self.heartbeat = timeout, heartbeat
        self.slots = asyncio.Semaphore(concurrency)
        self.tasks = {}
        self.closed = False

    @property
    def available(self):
        return self.adapter is not None and not self.closed

    def submit(self, ticket):
        if not self.available or ticket.run_id in self.tasks:
            return False
        task = asyncio.create_task(self._run(ticket))
        self.tasks[ticket.run_id] = task
        task.add_done_callback(lambda _: self.tasks.pop(ticket.run_id, None))
        return True

    def cancel(self, run_id):
        task = self.tasks.get(run_id)
        if task:
            task.cancel()

    async def _watch(self, runtime):
        while True:
            await asyncio.sleep(self.heartbeat)
            await runtime.heartbeat()

    async def _run(self, ticket):
        runtime = self.factory(ticket)
        started = False
        try:
            async with self.slots:
                await runtime.start()
                started = True
                tasks = [asyncio.create_task(execute(runtime, self.adapter)), asyncio.create_task(self._watch(runtime))]
                try:
                    agents = getattr(getattr(runtime, "snapshot", None), "graph_version", None) == "s8.2"
                    async with asyncio.timeout(min(self.timeout, 300) if agents else self.timeout):
                        ready, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                        for task in ready:
                            task.result()
                finally:
                    # Fence any provider that swallows cancellation and returns a late result.
                    runtime.stopped = True
                    for task in tasks:
                        task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
        except asyncio.CancelledError:
            if started:
                with suppress(Exception):
                    await runtime.fail("EXECUTION_INTERRUPTED")
            raise
        except Exception as exc:
            code = public_code(exc)
            if isinstance(exc, OutputError):
                log.warning("workflow_output_rejected run=%s execution=%s node=%s diagnostic=%s",
                            ticket.run_id, getattr(runtime, "current", None), getattr(runtime, "key", None),
                            json.dumps(exc.diagnostic))
            log.warning("workflow_execution_stopped run=%s code=%s", ticket.run_id, code)
            # A failed start can mean another owner won the DB transition.
            if started:
                try:
                    await runtime.fail(code)
                except Exception:
                    log.warning("workflow_terminal_write_unavailable run=%s", ticket.run_id)

    async def close(self):
        self.closed = True
        pending = list(self.tasks.values())
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)


def _load_adapter():
    target = os.getenv("CDP_DEPLOYMENT_TARGET")
    if target == "production":
        enabled = (os.getenv("CDP_DATABASE_BOOTSTRAP") == "1"
                   and os.getenv("CDP_PRODUCTION_WORKFLOW_EXECUTOR_ENABLED") == "1")
    else:
        enabled = target == "development" and os.getenv("CDP_WORKFLOW_EXECUTOR_ENABLED") == "1"
    if not enabled:
        return None
    try:
        from .adapter import ServiceAdapter
        from .graph import Workflow
        Workflow.graph()
        return ServiceAdapter()
    except Exception as exc:
        # History and cancellation remain available if the optional executor cannot start.
        log.error("workflow_executor_unavailable cause=%s", type(exc).__name__)
        return None


@asynccontextmanager
async def workflow_host(app):
    host = Host(_load_adapter())
    app.state.workflow_host = host
    try:
        yield host
    finally:
        await host.close()
