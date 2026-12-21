"""Best effort telemetry for actual provider attempts."""
import asyncio
import logging
import re
from time import perf_counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from app.db.session import get_database_manager

_log = logging.getLogger(__name__)
_context = ContextVar("model_calls", default={})
_ids = ("provider_id", "provider_name", "model_id", "model_name", "actor_id", "job_id",
        "resource_id", "agent_node_id", "logical_id", "batch_id", "attempt_id")
_tokens = ("input_tokens", "output_tokens", "total_tokens", "cached_input_tokens", "reasoning_tokens", "ttft_ms")
_columns = (*_ids, *_tokens, "called_at", "purpose", "verification", "success",
            "latency_ms", "retry_count", "estimated", "error_code")
# Keep the business identity even if a capability is later archived. Never
# join across providers or infer an identity from a display name.
_values = {k: ":" + k for k in _columns}
_values["model_id"] = """COALESCE((SELECT identity_id::text FROM public.model_registry
    WHERE id=CAST(:registry_id AS uuid) AND provider_id=CAST(:provider_id AS varchar)), :model_id)"""
_insert = text(f"INSERT INTO public.model_calls ({', '.join(_columns)}) "
               f"VALUES ({', '.join(_values.values())}) ON CONFLICT DO NOTHING")


@contextmanager
def call_context(**fields):
    values = {**_context.get(), **fields}
    values.setdefault("logical_id", str(uuid4()))
    token = _context.set(values)
    try:
        yield values["logical_id"]
    finally:
        _context.reset(token)


def _identity(value):
    if isinstance(value, (UUID, str, int)):
        label = str(value)
        if (0 < len(label) <= 256 and label.isprintable()
                and not re.search(r"(?i)authorization|bearer\s|api[-_ ]?key|sk-[a-z0-9]{8}|://", label)):
            return label
    return None


def _row(fields):
    row = {k: _identity(fields.get(k)) for k in _ids}
    if not row["provider_name"]:
        from app.schemas.providers import PROVIDERS
        template = PROVIDERS.get(row["provider_id"])
        if template:
            row["provider_name"] = template.label
    for key in ("logical_id", "attempt_id"):
        row[key] = row[key] or str(uuid4())
    for key in _tokens:
        value = fields.get(key)
        row[key] = value if type(value) is int and 0 <= value < 2**63 else None
    for key in ("success", "estimated", "verification"):
        row[key] = fields.get(key) is True
    code = fields.get("error_code")
    row["error_code"] = code if code and re.fullmatch(r"[A-Za-z0-9_]{1,80}", code) else None
    purpose = fields.get("purpose")
    row["purpose"] = purpose if purpose and re.fullmatch(r"[a-z0-9_]{1,64}", purpose) else "unknown"
    row["retry_count"] = max(0, int(fields.get("retry_count") or 0))
    latency = fields.get("latency_ms")
    row["latency_ms"] = max(0, round(latency)) if latency is not None else None
    row["called_at"] = fields.get("called_at") or (
        datetime.now(timezone.utc) - timedelta(milliseconds=row["latency_ms"] or 0))
    return row


async def _write(engine, row):
    # Preserve bootstrap creator and role without sharing a pool across event loops.
    private = create_async_engine(engine.url, pool=engine.pool.recreate(), hide_parameters=True)
    try:
        async with private.begin() as connection:
            try:
                registry_id = UUID(row["model_id"]) if row["model_id"] else None
            except ValueError:
                registry_id = None
            await connection.execute(_insert, {**row, "registry_id": registry_id})
    finally:
        await private.dispose()


async def record_call_async(**fields):
    try:
        fields = {**_context.get(), **fields}
        if _context.get().get("workflow_execution_id"):
            fields["agent_node_id"] = _context.get()["workflow_execution_id"]
            # The HTTP boundary records its own transport retry index, including zero.
            fields["retry_count"] = max(fields.get("retry_count") or 0, _context.get().get("output_retry", 0))
        manager = fields.pop("manager", None)
        if manager is None:
            if not get_database_manager.cache_info().currsize:
                _log.warning("model_call_storage_unbound")
                return
            manager = get_database_manager()
        await asyncio.wait_for(_write(getattr(manager, "engine", manager), _row(fields)), timeout=2)
    except Exception as exc:
        _log.warning("model_call_write_failed kind=%s", type(exc).__name__)


def record_call(**fields):
    try:
        values = {**_context.get(), **fields}
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            asyncio.run(record_call_async(**values))
        else:
            with ThreadPoolExecutor(max_workers=1) as executor:
                executor.submit(asyncio.run, record_call_async(**values)).result()
    except Exception as exc:
        _log.warning("model_call_write_failed kind=%s", type(exc).__name__)


def call_provider():
    return _context.get().get("provider_id") or "unknown"


class ProviderAttempt:
    """Keep only response metadata, after validating the provider result."""

    def __init__(self, *, capture_only=False, **fields):
        self.fields = fields
        self.capture_only = capture_only
        self.started = perf_counter()

    def received(self, response):
        if response.status_code != 200:
            self.fields["error_code"] = f"HTTP_{response.status_code}"

    def usage(self, data):
        usage = data.get("usage") if isinstance(data, dict) else None
        if isinstance(usage, dict):
            from app.services.model_attempt import token_fields
            self.fields.update(token_fields(usage))

    def _finish(self, error):
        self.fields["latency_ms"] = (perf_counter() - self.started) * 1000
        self.fields["success"] = error is None and "error_code" not in self.fields
        if error:
            self.fields.setdefault("error_code", type(error).__name__)
        return self.fields

    def __enter__(self):
        return self

    def __exit__(self, kind, error, traceback):
        if not self.capture_only:
            record_call(**self._finish(error))

    async def __aenter__(self):
        return self

    async def __aexit__(self, kind, error, traceback):
        await record_call_async(**self._finish(error))
