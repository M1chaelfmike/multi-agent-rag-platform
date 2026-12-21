"""Attempt instrumentation shared by live HTTP boundaries."""
import asyncio
from contextlib import asynccontextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from time import perf_counter
from uuid import uuid4

from app.services.model_calls import record_call_async
from app.services.model_registry import ModelError
from app.schemas.providers import PROVIDERS

_checked = ContextVar("checked_provider_attempt", default=None)


def model_fields(model):
    return dict(provider_id=model.provider, model_id=model.registry_id, model_name=model.model,
                purpose=model.purpose, verification=model.verify_once)


def token_fields(usage):
    usage = usage if hasattr(usage, "get") else {}
    prompt = usage.get("prompt_tokens_details")
    completion = usage.get("completion_tokens_details")
    cached = prompt.get("cached_tokens") if isinstance(prompt, dict) else None
    reasoning = completion.get("reasoning_tokens") if isinstance(completion, dict) else None
    return dict(cached_input_tokens=usage.get("prompt_cache_hit_tokens", cached),
                reasoning_tokens=usage.get("reasoning_tokens", reasoning),
                input_tokens=usage.get("prompt_tokens", usage.get("input_tokens")),
                output_tokens=usage.get("completion_tokens", usage.get("output_tokens")),
                total_tokens=usage.get("total_tokens"))


@asynccontextmanager
async def collect_attempts():
    # Flush only after leaving the provider deadline and releasing its slot.
    pending = []
    try:
        yield pending
    finally:
        for row in pending:
            await record_call_async(**row)


@asynccontextmanager
async def checked_attempt(before_send, *, retry_count):
    """Fence a single billable send after slot acquisition and include output validation in its metric."""
    async with collect_attempts() as rows:
        token = _checked.set((before_send, rows))
        try:
            yield
        except (ModelError, asyncio.CancelledError) as exc:
            for row in rows:
                row.update(success=False, error_code=str(exc) if isinstance(exc, ModelError) else "CHAT_CANCELLED")
            raise
        finally:
            _checked.reset(token)
            for row in rows:
                row["retry_count"] = retry_count


@asynccontextmanager
async def attempt(*, pending=None, **fields):
    if checked := _checked.get():
        before_send, pending = checked
        if pending:
            raise ModelError("MODEL_ATTEMPT_ALREADY_SENT")
        await before_send()
    template = PROVIDERS.get(fields.get("provider_id"))
    called_at = datetime.now(timezone.utc)
    started = perf_counter()
    result = {}
    success = False
    try:
        yield result
        success = not result.get("error")
    finally:
        row = dict(**fields, provider_name=template.label if template else None,
                   batch_id=result.get("batch_id") or uuid4(), success=success, called_at=called_at,
                   latency_ms=(perf_counter() - started) * 1000,
                   error_code=None if success else result.get("error", "PROVIDER_REQUEST_FAILED"),
                   **token_fields(result.get("usage")))
        if pending is None:
            await record_call_async(**row)
        else:
            pending.append(row)
