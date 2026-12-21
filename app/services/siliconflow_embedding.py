"""SiliconFlow embeddings adapter with an explicit one-request execution policy."""
from dataclasses import dataclass, field
from hashlib import sha256
import json
from math import isfinite
from numbers import Real
import re
import struct
from types import MappingProxyType
from typing import Any, Mapping

import httpx

from app.services.embedding_real_contract import (
    ENDPOINT,
    MODEL,
    MODEL_MAX_INPUT_TOKENS,
    PROVIDER,
    REVISION,
    REVISION_STATUS,
    SUPPORTED_DIMENSIONS,
    input_size_allowed,
)


MAX_RESPONSE_BYTES = 2 * 1024 * 1024
MAX_REQUEST_INPUTS = 4
_TRACE = re.compile(r"[A-Za-z0-9_.:-]{1,256}")


class EmbeddingProviderError(RuntimeError):
    """Fixed, secret-free provider failure. Callers must never automatically retry."""

    def __init__(self, code, *, status=None, request_attempted=False):
        self.code = code
        self.status = status
        self.request_attempted = request_attempted
        detail = f"{code} (HTTP {status})" if status is not None else code
        super().__init__(detail)


@dataclass(frozen=True)
class EmbeddingBatch:
    provider: str
    requested_model: str
    returned_model: str
    revision: str
    revision_status: str
    revision_verified: bool
    reusable: bool
    dimension: int
    input_sha256: str
    vectors: tuple[tuple[float, ...], ...] = field(repr=False)
    usage: Mapping[str, int] = field(repr=False)
    trace_id: str | None
    http_requests: int = 1


def _usage(value):
    if value is None:
        return MappingProxyType({})
    if not isinstance(value, dict):
        raise EmbeddingProviderError(
            "invalid_usage", request_attempted=True
        )
    result = {}
    for key, item in value.items():
        if (
            not isinstance(key, str)
            or not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", key)
            or type(item) is not int
            or item < 0
        ):
            raise EmbeddingProviderError(
                "invalid_usage", request_attempted=True
            )
        result[key] = item
    return MappingProxyType(result)


def input_sha256(inputs):
    return sha256(
        json.dumps(
            ["cdp-s77-provider-input/1", list(inputs)],
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


_input_sha256 = input_sha256


def _parse(response, *, model, dimension, count, input_sha256):
    if not 200 <= response.status_code < 300:
        code = {
            429: "rate_limited",
            500: "provider_internal_error",
            502: "provider_bad_gateway",
            503: "provider_unavailable",
            504: "provider_timeout",
        }.get(response.status_code, "http_rejected")
        if 300 <= response.status_code < 400:
            code = "redirect_forbidden"
        raise EmbeddingProviderError(
            code, status=response.status_code, request_attempted=True
        )
    if len(response.content) > MAX_RESPONSE_BYTES:
        raise EmbeddingProviderError("response_too_large", request_attempted=True)
    try:
        body = response.json()
    except (ValueError, UnicodeError) as exc:
        raise EmbeddingProviderError(
            "invalid_json", request_attempted=True
        ) from exc
    if not isinstance(body, dict) or body.get("model") != model:
        raise EmbeddingProviderError("model_mismatch", request_attempted=True)
    data = body.get("data")
    if not isinstance(data, list) or len(data) != count:
        raise EmbeddingProviderError("vector_count_mismatch", request_attempted=True)
    indexed = {}
    for item in data:
        if not isinstance(item, dict):
            raise EmbeddingProviderError("invalid_data", request_attempted=True)
        index = item.get("index")
        vector = item.get("embedding")
        if type(index) is not int or not 0 <= index < count or index in indexed:
            raise EmbeddingProviderError("invalid_index", request_attempted=True)
        if (
            not isinstance(vector, list)
            or len(vector) != dimension
            or any(
                not isinstance(value, Real)
                or isinstance(value, bool)
                or not isfinite(value)
                for value in vector
            )
        ):
            raise EmbeddingProviderError(
                "invalid_vector", request_attempted=True
            )
        try:
            packed = struct.pack(f"<{dimension}f", *(float(value) for value in vector))
            values = struct.unpack(f"<{dimension}f", packed)
        except (OverflowError, TypeError, ValueError, struct.error) as exc:
            raise EmbeddingProviderError(
                "invalid_vector", request_attempted=True
            ) from exc
        if any(not isfinite(value) for value in values):
            raise EmbeddingProviderError(
                "invalid_vector", request_attempted=True
            )
        indexed[index] = tuple(values)
    if set(indexed) != set(range(count)):
        raise EmbeddingProviderError("invalid_index", request_attempted=True)
    trace = response.headers.get("x-siliconcloud-trace-id")
    if trace is not None and not _TRACE.fullmatch(trace):
        trace = None
    return EmbeddingBatch(
        provider=PROVIDER,
        requested_model=model,
        returned_model=body["model"],
        revision=REVISION,
        revision_status=REVISION_STATUS,
        revision_verified=False,
        reusable=False,
        dimension=dimension,
        input_sha256=input_sha256,
        vectors=tuple(indexed[index] for index in range(count)),
        usage=_usage(body.get("usage")),
        trace_id=trace,
    )


async def embed_once(
    inputs,
    *,
    api_key,
    endpoint=ENDPOINT,
    model=MODEL,
    dimension: int,
    timeout=45.0,
    transport: httpx.AsyncBaseTransport | None = None,
) -> EmbeddingBatch:
    """Issue exactly one POST. Validation failures and response errors are final."""
    if (
        not isinstance(inputs, (list, tuple))
        or not 1 <= len(inputs) <= MAX_REQUEST_INPUTS
        or any(not isinstance(text, str) for text in inputs)
    ):
        raise ValueError(f"one to {MAX_REQUEST_INPUTS} text inputs are required")
    if any(
        not input_size_allowed(text)
        or len(text.encode("utf-8")) > MODEL_MAX_INPUT_TOKENS
        for text in inputs
    ):
        raise ValueError("provider input is empty, invalid, or may exceed the token limit")
    if dimension not in SUPPORTED_DIMENSIONS or type(dimension) is not int:
        raise ValueError("unsupported provider dimension")
    if endpoint != ENDPOINT:
        raise ValueError("S7.7 endpoint is fixed")
    if model != MODEL:
        raise ValueError("S7.7 model is fixed")
    if not isinstance(api_key, str) or not api_key.strip():
        raise ValueError("provider credential is unavailable")
    if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or not 0 < timeout <= 120:
        raise ValueError("invalid provider timeout")
    if transport is not None and not isinstance(transport, httpx.AsyncBaseTransport):
        raise ValueError("invalid HTTP transport")

    payload = dict(
        model=model,
        input=list(inputs),
        encoding_format="float",
        dimensions=dimension,
    )
    digest = input_sha256(inputs)
    headers = {
        "Authorization": "Bearer " + api_key.strip(),
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    owned = transport is None
    wire = (
        httpx.AsyncHTTPTransport(retries=0)
        if owned
        else transport
    )
    try:
        async with httpx.AsyncClient(
            transport=wire,
            follow_redirects=False,
            trust_env=False,
            timeout=timeout,
        ) as client:
            from app.services.model_egress import require_target, recheck_worker
            from app.services.model_attempt import attempt
            await recheck_worker()
            require_target("cloud", endpoint)
            async with attempt(provider_id="cloud", model_name=model) as metric:
                try:
                    response = await client.post(endpoint, headers=headers, json=payload)
                except httpx.TimeoutException as exc:
                    raise EmbeddingProviderError(
                        "timeout", request_attempted=True
                    ) from exc
                except httpx.RequestError as exc:
                    raise EmbeddingProviderError(
                        "transport_error", request_attempted=True
                    ) from exc
                batch = _parse(
                    response,
                    model=model,
                    dimension=dimension,
                    count=len(inputs),
                    input_sha256=digest,
                )
                metric["usage"] = batch.usage
                return batch
    finally:
        if owned:
            await wire.aclose()


async def embed_many(
    inputs,
    *,
    api_key,
    endpoint=ENDPOINT,
    model=MODEL,
    dimension: int,
    timeout=45.0,
    batch_size: int = MAX_REQUEST_INPUTS,
    transport: httpx.AsyncBaseTransport | None = None,
) -> EmbeddingBatch:
    """Embed any number of inputs through ordered requests of at most four texts."""
    if (
        not isinstance(inputs, (list, tuple))
        or not inputs
        or any(not isinstance(text, str) for text in inputs)
    ):
        raise ValueError("at least one text input is required")
    if type(batch_size) is not int or not 1 <= batch_size <= MAX_REQUEST_INPUTS:
        raise ValueError(f"batch_size must be between 1 and {MAX_REQUEST_INPUTS}")
    batches = []
    for start in range(0, len(inputs), batch_size):
        batches.append(await embed_once(
            inputs[start:start + batch_size],
            api_key=api_key,
            endpoint=endpoint,
            model=model,
            dimension=dimension,
            timeout=timeout,
            transport=transport,
        ))
    if len(batches) == 1:
        return batches[0]
    usage: dict[str, int] = {}
    for batch in batches:
        for key, value in batch.usage.items():
            usage[key] = usage.get(key, 0) + value
    traced = [batch.trace_id for batch in batches if batch.trace_id is not None]
    return EmbeddingBatch(
        provider=PROVIDER,
        requested_model=model,
        returned_model=MODEL,
        revision=REVISION,
        revision_status=REVISION_STATUS,
        revision_verified=False,
        reusable=False,
        dimension=dimension,
        input_sha256=input_sha256(inputs),
        vectors=tuple(vector for batch in batches for vector in batch.vectors),
        usage=MappingProxyType(usage),
        trace_id=traced[0] if len(traced) == 1 else None,
        http_requests=sum(batch.http_requests for batch in batches),
    )
