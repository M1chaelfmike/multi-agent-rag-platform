"""Measure the final projection without putting provider state in a ChunkBuild."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Limits:
    model: str
    revision: str
    tokens: int
    max_bytes: int | None = None


class BudgetExceeded(ValueError):
    def __init__(self, reason, metrics):
        self.reason = reason
        self.metrics = metrics
        super().__init__(f"{reason}: rebuild required, {metrics}")


def measure(body, value, adapter, limits, *, target=None, seq=None):
    """Exact for the identified offline tokenizer. Unpinned providers get an estimate."""
    if (
        not limits.model
        or not limits.revision
        or type(limits.tokens) is not int
        or limits.tokens < 1
        or limits.max_bytes is not None
        and (type(limits.max_bytes) is not int or limits.max_bytes < 1)
        or target is not None
        and (type(target) is not int or target < 1)
    ):
        raise ValueError("invalid projection limits")
    identity = adapter.identity.metadata()
    exact = limits.model == identity["model_id"] and limits.revision == identity["tokenizer_revision"]
    raw = len(adapter.encode(body))
    total = raw if value == body else len(adapter.encode(value))
    metrics = dict(
        seq=seq,
        model=limits.model,
        revision=limits.revision,
        tokenizer=identity,
        measurement="exact" if exact else "estimate",
        unit="token",
        body_tokens=raw,
        retrieval_tokens=total,
        retrieval_bytes=len(value.encode()),
        target=target,
        over_target=target is not None and total > target,
        hard_limit=limits.tokens,
        byte_limit=limits.max_bytes,
    )
    if total > limits.tokens:
        raise BudgetExceeded("TOKEN_LIMIT" if exact else "ESTIMATED_TOKEN_LIMIT", metrics)
    if limits.max_bytes is not None and metrics["retrieval_bytes"] > limits.max_bytes:
        raise BudgetExceeded("TRANSPORT_BYTE_LIMIT", metrics)
    return metrics
