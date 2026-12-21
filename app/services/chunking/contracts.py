"""Shared chunking contracts for S7.3-A."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
from typing import Protocol, runtime_checkable


METADATA_SCHEMA_REV = 1
LEGACY_IMPLEMENTATION_REV = "s7.3a.1"
STRUCTURE_REV = "s7.58k.1"
IMPLEMENTATION_REV = "s7.58k.2"
QUALITY_REV = "s7.9a.1"
QUALITY_STRATEGY_REV = "1+" + QUALITY_REV
SECTION_REV = "s7.9b.1"
SECTION_STRATEGY_REV = "1+" + SECTION_REV
TABLE_REV = "s7.9c.1"
TABLE_STRATEGY_REV = "1+" + TABLE_REV
FIGURE_REV = "s7.9d.1"
FIGURE_STRATEGY_REV = "1+" + FIGURE_REV
BUDGET_REV = "s7.9e.1"
BUDGET_STRATEGY_REV = "1+" + BUDGET_REV
REPAIR_REV = "s7.9f1.1"
REPAIR_STRATEGY_REV = "1+" + REPAIR_REV
COMPACT_REV = "s7.9f1.2"
COMPACT_STRATEGY_REV = "1+" + COMPACT_REV
EVIDENCE_REVS = (QUALITY_REV, SECTION_REV, TABLE_REV, FIGURE_REV, BUDGET_REV, REPAIR_REV, COMPACT_REV)
SPAN_UNIT = "unicode_codepoint"


class ChunkingStrategyError(RuntimeError):
    """Base error for chunking strategy selection and execution."""


class StrategyConfigError(ValueError):
    """Raised when a strategy configuration is invalid."""


class StrategyNotFoundError(ChunkingStrategyError):
    """Raised when a strategy ID is not registered."""


class StrategyUnavailableError(ChunkingStrategyError):
    """Raised when a known strategy cannot run in the current environment."""


class TokenizerUnavailableError(StrategyUnavailableError):
    """Raised when token_window has no offline production tokenizer."""


def sha256_bytes(text: str) -> bytes:
    """Return the SHA-256 digest of the UTF-8 encoded text."""
    if not isinstance(text, str):
        raise TypeError("text must be str")
    return hashlib.sha256(text.encode("utf-8")).digest()


def _require_json_object(value: object, name: str) -> dict[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    result = dict(value)
    if not all(isinstance(key, str) for key in result):
        raise TypeError(f"{name} keys must be strings")
    try:
        json.dumps(result, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be JSON serializable") from exc
    return result


@dataclass(frozen=True, slots=True)
class ChunkOutput:
    """Strategy-neutral Chunk output ready for the S7.3-B persistence boundary."""

    text: str
    seq: int
    sha: bytes
    span: Mapping[str, object]
    metadata: Mapping[str, object]

    def __post_init__(self) -> None:
        if not isinstance(self.text, str):
            raise TypeError("text must be str")
        if isinstance(self.seq, bool) or not isinstance(self.seq, int) or self.seq < 0:
            raise ValueError("seq must be a non-negative integer")
        if not isinstance(self.sha, bytes) or len(self.sha) != 32:
            raise ValueError("sha must be a 32-byte SHA-256 digest")
        if self.sha != sha256_bytes(self.text):
            raise ValueError("sha does not match text")

        span = _require_json_object(self.span, "span")
        required = ("start", "end", "start_line", "end_line")
        if not all(key in span for key in required):
            raise ValueError("span must contain start, end, start_line, and end_line")
        for key in ("start", "end", "start_line", "end_line"):
            value = span[key]
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"span.{key} must be a non-negative integer")
        if span["start"] >= span["end"]:
            raise ValueError("span must have start < end")
        if span["start_line"] < 1 or span["end_line"] < span["start_line"]:
            raise ValueError("span line positions are invalid")
        if span.get("unit") != SPAN_UNIT:
            raise ValueError(f"span.unit must be {SPAN_UNIT!r}")

        metadata = _require_json_object(self.metadata, "metadata")
        if metadata.get("metadata_schema_rev") != METADATA_SCHEMA_REV:
            raise ValueError("metadata_schema_rev is missing or unsupported")
        object.__setattr__(self, "span", span)
        object.__setattr__(self, "metadata", metadata)

    @property
    def sha256_hex(self) -> str:
        return self.sha.hex()


@runtime_checkable
class ChunkingStrategy(Protocol):
    """Small strategy interface used by the registry and future build service."""

    strategy_id: str
    strategy_rev: str
    implementation_rev: str
    display_name: str
    description: str
    available: bool
    unavailable_reason: str | None
    config_fields: Mapping[str, Mapping[str, object]]

    def normalize_config(
        self, config: Mapping[str, object] | None = None
    ) -> dict[str, object]:
        ...

    def chunk(
        self, markdown: str, config: Mapping[str, object] | None = None
    ) -> tuple[ChunkOutput, ...]:
        ...
