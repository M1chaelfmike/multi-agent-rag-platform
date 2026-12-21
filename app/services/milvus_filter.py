"""Structured Milvus filtering for S7.5 staging scopes.

No API in this module accepts a caller-supplied filter expression. Business
selectors and the server authorization target are UUIDs, a generation, or a
validated 64-hex scope. The resulting expression always contains the complete
physical target identity, so adding a business selector can only narrow it.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from numbers import Real
import re
from uuid import UUID

from app.services.dense_contract import InvalidDense

DENSE_DATABASE = re.compile(r"(?:cdp_prod|cdp_dev|cdp_v5_dense_v1|cdp_v5_test_[0-9a-f]{32})")
_SCOPE = re.compile(r"[0-9a-f]{64}")
_HEX64 = re.compile(r"[0-9a-f]{64}")
_PLAN_SEAL = object()
_PHYSICAL_STRINGS = (
    "scope", "kb_id", "doc_id", "build_id", "embedding_id", "attempt_id",
    "compute_fp", "manifest_sha", "space_fp",
)


@dataclass(frozen=True, slots=True)
class DenseFilter:
    """Typed business selector. It intentionally has no expression field."""
    kb_id: UUID | None = None
    doc_id: UUID | None = None
    markdown_id: UUID | None = None
    build_id: UUID | None = None
    embedding_id: UUID | None = None
    generation: int | None = None
    scope: str | None = None

    def __post_init__(self):
        for name in ("kb_id", "doc_id", "markdown_id", "build_id", "embedding_id"):
            value = getattr(self, name)
            if value is not None:
                if not isinstance(value, UUID):
                    raise InvalidDense(f"{name} must be a UUID")
                canonical = UUID(str(value))
                if canonical != value:
                    raise InvalidDense(f"{name} has a noncanonical UUID value")
                object.__setattr__(self, name, canonical)
        if self.generation is not None and (
                type(self.generation) is not int or self.generation <= 0):
            raise InvalidDense("generation must be a positive integer")
        if self.scope is not None and (
                not isinstance(self.scope, str) or not _SCOPE.fullmatch(self.scope)):
            raise InvalidDense("scope must be a 64-character lowercase hex digest")


@dataclass(frozen=True, slots=True)
class DenseScope:
    """Verified logical-to-physical mapping for one dense staging attempt."""
    database: str
    collection: str
    scope: str
    kb_id: UUID
    doc_id: UUID
    markdown_id: UUID
    build_id: UUID
    embedding_id: UUID
    generation: int
    attempt_id: UUID
    dimension: int
    metric: str
    chunk_count: int
    compute_fp: str
    manifest_sha: str
    space_fp: str

    def __post_init__(self):
        if not isinstance(self.database, str) or not DENSE_DATABASE.fullmatch(self.database):
            raise InvalidDense("invalid dense database")
        if (not isinstance(self.scope, str) or not _SCOPE.fullmatch(self.scope)
                or self.collection != "d1_" + self.scope):
            raise InvalidDense("invalid collection scope")
        for name in ("kb_id", "doc_id", "markdown_id", "build_id", "embedding_id", "attempt_id"):
            value = getattr(self, name)
            if not isinstance(value, UUID):
                raise InvalidDense(f"{name} must be a UUID")
            canonical = UUID(str(value))
            if canonical != value:
                raise InvalidDense(f"{name} has a noncanonical UUID value")
            object.__setattr__(self, name, canonical)
        for name in ("generation", "dimension", "chunk_count"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise InvalidDense(f"{name} must be a positive integer")
        if self.metric not in ("cosine", "l2", "ip"):
            raise InvalidDense("unsupported dense metric")
        for name in ("compute_fp", "manifest_sha", "space_fp"):
            value = getattr(self, name)
            if not isinstance(value, str) or not _HEX64.fullmatch(value):
                raise InvalidDense(f"{name} must be a 64-character lowercase hex digest")

    def physical_identity(self):
        return {
            "scope": self.scope,
            "kb_id": str(self.kb_id),
            "doc_id": str(self.doc_id),
            "build_id": str(self.build_id),
            "embedding_id": str(self.embedding_id),
            "generation": self.generation,
            "attempt_id": str(self.attempt_id),
            "compute_fp": self.compute_fp,
            "manifest_sha": self.manifest_sha,
            "space_fp": self.space_fp,
        }


@dataclass(frozen=True, slots=True, init=False)
class DenseFilterPlan:
    """A plan can only be issued from a typed scope and typed selector."""
    _target: DenseScope
    _selection: DenseFilter
    _expression: str

    def __init__(self, target, selection, expression, *, _seal=None):
        if _seal is not _PLAN_SEAL:
            raise InvalidDense("filter plan must be issued by the server")
        object.__setattr__(self, "_target", target)
        object.__setattr__(self, "_selection", selection)
        object.__setattr__(self, "_expression", expression)

    @property
    def target(self):
        return self._target

    @property
    def selection(self):
        return self._selection

    @property
    def expression(self):
        return self._expression


def _literal(value):
    if type(value) is int:
        return str(value)
    if not isinstance(value, str) or any(ch in value for ch in ('"', "\\", chr(13), chr(10))):
        raise InvalidDense("unsafe filter literal")
    return '"' + value + '"'


def _equal(field, value):
    return f"{field} == {_literal(value)}"


def build_filter_plan(target: DenseScope, selection: DenseFilter) -> DenseFilterPlan:
    """Conjoin the complete server target with the typed business selector."""
    if type(target) is not DenseScope or type(selection) is not DenseFilter:
        raise InvalidDense("typed target and selector are required")
    expected = {
        "kb_id": target.kb_id, "doc_id": target.doc_id, "markdown_id": target.markdown_id,
        "build_id": target.build_id, "embedding_id": target.embedding_id,
        "generation": target.generation, "scope": target.scope,
    }
    for name, value in expected.items():
        requested = getattr(selection, name)
        if requested is not None and requested != value:
            raise InvalidDense("business selector is outside the authorized scope")

    identity = target.physical_identity()
    # These predicates are mandatory even when the business selector is KB-only.
    # The collection is dedicated, and this second physical check rejects rows
    # written under a foreign scope/build/embedding/generation.
    conditions = [_equal(name, identity[name]) for name in _PHYSICAL_STRINGS]
    conditions.append(_equal("generation", identity["generation"]))

    # Repeat explicit business predicates after the mandatory target. This makes
    # the conjunction inspectable while preserving the same exact target.
    for name in ("kb_id", "doc_id", "build_id", "embedding_id", "generation", "scope"):
        value = getattr(selection, name)
        if value is not None:
            rendered = str(value) if type(value) is UUID else value
            conditions.append(_equal(name, rendered))
    expression = " && ".join(f"({item})" for item in conditions)
    return DenseFilterPlan(target, selection, expression, _seal=_PLAN_SEAL)


def validate_scope_row(scope: DenseScope, row) -> dict:
    """Validate every physical identity field before exposing a Milvus row."""
    if type(scope) is not DenseScope or not isinstance(row, dict):
        raise InvalidDense("invalid dense row")
    expected = scope.physical_identity()
    required = set(expected) | {"pk", "seq", "chunk_id", "chunk_sha"}
    metadata_keys = set(row) - {"vector"}
    if metadata_keys != required:
        raise InvalidDense("unexpected dense metadata fields")
    for key, value in expected.items():
        if type(row.get(key)) is not type(value) or row.get(key) != value:
            raise InvalidDense(f"dense row metadata mismatch: {key}")
    pk, seq = row.get("pk"), row.get("seq")
    if type(pk) is not int or type(seq) is not int or pk != seq + 1 or seq < 0:
        raise InvalidDense("dense primary key is not scoped seq + 1")
    try:
        chunk_id = UUID(row["chunk_id"])
    except (ValueError, TypeError, AttributeError):
        raise InvalidDense("invalid chunk_id") from None
    if str(chunk_id) != row["chunk_id"]:
        raise InvalidDense("noncanonical chunk_id")
    if not isinstance(row["chunk_sha"], str) or not _HEX64.fullmatch(row["chunk_sha"]):
        raise InvalidDense("invalid chunk_sha")
    return dict(row)


def validate_scope_vector(scope: DenseScope, vector):
    if (not isinstance(vector, (list, tuple)) or len(vector) != scope.dimension):
        raise InvalidDense("query vector dimension mismatch")
    values = []
    for value in vector:
        if not isinstance(value, Real) or isinstance(value, bool) or not isfinite(value):
            raise InvalidDense("query vector contains a non-finite value")
        values.append(float(value))
    return values
