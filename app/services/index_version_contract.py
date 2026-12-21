"""Frozen vector-space identity used by S7.6 publication scopes."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from app.services import embedding_real_contract as provider_contract
from app.services.embedding_contract import (
    FORMAT,
    IMPLEMENTATION,
    Space,
    fingerprint,
)


class IndexVersionError(RuntimeError):
    """Base error for refused IndexVersion operations."""


class InvalidIndexVersion(IndexVersionError):
    """The requested version, scope or operation violates the contract."""


class IncompatibleVectorSpace(InvalidIndexVersion):
    """A Dense resource cannot be retrieved beside this version's resources."""


class UnregisteredDenseResource(InvalidIndexVersion):
    """The Dense StoredObject or its verified Attempt lineage is unavailable."""


class UnsealedDenseResource(InvalidIndexVersion):
    """The Dense resource has not completed the frozen staged -> live sealing."""


class IndexVersionConflict(IndexVersionError):
    """An idempotency key or immutable snapshot conflicts with committed state."""


class StaleCurrentVersion(IndexVersionError):
    """The caller's expected Current Pointer no longer matches the database."""


_MOCK_MODEL_KEYS = frozenset({"provider", "registry_id", "model", "revision"})
_PROVIDER_MODEL_KEYS = frozenset({
    "provider", "registry_id", "model", "revision", "revision_status",
    "revision_verified", "reusable",
})
_OPTION_KEYS = frozenset({
    "dimension", "binding_rev", "shard_size", "metric", "target_space",
    "preprocessing", "truncation", "normalization", "dtype", "payload_format",
})
MOCK_CONTRACT_VERSION = "cdp-vector-space/mock-v1"
PROVIDER_CONTRACT_VERSION = "cdp-vector-space/provider-v1"
PROVIDER_TARGET_SPACE = "siliconflow-provider-managed/1"


@dataclass(frozen=True)
class VectorSpaceIdentity:
    """Complete versioned Vector Space identity.

    ``identity`` intentionally equals the existing Dense v1 ``space_fp`` for
    both the S7.4 mock contract and the S7.7 provider-backed contract. The full
    model and option dictionaries remain attached so callers compare the
    contract itself rather than treating a hash, dimension or metric alone as
    compatibility evidence.
    """

    contract_version: str
    identity: str
    model: dict[str, Any]
    options: dict[str, Any]
    binding_rev: int
    dimension: int
    metric: str
    target_space: str

    @classmethod
    def from_compute(cls, spec: dict[str, Any]) -> "VectorSpaceIdentity":
        if not isinstance(spec, dict):
            raise IncompatibleVectorSpace("Dense compute contract is missing")
        if spec.get("kind") != "embedding" or spec.get("slot") != "root":
            raise IncompatibleVectorSpace("unsupported Dense compute contract")

        model = spec.get("model")
        options = spec.get("options")
        if not isinstance(model, dict) or not isinstance(options, dict):
            raise IncompatibleVectorSpace("incomplete vector space contract")
        if set(options) != _OPTION_KEYS:
            raise IncompatibleVectorSpace("incomplete vector space contract")

        implementation = spec.get("implementation")
        schema = spec.get("schema")
        if implementation == IMPLEMENTATION and schema == "mock-bundle/1":
            contract_version = MOCK_CONTRACT_VERSION
            if set(model) != _MOCK_MODEL_KEYS:
                raise IncompatibleVectorSpace("incomplete embedding model identity")
            if any(not isinstance(value, str) or not value for value in model.values()):
                raise IncompatibleVectorSpace("invalid embedding model identity")
            try:
                space = Space(
                    options["dimension"],
                    options["binding_rev"],
                    options["shard_size"],
                    options["metric"],
                )
            except (TypeError, ValueError):
                raise IncompatibleVectorSpace("invalid vector space dimensions") from None
            if (options.get("target_space") != "mock-only/1"
                    or options.get("preprocessing") != "utf8"
                    or options.get("truncation") != "none"
                    or options.get("normalization") != "none"
                    or options.get("dtype") != "float32"
                    or options.get("payload_format") != FORMAT):
                raise IncompatibleVectorSpace("unsupported target space compatibility")
            binding_rev = space.binding_rev
            dimension = space.dimension
            metric = space.metric
        elif (implementation == provider_contract.IMPLEMENTATION
              and schema == provider_contract.ARTIFACT_SCHEMA):
            contract_version = PROVIDER_CONTRACT_VERSION
            if set(model) != _PROVIDER_MODEL_KEYS:
                raise IncompatibleVectorSpace("incomplete provider embedding model identity")
            if (model.get("provider") != provider_contract.PROVIDER
                    or model.get("registry_id") != "siliconflow/provider-managed"
                    or model.get("model") != provider_contract.MODEL
                    or model.get("revision") != provider_contract.REVISION
                    or model.get("revision_status") != provider_contract.REVISION_STATUS
                    or model.get("revision_verified") is not False
                    or model.get("reusable") is not provider_contract.REUSE_ELIGIBLE):
                raise IncompatibleVectorSpace(
                    "provider identity must remain provider-managed, unpinned and non-reusable"
                )
            try:
                space = provider_contract.Space(
                    options["dimension"],
                    options["binding_rev"],
                    options["shard_size"],
                    options["metric"],
                )
            except (TypeError, ValueError):
                raise IncompatibleVectorSpace("invalid provider vector space dimensions") from None
            if (options.get("target_space") != PROVIDER_TARGET_SPACE
                    or options.get("preprocessing") != "identity/utf8"
                    or options.get("truncation") != "none"
                    or options.get("normalization") != "none"
                    or options.get("dtype") != "float32"
                    or options.get("payload_format") != provider_contract.FORMAT):
                raise IncompatibleVectorSpace(
                    "unsupported provider target space compatibility"
                )
            binding_rev = space.binding_rev
            dimension = space.dimension
            metric = space.metric
        else:
            raise IncompatibleVectorSpace("unsupported Dense compute contract")

        copied_model = deepcopy(model)
        copied_options = deepcopy(options)
        return cls(
            contract_version=contract_version,
            identity=fingerprint([copied_model, copied_options]),
            model=copied_model,
            options=copied_options,
            binding_rev=binding_rev,
            dimension=dimension,
            metric=metric,
            target_space=options["target_space"],
        )

    @classmethod
    def from_persisted(cls, model: dict[str, Any],
                       options: dict[str, Any]) -> "VectorSpaceIdentity":
        """Rebuild the exact contract from immutable IndexVersion JSONB fields."""
        if not isinstance(model, dict) or not isinstance(options, dict):
            raise IncompatibleVectorSpace("persisted vector space identity is incomplete")
        target_space = options.get("target_space")
        if target_space == "mock-only/1":
            implementation, schema = IMPLEMENTATION, "mock-bundle/1"
        elif target_space == PROVIDER_TARGET_SPACE:
            implementation = provider_contract.IMPLEMENTATION
            schema = provider_contract.ARTIFACT_SCHEMA
        else:
            raise IncompatibleVectorSpace("persisted vector space contract is unsupported")
        return cls.from_compute({
            "kind": "embedding",
            "slot": "root",
            "implementation": implementation,
            "schema": schema,
            "model": model,
            "options": options,
        })

    def compatible_with(self, other: "VectorSpaceIdentity") -> bool:
        """Compatibility requires the complete contract, never a partial match."""
        return (
            isinstance(other, VectorSpaceIdentity)
            and self.contract_version == other.contract_version
            and self.identity == other.identity
            and self.model == other.model
            and self.options == other.options
            and self.binding_rev == other.binding_rev
            and self.dimension == other.dimension
            and self.metric == other.metric
            and self.target_space == other.target_space
        )
