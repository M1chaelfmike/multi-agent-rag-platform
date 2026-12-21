"""Canonical Embedding Profile identity and default resolution.

An Embedding Profile is independent of Knowledge Bases.  Its fingerprint is the
same complete ``VectorSpaceIdentity`` used by Dense publication, so changing an
API endpoint, timeout, or credential never marks documents stale while changing
provider/model/revision/dimension/metric or vector-space options does.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from uuid import UUID

from sqlalchemy import text

from app.services import embedding_real_contract as provider_contract
from app.services.document_management import (
    EmbeddingComputation,
    enabled_embeddings,
)
from app.services.embedding_contract import FORMAT
from app.services.index_version_contract import (
    MOCK_CONTRACT_VERSION,
    PROVIDER_CONTRACT_VERSION,
    PROVIDER_TARGET_SPACE,
    VectorSpaceIdentity,
)


PROVIDER_DISPLAY_NAMES = {
    "siliconflow": "SiliconFlow",
    "cloud": "SiliconFlow",
    "cdp.local.mock": "离线 Mock",
}


class EmbeddingProfileError(RuntimeError):
    def __init__(self, code: str, message: str | None = None):
        self.code = code
        super().__init__(message or code)


@dataclass(frozen=True)
class EmbeddingProfile:
    """Complete semantic identity for one executable embedding vector space."""

    key: str
    identity: str
    provider: str
    provider_display_name: str
    model: str
    display_name: str
    revision: str
    revision_status: str
    dimension: int
    metric: str
    binding_revision: int
    target_space: str
    shard_size: int
    contract_version: str
    vector_space: VectorSpaceIdentity
    registry_model_id: str | None = None
    native_dimension: int | None = None
    executable: bool = True

    def computation(self) -> EmbeddingComputation:
        return EmbeddingComputation(
            identity=self.identity,
            provider=self.provider,
            model=self.model,
            revision=self.revision,
            dimension=self.dimension,
            metric=self.metric,
            binding_revision=self.binding_revision,
            target_space=self.target_space,
            shard_size=self.shard_size,
            extra_options={
                "registry_model_id": self.registry_model_id,
                "native_dimension": self.native_dimension or self.dimension,
            },
        )

    def public(self, *, is_default: bool = False) -> dict[str, Any]:
        return {
            "profile_key": self.key,
            "identity": self.identity,
            "provider": self.provider,
            "provider_display_name": self.provider_display_name,
            "model": self.model,
            "display_name": self.display_name,
            "revision": self.revision,
            "revision_status": self.revision_status,
            "dimension": self.dimension,
            "metric": self.metric,
            "binding_revision": self.binding_revision,
            "target_space": self.target_space,
            "contract_version": self.contract_version,
            "is_default": is_default,
        }


@dataclass(frozen=True)
class EmbeddingProfileCatalog:
    profiles: tuple[EmbeddingProfile, ...]
    default_profile: EmbeddingProfile | None
    default_source: str
    default_error: str | None = None

    def find(self, profile_key: str) -> EmbeddingProfile | None:
        return next((item for item in self.profiles if item.key == profile_key), None)


def _display(provider: str, model: str) -> str:
    provider_name = PROVIDER_DISPLAY_NAMES.get(provider, provider)
    return f"{provider_name} · {model}"


def _provider_compute(config: EmbeddingComputation) -> dict[str, Any] | None:
    if (
        config.provider not in {"siliconflow", "cloud"}
        or config.identity != "siliconflow/provider-managed"
        or config.model != provider_contract.MODEL
        or config.revision != provider_contract.REVISION
        or config.target_space != PROVIDER_TARGET_SPACE
        or config.dimension not in provider_contract.SUPPORTED_DIMENSIONS
    ):
        return None
    return {
        "kind": "embedding",
        "slot": "root",
        "implementation": provider_contract.IMPLEMENTATION,
        "schema": provider_contract.ARTIFACT_SCHEMA,
        "model": {
            "provider": provider_contract.PROVIDER,
            "registry_id": "siliconflow/provider-managed",
            "model": provider_contract.MODEL,
            "revision": provider_contract.REVISION,
            "revision_status": provider_contract.REVISION_STATUS,
            "revision_verified": False,
            "reusable": provider_contract.REUSE_ELIGIBLE,
        },
        "options": {
            "dimension": config.dimension,
            "binding_rev": config.binding_revision,
            "shard_size": config.shard_size,
            "metric": config.metric,
            "target_space": PROVIDER_TARGET_SPACE,
            "preprocessing": "identity/utf8",
            "truncation": "none",
            "normalization": "none",
            "dtype": "float32",
            "payload_format": provider_contract.FORMAT,
        },
    }


def _mock_compute(config: EmbeddingComputation) -> dict[str, Any] | None:
    if (
        config.provider != "cdp.local.mock"
        or config.identity != "mock:sha256:1"
        or config.model != "counter"
        or config.revision != "cdp-mock-sha256/1"
        or config.target_space != "mock-only/1"
    ):
        return None
    return {
        "kind": "embedding",
        "slot": "root",
        "implementation": "cdp-mock-counter/1",
        "schema": "mock-bundle/1",
        "model": {
            "provider": "cdp.local.mock",
            "registry_id": "mock:sha256:1",
            "model": "counter",
            "revision": "cdp-mock-sha256/1",
        },
        "options": {
            "dimension": config.dimension,
            "binding_rev": config.binding_revision,
            "shard_size": config.shard_size,
            "metric": config.metric,
            "target_space": "mock-only/1",
            "preprocessing": "utf8",
            "truncation": "none",
            "normalization": "none",
            "dtype": "float32",
            "payload_format": FORMAT,
        },
    }


def compute_spec_for_computation(config: EmbeddingComputation) -> dict[str, Any] | None:
    """Return the exact frozen compute contract, or None when not executable."""
    if type(config.dimension) is not int or config.dimension <= 0:
        return None
    if config.metric not in ("cosine", "l2", "ip"):
        return None
    if type(config.binding_revision) is not int or config.binding_revision < 0:
        return None
    if type(config.shard_size) is not int or config.shard_size <= 0:
        return None
    if config.provider == "cdp.local.mock":
        return _mock_compute(config)
    return _provider_compute(config)


def profile_from_computation(config: EmbeddingComputation) -> EmbeddingProfile | None:
    compute = compute_spec_for_computation(config)
    if compute is None:
        return None
    try:
        vector = VectorSpaceIdentity.from_compute(compute)
    except Exception:
        return None
    provider = (
        "cdp.local.mock"
        if vector.contract_version == MOCK_CONTRACT_VERSION
        else provider_contract.PROVIDER
    )
    revision_status = (
        vector.model.get("revision_status") or vector.model.get("revision") or ""
    )
    extra = config.extra_options if isinstance(config.extra_options, dict) else {}
    registry_id = extra.get("registry_model_id")
    native = extra.get("native_dimension")
    return EmbeddingProfile(
        key=vector.identity,
        identity=config.identity,
        provider=provider,
        provider_display_name=PROVIDER_DISPLAY_NAMES.get(provider, provider),
        model=config.model,
        display_name=_display(provider, config.model),
        revision=config.revision,
        revision_status=str(revision_status),
        dimension=vector.dimension,
        metric=vector.metric,
        binding_revision=vector.binding_rev,
        target_space=vector.target_space,
        shard_size=int(vector.options.get("shard_size") or config.shard_size),
        contract_version=vector.contract_version,
        vector_space=vector,
        registry_model_id=str(registry_id) if registry_id else None,
        native_dimension=native if type(native) is int else vector.dimension,
    )


def profile_from_compute(compute: dict[str, Any]) -> EmbeddingProfile:
    """Rebuild a profile from an immutable Embedding/Dense artifact contract."""
    vector = VectorSpaceIdentity.from_compute(compute)
    model = vector.model
    if vector.contract_version == MOCK_CONTRACT_VERSION:
        provider = "cdp.local.mock"
    elif vector.contract_version == PROVIDER_CONTRACT_VERSION:
        provider = provider_contract.PROVIDER
    else:
        raise EmbeddingProfileError(
            "EMBEDDING_PROFILE_UNSUPPORTED",
            "embedding vector space contract is unsupported",
        )
    model_name = str(model.get("model") or "")
    revision = str(model.get("revision") or "")
    revision_status = str(model.get("revision_status") or revision)
    return EmbeddingProfile(
        key=vector.identity,
        identity=str(model.get("registry_id") or ""),
        provider=provider,
        provider_display_name=PROVIDER_DISPLAY_NAMES.get(provider, provider),
        model=model_name,
        display_name=_display(provider, model_name),
        revision=revision,
        revision_status=revision_status,
        dimension=vector.dimension,
        metric=vector.metric,
        binding_revision=vector.binding_rev,
        target_space=vector.target_space,
        shard_size=int(vector.options.get("shard_size") or 128),
        contract_version=vector.contract_version,
        vector_space=vector,
        registry_model_id=None,
        native_dimension=vector.dimension,
    )


def profile_from_artifact_snapshot(snapshot: dict[str, Any]) -> EmbeddingProfile | None:
    if not isinstance(snapshot, dict):
        return None
    compute = snapshot.get("compute")
    if not isinstance(compute, dict):
        return None
    try:
        return profile_from_compute(compute)
    except Exception:
        return None


def _merge_profile(
    profiles: dict[str, EmbeddingProfile], profile: EmbeddingProfile,
) -> None:
    existing = profiles.get(profile.key)
    if existing is None:
        profiles[profile.key] = profile
        return
    # Retain the registry binding in preference to an artifact-only projection.
    if existing.registry_model_id is None and profile.registry_model_id is not None:
        profiles[profile.key] = profile


async def load_embedding_profile_catalog(db) -> EmbeddingProfileCatalog:
    """Load enabled executable profiles and resolve the system default.

    Resolution order:
    1. ``system_default_models.kb_embedding_model_id`` when configured.
    2. Exactly one enabled/visible embedding registry row marked ``is_default``.
    3. Exactly one enabled executable profile in the Registry.
    Ambiguity never chooses a model silently.
    """
    configs = await enabled_embeddings(db)
    by_key: dict[str, EmbeddingProfile] = {}
    for config in configs:
        profile = profile_from_computation(config)
        if profile is not None:
            _merge_profile(by_key, profile)
    profiles = tuple(sorted(
        by_key.values(),
        key=lambda item: (
            item.provider_display_name,
            item.model,
            item.dimension,
            item.key,
        ),
    ))
    by_registry = {
        item.registry_model_id: item
        for item in profiles
        if item.registry_model_id is not None
    }

    default_profile: EmbeddingProfile | None = None
    default_source = "unconfigured"
    default_error: str | None = None

    explicit_id: UUID | None = None
    explicit_cleared = False
    has_defaults_table = bool(await db.scalar(text(
        "SELECT to_regclass('public.system_default_models') IS NOT NULL"
    )))
    if has_defaults_table:
        default_row = (await db.execute(text("""
            SELECT kb_embedding_model_id,kb_explicit
              FROM system_default_models WHERE singleton
        """))).mappings().one_or_none()
        if default_row is not None:
            explicit_id = default_row["kb_embedding_model_id"]
            explicit_cleared = bool(default_row["kb_explicit"]) and explicit_id is None

    if explicit_id is not None:
        matched = by_registry.get(str(explicit_id))
        if matched is None:
            default_error = "DEFAULT_EMBEDDING_PROFILE_UNAVAILABLE"
        else:
            default_profile = matched
            default_source = "system_default"
    elif explicit_cleared:
        default_error = "DEFAULT_EMBEDDING_PROFILE_UNAVAILABLE"
    elif profiles:
        legacy_defaults = set()
        if has_defaults_table:
            rows = (await db.execute(text("""
                SELECT id FROM model_registry
                 WHERE capability='embedding' AND enabled AND visible AND is_default
            """))).scalars().all()
            legacy_defaults = {str(item) for item in rows}
        matched_legacy = [
            item for item in profiles
            if item.registry_model_id in legacy_defaults
        ]
        if len(matched_legacy) == 1:
            default_profile = matched_legacy[0]
            default_source = "registry_provider_default"
        elif len(matched_legacy) > 1:
            default_error = "AMBIGUOUS_DEFAULT_EMBEDDING_PROFILE"
        elif len(profiles) == 1:
            default_profile = profiles[0]
            default_source = "unique_enabled_profile"
        else:
            default_error = "AMBIGUOUS_DEFAULT_EMBEDDING_PROFILE"
    else:
        default_error = "NO_EXECUTABLE_EMBEDDING_PROFILE"

    return EmbeddingProfileCatalog(
        profiles=profiles,
        default_profile=default_profile,
        default_source=default_source,
        default_error=default_error,
    )


async def resolve_default_embedding_profile(db) -> EmbeddingProfile:
    catalog = await load_embedding_profile_catalog(db)
    if catalog.default_profile is None:
        raise EmbeddingProfileError(
            catalog.default_error or "DEFAULT_EMBEDDING_PROFILE_UNAVAILABLE",
            "no unique executable default Embedding Profile is configured",
        )
    return catalog.default_profile


def public_profile_catalog(catalog: EmbeddingProfileCatalog) -> list[dict[str, Any]]:
    return [
        item.public(
            is_default=(
                catalog.default_profile is not None
                and catalog.default_profile.key == item.key
            )
        )
        for item in catalog.profiles
    ]
