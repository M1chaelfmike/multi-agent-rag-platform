from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator


Purpose = Literal["vlm_caption", "embedding", "reranker", "answer_llm", "chat"]
RegistryCapability = Literal["vlm_caption", "embedding", "reranker", "chat"]
ModelFeature = Literal["tool_calling", "json_object", "json_schema", "reasoning", "streaming"]
ProviderID = Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[a-z][a-z0-9_-]*$")]
SemanticLabel = Annotated[str, Field(min_length=1, max_length=100, pattern=r"^[A-Za-z0-9_.:/-]+$")]


class ModelMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    context_tokens: int | None = Field(default=None, ge=1, le=10_000_000)
    model_revision: SemanticLabel | None = None
    vector_contract: SemanticLabel | None = None
    embedding_metric: Literal["cosine", "l2", "ip"] | None = None
    max_output_tokens: int | None = Field(default=None, ge=1, le=1_000_000)
    input_modalities: list[Literal["text", "image"]] | None = Field(default=None, max_length=2)
    reasoning_efforts: list[Literal["low", "high", "max"]] | None = Field(default=None, max_length=3)
    generation_parameters: list[Literal["temperature", "max_tokens", "timeout_seconds", "thinking",
                                       "reasoning_effort", "response_format", "streaming"]] | None = Field(default=None,
                                                                                                          max_length=7)
    features: dict[ModelFeature, Literal["declared", "unknown", "unsupported"]] | None = None


class ModelDraft(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    provider_id: ProviderID
    capability: RegistryCapability
    api_model_name: str = Field(min_length=1, max_length=200, pattern=r"^[^\x00-\x1f\x7f]+$")
    display_name: str = Field(min_length=1, max_length=200)
    model_metadata: ModelMetadata = Field(default_factory=ModelMetadata)
    identity_id: UUID | None = None


class CanonicalModelDraft(BaseModel):
    """V4.1.2 registration contract; purpose is not a user-facing model type."""
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    provider_id: ProviderID
    model_type: Literal["chat", "embedding", "reranker"]
    api_model_name: str = Field(min_length=1, max_length=200, pattern=r"^[^\x00-\x1f\x7f]+$")
    display_name: str = Field(min_length=1, max_length=200)
    model_metadata: ModelMetadata = Field(default_factory=ModelMetadata)

    # Creation only. Re-use the existing immutable embedding dimension.
    dimension: int | None = Field(default=None, strict=True, ge=1, le=65536)

    @model_validator(mode="after")
    def validate_capability_metadata(self):
        if self.dimension is not None:
            if (self.provider_id not in {"dashscope", "cloud", "siliconflow"}
                    or self.model_type != "embedding"):
                raise ValueError("MODEL_METADATA_CAPABILITY_MISMATCH")
            if self.provider_id == "dashscope":
                from app.schemas.providers import dashscope_dimension

                dashscope_dimension(self.api_model_name, self.dimension)
            else:
                from app.services.embedding_real_contract import SUPPORTED_DIMENSIONS

                if self.dimension not in SUPPORTED_DIMENSIONS:
                    raise ValueError("EMBEDDING_DIMENSION_UNSUPPORTED")
        metadata = self.model_metadata
        if self.model_type != "chat":
            if metadata.features or metadata.input_modalities is not None or metadata.reasoning_efforts is not None or metadata.generation_parameters is not None:
                raise ValueError("MODEL_METADATA_CAPABILITY_MISMATCH")
        elif metadata.input_modalities is not None and (
            "text" not in metadata.input_modalities or len(set(metadata.input_modalities)) != len(metadata.input_modalities)
        ):
            raise ValueError("MODEL_INPUT_MODALITIES_INVALID")
        if self.model_type != "embedding" and metadata.vector_contract is not None:
            raise ValueError("MODEL_METADATA_CAPABILITY_MISMATCH")
        if self.model_type != "embedding" and metadata.embedding_metric is not None:
            raise ValueError("MODEL_METADATA_CAPABILITY_MISMATCH")
        if "json_schema" in (metadata.features or {}):
            raise ValueError("MODEL_FEATURE_NOT_REGISTRABLE")
        return self


class ModelPatch(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    row_version: int = Field(ge=1)
    display_name: str | None = Field(default=None, min_length=1, max_length=200)
    enabled: bool | None = None
    visible: bool | None = None
    model_metadata: ModelMetadata | None = None
    add_feature: ModelFeature | None = None
    confirm_disable: bool | None = None
    expected_impact_digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def reject_null_fields(self):
        if any(getattr(self, key) is None for key in self.model_fields_set):
            raise ValueError("Model fields cannot be null")
        return self


class CanonicalConfigPatch(BaseModel):
    """Editable configuration only; no client-owned verification state."""
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    context_tokens: int | None = Field(default=None, ge=1, le=10_000_000)
    model_revision: SemanticLabel | None = None
    vector_contract: SemanticLabel | None = None
    embedding_metric: Literal["cosine", "l2", "ip"] | None = None
    max_output_tokens: int | None = Field(default=None, ge=1, le=1_000_000)
    reasoning_efforts: list[Literal["low", "high", "max"]] | None = Field(default=None, max_length=3)
    generation_parameters: list[Literal["temperature", "max_tokens", "timeout_seconds", "thinking",
                                       "reasoning_effort", "response_format", "streaming"]] | None = Field(default=None, max_length=7)

    @model_validator(mode="after")
    def validate_patch(self):
        if not self.model_fields_set:
            raise ValueError("MODEL_CONFIGURATION_EMPTY")
        for key in ("reasoning_efforts", "generation_parameters"):
            values = getattr(self, key)
            if values is not None and len(values) != len(set(values)):
                raise ValueError("MODEL_CONFIGURATION_DUPLICATE_VALUE")
        return self


class CanonicalModelEdit(BaseModel):
    """One explicit edit of the canonical resource or its Vision request options."""
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    row_version: int = Field(ge=1)
    display_name: str | None = Field(default=None, min_length=1, max_length=200)
    add_feature: Literal["vision", "reasoning", "tool_calling", "json_object", "streaming"] | None = None

    model_metadata: CanonicalConfigPatch | None = None
    vision_metadata: CanonicalConfigPatch | None = None

    @model_validator(mode="after")
    def validate_edit(self):
        fields = self.model_fields_set - {"row_version"}
        if len(fields) != 1 or any(getattr(self, key) is None for key in fields):
            raise ValueError("MODEL_CANONICAL_SINGLE_EDIT_REQUIRED")
        return self


class CanonicalModelLifecycle(BaseModel):
    """One identity-level lifecycle transition; disable requires fresh consent."""
    model_config = ConfigDict(extra="forbid")
    row_version: int = Field(ge=1)
    state: Literal["enabled", "hidden", "disabled"]
    confirm_disable: bool | None = None
    expected_impact_digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_transition(self):
        confirmation_fields = self.model_fields_set & {"confirm_disable", "expected_impact_digest"}
        if self.state == "disabled":
            if self.confirm_disable is not True or not self.expected_impact_digest:
                raise ValueError("MODEL_DISABLE_CONFIRMATION_REQUIRED")
        elif confirmation_fields:
            raise ValueError("MODEL_LIFECYCLE_CONFIRMATION_NOT_APPLICABLE")
        return self


class CanonicalModelDelete(BaseModel):
    model_config = ConfigDict(extra="forbid")
    row_version: int = Field(ge=1)
    confirm_delete: bool = Field(strict=True)
    expected_impact_digest: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_confirmation(self):
        if self.confirm_delete is not True:
            raise ValueError("MODEL_DELETE_CONFIRMATION_REQUIRED")
        return self


class CanonicalVisionRemoval(BaseModel):
    model_config = ConfigDict(extra="forbid")
    row_version: int = Field(ge=1)
    confirm_remove: bool = Field(strict=True)
    expected_impact_digest: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_confirmation(self):
        if self.confirm_remove is not True:
            raise ValueError("MODEL_VISION_REMOVE_CONFIRMATION_REQUIRED")
        return self


class ModelDefault(BaseModel):
    model_config = ConfigDict(extra="forbid")
    row_version: int = Field(ge=1)
    is_default: bool = True


class GlobalSingleDefaultUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    row_version: int = Field(ge=1)
    model_id: UUID | None = None


class CanonicalCaptionDefaultUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    row_version: int = Field(ge=1)
    # Explicit null clears the slot; omission is an invalid request.
    model_id: UUID | None


class GlobalKnowledgeBaseDefaultUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    row_version: int = Field(ge=1)
    embedding_model_id: UUID | None = None
    reranker_model_id: UUID | None = None

    @model_validator(mode="after")
    def require_update(self):
        if not self.model_fields_set.intersection({"embedding_model_id", "reranker_model_id"}):
            raise ValueError("DEFAULT_MODEL_REQUIRED")
        return self


class ModelVerify(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: UUID
    feature: ModelFeature | None = None


class CanonicalModelVerify(BaseModel):
    """One independent probe on a public model; never a composite probe."""
    model_config = ConfigDict(extra="forbid")
    request_id: UUID
    capability: Literal["chat", "embedding", "reranker", "vision", "reasoning",
                        "tool_calling", "json_object", "streaming"]


class ModelSelection(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    provider: ProviderID
    model: str = Field(min_length=1, max_length=200)


class ModelProbe(ModelSelection):
    purpose: Purpose


class EmbeddingSelection(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    provider: ProviderID | None = None
    model: str | None = Field(default=None, min_length=1, max_length=200)
    embedding_model_id: UUID | None = None
    reranker_model_id: UUID | None = None

    @model_validator(mode="after")
    def one_identity(self):
        by_name = self.provider is not None and self.model is not None
        if (self.provider is None) != (self.model is None) or by_name == (self.embedding_model_id is not None):
            raise ValueError("Supply embedding_model_id or provider and model")
        return self


class RerankerBindingUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reranker_model_id: UUID | None
    version: int = Field(ge=0)


class CaptionSelection(ModelSelection):
    concurrency: int | None = Field(default=None, ge=1, le=8)
    retries: int | None = Field(default=None, ge=0, le=4)


class CaptionRegeneration(ModelSelection):
    language: Literal["auto", "en", "zh"] = "auto"
    request_id: UUID


class IndexSelection(ModelSelection):
    provider: ProviderID | None = None
    model: str | None = Field(default=None, min_length=1, max_length=200)
    run_id: UUID
    replaces_scope_id: UUID | None = None

    @model_validator(mode="after")
    def validate_selection(self):
        if (self.provider is None) != (self.model is None):
            raise ValueError("provider and model must be supplied together")
        return self


class SearchSelection(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    query: str = Field(min_length=1, max_length=32000)
    embedding: ModelSelection | None = None
    reranker: ModelSelection | None = None
    reranker_model_id: UUID | None = None
    rerank_mode: Literal["default", "off", "override"] | None = None
    allow_reranker_degradation: bool = False
    candidate_top_k: int = Field(default=10, ge=1, le=200)
    final_top_k: int = Field(default=5, ge=1, le=100)
    mode: Literal["vector", "keyword", "hybrid"] = "vector"
    keyword_top_k: int = Field(default=10, ge=1, le=200)
    rrf_k: int = Field(default=60, ge=1, le=200)

    @model_validator(mode="after")
    def validate_top_k(self):
        overrides = int(self.reranker is not None) + int(self.reranker_model_id is not None)
        if (overrides > 1 or (self.rerank_mode == "override" and overrides != 1)
                or (self.rerank_mode in {"off", "default"} and overrides)
                or (self.reranker_model_id is not None and self.rerank_mode != "override")):
            raise ValueError("Reranker override requires one model and an override mode")
        explicit = self.model_fields_set
        # Values omitted by the caller are resolved against deployment config in the route.
        if {"mode", "final_top_k"} <= explicit:
            if ("candidate_top_k" in explicit and self.mode in {"vector", "hybrid"}
                    and self.final_top_k > self.candidate_top_k):
                raise ValueError("final_top_k must be at most candidate_top_k")
            if ("keyword_top_k" in explicit and self.mode in {"keyword", "hybrid"}
                    and self.final_top_k > self.keyword_top_k):
                raise ValueError("final_top_k must be at most keyword_top_k")
        return self
