"""P1-03: public request/response schemas for knowledge base CRUD."""
from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, JsonValue, StringConstraints, model_validator

KBName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
KBDescription = Annotated[str, StringConstraints(strip_whitespace=True, max_length=5000)]
KBStatus = Literal["active", "archived"]


class KnowledgeBaseCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: KBName
    description: KBDescription | None = None
    settings: dict[str, JsonValue] = Field(default_factory=dict)
    embedding_model_id: UUID | None = None
    reranker_model_id: UUID | None = None


class KnowledgeBasePatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: KBName | None = None
    description: KBDescription | None = None
    settings: dict[str, JsonValue] | None = None
    status: KBStatus | None = None

    @model_validator(mode="after")
    def validate_patch(self) -> "KnowledgeBasePatch":
        if not self.model_fields_set:
            raise ValueError("PATCH must contain at least one editable field")
        for field_name in ("name", "settings", "status"):
            if field_name in self.model_fields_set and getattr(self, field_name) is None:
                raise ValueError(f"{field_name} cannot be null")
        return self


class KnowledgeBaseRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    name: str
    description: str | None
    # SQLAlchemy's column is named 'settings' but its Python ORM attribute is 'settings_json'.
    settings: dict[str, Any] = Field(validation_alias="settings_json")
    status: KBStatus
    created_at: datetime
    updated_at: datetime


class KnowledgeBasePage(BaseModel):
    items: list[KnowledgeBaseRead]
    total: int = Field(ge=0)
    limit: int = Field(ge=1)
    offset: int = Field(ge=0)
