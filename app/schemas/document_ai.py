"""Public fields only. Registry snapshots and model input never leave the service."""
from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator

Title = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=255)]
Description = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
Keyword = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]


class DocumentAIEdit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    revision: int = Field(ge=0)
    markdown_version_id: UUID | None
    title: Title | None = None
    description: Description | None = None
    keywords: list[Keyword] | None = Field(default=None, min_length=1, max_length=20)

    @model_validator(mode="after")
    def changed(self):
        if not self.model_fields_set.intersection({"title", "description", "keywords"}):
            raise ValueError("NO_CHANGES")
        return self

    @field_validator("keywords")
    @classmethod
    def unique(cls, value):
        return list(dict.fromkeys(value)) if value else value


class DocumentAIInfo(BaseModel):
    revision: int
    markdown_version_id: UUID | None
    title: str | None
    description: str | None
    keywords: list[str] | None
    protected_fields: list[str]
    ai_fields: list[str]
    model: str | None
    generated_at: datetime | None
    status: Literal["missing", "queued", "running", "completed", "failed", "stale", "restricted", "cancelled"]
    error: str | None
    job_id: UUID | None
    can_generate: bool
    can_edit: bool


class DocumentAIBatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    document_ids: list[UUID] = Field(min_length=1, max_length=100)
    kb_id: UUID | None = None
    mode: Literal["missing", "regenerate"]
    dry_run: bool


class DocumentAIItem(BaseModel):
    document_id: UUID
    reason: str | None
    job_id: UUID | None


class DocumentAIBatchResult(BaseModel):
    total: int
    eligible: int
    skipped: int
    items: list[DocumentAIItem]
