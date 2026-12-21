"""Document and knowledge-base membership contracts (P1-04)."""
from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator


class DocumentRead(BaseModel):
    id: UUID
    source_file_id: UUID
    sha256: str
    size_bytes: int
    storage_status: str
    title: str | None
    original_filename: str | None = None
    authors: list[Any]
    doi: str | None
    page_count: int | None
    language: str | None
    document_type: str
    metadata: dict[str, Any]
    created_at: datetime
    updated_at: datetime
    latest_run_status: str | None = None
    latest_chunk_count: int | None = None


class DocumentPage(BaseModel):
    items: list[DocumentRead]
    total: int = Field(ge=0)
    offset: int = Field(ge=0)
    limit: int = Field(ge=1)


class DocumentPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str | None = Field(default=None, max_length=1000)
    authors: list[JsonValue] | None = Field(default=None, max_length=200)
    doi: str | None = Field(default=None, max_length=255)
    page_count: int | None = Field(default=None, gt=0)
    language: str | None = Field(default=None, max_length=16)
    document_type: str | None = Field(default=None, min_length=1, max_length=40)
    metadata: dict[str, JsonValue] | None = None

    @model_validator(mode="after")
    def validate_changes(self) -> "DocumentPatch":
        if not self.model_fields_set:
            raise ValueError("PATCH must specify at least one field")
        for key in ("authors", "document_type", "metadata"):
            if key in self.model_fields_set and getattr(self, key) is None:
                raise ValueError(f"{key} cannot be null")
        return self


class MembershipRead(BaseModel):
    kb_id: UUID
    document_id: UUID
    created: bool
