"""Read projections for 0024 chunk builds."""

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, JsonValue


class Selection(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    strategy_id: str = Field(min_length=1, max_length=64)
    strategy_revision: str = Field(min_length=1, max_length=512)
    params: dict[str, int] = Field(default_factory=dict)


class StrategyView(BaseModel):
    strategy_id: str
    strategy_rev: str
    display_name: str
    description: str
    is_default: bool = False
    available: bool
    unavailable_reason: str | None
    config_fields: dict[str, dict[str, JsonValue]]


class BuildView(BaseModel):
    build_id: UUID
    doc_id: UUID
    markdown_id: UUID
    strategy_id: str | None
    display_name: str
    strategy_rev: str
    params_hash: str
    params: dict[str, JsonValue] | None
    created_at: datetime
    chunk_count: int
    status: str
    validation: Literal["passed_at_build", "not_recorded"]


class ChunkView(BaseModel):
    chunk_id: UUID
    seq: int
    sha: str
    text: str
    span: dict[str, JsonValue]
    metadata_rev: int
    metadata: dict[str, JsonValue]


class ChunkPage(BaseModel):
    build_id: UUID
    total: int
    items: list[ChunkView]
    next_cursor: str | None
