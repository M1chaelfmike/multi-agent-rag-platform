from datetime import datetime, timezone
from uuid import UUID
import unicodedata

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator


class Upload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=255)
    expires_at: AwareDatetime | None = None

    @field_validator("name")
    @classmethod
    def safe_name(cls, value):
        if (not value.strip() or any(c in "/\\:" or not c.isprintable() for c in value)
                or not value.lower().endswith(".pdf")):
            raise ValueError("Invalid display name")
        return unicodedata.normalize("NFC", value)

    @field_validator("expires_at")
    @classmethod
    def utc(cls, value):
        return value.astimezone(timezone.utc) if value else None


class AssetView(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    asset_id: UUID
    name: str
    file_type: str
    size_bytes: int = Field(ge=0)
    ephemeral: bool
    expires_at: datetime | None
    rev: int
    owner_display: str | None = None


class Receipt(BaseModel):
    batch_id: UUID
    asset_id: UUID
