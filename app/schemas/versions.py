"""Public projections contain business identifiers and plain text only."""
from typing import Literal
from uuid import UUID

from app.schemas.knowledge import Input, Revision


class VersionSummary(Input):
    version_id: UUID
    state: Literal["published", "history"]
    milestone: int


class History(Revision):
    display: UUID | None
    retrieval: UUID | None
    versions: list[VersionSummary]


class Candidates(Revision):
    candidate: UUID | None
    versions: list[UUID]


class ImageCaption(Input):
    image_id: UUID
    caption_id: UUID
    caption: str


class Manuscript(Revision):
    version_id: UUID
    state: Literal["candidate", "published", "history"]
    markdown_id: UUID | None
    parent_markdown: UUID | None
    markdown: str
    images: list[ImageCaption]
