"""Read-only Markdown input contract for the later persistence adapter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable
from uuid import UUID

from app.services.chunking.contracts import sha256_bytes


@dataclass(frozen=True, slots=True)
class MarkdownInput:
    """Verified immutable Markdown payload passed to chunking strategies."""

    doc_id: UUID
    markdown_id: UUID
    markdown: str
    sha: bytes
    enhancement: str | None = None
    caption_manifest: dict | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.doc_id, UUID) or not isinstance(self.markdown_id, UUID):
            raise TypeError("doc_id and markdown_id must be UUID values")
        if not isinstance(self.markdown, str):
            raise TypeError("markdown must be str")
        if not isinstance(self.sha, bytes) or len(self.sha) != 32:
            raise ValueError("sha must be a 32-byte SHA-256 digest")
        if self.sha != sha256_bytes(self.markdown):
            raise ValueError("Markdown digest does not match content")


@runtime_checkable
class MarkdownInputAdapter(Protocol):
    """Explicit-ID input boundary; implementations must not select latest runs."""

    def load_markdown(self, *, doc_id: UUID, markdown_id: UUID) -> MarkdownInput:
        ...
