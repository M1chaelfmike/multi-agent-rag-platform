from datetime import datetime
from typing import Literal

from pydantic import BaseModel


class DocumentRecord(BaseModel):
    """Record for a single uploaded document."""

    document_id: str
    filename: str
    size_bytes: int
    status: Literal["uploaded"] = "uploaded"
    stored_path: str


class DocumentMetadata(BaseModel):
    """Metadata for a document."""

    document_id: str
    filename: str
    size_bytes: int
    status: Literal["uploaded"] = "uploaded"
    stored_path: str


class BatchMetadata(BaseModel):
    """Metadata for a batch of documents."""

    batch_id: str
    created_at: datetime
    status: Literal["uploaded"] = "uploaded"
    total_documents: int
    documents: list[DocumentRecord]


class BatchRecord(BaseModel):
    """Record for a batch of uploaded documents."""

    batch_id: str
    created_at: datetime
    status: Literal["uploaded"] = "uploaded"
    total_documents: int
    documents: list[DocumentRecord]


class BatchUploadResponse(BatchRecord):
    """Batch metadata plus the processing queue acceptance status."""

    processing_status: Literal["queued"] = "queued"
