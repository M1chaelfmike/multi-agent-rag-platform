"""Contracts for retrying an existing durable processing run."""
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class ProcessingRunRetry(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    reason: str = Field(default="Manual retry", min_length=1, max_length=1000)


class ProcessingRunRetryAccepted(BaseModel):
    run_id: UUID
    batch_id: str
    document_id: str
    status: Literal["queued"] = "queued"
    processing_backend: Literal["p3_postgres_worker"] = "p3_postgres_worker"
    attempt_count: int
    max_attempts: int
    already_queued: bool
    resume_strategy: Literal["checkpoint"] = "checkpoint"
