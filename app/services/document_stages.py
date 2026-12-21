"""Server-owned processing target stages for V5 documents."""
from __future__ import annotations

from enum import StrEnum
import os


class DocumentStage(StrEnum):
    UPLOAD = "UPLOAD"
    MARKDOWN = "MARKDOWN"
    VLM_CAPTION = "VLM_CAPTION"
    CHUNK = "CHUNK"
    EMBEDDING = "EMBEDDING"
    MILVUS = "MILVUS"
    PUBLISHED = "PUBLISHED"


STAGE_ORDER: tuple[DocumentStage, ...] = tuple(DocumentStage)
EXECUTABLE_STAGES: tuple[DocumentStage, ...] = (
    DocumentStage.MARKDOWN,
    DocumentStage.VLM_CAPTION,
    DocumentStage.CHUNK,
    DocumentStage.EMBEDDING,
    DocumentStage.MILVUS,
    DocumentStage.PUBLISHED,
)
# Code-level default ceiling; callers should read get_max_open_stage() at runtime.
MAX_OPEN_STAGE = DocumentStage.UPLOAD


def stage_index(stage: DocumentStage | str) -> int:
    value = stage if isinstance(stage, DocumentStage) else DocumentStage(stage)
    return STAGE_ORDER.index(value)


def get_max_open_stage() -> DocumentStage:
    """Return the authoritative server-side maximum open processing stage."""
    raw = os.getenv("CDP_V5_MAX_OPEN_STAGE", "").strip().upper()
    if not raw:
        return MAX_OPEN_STAGE
    try:
        return DocumentStage(raw)
    except ValueError:
        return MAX_OPEN_STAGE


def is_stage_open(target: DocumentStage | str) -> bool:
    stage = target if isinstance(target, DocumentStage) else DocumentStage(target)
    return stage_index(stage) <= stage_index(get_max_open_stage())


class StageLocked(RuntimeError):
    def __init__(self, target: DocumentStage, maximum: DocumentStage):
        self.target = target
        self.maximum = maximum
        super().__init__(f"{target} is locked; maximum open stage is {maximum}")


def require_open_stage(target: DocumentStage | str) -> DocumentStage:
    stage = target if isinstance(target, DocumentStage) else DocumentStage(target)
    maximum = get_max_open_stage()
    if stage_index(stage) > stage_index(maximum):
        raise StageLocked(stage, maximum)
    return stage


def complete_vector_target(stage: DocumentStage) -> DocumentStage:
    """User-facing vector indexing always finishes with atomic publication."""
    if (
        stage == DocumentStage.MILVUS
        and stage_index(DocumentStage.PUBLISHED) <= stage_index(get_max_open_stage())
    ):
        return DocumentStage.PUBLISHED
    return stage
