"""Append-only immutable processing event logging and actor presentation helpers."""
from __future__ import annotations

import json
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import select, text


# The caller has already verified a current association and its document ACL.
# Both documents and KBs support explicit history denials.
HISTORY_ALLOWED = """NOT EXISTS (
    SELECT FROM resource_grants h WHERE h.grantee_id=:actor
      AND (h.doc_id=d.processing_doc_id OR h.kb_id=l.kb_id)
      AND h.action='history' AND h.effect='deny' AND h.revoked_at IS NULL
      AND (h.expiry IS NULL OR h.expiry>clock_timestamp())
)"""


async def record_processing_event(
    db,
    *,
    document_id: UUID,
    event_type: str,
    state: str,
    source_version_id: UUID | None = None,
    job_id: UUID | None = None,
    run_number: int | None = None,
    stage: str | None = None,
    attempt_number: int | None = None,
    actor_id: UUID | None = None,
    executor_type: str = "system",
    duration_ms: int | None = None,
    error_code: str | None = None,
    error_message: str | None = None,
    detail: dict[str, Any] | None = None,
) -> UUID:
    """Insert a single immutable event row into v5_document_processing_events."""
    event_id = uuid4()
    safe_duration = max(0, int(duration_ms)) if duration_ms is not None else None
    safe_executor = executor_type if executor_type in {"user", "worker", "system"} else "system"
    await db.execute(
        text("""
            INSERT INTO v5_document_processing_events(
                event_id, document_id, source_version_id, job_id, run_number,
                stage, attempt_number, event_type, state, actor_id,
                executor_type, duration_ms, error_code, error_message,
                detail, created_at
            ) VALUES (
                :event_id, :document_id, :source_version_id, :job_id, :run_number,
                :stage, :attempt_number, :event_type, :state, :actor_id,
                :executor_type, :duration_ms, :error_code, :error_message,
                CAST(:detail AS jsonb), clock_timestamp()
            )
        """),
        {
            "event_id": event_id,
            "document_id": document_id,
            "source_version_id": source_version_id,
            "job_id": job_id,
            "run_number": run_number,
            "stage": stage,
            "attempt_number": attempt_number,
            "event_type": event_type,
            "state": state,
            "actor_id": actor_id,
            "executor_type": safe_executor,
            "duration_ms": safe_duration,
            "error_code": error_code,
            "error_message": error_message[:2000] if error_message else None,
            "detail": json.dumps(detail or {}, ensure_ascii=False, separators=(",", ":")),
        },
    )
    return event_id


def document_business_code(document_id: UUID) -> str:
    """Return a deterministic non-UUID business identifier for UI display."""
    return f"DOC-{document_id.hex[:8].upper()}"


async def resolve_actor_map(db, principal_ids: set[UUID]) -> dict[UUID, dict[str, Any]]:
    """Resolve principal UUIDs into display labels respecting deleted-account rules."""
    if not principal_ids:
        return {}
    from app.models.identity import Principal
    from app.services.user_display import (
        ACCOUNT_DELETED,
        ACCOUNT_NORMAL,
        UNKNOWN_ACCOUNT_LABEL,
        resolve_account_presentations,
    )

    presentations = await resolve_account_presentations(db, principal_ids)
    normal_ids = {
        uid for uid, (_, status) in presentations.items() if status == ACCOUNT_NORMAL
    }
    subjects: dict[UUID, str] = {}
    if normal_ids:
        rows = (
            await db.execute(
                select(Principal.principal_id, Principal.subject).where(
                    Principal.principal_id.in_(normal_ids),
                )
            )
        ).all()
        subjects = {pid: subj for pid, subj in rows if subj}

    resolved: dict[UUID, dict[str, Any]] = {}
    for pid in principal_ids:
        if pid in presentations:
            label, status = presentations[pid]
            if status == ACCOUNT_DELETED:
                resolved[pid] = {
                    "actor_type": "deleted",
                    "actor_name": label,
                    "actor_employee_id": None,
                }
            elif status == ACCOUNT_NORMAL:
                resolved[pid] = {
                    "actor_type": "user",
                    "actor_name": label,
                    "actor_employee_id": subjects.get(pid),
                }
            else:
                resolved[pid] = {
                    "actor_type": "unknown",
                    "actor_name": UNKNOWN_ACCOUNT_LABEL,
                    "actor_employee_id": None,
                }
        else:
            resolved[pid] = {
                "actor_type": "unknown",
                "actor_name": UNKNOWN_ACCOUNT_LABEL,
                "actor_employee_id": None,
            }
    return resolved


def executor_label(executor_type: str | None) -> str:
    if executor_type == "worker":
        return "系统 Worker"
    if executor_type == "user":
        return "发起人"
    return "系统"
