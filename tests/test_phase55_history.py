from contextlib import nullcontext
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import asyncio

from app.schemas.document_management import ProcessingHistoryEvent
from app.services.document_upload import UploadOnlyDocumentService


def test_history_reads_document_ledger_once_and_preserves_retries(monkeypatch):
    doc, source, user, job, stage = (uuid4() for _ in range(5))
    now = datetime.now(timezone.utc)
    common = dict(source_version_id=source, created_at=now)
    originals = [dict(**common, revision=2, filename="report.pdf", target_stage="CHUNK", created_by=user)]
    base = dict(**common, job_id=job, run_number=2)
    events = [dict(**base, event_id=uuid4(), stage=None, attempt_number=None,
                   event_type="run.retried", state="queued", actor_id=user, executor_type="user",
                   duration_ms=None, error_code=None, error_message=None, detail={})]
    rows = [dict(**base, requested_by=user, parent_job_id=None, state="succeeded",
                 run_kind="continue", target_stage="CHUNK", started_at=now, finished_at=now,
                 purpose=None, stage_row_id=stage, attempt_row_id=uuid4(), stage="CHUNK",
                 stage_state="succeeded", attempt_state=state, attempt_number=i, attempt_start=now,
                 attempt_end=now, duration_ms=0, error_code="ReadTimeout" if i == 1 else None)
            for i, state in enumerate(("failed", "succeeded"), 1)]
    rows.append(dict(rows[0], stage="MARKDOWN", stage_row_id=uuid4(),
                     stage_state="skipped", attempt_row_id=None))
    results = []
    for data in (originals, events, rows):
        result = Mock()
        result.mappings.return_value.all.return_value = data
        results.append(result)
    db = SimpleNamespace(execute=AsyncMock(side_effect=results))
    api = SimpleNamespace(db=db, owner=user, policy=None, transaction=nullcontext)
    service = UploadOnlyDocumentService(api, None)
    service.access.resolve_document_context = AsyncMock()
    actors = AsyncMock(return_value={user: dict(actor_type="user", actor_name="李明", actor_employee_id=None)})
    monkeypatch.setattr("app.services.processing_events.resolve_actor_map", actors)
    output = [ProcessingHistoryEvent(**row) for row in asyncio.run(service.history(doc, None))]
    service.access.resolve_document_context.assert_awaited_once_with(doc, None)
    actors.assert_awaited_once_with(db, {user})
    assert db.execute.await_count == 3
    assert {e.kind for e in output} == {"replace", "run.retried", "processing_job"}
    summary, = [e for e in output if e.kind == "processing_job"]
    assert summary.job_id == job and summary.revision == 2 and summary.actor_name == "李明"
    assert summary.skipped_stages == ["MARKDOWN"]
    assert [a.state for a in summary.attempts] == ["failed", "succeeded"]
    assert summary.attempts[0].error_code == "ReadTimeout"
    assert summary.duration_ms == 0 and summary.state == "succeeded"
