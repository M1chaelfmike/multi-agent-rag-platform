
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from app.core.config import Settings
from app.services.live_artifact_publication import publish_completed_document
from app.services.document_pipeline_service import (
    run_document_pipeline,
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _save_state(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    temp = path.with_name(path.name + ".tmp")
    temp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temp.replace(path)


def _load_documents(
    settings: Settings,
    batch_id: str,
) -> list[dict]:
    batch_path = settings.task_dir / f"{batch_id}.json"

    batch = json.loads(
        batch_path.read_text(encoding="utf-8")
    )

    if batch.get("batch_id") != batch_id:
        raise ValueError("Batch ID mismatch")

    documents = batch.get("documents")

    if not isinstance(documents, list) or not documents:
        raise ValueError("Batch contains no documents")

    seen = set()

    for document in documents:
        document_id = document.get("document_id")

        if (
            not isinstance(document_id, str)
            or re.fullmatch(r"[0-9a-f]{32}", document_id)
            is None
        ):
            raise ValueError("Invalid document ID")

        if document_id in seen:
            raise ValueError(
                f"Duplicate document ID: {document_id}"
            )

        seen.add(document_id)

    return documents


async def run_batch_pipeline(
    settings: Settings,
    batch_id: str,
) -> dict:
    """Process every document in a batch sequentially."""

    if re.fullmatch(r"[0-9a-f]{32}", batch_id) is None:
        raise ValueError("Invalid batch ID")

    documents = _load_documents(settings, batch_id)

    output_dir = settings.output_dir / batch_id
    state_path = output_dir / "batch_state.json"

    state = {
        "batch_id": batch_id,
        "status": "running",
        "started_at": _now(),
        "total_documents": len(documents),
        "processed_documents": 0,
        "current_document_id": None,
        "documents": [
            {
                "document_id": doc["document_id"],
                "filename": doc.get("filename"),
                "status": "pending",
            }
            for doc in documents
        ],
    }

    _save_state(state_path, state)

    print(
        f"\n[Batch] Starting {batch_id}"
        f" ({len(documents)} documents)"
    )

    for index, item in enumerate(state["documents"], start=1):
        document_id = item["document_id"]

        print(
            f"\n[Batch] Document "
            f"{index}/{len(documents)}: {document_id}"
        )

        item["status"] = "running"
        item["started_at"] = _now()

        state["current_document_id"] = document_id
        state["updated_at"] = _now()

        _save_state(state_path, state)

        try:
            result = await run_document_pipeline(
                settings=settings,
                batch_id=batch_id,
                document_id=document_id,
            )

            # P2-03: publish and verify BEFORE declaring batch item complete.
            await publish_completed_document(
                settings=settings, batch_id=batch_id, document_id=document_id
            )

            item.update({
                "status": "completed",
                "final_markdown": result["final_markdown"],
                "quality_report": result["quality_report"],
                "quality_status": result["quality_status"],
                "completed_at": _now(),
            })

            print(
                f"[Batch] Completed: {document_id}"
            )

        except Exception as exc:
            item.update({
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
                "failed_at": _now(),
            })

            print(
                f"[Batch] Failed: {document_id}"
                f" - {exc}"
            )

        finally:
            state["processed_documents"] = index
            state["current_document_id"] = None
            state["updated_at"] = _now()

            _save_state(state_path, state)

    completed = sum(
        item["status"] == "completed"
        for item in state["documents"]
    )

    failed = sum(
        item["status"] == "failed"
        for item in state["documents"]
    )

    needs_review = sum(
        item["status"] == "completed"
        and item.get("quality_status") == "needs_review"
        for item in state["documents"]
    )

    if failed == 0:
        batch_status = "completed"
    elif completed == 0:
        batch_status = "failed"
    else:
        batch_status = "partial_failed"

    state.update({
        "status": batch_status,
        "completed_documents": completed,
        "failed_documents": failed,
        "needs_review_documents": needs_review,
        "completed_at": _now(),
    })

    _save_state(state_path, state)

    print("\n=== Batch Summary ===")
    print("Status:", batch_status)
    print("Total:", len(documents))
    print("Completed:", completed)
    print("Failed:", failed)
    print("Needs review:", needs_review)

    return state
