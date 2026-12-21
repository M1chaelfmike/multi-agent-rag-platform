"""Read operational facts from PostgreSQL and existing local run manifests."""
import asyncio
from collections import defaultdict
from datetime import datetime
import json
import math
from pathlib import Path

from sqlalchemy import select, text

from app.models.business import BatchDocument
from app.services.caption_regeneration import caption_occurrence
from app.services.pipeline_checkpoints import STAGES


def manifest(root: Path, file: Path) -> dict:
    try:
        if file.is_symlink() or not file.resolve().is_relative_to(root.resolve()):
            return {}
        value = json.loads(file.read_text(encoding="utf-8-sig"))
        return value if isinstance(value, dict) else {}
    except (ValueError, OSError):
        return {}


def _duration(stage) -> float | None:
    if not isinstance(stage, dict):
        return None
    try:
        start = datetime.fromisoformat(stage["started_at"])
        end = datetime.fromisoformat(stage.get("completed_at") or stage["failed_at"])
        seconds = (end - start).total_seconds()
        return round(seconds * 1000, 2) if seconds >= 0 else None
    except (KeyError, ValueError, TypeError):
        return None


def run_observation(occurrence, settings) -> dict:
    if occurrence is None:
        return {}
    batch, document = occurrence.batch_id.hex, occurrence.id.hex
    folder = settings.output_dir / batch / document
    data = manifest(settings.output_dir, folder / "pipeline_state.json")
    timings = {}
    stages = data.get("stages")
    if isinstance(stages, dict):
        for name in STAGES:
            timing = _duration(stages.get(name))
            if timing is not None:
                timings[name] = timing
    progress_root = settings.mineru_dir.parent / "vlm_checkpoints"
    progress = manifest(progress_root, progress_root / batch / document / "progress.json")
    counts = {key: progress[key] for key in ("total_images", "completed_images", "failed_images")
              if type(progress.get(key)) is int and progress[key] >= 0}
    return {"stage_timings_ms": timings, "image_progress": counts or None}


async def operation_summary(conn):
    status_tables = ("processing_runs", "vector_index_jobs", "knowledge_base_embedding_rebuilds")
    counts = {}
    for name in status_tables:
        if (await conn.execute(text("SELECT to_regclass(:name) IS NOT NULL"), {"name": "public." + name})).scalar_one():
            counts[name] = dict((await conn.execute(text(
                f"SELECT status,count(*) FROM {name} GROUP BY status"
            ))).all())
    workers = (await conn.execute(text("""
        SELECT count(DISTINCT worker_id) FILTER (
                  WHERE status='running' AND lease_expires_at > now()) AS active_worker_leases,
               max(heartbeat_at) FILTER (
                  WHERE status='running' AND lease_expires_at > now()) AS latest_active_heartbeat,
               max(finished_at) AS latest_pdf_completion,
               coalesce(sum(greatest(attempt_count-1,0)),0) AS repeat_attempts
        FROM processing_runs
    """))).mappings().one()
    retries = (await conn.execute(text(
        "SELECT count(*) FROM processing_stage_runs WHERE stage_name='manual_retry'"
    ))).scalar_one()
    return {"status_counts": counts, **workers, "manual_retry_requests": retries}


def aggregate_captions(settings, rows) -> list[dict]:
    groups = defaultdict(list)
    for provider, model, occurrence in rows:
        if occurrence is None:
            continue
        root = settings.mineru_dir
        folder = root / occurrence.batch_id.hex / occurrence.id.hex
        data = manifest(root, folder / "caption_manifest.json")
        images = data.get("images")
        if data.get("status") == "completed" and isinstance(images, list):
            groups[provider, model].extend(img for img in images if isinstance(img, dict))
    result = []
    for (provider, model), images in sorted(groups.items()):
        times = [img["duration_seconds"] for img in images
                 if type(img.get("duration_seconds")) in (int, float) and math.isfinite(img["duration_seconds"]) and img["duration_seconds"] >= 0]
        totals = {}
        for key in ("prompt_tokens", "completion_tokens"):
            observed = [img[key] for img in images if type(img.get(key)) is int and img[key] >= 0]
            totals[key] = sum(observed) if observed else None
        result.append({"provider": provider, "model": model, "purpose": "vlm_caption",
                       "successful_images": len(images),
                       "average_success_ms": round(sum(times) * 1000 / len(times), 2) if times else None,
                       **totals})
    return result


async def recent_model_observations(session, settings, limit: int):
    available = (await session.execute(text(
        "SELECT to_regclass('public.processing_run_model_configs') IS NOT NULL"
    ))).scalar_one()
    if not available:
        return []
    recent = (await session.execute(text("""
        SELECT r.id, r.document_id, m.config->>'provider' AS provider, m.config->>'model' AS model
        FROM processing_runs r JOIN processing_run_model_configs m ON m.run_id=r.id
        WHERE r.status='completed' AND m.config->>'provider' ~ '^[a-z][a-z0-9_-]{0,63}$'
          AND m.config->>'model' IS NOT NULL
        ORDER BY r.finished_at DESC NULLS LAST,r.id LIMIT :limit
    """), {"limit": limit})).mappings().all()
    if not recent:
        return []
    grouped = defaultdict(list)
    candidates = (await session.scalars(select(BatchDocument).where(
        BatchDocument.document_id.in_({row["document_id"] for row in recent})
    ))).all()
    for candidate in candidates:
        grouped[candidate.document_id].append(candidate)
    rows = [(row["provider"], row["model"], caption_occurrence(row["id"], grouped[row["document_id"]]))
            for row in recent]
    return await asyncio.to_thread(aggregate_captions, settings, rows)
