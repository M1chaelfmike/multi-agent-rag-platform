
import asyncio
import json
import re
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile

from app.core.config import Settings
from app.services.mineru_client import MinerUClient
from app.services.mineru_result_processor import process_result
from app.services.minio_asset_service import upload_mineru_images
from app.services.markdown_asset_processor import build_asset_markdown
from app.services.vlm_caption_service import (
    B4_PROMPT_VERSION,
    B4_REQUEST_PARAMETERS,
    caption_markdown_images,
    is_current_b4_caption_manifest,
)
from app.services.markdown_finalizer import FINAL_MARKDOWN_FORMAT_VERSION, finalize_markdown
from app.services.table_caption_service import TABLE_CAPTION_VERSION, describe_markdown_tables
from app.services.pipeline_checkpoints import PipelineCheckpoints, input_digest
from app.services.mineru_result_processor import RESULT_PROCESSOR_VERSION
from app.services.pdf_text_recovery import PDF_TEXT_RECOVERY_VERSION


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    temp_path = path.with_name(path.name + ".tmp")
    temp_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temp_path.replace(path)


def _check_id(value: str) -> None:
    if re.fullmatch(r"[0-9a-f]{32}", value) is None:
        raise ValueError(f"Invalid identifier: {value}")


async def mineru_stage_inputs(settings: Settings, pdf_path: Path, filename: str) -> dict:
    source = getattr(settings, "VLM_RECAPTION_SOURCE", "")
    inputs = {"pdf_sha256": await input_digest(pdf_path, settings.DATA_DIR), "filename": filename}
    if source:
        return {**inputs, "recaption_source": source}
    return {**inputs, "backend": settings.MINERU_BACKEND, "server_url": settings.MINERU_VLM_SERVER_URL}


def extraction_stage_inputs(settings: Settings) -> dict:
    source = getattr(settings, "VLM_RECAPTION_SOURCE", "")
    if source:
        return {"recaption_source": source}
    return {"processor_version": RESULT_PROCESSOR_VERSION, "recovery_version": PDF_TEXT_RECOVERY_VERSION}


def _check_zip(path: Path) -> bool:
    if not path.is_file():
        return False

    try:
        with ZipFile(path) as archive:
            if archive.testzip() is not None:
                return False
    except (BadZipFile, OSError):
        return False

    return True


def _get_document(
    settings: Settings,
    batch_id: str,
    document_id: str,
) -> dict:
    batch_path = settings.task_dir / f"{batch_id}.json"

    batch = json.loads(
        batch_path.read_text(encoding="utf-8")
    )

    if batch["batch_id"] != batch_id:
        raise ValueError("Batch ID mismatch")

    for document in batch["documents"]:
        if document["document_id"] == document_id:
            return document

    raise ValueError("Document not found in batch")


async def _run_mineru(
    settings: Settings,
    pdf_path: Path,
    original_name: str,
    zip_path: Path,
    state: dict,
    state_path: Path,
) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)

    async with MinerUClient(settings) as mineru:
        submission = await mineru.submit_pdf(
            pdf_path,
            original_name=original_name,
        )

        task_id = submission["task_id"]
        state["mineru_task_id"] = task_id
        from app.services.infrastructure_clients import active_infrastructure

        current = active_infrastructure.get()
        if current is not None:
            config = current.services["mineru"][0]
            state["mineru_configuration"] = {
                **config.reference.model_dump(), "endpoint": str(config.settings.endpoint),
                "backend": settings.MINERU_BACKEND, "server_url": settings.MINERU_VLM_SERVER_URL or None,
            }
        _save_json(state_path, state)

        deadline = (
            time.monotonic()
            + settings.MINERU_TASK_TIMEOUT_SECONDS
        )

        while True:
            task = await mineru.get_task(task_id)
            status = str(task["status"]).lower()

            print(f"[MinerU] {task_id}: {status}")

            if status == "completed":
                break

            if status in ("failed", "error", "cancelled"):
                raise RuntimeError(
                    f"MinerU task failed: {status}"
                )

            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"MinerU task timed out: {task_id}"
                )

            await asyncio.sleep(
                settings.MINERU_POLL_INTERVAL_SECONDS
            )

        await mineru.download_zip(task_id, zip_path)


def _build_quality_report(
    settings: Settings,
    batch_id: str,
    document_id: str,
    final_path: Path,
) -> dict:
    result_dir = (
        settings.mineru_dir / batch_id / document_id
    )

    manifest = json.loads(
        (result_dir / "result_manifest.json").read_text(
            encoding="utf-8"
        )
    )

    def resolve_extracted_path(value: str, label: str) -> Path:
        relative = PurePosixPath(value)
        if (
            relative.is_absolute()
            or not relative.parts
            or ".." in relative.parts
            or any(part in {"", "."} for part in relative.parts)
        ):
            raise ValueError(f"Unsafe {label} path")

        extract_dir = result_dir / "extracted"
        resolved = extract_dir.joinpath(*relative.parts).resolve()
        if not resolved.is_relative_to(extract_dir.resolve()):
            raise ValueError(f"{label} path escapes extraction directory")
        return resolved

    # "markdown" is the active downstream Markdown (recovered sidecar when
    # available); "source_markdown" always points to untouched MinerU output.
    source_relative = manifest.get(
        "source_markdown",
        manifest["markdown"],
    )
    active_path = resolve_extracted_path(
        manifest["markdown"],
        "Markdown",
    )
    source_path = resolve_extracted_path(
        source_relative,
        "source Markdown",
    )

    source_markdown = source_path.read_text(encoding="utf-8")
    active_markdown = active_path.read_text(encoding="utf-8")
    final = final_path.read_text(encoding="utf-8")

    recovery_manifest_name = manifest.get(
        "text_recovery_manifest",
        "text_recovery_manifest.json",
    )
    recovery_manifest_path = result_dir / recovery_manifest_name

    if recovery_manifest_path.is_file():
        recovery_manifest = json.loads(
            recovery_manifest_path.read_text(encoding="utf-8")
        )
    else:
        recovery_manifest = {}

    caption_manifest_path = result_dir / "caption_manifest.json"
    if caption_manifest_path.is_file():
        caption_manifest = json.loads(
            caption_manifest_path.read_text(encoding="utf-8")
        )
    elif not manifest.get("markdown_image_references"):
        # Backward-compatible fallback for older text-only documents.
        caption_manifest = {"images": []}
    else:
        raise FileNotFoundError(caption_manifest_path)

    caption_items = caption_manifest.get("images", [])
    if not isinstance(caption_items, list):
        raise ValueError("Invalid images list in caption_manifest.json")

    active_replacement_count = active_markdown.count("\ufffd")
    final_replacement_count = final.count("\ufffd")

    issues = []
    if final_replacement_count:
        issues.append("unresolved_unicode_replacement")

    if (
        active_replacement_count
        and "text_recovery_incomplete" not in issues
    ):
        issues.append("text_recovery_incomplete")

    caption_count = len(caption_items)
    if caption_count:
        issues.append("vlm_captions_pending_review")
    if caption_manifest.get("status") == "deferred" and caption_manifest.get("deferred_image_references"):
        issues.append("vlm_captions_deferred")

    return {
        "batch_id": batch_id,
        "document_id": document_id,
        "checked_at": _now(),
        "original_replacement_chars": source_markdown.count("\ufffd"),
        "recovered_replacement_chars": active_replacement_count,
        "final_replacement_chars": final_replacement_count,
        "text_recovery_status": recovery_manifest.get("status"),
        "text_recovery_version": recovery_manifest.get("version"),
        "text_recovered_runs": recovery_manifest.get("recovered_runs", 0),
        "text_unresolved_runs": recovery_manifest.get("unresolved_runs", 0),
        "source_markdown": source_relative,
        "active_markdown": manifest["markdown"],
        "vlm_experiment": caption_manifest.get("experiment"),
        "vlm_prompt_version": caption_manifest.get("prompt_version"),
        "vlm_caption_count": caption_count,
        "issues": issues,
        "quality_status": (
            "needs_review" if issues else "passed"
        ),
    }


async def _run_sync_stage(timeout: float, function, *args, **kwargs):
    task = asyncio.create_task(asyncio.to_thread(function, *args, **kwargs))
    try:
        return await asyncio.wait_for(asyncio.shield(task), timeout)
    except (TimeoutError, asyncio.CancelledError):
        # The thread can still write to the run workspace. Keep the attempt in
        # progress until those writes finish so a retry cannot race them.
        await asyncio.gather(task, return_exceptions=True)
        raise


async def run_document_pipeline(
    settings: Settings,
    batch_id: str,
    document_id: str,
    *,
    before_vlm_caption=None,
) -> dict:
    """Run one uploaded PDF through all processing stages."""

    _check_id(batch_id)
    _check_id(document_id)

    document = _get_document(
        settings, batch_id, document_id
    )

    pdf_path = (
        settings.upload_dir
        / batch_id
        / f"{document_id}.pdf"
    )

    if not pdf_path.is_file():
        raise FileNotFoundError(pdf_path)

    result_dir = (
        settings.mineru_dir / batch_id / document_id
    )
    output_dir = (
        settings.output_dir / batch_id / document_id
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    zip_path = result_dir / "result.zip"
    result_manifest = result_dir / "result_manifest.json"
    minio_manifest = result_dir / "minio_manifest.json"
    caption_manifest = result_dir / "caption_manifest.json"

    state_path = output_dir / "pipeline_state.json"

    state = {
        "batch_id": batch_id,
        "document_id": document_id,
        "status": "running",
        "current_stage": None,
        "started_at": _now(),
    }

    checkpoints = PipelineCheckpoints(state_path, state, settings.DATA_DIR)
    checkpoints.save()
    recaption = bool(getattr(settings, "VLM_RECAPTION_SOURCE", ""))
    stage_timeout = float(getattr(settings, "PIPELINE_STAGE_TIMEOUT_SECONDS", 7200.0))

    try:
        # Stage 1: MinerU
        if await checkpoints.start("mineru", inputs=await mineru_stage_inputs(settings, pdf_path, document["filename"])):
            if recaption:
                raise ValueError("RECAPTION_SOURCE_CHECKPOINT_INVALID")
            if checkpoints.reuse_existing and _check_zip(zip_path):
                print("[Skip] Existing valid MinerU ZIP")
            else:
                async with asyncio.timeout(stage_timeout):
                    await _run_mineru(
                        settings, pdf_path, document["filename"], zip_path, state, state_path,
                    )
            await checkpoints.complete("mineru", [zip_path])

        # Stage 2: ZIP extraction + native PDF text recovery.
        # process_result is idempotent and internally checks its processor version.
        if await checkpoints.start("extract_and_recover", inputs=extraction_stage_inputs(settings)):
            if recaption:
                raise ValueError("RECAPTION_SOURCE_CHECKPOINT_INVALID")
            result_data = await _run_sync_stage(
                stage_timeout, process_result, settings, batch_id, document_id,
                force=not checkpoints.reuse_existing,
            )
            await checkpoints.complete("extract_and_recover", [
                result_manifest, result_dir / "text_recovery_manifest.json", result_dir / "extracted",
            ])
        else:
            result_data = json.loads(result_manifest.read_text(encoding="utf-8"))

        state["text_recovery"] = {
            "status": result_data.get("text_recovery_status"),
            "recovered_markdown": result_data.get("recovered_markdown"),
            "manifest": result_data.get("text_recovery_manifest"),
        }
        _save_json(state_path, state)

        # Stage 3: MinIO
        if await checkpoints.start("minio", inputs={
            "endpoint": settings.MINIO_ENDPOINT, "bucket": settings.MINIO_BUCKET,
            "secure": settings.MINIO_SECURE,
        }):
            if checkpoints.reuse_existing and minio_manifest.is_file():
                print("[Skip] Existing MinIO manifest")
            else:
                await _run_sync_stage(stage_timeout, upload_mineru_images, settings, batch_id, document_id)
            await checkpoints.complete("minio", [minio_manifest])

        # Stage 4: Markdown asset URLs
        if await checkpoints.start("markdown_assets", inputs={"base_url": settings.ASSET_BASE_URL}):
            await _run_sync_stage(stage_timeout, build_asset_markdown, settings, batch_id, document_id)
            await checkpoints.complete("markdown_assets", [output_dir / "assets.md"])

        # Stage 5: VLM captions (the selected production configuration is B4).
        from app.services.infrastructure_clients import active_infrastructure

        parser_only = active_infrastructure.get() is not None and before_vlm_caption is None
        prompt_version = settings.VLM_PROMPT_VERSION or B4_PROMPT_VERSION
        if await checkpoints.start("vlm_captions", inputs={
            "model": settings.VLM_MODEL, "provider": settings.VLM_API_BASE_URL,
            "prompt_version": prompt_version, "request_parameters": B4_REQUEST_PARAMETERS,
            **({"caption_language": settings.VLM_CAPTION_LANGUAGE}
               if getattr(settings, "VLM_CAPTION_LANGUAGE", "auto") != "auto" else {}),
            **({"model_fingerprint": settings.VLM_CONFIG_FINGERPRINT} if settings.VLM_CONFIG_FINGERPRINT else {}),
            **({"provider_pending": True} if parser_only else {}),
        }):
            resource_data = json.loads(result_manifest.read_text(encoding="utf-8"))
            image_refs = resource_data.get("markdown_image_references", [])
            if parser_only:
                _save_json(caption_manifest, {"batch_id": batch_id, "document_id": document_id,
                                              "images": [], "status": "deferred", "captioned_images": 0,
                                              "deferred_image_references": image_refs})
            elif (checkpoints.reuse_existing and not settings.VLM_CONFIG_FINGERPRINT
                and getattr(settings, "VLM_CAPTION_LANGUAGE", "auto") == "auto" and is_current_b4_caption_manifest(
                manifest_path=caption_manifest, batch_id=batch_id, document_id=document_id,
                image_refs=image_refs, model=settings.VLM_MODEL, prompt_version=prompt_version,
            )):
                print("[Skip] Existing captions match the current B4 configuration")
            else:
                if before_vlm_caption is not None:
                    from app.services.provider_configuration import provider_operation

                    async with provider_operation(fresh=True):
                        caption_config = await before_vlm_caption() or settings
                        await _run_sync_stage(stage_timeout, caption_markdown_images, caption_config, batch_id, document_id)
                else:
                    await _run_sync_stage(stage_timeout, caption_markdown_images, settings, batch_id, document_id)
            await checkpoints.complete("vlm_captions", [caption_manifest])

        annotated_assets = output_dir / "assets_with_table_descriptions.md"
        if await checkpoints.start("table_descriptions", inputs={"version": TABLE_CAPTION_VERSION,
                                                                  **({"provider_pending": True} if parser_only else {})}):
            if recaption or parser_only:
                if parser_only or not annotated_assets.is_file():
                    await _run_sync_stage(stage_timeout, shutil.copyfile, output_dir / "assets.md", annotated_assets)
            else:
                from app.services.provider_configuration import provider_operation

                async with asyncio.timeout(stage_timeout):
                    async with provider_operation(fresh=True):
                        caption_config = (await before_vlm_caption() or settings) if before_vlm_caption else settings
                        await describe_markdown_tables(caption_config, output_dir / "assets.md", annotated_assets)
            await checkpoints.complete("table_descriptions", [annotated_assets])

        # Final Markdown
        final_path = output_dir / "final.md"
        if await checkpoints.start("finalize", inputs={"format_version": FINAL_MARKDOWN_FORMAT_VERSION}):
            final_result = await _run_sync_stage(
                stage_timeout, finalize_markdown, settings, batch_id, document_id, assets_path=annotated_assets,
            )
            final_path = Path(final_result["output_path"])
            await checkpoints.complete("finalize", [final_path])

        # Quality report
        quality_path = output_dir / "quality_report.json"
        if await checkpoints.start("quality_check"):
            quality = await _run_sync_stage(
                stage_timeout, _build_quality_report, settings, batch_id, document_id, final_path,
            )
            _save_json(quality_path, quality)
            await checkpoints.complete("quality_check", [quality_path])
        else:
            quality = json.loads(quality_path.read_text(encoding="utf-8"))

        state.update({
            "status": "completed",
            "current_stage": None,
            "completed_at": _now(),
            "final_markdown": str(final_path),
            "quality_report": str(quality_path),
            "quality_status": quality["quality_status"],
        })
        _save_json(state_path, state)

        print("\n[Pipeline] Completed")

        return state

    except Exception as exc:
        checkpoints.failed(f"{type(exc).__name__}: {exc}")
        state.update({
            "status": "failed",
            "failed_at": _now(),
            "error": f"{type(exc).__name__}: {exc}",
        })
        _save_json(state_path, state)
        raise
