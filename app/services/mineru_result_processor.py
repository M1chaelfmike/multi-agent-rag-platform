import json
import re
import shutil
import stat
import zipfile

from pathlib import Path, PurePosixPath

from app.core.config import Settings
from app.services.pdf_text_recovery import (
    PDF_TEXT_RECOVERY_VERSION,
    recover_markdown_from_pdf,
)


MAX_ZIP_ENTRIES = 2000
MAX_UNPACKED_BYTES = 1024 * 1024 * 1024

RESULT_PROCESSOR_VERSION = "2.0"
RECOVERY_MANIFEST_NAME = "text_recovery_manifest.json"

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp"
}


def _safe_extracted_path(extract_dir: Path, relative_value: str) -> Path:
    relative = PurePosixPath(relative_value)

    if (
        relative.is_absolute()
        or not relative.parts
        or ".." in relative.parts
        or any(part in {"", "."} for part in relative.parts)
    ):
        raise ValueError(f"Unsafe extracted path: {relative_value}")

    base = extract_dir.resolve()
    resolved = extract_dir.joinpath(*relative.parts).resolve()

    if not resolved.is_relative_to(base):
        raise ValueError(f"Path escapes extraction directory: {relative_value}")

    return resolved


def _load_existing_manifest(path: Path) -> dict | None:
    if not path.is_file():
        return None

    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

    return value if isinstance(value, dict) else None


def _is_current_result(
    manifest: dict | None,
    result_dir: Path,
    extract_dir: Path,
) -> bool:
    if not isinstance(manifest, dict):
        return False

    if (
        manifest.get("processor_version") != RESULT_PROCESSOR_VERSION
        or manifest.get("text_recovery_version") != PDF_TEXT_RECOVERY_VERSION
    ):
        return False

    recovery_manifest_path = result_dir / RECOVERY_MANIFEST_NAME
    if not recovery_manifest_path.is_file():
        return False

    try:
        recovery = json.loads(
            recovery_manifest_path.read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError):
        return False

    if (
        not isinstance(recovery, dict)
        or recovery.get("version") != PDF_TEXT_RECOVERY_VERSION
    ):
        return False

    # Retry these states on the next run because they may be transient.
    if recovery.get("status") in {
        "skipped_pdf_missing",
        "skipped_middle_json_missing",
        "skipped_pymupdf_missing",
        "skipped_source_read_error",
        "error",
    }:
        return False

    try:
        active_markdown = _safe_extracted_path(
            extract_dir,
            manifest["markdown"],
        )
    except (KeyError, TypeError, ValueError):
        return False

    return active_markdown.is_file()


def process_result(
    settings: Settings,
    batch_id: str,
    document_id: str,
    *,
    force: bool = False,
) -> dict:
    """Extract MinerU resources and recover damaged Markdown text from PDF."""

    # 1. Validate identifiers
    for value in (batch_id, document_id):
        if not re.fullmatch(r"[0-9a-f]{32}", value):
            raise ValueError("Invalid Batch ID or Document ID")

    # 2. Locate the downloaded ZIP and result directories
    result_dir = settings.mineru_dir / batch_id / document_id
    zip_path = result_dir / "result.zip"
    extract_dir = result_dir / "extracted"
    manifest_path = result_dir / "result_manifest.json"

    # Initialize before any cache or extraction branches.
    temp_manifest_path = result_dir / "result_manifest.json.tmp"
    created_extract_dir = False

    if not zip_path.is_file():
        raise FileNotFoundError(zip_path)


        existing_manifest = _load_existing_manifest(manifest_path)

        # Reuse only a result produced by the current extraction/recovery version.
        if (
            not force and extract_dir.is_dir()
            and _is_current_result(
                existing_manifest,
                result_dir,
                extract_dir,
            )
        ):
            print("[Skip] MinerU extraction and PDF text recovery are current")
            return existing_manifest

        # Reject unexpected extraction paths.
        if extract_dir.exists() and not extract_dir.is_dir():
            raise FileExistsError(
                f"Extraction path is not a directory: {extract_dir}"
            )

        # Any existing extraction that failed current-version validation
        # is stale or incomplete. Rebuild it from the retained ZIP,
        # regardless of whether an old manifest exists.
        if extract_dir.is_dir():
            print(
                "[Rebuild] Existing extraction is stale or incomplete; "
                "re-extracting from ZIP"
            )
            shutil.rmtree(extract_dir)



    try:
        # 3. Validate and extract the ZIP only when no extraction exists.
        if not extract_dir.is_dir():
            with zipfile.ZipFile(zip_path) as archive:
                entries = archive.infolist()

                if len(entries) > MAX_ZIP_ENTRIES:
                    raise ValueError("Too many ZIP entries")

                total_size = sum(
                    entry.file_size for entry in entries
                )

                if total_size > MAX_UNPACKED_BYTES:
                    raise ValueError("ZIP exceeds extraction limit")

                # Reject unsafe archive paths and symbolic links.
                safe_entries = []
                seen = set()

                for entry in entries:
                    name = entry.filename
                    relative = PurePosixPath(name)

                    if (
                        not name
                        or "\\" in name
                        or relative.is_absolute()
                        or ".." in relative.parts
                        or any(":" in part for part in relative.parts)
                    ):
                        raise ValueError(
                            f"Unsafe ZIP entry: {name}"
                        )

                    mode = entry.external_attr >> 16
                    if stat.S_IFMT(mode) == stat.S_IFLNK:
                        raise ValueError(
                            f"Symbolic link not allowed: {name}"
                        )

                    normalized = relative.as_posix().casefold()
                    if normalized in seen:
                        raise ValueError(
                            f"Duplicate ZIP entry: {name}"
                        )
                    seen.add(normalized)

                    safe_entries.append((entry, relative))

                bad_file = archive.testzip()
                if bad_file is not None:
                    raise ValueError(
                        f"ZIP integrity error: {bad_file}"
                    )

                extract_dir.mkdir(
                    parents=True,
                    exist_ok=False,
                )
                created_extract_dir = True

                for entry, relative in safe_entries:
                    destination = extract_dir.joinpath(
                        *relative.parts
                    )

                    if entry.is_dir():
                        destination.mkdir(
                            parents=True,
                            exist_ok=True,
                        )
                        continue

                    destination.parent.mkdir(
                        parents=True,
                        exist_ok=True,
                    )

                    # Stream files to disk rather than loading them into RAM.
                    with archive.open(entry) as source:
                        with destination.open("xb") as output:
                            shutil.copyfileobj(
                                source,
                                output,
                                length=1024 * 1024,
                            )

        # 4. Discover parsed resources. The recovered sidecar uses the
        #    ".md.recovered" suffix, so it does not count as another *.md file.
        markdown_files = sorted(
            extract_dir.rglob("*.md")
        )

        if len(markdown_files) != 1:
            raise ValueError(
                "Expected exactly one original Markdown file, "
                f"found {len(markdown_files)}"
            )

        source_markdown_path = markdown_files[0]

        json_files = sorted(
            extract_dir.rglob("*.json")
        )

        middle_json_files = [
            path for path in json_files
            if path.name.endswith("_middle.json")
        ]

        if len(middle_json_files) > 1:
            raise ValueError(
                "Expected at most one MinerU middle JSON file, "
                f"found {len(middle_json_files)}"
            )

        middle_json_path = (
            middle_json_files[0]
            if middle_json_files
            else None
        )

        image_files = sorted(
            path for path in extract_dir.rglob("*")
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        )

        # 5. Verify Markdown image references against the original MinerU MD.
        markdown = source_markdown_path.read_text(
            encoding="utf-8"
        )

        references = re.findall(
            r'!\[[^\]]*\]\((images/[^)\s]+)\)',
            markdown,
        )

        missing = [
            ref for ref in references
            if not (source_markdown_path.parent / ref).is_file()
        ]

        if missing:
            raise ValueError(
                f"Missing referenced images: {missing}"
            )

        # 6. Recover only glyphs that can be matched exactly to the source PDF.
        pdf_path = (
            settings.upload_dir
            / batch_id
            / f"{document_id}.pdf"
        )

        recovery_manifest_path = result_dir / RECOVERY_MANIFEST_NAME
        recovered_sidecar = source_markdown_path.with_name(
            source_markdown_path.name + ".recovered"
        )

        # Remove a sidecar from an older recovery version before rebuilding it.
        recovered_sidecar.unlink(missing_ok=True)

        recovery = recover_markdown_from_pdf(
            pdf_path=pdf_path,
            markdown_path=source_markdown_path,
            middle_json_path=middle_json_path,
            recovery_manifest_path=recovery_manifest_path,
        )

        active_markdown_path = source_markdown_path
        if recovery.get("recovered_markdown"):
            candidate = source_markdown_path.with_name(
                recovery["recovered_markdown"]
            )
            if not candidate.is_file():
                raise FileNotFoundError(candidate)
            active_markdown_path = candidate

        # 7. Generate our resource manifest.
        def relative_path(path: Path) -> str:
            return path.relative_to(
                extract_dir
            ).as_posix()

        manifest = {
            "batch_id": batch_id,
            "document_id": document_id,
            "processor_version": RESULT_PROCESSOR_VERSION,
            "text_recovery_version": PDF_TEXT_RECOVERY_VERSION,
            # Downstream stages consume this path. It points to the recovered
            # sidecar when recovery succeeded, otherwise to original MinerU MD.
            "markdown": relative_path(active_markdown_path),
            "source_markdown": relative_path(source_markdown_path),
            "recovered_markdown": (
                relative_path(active_markdown_path)
                if active_markdown_path != source_markdown_path
                else None
            ),
            "text_recovery_manifest": RECOVERY_MANIFEST_NAME,
            "text_recovery_status": recovery.get("status"),
            "json_files": [
                relative_path(path) for path in json_files
            ],
            "images": [
                relative_path(path) for path in image_files
            ],
            "markdown_image_references": references,
        }

        temp_manifest_path.write_text(
            json.dumps(
                manifest,
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        temp_manifest_path.replace(manifest_path)

        # B4 figure context is read from manifest["markdown"]. If the result is
        # being upgraded, old captions may have used the damaged source text.
        # Force B4 to regenerate them against the active Markdown.
        caption_manifest_path = result_dir / "caption_manifest.json"
        caption_manifest_path.unlink(missing_ok=True)

        return manifest

    except Exception:
        temp_manifest_path.unlink(missing_ok=True)

        if created_extract_dir:
            shutil.rmtree(
                extract_dir,
                ignore_errors=True,
            )

        raise
