import hashlib
import json
import re
from pathlib import Path, PurePosixPath
from typing import Any

from app.core.config import Settings
from app.services.original_pdf_storage import make_minio_client


CONTENT_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}

BLOCK_SIZE = 1024 * 1024


def calculate_sha256(path: Path) -> str:
    """Calculate SHA-256 without loading the whole file."""

    digest = hashlib.sha256()

    with path.open("rb") as file:
        while block := file.read(BLOCK_SIZE):
            digest.update(block)

    return digest.hexdigest()


def _write_manifest(path: Path, data: dict[str, Any]) -> None:
    temp_path = path.with_name(path.name + ".tmp")
    temp_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temp_path.replace(path)


def _safe_manifest_path(value: str, label: str) -> PurePosixPath:
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError(f"Invalid {label}")

    relative = PurePosixPath(value)
    if (
        relative.is_absolute()
        or not relative.parts
        or any(part in {"", ".", ".."} for part in relative.parts)
    ):
        raise ValueError(f"Unsafe {label}: {value}")

    return relative


def upload_mineru_images(
    settings: Settings,
    batch_id: str,
    document_id: str,
) -> dict:
    """Upload only Markdown-referenced MinerU images to MinIO.

    A document without Markdown image references receives an empty manifest.
    In that case MinIO is not contacted, allowing text-only PDFs to complete.
    """

    for value in (batch_id, document_id):
        if not re.fullmatch(r"[0-9a-f]{32}", value):
            raise ValueError("Invalid Batch ID or Document ID")

    result_dir = settings.mineru_dir / batch_id / document_id
    extracted_dir = result_dir / "extracted"
    manifest_path = result_dir / "result_manifest.json"

    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    if (
        manifest.get("batch_id") != batch_id
        or manifest.get("document_id") != document_id
    ):
        raise ValueError("Manifest ID mismatch")

    markdown_relative = _safe_manifest_path(
        manifest.get("markdown"),
        "Markdown path",
    )

    references = manifest.get("markdown_image_references", [])
    if not isinstance(references, list) or any(
        not isinstance(item, str) for item in references
    ):
        raise ValueError("Invalid markdown_image_references in result manifest")

    output_path = result_dir / "minio_manifest.json"
    bucket = settings.MINIO_BUCKET

    # No Markdown image references means there are no assets to serve.
    # Save the expected manifest shape without requiring a MinIO connection.
    if not references:
        output = {
            "batch_id": batch_id,
            "document_id": document_id,
            "bucket": bucket,
            "image_count": 0,
            "images": [],
        }
        _write_manifest(output_path, output)
        print("[MinIO] No Markdown images; created empty manifest")
        return output

    if not extracted_dir.is_dir():
        raise FileNotFoundError(extracted_dir)

    available_images = manifest.get("images", [])
    if not isinstance(available_images, list) or any(
        not isinstance(item, str) for item in available_images
    ):
        raise ValueError("Invalid images list in result manifest")

    available_set = set(available_images)
    referenced_sources: list[str] = []

    for image_ref in references:
        reference = _safe_manifest_path(
            image_ref,
            "Markdown image reference",
        )

        if reference.parts[0] != "images":
            raise ValueError(
                f"Unexpected Markdown image reference: {image_ref}"
            )

        source_relative = markdown_relative.parent / reference
        source_name = source_relative.as_posix()

        if source_name not in available_set:
            raise ValueError(
                f"Referenced image missing from result manifest: {source_name}"
            )

        if source_name not in referenced_sources:
            referenced_sources.append(source_name)

    if not settings.MINIO_ENDPOINT:
        raise ValueError(
            "MINIO_ENDPOINT must be configured when the PDF contains images"
        )

    client = make_minio_client(settings)

    if not client.bucket_exists(bucket):
        raise RuntimeError(f"MinIO bucket not found: {bucket}")

    uploaded_images = []

    for relative_name in referenced_sources:
        relative = _safe_manifest_path(
            relative_name,
            "MinIO image source",
        )
        image_path = extracted_dir.joinpath(*relative.parts)

        if (
            not image_path.is_file()
            or not image_path.resolve().is_relative_to(extracted_dir.resolve())
        ):
            raise ValueError(
                f"Image not found or unsafe: {relative_name}"
            )

        extension = image_path.suffix.lower()
        if extension not in CONTENT_TYPES:
            raise ValueError(f"Unsupported image format: {extension}")

        digest = calculate_sha256(image_path)
        object_key = (
            f"documents/{batch_id}/{document_id}/"
            f"images/{digest}{extension}"
        )

        result = client.fput_object(
            bucket_name=bucket,
            object_name=object_key,
            file_path=str(image_path),
            content_type=CONTENT_TYPES[extension],
        )

        remote = client.stat_object(bucket, object_key)
        local_size = image_path.stat().st_size

        if remote.size != local_size:
            raise RuntimeError(f"Size mismatch: {relative_name}")

        uploaded_images.append({
            "source": relative_name,
            "object_key": object_key,
            "size_bytes": local_size,
            "sha256": digest,
            "etag": result.etag,
        })

        print(f"[UPLOADED] {image_path.name}")

    output = {
        "batch_id": batch_id,
        "document_id": document_id,
        "bucket": bucket,
        "image_count": len(uploaded_images),
        "images": uploaded_images,
    }

    _write_manifest(output_path, output)
    return output
