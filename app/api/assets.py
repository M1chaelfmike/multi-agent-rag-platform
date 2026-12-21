import json
import re
from pathlib import Path
from typing import Annotated, Iterator

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from minio.error import S3Error

from app.core.config import Settings, get_settings
from app.services.original_pdf_storage import make_minio_client


router = APIRouter(
    prefix="/assets",
    tags=["Assets"],
)

CONTENT_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}


def stream_minio_image(response) -> Iterator[bytes]:
    """Stream a MinIO object and close its connection."""

    try:
        yield from response.stream(64 * 1024)
    finally:
        response.close()
        response.release_conn()


@router.get(
    "/documents/{batch_id}/{document_id}/images/{filename}"
)
def get_document_image(
    batch_id: str,
    document_id: str,
    filename: str,
    settings: Annotated[Settings, Depends(get_settings)],
):
    """Serve an image stored in a private MinIO bucket."""

    # 1. Validate identifiers and image filename
    for identifier in (batch_id, document_id):
        if re.fullmatch(r"[0-9a-f]{32}", identifier) is None:
            raise HTTPException(400, "Invalid identifier")

    if re.fullmatch(
        r"[0-9a-f]{64}\.(jpg|jpeg|png|webp)",
        filename,
    ) is None:
        raise HTTPException(400, "Invalid image filename")

    # 2. Load the document's MinIO mapping
    result_dir = (
        settings.mineru_dir / batch_id / document_id
    )
    manifest_path = result_dir / "minio_manifest.json"

    if not manifest_path.is_file():
        raise HTTPException(404, "Asset manifest not found")

    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    if (
        manifest.get("batch_id") != batch_id
        or manifest.get("document_id") != document_id
        or manifest.get("bucket") != settings.MINIO_BUCKET
    ):
        raise HTTPException(500, "Invalid asset manifest")

    # 3. Locate an explicitly registered object
    image = next(
        (
            item for item in manifest["images"]
            if Path(item["object_key"]).name == filename
        ),
        None,
    )

    if image is None:
        raise HTTPException(404, "Image not found")

    expected_prefix = (
        f"documents/{batch_id}/{document_id}/images/"
    )

    object_key = image["object_key"]

    if object_key != expected_prefix + filename:
        raise HTTPException(500, "Invalid object mapping")

    extension = Path(filename).suffix.lower()

    # 4. Access private MinIO via unified client configuration
    try:
        client = make_minio_client(settings)
    except ValueError as exc:
        raise HTTPException(502, "MinIO unavailable") from exc

    try:
        response = client.get_object(
            bucket_name=settings.MINIO_BUCKET,
            object_name=object_key,
        )
    except S3Error as exc:
        if exc.code in ("NoSuchKey", "NoSuchBucket"):
            raise HTTPException(404, "Stored image not found") from exc
        raise HTTPException(502, "MinIO access failed") from exc
    except Exception as exc:
        raise HTTPException(502, "MinIO unavailable") from exc

    # 5. Stream image bytes to the caller
    return StreamingResponse(
        stream_minio_image(response),
        media_type=CONTENT_TYPES[extension],
        headers={
            "Cache-Control": "private, max-age=3600",
            "X-Content-Type-Options": "nosniff",
        },
    )
