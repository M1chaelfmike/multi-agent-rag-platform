import re
import shutil
from datetime import datetime, timezone
from uuid import uuid4

from fastapi import HTTPException, UploadFile

from app.core.config import Settings
from app.schemas.document import BatchRecord, DocumentRecord

BLOCK_SIZE = 1024 * 1024  # 1 MB

def save_batch(
        files: list[UploadFile],
        settings: Settings
) -> BatchRecord:
    """Save a batch of uploaded files and return metadata about the batch."""


    # 1. Validate that at least one file is provided
    if not files:
        raise HTTPException(
            status_code=400,
            detail="At least one PDF is required",
        )

    if len(files) > settings.MAX_FILES_PER_BATCH:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Maximum {settings.MAX_FILES_PER_BATCH} "
                "PDFs per batch"
            ),
        )

    # 2. Create directories for uploads and tasks if they don't exist
    settings.upload_dir.mkdir(
        parents=True,
        exist_ok=True,
    )
    settings.task_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # 3. Generate a unique batch ID and create a directory for the batch
    batch_id = uuid4().hex

    batch_dir = settings.upload_dir / batch_id
    batch_dir.mkdir()

    manifest_path = settings.task_dir / f"{batch_id}.json"
    temp_manifest_path = settings.task_dir / f"{batch_id}.json.tmp"

    documents = []

    max_bytes = settings.MAX_FILE_SIZE_MB * 1024 * 1024
    read_chunk_bytes = int(getattr(settings, "UPLOAD_READ_CHUNK_BYTES", BLOCK_SIZE))
    if not 65536 <= read_chunk_bytes <= 16 * 1024 * 1024:
        raise ValueError("UPLOAD_READ_CHUNK_BYTES must be between 65536 and 16777216")

    try:
        # 4. Process each uploaded file
        for upload in files:

            # Keep the original filename, but sanitize it to avoid directory traversal issues
            original_name = (
                (upload.filename or "")
                .replace("\\", "/")
                .split("/")[-1]
                .strip()
            )

            # Validate that the file is a PDF based on its extension
            if (
                not original_name
                or not original_name.lower().endswith(".pdf")
            ):
                raise HTTPException(
                status_code=400,
                detail=f"Not a PDF filename: {original_name!r}",
                )

            # Validate that the file is a valid PDF based on its header
            upload.file.seek(0)

            if upload.file.read(5) != b"%PDF-":
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid PDF header: {original_name}",
                )

            upload.file.seek(0)

            # 5. Generate a unique document ID for the uploaded file
            document_id = uuid4().hex

            destination = batch_dir / f"{document_id}.pdf"

            # 6. Validate the file size and save the file to the destination path
            size = 0

            with destination.open("xb") as output:
                while block := upload.file.read(read_chunk_bytes):
                    size += len(block)

                    if size > max_bytes:
                        raise HTTPException(
                            status_code=413,
                            detail=f"File too large: {original_name}",
                        )

                    output.write(block)

            # 7. Create a DocumentRecord for the uploaded file
            documents.append(
                DocumentRecord(
                    document_id=document_id,
                    filename=original_name,
                    size_bytes=size,
                    stored_path=(
                    f"uploads/{batch_id}/{document_id}.pdf"
                    ),
                )
            )

        # 8. Create a BatchRecord for the batch of uploaded files
        batch = BatchRecord(
            batch_id=batch_id,
            created_at=datetime.now(timezone.utc),
            total_documents=len(documents),
            documents=documents,
        )

        # 9. Write the batch to a temporary manifest file
        temp_manifest_path.write_text(
            batch.model_dump_json(indent=2),
            encoding="utf-8",
        )

        temp_manifest_path.replace(manifest_path)

        return batch

    except Exception:
        # If an error occurs, clean up the batch directory and temporary manifest file
        shutil.rmtree(batch_dir, ignore_errors=True)
        temp_manifest_path.unlink(missing_ok=True)
        manifest_path.unlink(missing_ok=True)

        raise

def load_batch(
    batch_id: str,
    settings: Settings
) -> BatchRecord:
    """Load a batch of uploaded files from the manifest file."""

    # 1. Validate the batch ID format (must be a 32-character hexadecimal string)
    if re.fullmatch(r"[0-9a-f]{32}", batch_id) is None:
        raise HTTPException(
        status_code=400,
        detail="Invalid Batch ID",
    )

    # 2. Check if the manifest file for the batch exists
    manifest_path = settings.task_dir / f"{batch_id}.json"

    if not manifest_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Batch not found",
        )

    # 3. Load the batch metadata from the manifest file and return it as a BatchRecord
    return BatchRecord.model_validate_json(
        manifest_path.read_text(encoding="utf-8")
    )
