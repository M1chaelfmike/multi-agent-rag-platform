import tempfile
from io import BytesIO
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from fastapi import HTTPException, UploadFile

from app.main import app
from app.core.config import Settings, get_settings
from app.services.upload_service import save_batch

class TestDocumentUpload(unittest.TestCase):

    def setUp(self):
        """Set up a temporary directory for uploads and tasks."""

        self.temp_dir = tempfile.TemporaryDirectory()

        self.settings = Settings(
            DATA_DIR=Path(self.temp_dir.name),
            MAX_FILES_PER_BATCH=2,
            MAX_FILE_SIZE_MB=1,
        )

        app.dependency_overrides[get_settings] = (
            lambda: self.settings
        )

        # File/HTTP contract tests use isolated storage and the scheduling boundary.
        for dependency in ("register_saved_upload_batch", "schedule_uploaded_batch"):
            boundary = patch(f"app.api.documents.{dependency}", return_value=None)
            boundary.start()
            self.addCleanup(boundary.stop)
        self.client = TestClient(app)

    def tearDown(self):
        """Clean up the temporary directory."""

        self.client.close()
        app.dependency_overrides.clear()
        self.temp_dir.cleanup()

    def save_offline(self, files):
        """The retired HTTP entry point must never reach storage or the queue."""
        blocked = self.client.post("/api/v1/documents/upload", files=files)
        self.assertEqual(blocked.status_code, 409)
        self.assertEqual(blocked.json()["detail"], "LEGACY_UPLOAD_DISABLED: use POST /api/v1/v5/documents")
        self.assertFalse(list(self.settings.task_dir.glob("*.json")))
        self.assertFalse(list(self.settings.upload_dir.rglob("*.pdf")))
        uploads = [UploadFile(BytesIO(raw), filename=name) for _, (name, raw, _) in files]
        return save_batch(uploads, self.settings)

    @staticmethod
    def pdf_content(version="1.4"):
        """Return bytes representing a minimal PDF file."""
        return (
            f"%PDF-{version}\n"
            "1 0 obj\n"
            "<<>>\n"
            "endobj\n"
            "%%EOF\n"
        ).encode("ascii")


    def test_01_upload_multiple_pdfs(self):
        """Test multiple PDF uploads and byte-for-byte integrity."""

        # 1. Prepare two PDF files with the same filename
        expected_contents = [
            self.pdf_content("1.4"),
            self.pdf_content("1.7"),
        ]

        files = [
            (
                "files",
                ("paper.pdf", expected_contents[0], "application/pdf"),
            ),
            (
                "files",
                ("paper.pdf", expected_contents[1], "application/pdf"),
            ),
        ]

        # 2. Upload two PDFs
        data = self.save_offline(files).model_dump(mode="json")

        # 3. Validate batch metadata
        self.assertEqual(data["status"], "uploaded")
        self.assertEqual(data["total_documents"], 2)

        batch_id = data["batch_id"]
        documents = data["documents"]

        # 4. Validate unique Document IDs
        self.assertNotEqual(
            documents[0]["document_id"],
            documents[1]["document_id"],
        )

        # 5. Validate saved PDF integrity
        for document, expected in zip(
            documents,
            expected_contents,
            strict=True,
        ):
            saved_path = (
                self.settings.DATA_DIR
                / document["stored_path"]
            )

            # File must exist
            self.assertTrue(saved_path.is_file())

            # Actual file size must equal original size
            self.assertEqual(
                saved_path.stat().st_size,
                len(expected),
            )

            # Metadata size must also match
            self.assertEqual(
                document["size_bytes"],
                len(expected),
            )

            # Saved content must match the original exactly
            self.assertEqual(
                saved_path.read_bytes(),
                expected,
            )

        # 6. Validate batch JSON persistence
        manifest_path = (
            self.settings.task_dir
            / f"{batch_id}.json"
        )

        self.assertTrue(manifest_path.is_file())

        # 7. Query saved batch metadata
        query_response = self.client.get(
            f"/api/v1/batches/{batch_id}"
        )

        self.assertEqual(query_response.status_code, 200)

        saved_batch = query_response.json()

        self.assertEqual(
            saved_batch["batch_id"],
            batch_id,
        )

        self.assertEqual(
            saved_batch["documents"],
            documents,
        )

    def test_02_invalid_pdf(self):
        """Test uploading a file that is not a PDF."""

        with self.assertRaises(HTTPException) as error:
            self.save_offline([("files", ("fake.pdf", b"Hello World", "application/pdf"))])
        self.assertEqual(error.exception.status_code, 400)

    def test_03_file_too_large(self):
        """Test uploading a file that exceeds the maximum size."""

        content = (
            b"%PDF-1.4\n"
            + b"x" * (1024 * 1024)
        )

        with self.assertRaises(HTTPException) as error:
            self.save_offline([("files", ("large.pdf", content, "application/pdf"))])
        self.assertEqual(error.exception.status_code, 413)

    def test_04_exceed_max_files_per_batch(self):
        """Test uploading more files than the maximum allowed per batch."""

        files = [
            (
                "files",
                (
                    f"paper_{i}.pdf",
                    self.pdf_content(),
                    "application/pdf",
                ),
            )
            for i in range(3)
        ]

        with self.assertRaises(HTTPException) as error:
            self.save_offline(files)
        self.assertEqual(error.exception.status_code, 400)

        # Validate that no task records were created
        task_records = list(
            self.settings.task_dir.glob("*.json")
        )

        self.assertEqual(len(task_records), 0)

        # Validate that no PDF files were saved
        saved_pdfs = list(
            self.settings.upload_dir.rglob("*.pdf")
        )

        self.assertEqual(len(saved_pdfs), 0)

    def test_05_batch_rollback(self):

        files = [
            (
                "files",
                (
                    "valid.pdf",
                    self.pdf_content(),
                    "application/pdf",
                ),
            ),
            (
                "files",
                (
                    "invalid.pdf",
                    b"This is not a PDF",
                    "application/pdf",
                ),
            ),
        ]

        with self.assertRaises(HTTPException) as error:
            self.save_offline(files)
        self.assertEqual(error.exception.status_code, 400)

        # 2. No task records should be present in the task directory
        task_files = list(
            self.settings.task_dir.glob("*.json")
        )
        self.assertEqual(len(task_files), 0)

        # 3. No PDF files should be present in the upload directory
        uploaded_files = list(
            self.settings.upload_dir.rglob("*.pdf")
        )
        self.assertEqual(len(uploaded_files), 0)





if __name__ == "__main__":
    unittest.main()
