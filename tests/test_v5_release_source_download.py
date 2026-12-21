"""Exercise the actual original-file response without a storage or network dependency."""
import asyncio
from unittest.mock import AsyncMock, Mock
from urllib.parse import unquote
from uuid import uuid4

import pytest
from fastapi import HTTPException

from app.api import document_management as routes


@pytest.mark.parametrize("filename,mime,fallback", [
    ("中文论文 🐦 100%.pdf", "application/pdf", "original.pdf"),
    ("α'β;章节.md", "text/markdown", "original.md"),
    ("100%20.pdf", "application/pdf", "original.pdf"),
    ("progress notes.md", "text/markdown", None),
])
def test_source_download_filename(monkeypatch, filename, mime, fallback):
    source = AsyncMock(return_value=({"filename": filename, "mime_type": mime}, b"original"))
    service = Mock(source_content=source)
    monkeypatch.setattr(routes, "upload_documents_service", lambda api: service)
    document_id, version_id, kb_id = uuid4(), uuid4(), uuid4()
    response = asyncio.run(routes.source_content(document_id, version_id, object(), kb_id))
    source.assert_awaited_once_with(document_id, version_id, kb_id)
    assert response.body == b"original"
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-content-type-options"] == "nosniff"
    header = response.headers["content-disposition"]
    assert header.isascii()
    if fallback:
        base, encoded = header.split("; filename*=UTF-8''")
        assert base == f'inline; filename="{fallback}"'
        assert unquote(encoded) == filename
    else:
        assert header == f'inline; filename="{filename}"'


def test_source_download_strips_unsafe_characters(monkeypatch):
    source = AsyncMock(return_value=(
        {"filename": 'a"\\/\r\n\x00\x7fb.pdf', "mime_type": "application/pdf"}, b"pdf",
    ))
    monkeypatch.setattr(routes, "upload_documents_service", lambda api: Mock(source_content=source))
    response = asyncio.run(routes.source_content(uuid4(), uuid4(), object()))
    assert response.headers["content-disposition"] == 'inline; filename="ab.pdf"'


def test_source_download_still_checks_authorization(monkeypatch):
    source = AsyncMock(side_effect=routes.UploadPermissionDenied("blocked"))
    monkeypatch.setattr(routes, "upload_documents_service", lambda api: Mock(source_content=source))
    with pytest.raises(HTTPException) as exc:
        asyncio.run(routes.source_content(uuid4(), uuid4(), object()))
    assert exc.value.status_code == 403
    assert exc.value.headers["Cache-Control"] == "no-store"
