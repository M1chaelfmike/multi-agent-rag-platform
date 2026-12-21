"""S2.2a contract tests: offline, no actual database or Provider requests."""
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.api import model_management as api
from app.schemas.model_dispatch import CanonicalModelDraft
from app.services import canonical_model_management as service
from app.services.model_availability import DirectoryError


BASE = dict(provider_id="local", api_model_name="Case-Sensitive", display_name="Test")
IDENTITY = UUID(int=10)
CAPTION = UUID(int=11)


def draft(model_type="chat", **metadata):
    return CanonicalModelDraft(**BASE, model_type=model_type, model_metadata=metadata)


def returned_row(payload):
    return {**payload.model_dump(), "id": CAPTION if payload.capability == "vlm_caption" else IDENTITY,
            "identity_id": IDENTITY, "visible": True, "global_enabled": False,
            "row_version": 1, "verification_status": "pending", "verification": {"status": "pending"}}


def test_contract_accepts_only_three_types():
    for kind in ("chat", "embedding", "reranker"):
        assert draft(kind).model_type == kind
    with pytest.raises(ValidationError):
        draft("vlm_caption")
    with pytest.raises(ValidationError):
        CanonicalModelDraft(**BASE, model_type="chat", identity_id=IDENTITY)


@pytest.mark.parametrize("metadata", [
    {"input_modalities": ["image"]}, {"input_modalities": ["text", "text"]},
    {"features": {"json_schema": "declared"}}, {"features": {"reasoning": "verified"}},
    {"vector_contract": "v1"},
])
def test_rejects_invalid_chat_metadata(metadata):
    with pytest.raises(ValidationError):
        draft(**metadata)


@pytest.mark.parametrize("kind", ["embedding", "reranker"])
def test_vector_types_reject_chat_declarations(kind):
    with pytest.raises(ValidationError):
        draft(kind, input_modalities=["text", "image"])
    with pytest.raises(ValidationError):
        draft(kind, features={"streaming": "declared"})


def client_fixture():
    app = FastAPI()
    app.include_router(api.router, prefix="/api/v1")
    app.dependency_overrides[api.get_settings] = lambda: object()
    app.dependency_overrides[api.require_model_admin] = lambda: "operator"
    db = MagicMock()
    conn = object()
    db.engine.begin.return_value.__aenter__ = AsyncMock(return_value=conn)
    db.engine.begin.return_value.__aexit__ = AsyncMock(return_value=False)
    return app, db, conn


@pytest.mark.parametrize("kind", ["chat", "embedding", "reranker"])
def test_one_draft_without_vision(kind):
    app, db, conn = client_fixture()
    with patch.object(api, "get_database_manager", return_value=db), \
         patch.object(api.directory, "require_registry", new_callable=AsyncMock), \
         patch.object(api.directory, "require_identities", new_callable=AsyncMock), \
         patch.object(api.directory, "find_model", new_callable=AsyncMock, return_value=None), \
         patch.object(api.directory, "create_model", new_callable=AsyncMock,
                      side_effect=lambda *args: returned_row(args[-1])) as create:
        response = TestClient(app).post("/api/v1/models/registry", json=draft(kind).model_dump())
    assert response.status_code == 201, response.text
    assert response.headers["cache-control"] == "no-store"
    assert response.json()["model_type"] == kind
    assert response.json()["legacy_caption_registry_id"] is None
    assert create.await_count == 1
    assert create.await_args.args[0] is conn
    assert db.engine.begin.call_count == 1
    assert response.json()["base_verification"]["status"] == "pending"


def test_vision_declares_internal_caption_in_same_transaction():
    app, db, conn = client_fixture()
    payload = draft(input_modalities=["text", "image"], model_revision="r1",
                    features={"reasoning": "declared", "streaming": "declared"})
    with patch.object(api, "get_database_manager", return_value=db), \
         patch.object(api.directory, "require_registry", new_callable=AsyncMock), \
         patch.object(api.directory, "require_identities", new_callable=AsyncMock), \
         patch.object(api.directory, "find_model", new_callable=AsyncMock, return_value=None), \
         patch.object(api.directory, "create_model", new_callable=AsyncMock,
                      side_effect=lambda *args: returned_row(args[-1])) as create:
        response = TestClient(app).post("/api/v1/models/registry", json=payload.model_dump())
    assert response.status_code == 201, response.text
    result = response.json()
    assert result["id"] == str(IDENTITY) and result["legacy_caption_registry_id"] == str(CAPTION)
    assert result["features"]["vision"]["status"] == "pending"
    assert result["features"]["reasoning"]["status"] == "declared"
    assert create.await_count == 2 and db.engine.begin.call_count == 1
    chat, caption = [call.args[-1] for call in create.await_args_list]
    assert all(call.args[0] is conn for call in create.await_args_list)
    assert chat.capability == "chat" and caption.capability == "vlm_caption"
    assert caption.identity_id == IDENTITY and caption.model_metadata.model_revision == "r1"
    assert caption.model_metadata.features is None
    assert chat.model_metadata.features == payload.model_metadata.features


def test_existing_caption_requires_explicit_adoption():
    app, db, _ = client_fixture()
    with patch.object(api, "get_database_manager", return_value=db), \
         patch.object(api.directory, "require_registry", new_callable=AsyncMock), \
         patch.object(api.directory, "require_identities", new_callable=AsyncMock), \
         patch.object(api.directory, "find_model", new_callable=AsyncMock, side_effect=[None, {"id": CAPTION}]), \
         patch.object(api.directory, "create_model", new_callable=AsyncMock) as create:
        response = TestClient(app).post("/api/v1/models/registry", json=draft().model_dump())
    assert response.status_code == 409
    assert response.json()["detail"] == "MODEL_CANONICAL_ADOPTION_REQUIRED"
    create.assert_not_awaited()


def test_caption_error_propagates_out_of_transaction():
    app, db, _ = client_fixture()
    first = returned_row(service.ModelDraft(**BASE, capability="chat"))
    with patch.object(api, "get_database_manager", return_value=db), \
         patch.object(api.directory, "require_registry", new_callable=AsyncMock), \
         patch.object(api.directory, "require_identities", new_callable=AsyncMock), \
         patch.object(api.directory, "find_model", new_callable=AsyncMock, return_value=None), \
         patch.object(api.directory, "create_model", new_callable=AsyncMock,
                      side_effect=[first, DirectoryError("MODEL_VISION_UNSUPPORTED", 422)]):
        response = TestClient(app).post("/api/v1/models/registry", json=draft(input_modalities=["text", "image"]).model_dump())
    assert response.status_code == 422
    assert db.engine.begin.return_value.__aexit__.await_args.args[0] is DirectoryError


def test_unauthenticated_write_cannot_open_database():
    app, _, _ = client_fixture()
    app.dependency_overrides.pop(api.require_model_admin)
    from tests.release_identity_fixture import human_client, sign_in
    with human_client(app, role="ADMIN") as client, patch.object(api, "get_database_manager") as db:
        assert client.post("/api/v1/models/registry", json=draft().model_dump()).status_code == 401
        sign_in(client)
        response = client.post("/api/v1/models/registry", json=draft().model_dump())
    assert response.status_code == 403
    assert response.headers["cache-control"] == "no-store"
    db.assert_not_called()


def test_duplicate_chat_rejected_before_writes():
    app, db, _ = client_fixture()
    with patch.object(api, "get_database_manager", return_value=db), \
         patch.object(api.directory, "require_registry", new_callable=AsyncMock), \
         patch.object(api.directory, "require_identities", new_callable=AsyncMock), \
         patch.object(api.directory, "find_model", new_callable=AsyncMock, return_value={"id": IDENTITY}), \
         patch.object(api.directory, "create_model", new_callable=AsyncMock) as create:
        response = TestClient(app).post("/api/v1/models/registry", json=draft().model_dump())
    assert response.status_code == 409
    assert response.json()["detail"] == "MODEL_IDENTITY_ALREADY_EXISTS"
    create.assert_not_awaited()
