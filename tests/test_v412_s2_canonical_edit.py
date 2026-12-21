"""S2.2b offline tests: identity locking, declaration, and evidence retention."""
import asyncio
from copy import deepcopy
from dataclasses import replace
from contextlib import ExitStack
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import SecretStr, ValidationError

from app.api import model_management as api
from app.schemas.model_dispatch import CanonicalModelEdit
from app.services import canonical_model_management as service, chat_gateway
from app.services.model_availability import DirectoryError, capability_verification_digest
from app.services.model_registry import Model

CHAT, CAPTION = UUID(int=1), UUID(int=2)
BASE = dict(provider_id="local", api_model_name="qwen3.5-4b", display_name="Qwen", visible=True)


def row(kind="chat", **overrides):
    return {**BASE, "id": CHAT if kind == "chat" else CAPTION, "identity_id": CHAT,
            "capability": kind, "enabled": True, "row_version": 20, "attempt_id": None,
            "semantic_conflict": False, "verification_status": "verified",
            "verification": {"status": "verified"}, "model_metadata": {}, **overrides}


def payload(feature="vision", version=20):
    return CanonicalModelEdit(row_version=version, add_feature=feature)


class FakeDirectory:
    def __init__(self, primary, caption=None, foreign=None):
        self.primary, self.caption, self.foreign = primary, caption, foreign
        self.identity = {**BASE, "id": CHAT, "enabled": True}
        self.conn = object()
        self.settings = object()
        self.stack = ExitStack()

    def __enter__(self):
        d = service.directory
        def mock(name, **kw):
            return self.stack.enter_context(patch.object(d, name, new_callable=AsyncMock, **kw))
        self.get = mock("get_model", return_value=self.primary)
        self.ident = mock("identity_row", side_effect=lambda *a, **kw: dict(self.identity))
        self.siblings = mock("identity_capabilities", side_effect=lambda *a, **kw: [self.primary] + ([self.caption] if self.caption else []))
        self.find = mock("find_model", side_effect=lambda *a, **kw: self.foreign or self.caption)
        self.create = mock("create_model", side_effect=self._create)
        self.update = mock("update_row", side_effect=self._update)
        self.event = mock("record_event")
        self.patch = mock("patch_model")
        self.stack.enter_context(patch.object(d, "capability_adapter", return_value=({}, "llama_cpp")))
        self.stack.enter_context(patch.object(d, "public_model", side_effect=lambda settings, row: row))
        return self

    def __exit__(self, *args):
        self.stack.close()

    def _create(self, conn, settings, actor, draft):
        self.caption = row("vlm_caption", enabled=False, row_version=1,
                           verification_status="pending", verification={"status": "pending"},
                           model_metadata=draft.model_metadata.model_dump(exclude_none=True))
        return self.caption

    def _update(self, conn, model_id, **fields):
        assert model_id == CHAT
        self.primary.update(fields)
        self.primary["row_version"] += 1

    def edit(self, edit=None, model_id=CHAT):
        return asyncio.run(service.edit(self.conn, self.settings, model_id, "tester", edit or payload()))


@pytest.mark.parametrize("data", [{}, {"add_feature": None}, {"display_name": None},
    {"add_feature": "json_schema"}, {"add_feature": "vision", "display_name": "Other"},
    {"enabled": True}, {"model_metadata": {"features": {"vision": "verified"}}}])
def test_reject_invalid_edit_contract(data):
    with pytest.raises(ValidationError):
        CanonicalModelEdit(row_version=20, **data)


def test_add_vision_creates_pending_projection_without_changing_text_digests():
    metadata = {"input_modalities": ["text"], "model_revision": "r1", "context_tokens": 4096,
                "features": {"reasoning": "verified", "tool_calling": "verified"},
                "capability_verification": {"success_digest": "old-base"},
                "feature_verification": {"reasoning": {"digest": "old-feature"}}}
    original = deepcopy(metadata)
    model = Model("local", BASE["api_model_name"], "chat", "llama_cpp", "http://mock.invalid",
                  SecretStr(""), registry_id=CHAT, metadata=original)
    with FakeDirectory(row(model_metadata=metadata)) as fake:
        result = fake.edit()
        assert result["features"]["vision"]["status"] == "pending"
        assert result["legacy_caption_registry_id"] == CAPTION
        assert result["row_version"] == 21
        draft = fake.create.await_args.args[-1]
        assert draft.identity_id == CHAT and draft.capability == "vlm_caption"
        assert draft.model_metadata.model_revision == "r1"
        assert draft.model_metadata.features is None
        assert fake.caption["enabled"] is False
        assert fake.get.await_args.args == (fake.conn, CHAT)
        assert fake.ident.await_args_list[0].kwargs == {"lock": True}
        assert fake.siblings.await_args_list[0].kwargs == {"lock": True}
        assert fake.primary["model_metadata"] == {**original, "input_modalities": ["text", "image"]}
        after = replace(model, metadata=fake.primary["model_metadata"])
        assert capability_verification_digest(after) == capability_verification_digest(model)
        assert after.task_snapshot() == model.task_snapshot()
        for feature in ("reasoning", "tool_calling", "streaming", "json_object"):
            assert chat_gateway.feature_verification_digest(after, feature) == chat_gateway.feature_verification_digest(model, feature)
        fake.event.assert_awaited_once()


def test_existing_caption_reused_without_copying_or_rewriting_evidence():
    caption = row("vlm_caption", model_metadata={"capability_verification": {"success_digest": "old"},
                                                 "features": {"streaming": "verified"}})
    before = deepcopy(caption)
    with FakeDirectory(row(), caption) as fake:
        result = fake.edit()
        assert result["features"]["vision"]["status"] == "migration_pending"
        assert result["features"]["streaming"]["status"] == "unknown"
        assert fake.caption == before
        fake.create.assert_not_awaited()
        fake.update.assert_awaited_once()
        again = fake.edit(payload(version=21))
        assert again["row_version"] == 21
        fake.update.assert_awaited_once()


@pytest.mark.parametrize("primary,caption,foreign,error", [
    (row(row_version=21), None, None, "MODEL_ROW_VERSION_MISMATCH"),
    (row("vlm_caption"), None, None, "MODEL_CANONICAL_ID_REQUIRED"),
    (row("embedding"), None, None, "MODEL_METADATA_CAPABILITY_MISMATCH"),
    (row(attempt_id=UUID(int=9)), None, None, "MODEL_VERIFICATION_IN_PROGRESS"),
    (row(), row("vlm_caption", model_metadata={"feature_attempt": {"feature": "streaming"}}), None, "MODEL_VERIFICATION_IN_PROGRESS"),
    (row(), None, row("vlm_caption", identity_id=UUID(int=3)), "MODEL_CANONICAL_ADOPTION_REQUIRED"),
    (row(model_metadata={"model_revision": "r1"}), row("vlm_caption"), None, "MODEL_SEMANTIC_IDENTITY_MISMATCH"),
    (row(model_metadata={"input_modalities": ["text"]}), row("vlm_caption"), None, "MODEL_VISION_DECLARATION_CONFLICT"),
    (row(), row("vlm_caption", model_metadata={"input_modalities": ["text"]}), None, "MODEL_VISION_DECLARATION_CONFLICT"),
])
def test_conflicts_fail_without_writes(primary, caption, foreign, error):
    # A vector canonical resource has its own registry ID.
    if primary["capability"] == "embedding":
        primary = {**primary, "id": CHAT}
    with FakeDirectory(primary, caption, foreign) as fake:
        with pytest.raises(DirectoryError, match=error):
            fake.edit()
        fake.create.assert_not_awaited()
        fake.update.assert_not_awaited()
        fake.patch.assert_not_awaited()
        fake.event.assert_not_awaited()


@pytest.mark.parametrize("edit", [CanonicalModelEdit(row_version=20, display_name="Renamed"), payload("streaming")])
def test_name_and_text_feature_use_existing_patch_contract(edit):
    with FakeDirectory(row()) as fake:
        fake.edit(edit)
        old = fake.patch.await_args.args[-1]
        assert old.model_dump(exclude_unset=True) == edit.model_dump(exclude_unset=True)
        fake.create.assert_not_awaited()
        fake.update.assert_not_awaited()


def test_failed_caption_create_does_not_update_chat():
    with FakeDirectory(row()) as fake:
        fake.create.side_effect = DirectoryError("MODEL_VISION_UNSUPPORTED", 422)
        with pytest.raises(DirectoryError, match="MODEL_VISION_UNSUPPORTED"):
            fake.edit()
        fake.update.assert_not_awaited()
        fake.event.assert_not_awaited()


def test_api_transaction_auth_and_no_store():
    app = FastAPI()
    app.include_router(api.router, prefix="/api/v1")
    app.dependency_overrides[api.get_settings] = lambda: object()
    app.dependency_overrides[api.require_model_admin] = lambda: "operator"
    db = MagicMock()
    conn = object()
    db.engine.begin.return_value.__aenter__ = AsyncMock(return_value=conn)
    db.engine.begin.return_value.__aexit__ = AsyncMock(return_value=False)
    with patch.object(api, "get_database_manager", return_value=db), \
         patch.object(api.directory, "require_registry", new_callable=AsyncMock), \
         patch.object(api.directory, "require_identities", new_callable=AsyncMock), \
         patch.object(service, "edit", new_callable=AsyncMock, return_value={"id": CHAT}) as edit:
        response = TestClient(app).patch(f"/api/v1/models/registry/{CHAT}", json=payload().model_dump(exclude_unset=True))
        assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
        assert edit.await_args.args[0] is conn and db.engine.begin.call_count == 1
        edit.side_effect = DirectoryError("MODEL_CANONICAL_ADOPTION_REQUIRED", 409)
        response = TestClient(app).patch(f"/api/v1/models/registry/{CHAT}", json=payload().model_dump(exclude_unset=True))
        assert response.status_code == 409
        assert db.engine.begin.return_value.__aexit__.await_args.args[0] is DirectoryError
    app.dependency_overrides.pop(api.require_model_admin)
    from tests.release_identity_fixture import human_client, sign_in
    with human_client(app, role="ADMIN") as client, patch.object(api, "get_database_manager") as forbidden:
        sign_in(client)
        response = client.patch(f"/api/v1/models/registry/{CHAT}", json=payload().model_dump(exclude_unset=True))
        assert response.status_code == 403 and response.headers["cache-control"] == "no-store"
        forbidden.assert_not_called()
