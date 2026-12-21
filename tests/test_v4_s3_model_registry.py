"""S3 contracts exercised with PostgreSQL and a counted HTTP fixture."""
import asyncio
from base64 import b64decode
import json
import os
import sys
from unittest import IsolatedAsyncioTestCase, TestCase, skipUnless
from unittest.mock import patch
from uuid import UUID, uuid4

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient, MockTransport, ReadTimeout, Response
import pymupdf
from pydantic import SecretStr
from sqlalchemy import bindparam, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.exc import IntegrityError

from app.api import model_dispatch, model_management
from app.core.config import Settings, get_settings
from app.db.session import DatabaseManager
from app.db.settings import DatabaseSettings
from app.services.model_directory import finish_verification, resolve_locked_model, select_business
from app.services.model_registry import ModelError, provider_model, select_model


FIXTURE_PASSWORD = "cdp-isolated-fixture"
OPERATOR_TOKEN = "controlled-admin-" + "a" * 35
OPERATOR = "isolated-test-operator"
AUTH = {"Authorization": f"Bearer {OPERATOR_TOKEN}"}
ROOT = "/api/v1/models"


def fixture_database():
    settings = DatabaseSettings(_env_file=None)
    if (settings.DATABASE_HOST != "127.0.0.1" or settings.DATABASE_PORT == 5432 or
            settings.DATABASE_PASSWORD.get_secret_value() != FIXTURE_PASSWORD):
        raise RuntimeError("S3 tests require the disposable loopback PostgreSQL fixture")
    return DatabaseManager(settings)


class IdentityTests(TestCase):
    def test_v1_transport_and_v2_semantic_fields_are_separate(self):
        settings = Settings(_env_file=None)
        stable = uuid4()
        options = dict(dimension=1024, registry_id=stable, metadata={"model_revision": "revision_1"})
        first = provider_model(settings, "local", "embedding", "Case-Sensitive", **options)
        changed = settings.model_copy(update={"LLAMA_SWAP_BASE_URL": "http://127.0.0.1:31011/v1",
                                              "CDP_EMBEDDING_API_KEY": SecretStr("controlled-key")})
        second = provider_model(changed, "local", "embedding", "Case-Sensitive", **options)
        self.assertNotEqual(first.snapshot()["fingerprint"], second.snapshot()["fingerprint"])
        self.assertEqual(first.task_snapshot()["semantic_fingerprint"], second.task_snapshot()["semantic_fingerprint"])
        for dimension, name, metadata in ((3, "Case-Sensitive", options["metadata"]),
                                          (1024, "case-sensitive", options["metadata"]),
                                          (1024, "Case-Sensitive", {"model_revision": "revision_2"})):
            third = provider_model(settings, "local", "embedding", name, dimension=dimension,
                                   registry_id=stable, metadata=metadata)
            self.assertNotEqual(first.task_snapshot()["semantic_fingerprint"], third.task_snapshot()["semantic_fingerprint"])

    def test_operator_requires_a_single_explicit_secret_source(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from starlette.requests import Request
        from fastapi import HTTPException

        request = Request({"type": "http", "headers": [(b"authorization", AUTH["Authorization"].encode())]})
        with TemporaryDirectory() as temp:
            token_file = Path(temp) / "token"
            token_file.write_text(OPERATOR_TOKEN, encoding="utf-8")
            config = {"CDP_MODEL_ADMIN_ID": OPERATOR, "CDP_MODEL_ADMIN_TOKEN_FILE": str(token_file)}
            from tests.release_identity_fixture import first_run
            with patch.dict(os.environ, config, clear=True), first_run():
                self.assertEqual(model_management.require_bootstrap_operator(request), OPERATOR)
                os.environ["CDP_MODEL_ADMIN_TOKEN"] = OPERATOR_TOKEN
                with self.assertRaises(HTTPException) as conflict:
                    model_management.require_bootstrap_operator(request)
                self.assertEqual(conflict.exception.detail, "BOOTSTRAP_OPERATOR_DISABLED")


@skipUnless(os.environ.get("CDP_S3_DB_TEST") == "1", "requires disposable S3 PostgreSQL")
class RegistryIntegration(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.db = fixture_database()
        self.addAsyncCleanup(self.db.dispose)
        self.settings = Settings(_env_file=None, CDP_LOCAL_MODEL_API_KEY=SecretStr("controlled-local-key"),
                                 VLM_API_KEY=SecretStr(""))
        app = FastAPI()
        app.include_router(model_management.router, prefix="/api/v1")
        app.include_router(model_dispatch.router, prefix="/api/v1")
        app.dependency_overrides[get_settings] = lambda: self.settings
        self.client = AsyncClient(transport=ASGITransport(app=app), base_url="http://fixture")
        self.addAsyncCleanup(self.client.aclose)
        db_patch = patch.object(model_management, "get_database_manager", return_value=self.db)
        auth_patch = patch.dict(os.environ, {"CDP_MODEL_ADMIN_ID": OPERATOR, "CDP_MODEL_ADMIN_TOKEN": OPERATOR_TOKEN})
        for patcher in (db_patch, auth_patch, patch.object(model_dispatch, "get_database_manager", return_value=self.db)):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.calls = []

    def transport(self, handler):
        async def counted(request):
            self.calls.append(request.url.path)
            self.assertEqual(request.headers["authorization"], "Bearer controlled-local-key")
            return await handler(request)

        def client(**kwargs):
            return AsyncClient(transport=MockTransport(counted), **kwargs)

        return patch("app.services.model_registry.httpx.AsyncClient", client)

    async def create(self, capability="embedding", provider="local", name=None):
        name = name or "fixture-" + uuid4().hex
        data = dict(provider_id=provider, capability=capability, api_model_name=name, display_name="Fixture Model")
        response = await self.client.post(ROOT, json=data, headers=AUTH)
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()

    async def verify(self, model, request_id=None, *, feature=None):
        payload = {"request_id": str(request_id or uuid4())}
        if feature:
            payload["feature"] = feature
        return await self.client.post(f"{ROOT}/{model['id']}/verify", headers=AUTH,
                                      json=payload)

    async def patch(self, model, **fields):
        if fields.get("enabled") is False:
            preview = await self.client.get(f"{ROOT}/{model['id']}/disable-impact", headers=AUTH)
            self.assertEqual(preview.status_code, 200, preview.text)
            fields.update(confirm_disable=True, expected_impact_digest=preview.json()["impact_digest"])
        return await self.client.patch(f"{ROOT}/{model['id']}", headers=AUTH,
                                       json={"row_version": model["row_version"], **fields})

    async def internal_patch(self, model, **fields):
        # Simulate an independent writer after the public API rejects the edit.
        # Keep testing completion fencing even when the API preflight blocks it.
        from app.schemas.model_dispatch import ModelPatch
        from app.services.model_directory import patch_model
        async with self.db.engine.begin() as conn:
            return await patch_model(conn, self.settings, UUID(str(model["id"])), OPERATOR,
                                     ModelPatch(row_version=model["row_version"], **fields))

    async def set_default(self, model):
        return await self.client.put(f"{ROOT}/{model['id']}/default", headers=AUTH,
                                     json={"row_version": model["row_version"]})

    async def test_f4_declaration_probes_and_scoped_invalidation(self):
        row = await self.create("chat")
        self.assertEqual(set(row["addable_features"]), {"json_object", "tool_calling", "reasoning", "streaming"})
        self.assertEqual(row["feature_verification"], {})
        for feature in ("json_schema", "tool_calling"):
            self.assertEqual((await self.verify(row, feature=feature)).status_code, 422)
        self.assertEqual((await self.patch(row, add_feature="json_schema")).status_code, 422)
        embedding = await self.create()
        self.assertEqual(embedding["addable_features"], [])
        self.assertEqual((await self.patch(embedding, add_feature="json_object")).status_code, 422)
        for feature in ("json_object", "tool_calling", "reasoning", "streaming"):
            response = await self.patch(row, add_feature=feature)
            self.assertEqual(response.status_code, 200, response.text)
            row = response.json()
            self.assertEqual(row["feature_verification"][feature]["status"], "declared")
        self.assertEqual((await self.patch(row, add_feature="reasoning")).status_code, 409)
        self.assertEqual(self.calls, [])
        siblings = dict(provider_id="local", identity_id=row["identity_id"], api_model_name=row["model"],
                        display_name="Fixture Model")
        for purpose in ("embedding", "reranker"):
            response = await self.client.post(ROOT, headers=AUTH, json={**siblings, "capability": purpose})
            self.assertEqual(response.status_code, 422)
        response = await self.client.post(ROOT, headers=AUTH, json={**siblings, "capability": "vlm_caption"})
        self.assertEqual(response.status_code, 201, response.text)
        vision = response.json()

        async def mock(request):
            payload = json.loads(request.content)
            if payload["stream"]:
                return Response(200, headers={"Content-Type": "text/event-stream"}, text=(
                    'data: {"choices":[{"index":0,"delta":{"content":"alpha beta "}}]}\n\n'
                    'data: {"choices":[{"index":0,"delta":{"content":"gamma delta epsilon"},"finish_reason":"stop"}]}\n\n'
                    'data: [DONE]\n\n'))
            if payload.get("chat_template_kwargs", {}).get("enable_thinking"):
                return Response(200, json={"choices": [{"message": {"content": "8"}, "finish_reason": "stop"}],
                                           "usage": {"completion_tokens_details": {"reasoning_tokens": 4}}})
            if payload.get("response_format") == {"type": "json_object"}:
                content = '{"value":7}'
            elif payload.get("tools"):
                content = "Tool ignored by mock."
            else:
                content = "OK"
            return Response(200, json={"choices": [{"message": {"content": content}, "finish_reason": "stop"}]})

        with self.transport(mock):
            first = (await self.verify(row, feature="json_object")).json()
            self.assertEqual(first["attempt"]["status"], "verified", first)
            self.assertEqual(first["model"]["verification"]["status"], "pending")
            base = (await self.verify(row)).json()["model"]
            self.assertEqual(base["model_metadata"]["features"], first["model"]["model_metadata"]["features"])
            for feature, expected in (("reasoning", "verified"), ("streaming", "verified"), ("tool_calling", "failed")):
                outcome = (await self.verify(base, feature=feature)).json()
                self.assertEqual(outcome["attempt"]["status"], expected, outcome)
                self.assertEqual(outcome["model"]["verification"]["status"], "verified")
        self.assertEqual(len(self.calls), 5)
        vision = (await self.client.get(f"{ROOT}/{vision['id']}")).json()
        self.assertEqual(vision["verification"]["status"], "pending")
        row = (await self.client.get(f"{ROOT}/{row['id']}")).json()
        self.assertEqual(row["feature_verification"]["tool_calling"]["error"], "MODEL_TOOL_PROBE_FAILED")
        self.assertTrue(row["feature_verification"]["json_object"]["checked_at"])
        self.assertNotIn("digest", row["feature_verification"]["tool_calling"])
        row = (await self.patch(row, display_name="New label")).json()
        row = (await self.patch(row, model_metadata={"context_tokens": 10000})).json()
        self.assertEqual(row["verification"]["status"], "verified")
        self.assertEqual(row["feature_verification"]["streaming"]["status"], "verified")
        row = (await self.patch(row, model_metadata={"generation_parameters": ["max_tokens", "thinking", "response_format"]})).json()
        self.assertEqual(row["feature_verification"]["streaming"]["status"], "stale")
        self.assertEqual(row["feature_verification"]["json_object"]["status"], "verified")
        self.assertEqual(row["verification"]["status"], "verified")
        self.settings = self.settings.model_copy(update={"CDP_LOCAL_MODEL_API_KEY": SecretStr("rotated-fixture-key")})
        rotated = (await self.client.get(f"{ROOT}/{row['id']}")).json()
        self.assertEqual(rotated["verification"]["status"], "stale")
        self.assertEqual(rotated["feature_verification"]["json_object"]["status"], "stale")

    async def test_f4_4_tool_calling_roundtrip_and_selective_stale_invalidation(self):
        row = await self.create("chat")
        for feature in ("tool_calling", "reasoning", "streaming", "json_object"):
            row = (await self.patch(row, add_feature=feature)).json()
        embedding = await self.create("embedding")

        async def roundtrip_mock(request):
            payload = json.loads(request.content)
            if request.url.path.endswith("/embeddings"):
                return Response(200, json={"data": [{"index": 0, "embedding": [1.0, 0.0]},
                                                    {"index": 1, "embedding": [0.0, 1.0]}]})
            if payload.get("tools"):
                tool_msgs = [m for m in payload["messages"] if m.get("role") == "tool"]
                if not tool_msgs:
                    probe_key = payload["tools"][0]["function"]["parameters"]["properties"]["probe_key"]["const"]
                    self.assertEqual(payload["tool_choice"], "auto")
                    return Response(200, json={
                        "choices": [{
                            "message": {
                                "content": None,
                                "tool_calls": [{
                                    "id": "call_rt_1", "type": "function",
                                    "function": {"name": "lookup_probe_token",
                                                 "arguments": json.dumps({"probe_key": probe_key})},
                                }],
                            },
                            "finish_reason": "tool_calls",
                        }],
                        "usage": {"total_tokens": 11},
                    })
                token = json.loads(tool_msgs[-1]["content"])["token"]
                return Response(200, json={"choices": [{"message": {"content": f"Token: {token}"}, "finish_reason": "stop"}],
                                           "usage": {"total_tokens": 9}})
            if payload.get("response_format") == {"type": "json_object"}:
                return Response(200, json={"choices": [{"message": {"content": '{"value":7}'}, "finish_reason": "stop"}]})
            return Response(200, json={"choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}]})

        with self.transport(roundtrip_mock):
            embedding = (await self.verify(embedding)).json()["model"]
            row = (await self.verify(row)).json()["model"]
            row = (await self.verify(row, feature="json_object")).json()["model"]
            before = len(self.calls)
            tc_res = (await self.verify(row, feature="tool_calling")).json()
            self.assertEqual(len(self.calls) - before, 2)
            self.assertEqual(tc_res["attempt"]["status"], "verified", tc_res)
            fv = tc_res["model"]["feature_verification"]["tool_calling"]
            self.assertEqual(fv["status"], "verified")
            self.assertEqual(fv["method"], "tool_calling_roundtrip_probe_v2")
            self.assertEqual(fv["probe_version"], "tool_calling_v2_roundtrip")
            self.assertEqual(fv["request_count"], 2)

        # Simulate legacy pre-F4.4 feature verification digests without probe_version:
        # upgraded features (tool_calling/reasoning/streaming) must become stale while
        # unaffected json_object, chat, and embedding verifications remain verified.
        async with self.db.engine.begin() as conn:
            current_meta = (await conn.execute(
                text("SELECT model_metadata FROM model_registry WHERE id=:id"), {"id": UUID(row["id"])}
            )).scalar_one()
            patched_meta = dict(current_meta)
            patched_meta["features"] = {
                **patched_meta.get("features", {}),
                "tool_calling": "verified",
                "reasoning": "verified",
                "streaming": "verified",
            }
            patched_meta["feature_verification"] = {
                **patched_meta.get("feature_verification", {}),
                "tool_calling": {"digest": "legacy-v1-digest", "checked_at": "2026-12-09T00:00:00+00:00",
                                 "error": None, "method": "tool_calling_probe"},
                "reasoning": {"digest": "legacy-v1-digest", "checked_at": "2026-12-09T00:00:00+00:00",
                              "error": None, "method": "reasoning_probe"},
                "streaming": {"digest": "legacy-v1-digest", "checked_at": "2026-12-09T00:00:00+00:00",
                              "error": None, "method": "streaming_probe"},
            }
            await conn.execute(
                text("UPDATE model_registry SET model_metadata=:meta WHERE id=:id")
                .bindparams(bindparam("meta", type_=JSONB)),
                {"id": UUID(row["id"]), "meta": patched_meta},
            )

        reloaded_chat = (await self.client.get(f"{ROOT}/{row['id']}")).json()
        reloaded_embed = (await self.client.get(f"{ROOT}/{embedding['id']}")).json()
        self.assertEqual(reloaded_chat["verification"]["status"], "verified")
        self.assertEqual(reloaded_embed["verification"]["status"], "verified")
        self.assertEqual(reloaded_chat["feature_verification"]["json_object"]["status"], "verified")
        for upgraded in ("tool_calling", "reasoning", "streaming"):
            self.assertEqual(reloaded_chat["feature_verification"][upgraded]["status"], "stale")
            self.assertTrue(reloaded_chat["feature_verification"][upgraded]["requires_reverification"])

    async def test_f4_feature_attempt_fencing_and_workflow_dependency(self):
        from app.services import node_model_profiles as profiles

        row = await self.create("chat")
        row = (await self.patch(row, add_feature="json_object")).json()
        started, release = asyncio.Event(), asyncio.Event()

        async def waiting(request):
            payload = json.loads(request.content)
            content = "OK"
            if "response_format" in payload:
                started.set()
                await release.wait()
                content = '{"value":7}'
            return Response(200, json={"choices": [{"message": {"content": content}, "finish_reason": "stop"}]})

        request_id = uuid4()
        with self.transport(waiting):
            row = (await self.verify(row)).json()["model"]
            row = (await self.patch(row, enabled=True)).json()
            draft = profiles.Profile(graph_key="fixture", node_key="node", profile_name="F4", capability="chat",
                                     model_id=row["id"], required_features=("json_object",), lifecycle="active")
            async with self.db.engine.begin() as conn:
                self.assertEqual((await profiles.validate_profile(conn, self.settings, draft.model_dump(by_alias=True)))["reason"],
                                 "PROFILE_FEATURE_NOT_VERIFIED_JSON_OBJECT")
            pending = asyncio.create_task(self.verify(row, request_id, feature="json_object"))
            try:
                await asyncio.wait_for(started.wait(), 3)
                self.assertEqual((await self.verify(row, feature="json_object")).status_code, 409)
                replay = (await self.verify(row, request_id, feature="json_object")).json()
                self.assertEqual(replay["attempt"]["status"], "verifying")
                self.assertEqual(replay["model"]["verification_status"], "verified")
                refused = await self.patch(replay["model"], model_metadata={"features": {}})
                self.assertEqual(refused.status_code, 409)
                self.assertEqual(refused.json()["detail"], "MODEL_VERIFICATION_IN_PROGRESS")
                await self.internal_patch(replay["model"], model_metadata={"features": {}})
                row = (await self.client.get(f"{ROOT}/{row['id']}")).json()
                row = (await self.patch(row, add_feature="json_object")).json()
            finally:
                release.set()
            stale = (await pending).json()
            self.assertEqual(stale["attempt"]["error"], "VERIFY_MODEL_CHANGED")
            self.assertEqual(stale["model"]["feature_verification"]["json_object"]["status"], "declared")
            row = (await self.verify(row, feature="json_object")).json()["model"]

        async with self.db.engine.begin() as conn:
            await profiles.save_profile(conn, self.settings, OPERATOR, draft)
        blocked = await self.patch(row, model_metadata={"features": {}})
        self.assertEqual(blocked.status_code, 422)
        self.assertEqual(blocked.json()["detail"], "MODEL_CANONICAL_EDIT_REQUIRED")
        from app.services.model_directory import DirectoryError
        with self.assertRaisesRegex(DirectoryError, "MODEL_FEATURE_IN_USE") as failure:
            await self.internal_patch(row, model_metadata={"features": {}})
        self.assertEqual(failure.exception.status, 409)
        row = (await self.patch(row, enabled=False)).json()
        self.assertEqual(row["feature_verification"]["json_object"]["status"], "verified")
        async with self.db.engine.connect() as conn:
            status = await profiles.validate_profile(conn, self.settings, draft.model_dump(by_alias=True))
            self.assertEqual(status["reason"], "MODEL_DISABLED")

    async def test_draft_filters_identity_bounds_enable_and_authorization(self):
        name = "Case/" + uuid4().hex
        body = {"provider_id": "local", "api_model_name": name, "display_name": "Draft", "capability": "embedding"}
        self.assertEqual((await self.client.post(ROOT, json=body)).status_code, 401)
        self.assertEqual((await self.client.post(ROOT, json=body, headers={"Authorization": "Bearer unknown"})).status_code, 401)
        with patch.dict(os.environ, {"CDP_MODEL_ADMIN_ID": ""}):
            self.assertEqual((await self.client.post(ROOT, json=body, headers=AUTH)).status_code, 403)
        row = await self.create(name=name)
        self.assertEqual(row["verification_status"], "pending")
        self.assertEqual((await self.client.post(ROOT, json=body, headers=AUTH)).status_code, 409)
        await self.create(name=name.lower())
        other = await self.create(provider="cloud", name=name)
        self.assertNotEqual(other["id"], row["id"])
        for invalid in (dict(capability="answer_llm"), dict(provider_id="not-a-provider"), dict(api_key="never-reflect-me")):
            response = await self.client.post(ROOT, json=body | invalid, headers=AUTH)
            self.assertEqual(response.status_code, 422)
            self.assertNotIn("never-reflect-me", response.text)
        self.assertEqual((await self.patch(row, api_model_name="replacement")).status_code, 422)
        self.assertEqual((await self.patch(row, enabled=True)).status_code, 422)
        self.assertEqual((await self.set_default(row)).status_code, 422)
        combined = await self.patch(row, display_name="Renamed", model_metadata={"context_tokens": 2048})
        self.assertEqual(combined.status_code, 422)
        self.assertEqual(combined.json()["detail"], "MODEL_CANONICAL_SINGLE_EDIT_REQUIRED")
        renamed = (await self.patch(row, display_name="Renamed")).json()
        renamed = (await self.patch(renamed, model_metadata={"context_tokens": 2048})).json()
        self.assertEqual((renamed["id"], renamed["api_model_name"], renamed["context_tokens"]), (row["id"], name, 2048))
        pending = await self.patch(renamed, visible=False)
        self.assertEqual(pending.status_code, 409)
        self.assertEqual(pending.json()["detail"], "MODEL_ENABLE_BEFORE_HIDE")
        hidden = await self.internal_patch(renamed, visible=False)
        normal = (await self.client.get(ROOT + "?provider=local&purpose=embedding")).json()["models"]
        self.assertNotIn(row["id"], {model["id"] for model in normal})
        management = (await self.client.get(ROOT + "?include_hidden=true", headers=AUTH)).json()["models"]
        self.assertIn(row["id"], {model["id"] for model in management})
        self.assertTrue((await self.internal_patch(hidden, visible=True))["visible"])
        self.assertEqual(self.calls, [])

    async def test_verification_and_atomic_default_switch(self):
        first, second = await self.create(), await self.create()

        async def vectors(request):
            body = json.loads(request.content)
            self.assertEqual(body["input"], ["Cardiac rhythm", "Optical lens"])
            return Response(200, json={"data": [{"index": 1, "embedding": [0, 1]}, {"index": 0, "embedding": [1, 0]}]})

        attempt = uuid4()
        with self.transport(vectors):
            result = (await self.verify(first, attempt)).json()
            self.assertEqual(result["attempt"], {"status": "verified", "error": None, "dimension": 2})
            self.assertFalse(result["model"]["enabled"])
            self.assertEqual((await self.verify(first, attempt)).json()["attempt"], result["attempt"])
            second = (await self.verify(second)).json()["model"]
        self.assertEqual(self.calls, ["/v1/embeddings", "/v1/embeddings"])
        first = (await self.patch(result["model"], enabled=True)).json()
        second = (await self.patch(second, enabled=True)).json()
        self.assertEqual((await self.patch(first, model_metadata={"model_revision": "different"})).status_code, 409)
        switched = await asyncio.gather(self.set_default(first), self.set_default(second))
        self.assertTrue(all(response.status_code == 200 for response in switched))
        current = [(await self.client.get(f"{ROOT}/{model['id']}")).json() for model in (first, second)]
        winner, = [model for model in current if model["is_default"]]
        async with self.db.engine.connect() as conn:
            picked = await select_business(conn, self.settings, "embedding", "local")
            self.assertEqual(str(picked.registry_id), winner["id"])
        duplicate = next(model for model in current if model["id"] != winner["id"])
        with self.assertRaises(IntegrityError):
            async with self.db.engine.begin() as conn:
                await conn.execute(text("UPDATE model_registry SET is_default=true WHERE id=:id"), {"id": UUID(duplicate["id"])})
        self.assertFalse((await self.patch(winner, visible=False)).json()["is_default"])
        history = await self.client.get(f"{ROOT}/{winner['id']}/events", headers=AUTH)
        self.assertEqual(history.status_code, 200)
        self.assertTrue(all(event["actor"] == OPERATOR for event in history.json()["events"]))
        self.assertNotIn("controlled-local-key", history.text)

    async def test_capability_fixtures_errors_and_no_verify_retries(self):
        for capability, result_status, expected_code in (
            ("vlm_caption", "verified", None), ("vlm_caption", "failed", "VISION_PROBE_COLOR_MISMATCH"),
            ("reranker", "verified", None), ("reranker", "failed", "RERANK_RESULT_INDEX_INVALID"),
            ("reranker", "failed", "RERANK_RESULT_COUNT_INVALID"),
            ("embedding", "failed", "P5_EMBEDDING_BATCH_DIMENSION_MISMATCH"),
            ("embedding", "failed", "P5_EMBEDDING_BATCH_NONFINITE"),
            ("embedding", "failed", "PROVIDER_HTTP_401"),
            ("embedding", "unavailable", "PROVIDER_HTTP_429"),
            ("embedding", "uncertain", "PROVIDER_TIMEOUT"),
        ):
            with self.subTest(capability=capability, code=expected_code):
                if capability == "vlm_caption":
                    chat = await self.create("chat")
                    response = await self.client.post(ROOT, headers=AUTH, json={
                        "provider_id": "local", "api_model_name": chat["api_model_name"],
                        "capability": capability, "display_name": chat["display_name"],
                        "identity_id": chat["identity_id"]})
                    self.assertEqual(response.status_code, 201, response.text)
                    row = response.json()
                else:
                    row = await self.create(capability)

                async def response(request):
                    if expected_code == "PROVIDER_TIMEOUT":
                        raise ReadTimeout("fixture-private-message", request=request)
                    if expected_code in {"PROVIDER_HTTP_401", "PROVIDER_HTTP_429"}:
                        return Response(int(expected_code[-3:]), text="fixture-private-message")
                    if capability == "vlm_caption":
                        body = json.loads(request.content)
                        encoded = body["messages"][0]["content"][1]["image_url"]["url"].split(",", 1)[1]
                        pixels = pymupdf.Pixmap(b64decode(encoded))
                        colors = {(255, 0, 0): "red", (0, 0, 255): "blue", (0, 255, 0): "green", (255, 255, 0): "yellow"}
                        answer = "violet" if expected_code else colors[pixels.pixel(0, 0)]
                        return Response(200, json={"choices": [{"message": {"content": answer}}]})
                    if capability == "reranker":
                        if expected_code == "RERANK_RESULT_COUNT_INVALID":
                            return Response(200, json={"result": "malformed"})
                        return Response(200, json={"results": [{"index": 0, "relevance_score": 1},
                            {"index": 0 if expected_code else 1, "relevance_score": .25}]})
                    if expected_code == "P5_EMBEDDING_BATCH_NONFINITE":
                        return Response(200, text='{"data":[{"index":0,"embedding":[NaN]},{"index":1,"embedding":[1]}]}')
                    return Response(200, json={"data": [{"index": 0, "embedding": [1]}, {"index": 1, "embedding": [1, 2]}]})

                before = len(self.calls)
                with self.transport(response):
                    result = await self.verify(row)
                self.assertEqual((result.json()["attempt"]["status"], result.json()["attempt"]["error"]),
                                 (result_status, expected_code))
                self.assertEqual(len(self.calls), before + 1)
                self.assertNotIn("fixture-private-message", result.text)
        cloud = await self.create(provider="cloud")
        outcome = (await self.verify(cloud)).json()["attempt"]
        self.assertEqual(outcome, {"status": "unavailable", "error": "PROVIDER_NOT_CONFIGURED"})

    async def test_concurrent_verify_model_change_and_process_loss(self):
        row = await self.create()
        first_id = uuid4()
        got_request, release = asyncio.Event(), asyncio.Event()

        async def waiting(request):
            got_request.set()
            await release.wait()
            return Response(200, json={"data": [{"index": 0, "embedding": [0]}, {"index": 1, "embedding": [1]}]})

        with self.transport(waiting):
            first = asyncio.create_task(self.verify(row, first_id))
            try:
                await asyncio.wait_for(got_request.wait(), 3)
                self.assertEqual((await self.verify(row)).status_code, 409)
                repeated = (await self.verify(row, first_id)).json()
                self.assertEqual(repeated["attempt"]["status"], "verifying")
                blocked = await self.patch(repeated["model"], display_name="New label")
                self.assertEqual(blocked.status_code, 409)
                self.assertEqual(blocked.json()["detail"], "MODEL_VERIFICATION_IN_PROGRESS")
                await self.internal_patch(repeated["model"], display_name="New label")
                self.assertEqual((await self.verify(row)).status_code, 409)
            finally:
                release.set()
            self.assertEqual((await first).json()["attempt"]["status"], "uncertain")
            self.assertEqual(len(self.calls), 1)
        interrupted = uuid4()
        process = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "tests.fixtures.v4_s3_database", "hold-verify", row["id"], str(interrupted),
            stdout=asyncio.subprocess.PIPE,
        )
        try:
            version = int(await asyncio.wait_for(process.stdout.readline(), 8))
        finally:
            if process.returncode is None:
                process.kill()
            await process.wait()
        model = provider_model(self.settings, "local", "embedding", row["api_model_name"], registry_id=UUID(row["id"]))
        async with self.db.engine.begin() as conn:
            await conn.execute(text("UPDATE model_registry SET attempt_deadline=now()-interval '1 minute' WHERE id=:id"),
                               {"id": model.registry_id})
        self.assertEqual((await self.client.get(f"{ROOT}/{row['id']}")).json()["verification_status"], "uncertain")
        recorded = (await self.verify(row, interrupted)).json()["attempt"]
        self.assertEqual(recorded["error"], "VERIFY_ATTEMPT_EXPIRED")
        async with self.db.engine.begin() as conn:
            stale = await finish_verification(conn, model, OPERATOR, interrupted, version, dimension=1)
        self.assertEqual(stale["status"], "uncertain")
        self.assertEqual(len(self.calls), 1)

    async def test_historical_v1_snapshot_keeps_fingerprint_and_transport_gate(self):
        v1 = select_model(self.settings, "embedding", "local", "qwen3-embedding-0.6b").snapshot()
        async with self.db.engine.connect() as conn:
            # Other suites qualify the shared seed with different credentials.
            # Restore the pre-verification seed state only within this connection's
            # transaction; closing the connection rolls back even on assertion failure.
            restored_seed = await conn.execute(text("""
                UPDATE model_registry
                SET enabled=false, is_default=false, verification_status='pending',
                    verified_at=NULL, verified_policy=NULL,
                    model_metadata=model_metadata - 'capability_verification'
                WHERE provider_id=:provider AND capability=:purpose AND api_model_name=:model AND origin='seed'
                RETURNING id
            """), v1)
            self.assertIsNotNone(restored_seed.scalar_one())
            historic = await resolve_locked_model(conn, self.settings, v1, "embedding")
            self.assertEqual(v1, historic.snapshot())
            changed = self.settings.model_copy(update={"LLAMA_SWAP_BASE_URL": "http://127.0.0.1:31723/v1"})
            with self.assertRaisesRegex(ModelError, "MODEL_SNAPSHOT_CONFIGURATION_CHANGED"):
                await resolve_locked_model(conn, changed, v1, "embedding")
            with self.assertRaisesRegex(ModelError, "MODEL_SNAPSHOT_CONFIGURATION_CHANGED"):
                await resolve_locked_model(conn, self.settings, v1 | {"dimension": 3}, "embedding")

    async def test_bound_scope_and_rebuild_submission_make_no_verification_request(self):
        from app.services.kb_embedding import read_binding, write_binding
        from tests.test_kb_embedding_integration import seed_index

        first, target = await self.create(), await self.create()

        async def vectors(request):
            return Response(200, json={"data": [{"index": 0, "embedding": [1, 0]}, {"index": 1, "embedding": [0, 1]}]})

        with self.transport(vectors):
            for row in (first, target):
                verified = (await self.verify(row)).json()["model"]
                enabled = (await self.patch(verified, enabled=True)).json()
                if row is first:
                    first_enabled = enabled
        kb_id = uuid4()
        async with self.db.engine.begin() as conn:
            row = await select_business(conn, self.settings, "embedding", "local", first["api_model_name"])
            snapshot = row.task_snapshot()
            await conn.execute(text("INSERT INTO knowledge_bases(id,name) VALUES (:id,'s3 rebuild test')"), {"id": kb_id})
            await write_binding(conn, kb_id, snapshot)
            await seed_index(conn, kb_id, snapshot)
        self.assertEqual(len(self.calls), 2)
        with self.transport(vectors):
            rebuilt = await self.client.post(f"/api/v1/knowledge-bases/{kb_id}/embedding/rebuild",
                                             json={"provider": "local", "model": target["api_model_name"]})
        self.assertEqual(rebuilt.status_code, 202, rebuilt.text)
        async def close_fixture_rebuild():
            async with self.db.engine.begin() as conn:
                await conn.execute(text("""UPDATE knowledge_base_embedding_rebuilds SET status='failed'
                    WHERE id=:id AND status='queued'"""), {"id": UUID(rebuilt.json()["id"])})

        self.addAsyncCleanup(close_fixture_rebuild)
        self.assertEqual(rebuilt.json()["target"]["registry_id"], target["id"])
        self.assertEqual(len(self.calls), 2)
        # Hiding (enabled=True, visible=False) removes the model from new pickers without disrupting existing bindings.
        hidden = (await self.patch(first_enabled, visible=False)).json()
        self.assertTrue(hidden["configured_enabled"])
        self.assertFalse(hidden["visible"])
        async with self.db.engine.connect() as conn:
            self.assertEqual(await read_binding(conn, kb_id), snapshot)
            resumed = await resolve_locked_model(conn, self.settings, snapshot, "embedding")
            self.assertEqual(resumed.task_snapshot(), snapshot)
            with self.assertRaisesRegex(ModelError, "MODEL_NOT_SELECTABLE"):
                await select_business(conn, self.settings, "embedding", "local", first["api_model_name"])
        # Disabling (enabled=False) preserves the historical binding record while globally blocking locked use.
        disabled = (await self.patch(hidden, enabled=False)).json()
        self.assertFalse(disabled["configured_enabled"])
        async with self.db.engine.connect() as conn:
            self.assertEqual(await read_binding(conn, kb_id), snapshot)
            with self.assertRaisesRegex(ModelError, "MODEL_DISABLED"):
                await resolve_locked_model(conn, self.settings, snapshot, "embedding")
            with self.assertRaisesRegex(ModelError, "MODEL_NOT_SELECTABLE"):
                await select_business(conn, self.settings, "embedding", "local", first["api_model_name"])
        # Re-enabling restores locked use without modifying historical binding or identity.
        reenabled = (await self.patch(disabled, enabled=True)).json()
        self.assertTrue(reenabled["configured_enabled"])
        async with self.db.engine.connect() as conn:
            restored = await resolve_locked_model(conn, self.settings, snapshot, "embedding")
            self.assertEqual(restored.task_snapshot(), snapshot)

    async def test_changed_embedding_dimension_revokes_default_without_overwriting_dimension(self):
        row = await self.create()

        async def vectors(request):
            return Response(200, json={"data": [{"index": index, "embedding": [1] * dimension} for index in range(2)]})

        dimension = 2
        with self.transport(vectors):
            verified = (await self.verify(row)).json()["model"]
            enabled = (await self.patch(verified, enabled=True)).json()
            self.assertEqual((await self.set_default(enabled)).status_code, 200)
            dimension = 3
            mismatch = (await self.verify(row)).json()
        self.assertEqual(mismatch["attempt"]["error"], "MODEL_VECTOR_IDENTITY_CONFLICT")
        self.assertTrue(mismatch["attempt"]["default_cleared"])
        self.assertEqual(mismatch["model"]["dimension"], 2)
        self.assertFalse(mismatch["model"]["enabled"])
        denied = await self.patch(mismatch["model"], enabled=True)
        self.assertEqual(denied.status_code, 422)
        self.assertEqual(denied.json()["detail"], "MODEL_VERIFICATION_REQUIRED")
        from app.services.model_directory import DirectoryError
        with self.assertRaises(DirectoryError) as failure:
            await self.internal_patch(mismatch["model"], enabled=True)
        self.assertEqual(failure.exception.status, 409)
