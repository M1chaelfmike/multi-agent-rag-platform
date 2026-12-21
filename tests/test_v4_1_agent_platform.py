from contextlib import asynccontextmanager
from dataclasses import replace
import asyncio
import json
import os
from pathlib import Path
from shutil import copytree
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import httpx
from pydantic import SecretStr
from sqlalchemy import text

from app.core.config_loader import load_config
from app.schemas.chat import GenerationOptions, InvocationContext, Message, ResponseFormat, ToolDefinition
from app.schemas.model_dispatch import ModelDraft, ModelPatch
from app.services import chat_gateway as chat, model_directory as directory, node_model_profiles as profiles
from app.services import connection_diagnostics, system_settings
from app.services.model_registry import Model, ModelError, provider_model, verify_capability


BASE = Path(__file__).resolve().parents[1] / "config"


@asynccontextmanager
async def transport(handler):
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with patch("app.services.model_registry._api_clients", {asyncio.get_running_loop(): client}):
            yield


def result(message, finish="stop", usage=None):
    return httpx.Response(200, json={"id": "fixture-response", "usage": usage,
                                    "choices": [{"message": message, "finish_reason": finish}]})


def deepseek(purpose="chat", api_name="deepseek-flash"):
    return Model("deepseek", api_name, purpose, "deepseek_chat", "https://api.deepseek.com", SecretStr("fixture-key"),
                 timeout_seconds=1, registry_id=uuid4())


class ChatContractTests(unittest.IsolatedAsyncioTestCase):
    async def test_chat_tools_keep_reasoning_on_every_assistant_turn(self):
        calls = []

        def handle(request):
            calls.append(json.loads(request.content))
            self.assertEqual(request.url.path, "/chat/completions")
            self.assertEqual(request.headers["Authorization"], "Bearer fixture-key")
            if len(calls) == 1:
                return result({"content": "first", "reasoning_content": "fixture private state"})
            if len(calls) == 2:
                self.assertEqual(calls[-1]["messages"][1]["reasoning_content"], "fixture private state")
                return result({"content": None, "reasoning_content": "tool state", "tool_calls": [{
                    "id": "echo-1", "type": "function", "function": {"name": "echo", "arguments": '{"value":7}'},
                }]}, "tool_calls")
            self.assertEqual(calls[-1]["messages"][-2]["reasoning_content"], "tool state")
            self.assertEqual(calls[-1]["messages"][-1]["tool_call_id"], "echo-1")
            return result({"content": "final", "reasoning_content": "done"},
                          usage={"completion_tokens_details": {"reasoning_tokens": 12}, "prompt_cache_hit_tokens": 3})

        model = deepseek()
        options = GenerationOptions(thinking="enabled", reasoning_effort="max")
        tools = (ToolDefinition(name="echo", parameters={"type": "object"}),)
        history = [Message(role="user", content="Hello")]
        async with transport(handle):
            first = await chat.invoke_chat(model, history, options, tools=tools)
            history.extend([Message(role="assistant", content=first.content, reasoning=first.reasoning),
                            Message(role="user", content="Use echo")])
            second = await chat.invoke_chat(model, history, options, tools=tools, tool_choice="echo")
            history.extend([Message(role="assistant", reasoning=second.reasoning, tool_calls=second.tool_calls),
                            Message(role="tool", content="7", tool_call_id="echo-1")])
            third = await chat.invoke_chat(model, history, options, tools=tools)
            with self.assertRaisesRegex(ModelError, "REASONING_IDENTITY_MISMATCH"):
                await chat.invoke_chat(deepseek(api_name="deepseek-v4-pro"), history, options, tools=tools)
        self.assertEqual(third.content, "final")
        self.assertEqual(third.usage, {"reasoning_tokens": 12, "prompt_cache_hit_tokens": 3})
        self.assertEqual(calls[0]["thinking"], {"type": "enabled"})
        self.assertEqual(calls[0]["reasoning_effort"], "max")
        self.assertNotIn("fixture private state", str(chat.invocation_observations()))

    async def test_flash_vision_and_pro_chat(self):
        from app.services.model_registry import vision_probe_image

        expected, image = vision_probe_image()
        wire = []

        def handle(request):
            payload = json.loads(request.content)
            wire.append(payload)
            return result({"content": expected if payload["model"] == "deepseek-flash" else "OK"})

        async with transport(handle), async_patch_vision(expected, image):
            await verify_capability(deepseek("vlm_caption"))
            await verify_capability(deepseek(api_name="deepseek-v4-pro"))
        self.assertEqual(wire[0]["messages"][0]["content"][1]["image_url"]["url"], image)
        self.assertEqual(wire[0]["thinking"], {"type": "disabled"})
        with self.assertRaisesRegex(ModelError, "VISION_UNSUPPORTED"):
            chat.build_payload(deepseek("vlm_caption", "deepseek-v4-pro"),
                               [Message(role="user", content="hello")], GenerationOptions())

    async def test_json_output_and_schema_validation(self):
        model = deepseek()
        messages = [Message(role="user", content="Return a JSON object.")]
        schema = ResponseFormat.model_validate({"type": "json_schema", "schema": {"type": "object", "properties": {
            "n": {"type": "integer"}}, "required": ["n"]}})
        options = GenerationOptions(response_format=schema, thinking="disabled")
        async with transport(lambda request: result({"content": '{"n":4}'})):
            response = await chat.invoke_chat(model, messages, options)
        self.assertEqual(response.content, '{"n":4}')
        async with transport(lambda request: result({"content": '{"n":"bad"}'})):
            with self.assertRaisesRegex(ModelError, "JSON_SCHEMA_MISMATCH"):
                await chat.invoke_chat(model, messages, options)
        async with transport(lambda request: result({"content": '{"n":4'}, "length")):
            with self.assertRaisesRegex(ModelError, "OUTPUT_TRUNCATED"):
                await chat.invoke_chat(model, messages, options)
        with self.assertRaisesRegex(ModelError, "JSON_INSTRUCTION_REQUIRED"):
            chat.build_payload(model, [Message(role="user", content="Return a number")], options)
        with self.assertRaisesRegex(ModelError, "SCHEMA_REFERENCE_UNSUPPORTED"):
            chat.schema_validator({"$ref": "https://example.invalid/schema"})

    async def test_stream_usage_tool_arguments_and_disconnect(self):
        chunks = [
            {"choices": [{"index": 0, "delta": {"reasoning_content": "test", "tool_calls": [
                {"index": 0, "id": "echo-1", "type": "function", "function": {"name": "echo", "arguments": '{"n":'}},
            ]}}]},
            {"choices": [{"index": 0, "delta": {"tool_calls": [
                {"index": 0, "function": {"arguments": '3}'}},
            ]}, "finish_reason": "tool_calls"}]},
            {"choices": [], "usage": {"total_tokens": 17}},
        ]
        events = "".join("data: " + json.dumps(chunk) + "\n\n" for chunk in chunks)
        calls = []

        def handler(request):
            calls.append(request)
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, text=events + "data: [DONE]\n\n")

        messages = [Message(role="user", content="Call the echo tool")]
        tools = (ToolDefinition(name="echo", parameters={"type": "object"}),)
        async with transport(handler):
            stream = chat.stream_chat(deepseek(), messages, tools=tools)
            values = [event async for event in stream]
            self.assertEqual(values[-1]["result"].tool_calls[0].function.arguments, '{"n":3}')
            self.assertEqual(values[-1]["result"].usage, {"total_tokens": 17})
            stream = chat.stream_chat(deepseek(), messages, tools=tools)
            await anext(stream)
            await stream.aclose()
        self.assertEqual(len(calls), 2)
        self.assertEqual(chat.invocation_observations()[0]["status"], "cancelled")

    async def test_http_and_timeout_do_not_replay(self):
        calls = 0

        async def handler(request):
            nonlocal calls
            calls += 1
            if calls == 1:
                return httpx.Response(503, text="fixture provider error")
            await asyncio.sleep(2)
            return result({"content": "unexpected"})

        model = replace(deepseek(), timeout_seconds=0.02, max_retries=4)
        messages = [Message(role="user", content="Hello")]
        async with transport(handler):
            with self.assertRaisesRegex(ModelError, "PROVIDER_HTTP_503"):
                await chat.invoke_chat(model, messages)
            with self.assertRaisesRegex(ModelError, "PROVIDER_TIMEOUT"):
                await chat.invoke_chat(model, messages)
        self.assertEqual(calls, 2)

    async def test_disabled_and_missing_key_are_local_errors(self):
        bundle = load_config(mode="yaml", config_dir=BASE, environ={})
        with self.assertRaisesRegex(ModelError, "PROVIDER_DISABLED"):
            provider_model(bundle.settings, "deepseek", "chat", "deepseek-flash")
        bundle.settings._provider_entries["deepseek"].enabled = True
        with self.assertRaisesRegex(ModelError, "PROVIDER_NOT_CONFIGURED"):
            provider_model(bundle.settings, "deepseek", "chat", "deepseek-flash")


@asynccontextmanager
async def async_patch_vision(color, image):
    with patch("app.services.model_registry.vision_probe_image", return_value=(color, image)):
        yield


class SettingsDraftTests(unittest.TestCase):
    def test_candidate_applies_to_scratch_yaml_with_stale_write_rejected(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp) / "config"
            copytree(BASE, folder)
            runtime = load_config(mode="yaml", config_dir=folder, profile="docker")
            base_revision = system_settings.settings_revision(runtime)
            preview = system_settings.preview(runtime, "worker", system_settings.Draft(
                revision=base_revision, changes={"processing.worker.poll_seconds": 2.0}))
            patch_file = Path(temp) / "candidate.json"
            patch_file.write_text(json.dumps(preview["candidate"]), encoding="utf-8")
            command = [sys.executable, "-m", "scripts.v4_1_apply_settings", str(patch_file),
                       "--config-dir", str(folder), "--profile", "docker"]
            applied = subprocess.run(command, capture_output=True, check=False, text=True)
            self.assertEqual(applied.returncode, 0, applied.stderr)
            self.assertEqual(json.loads(applied.stdout)["restart_required"], ["worker"])
            self.assertEqual(load_config(mode="yaml", config_dir=folder, profile="docker").v4_config.
                             processing.worker.poll_seconds, 2.0)
            self.assertEqual(system_settings.read_section(runtime, "worker")["configuration_state"], "restart_required")
            retry = subprocess.run(command, capture_output=True, check=False, text=True)
            self.assertNotEqual(retry.returncode, 0)
            self.assertIn("SETTINGS_REVISION_CHANGED", retry.stderr)

    def test_sources_schema_conflict_and_secret_allowlist(self):
        with TemporaryDirectory() as temp, patch.dict(os.environ, {"CDP_DB_HOST": "override-db"}, clear=True):
            folder = Path(temp) / "config"
            copytree(BASE, folder)
            runtime = load_config(mode="yaml", config_dir=folder, profile="docker")
            view = system_settings.read_section(runtime, "infrastructure")
            revision = view["revision"]
            field = next(field for field in view["fields"] if field["path"] == "infrastructure.database.host")
            self.assertEqual(field["yaml"], "agent-infra-postgres-1")
            patch_result = system_settings.preview(runtime, "infrastructure", system_settings.Draft(
                revision=revision, changes={"infrastructure.database.host": "fixture-db",
                                            "processing.mineru.poll_interval_seconds": 2.0}))
            self.assertTrue(patch_result["requires_data_compatibility_review"])
            self.assertEqual(patch_result["state"], "validated_unapplied")
            candidate = system_settings.Candidate.model_validate(patch_result["candidate"])
            path, staged = system_settings.candidate_file(runtime, candidate)
            self.assertEqual(path.name, "docker.yaml")
            self.assertEqual(staged["infrastructure"]["database"]["host"], "fixture-db")
            self.assertEqual(staged["processing"]["mineru"]["poll_interval_seconds"], 2.0)
            with self.assertRaisesRegex(ModelError, "FIELD_NOT_EDITABLE"):
                system_settings.preview(runtime, "infrastructure", system_settings.Draft(
                    revision=revision, changes={"infrastructure.database.password": "fixture-secret"}))
            with self.assertRaisesRegex(ModelError, "DEFAULT_PROVIDER_EMBEDDING_REQUIRED"):
                system_settings.preview(runtime, "defaults", system_settings.Draft(
                    revision=revision, changes={"retrieval.default_provider_id": "deepseek"}))
            with self.assertRaises(ModelError):
                system_settings.preview(runtime, "worker", system_settings.Draft(revision=revision,
                    changes={"processing.worker.heartbeat_interval_seconds": 99.0}))
            (folder / "processing.yaml").write_text("# updated\n" + (folder / "processing.yaml").read_text(encoding="utf-8"),
                                                    encoding="utf-8")
            with self.assertRaisesRegex(ModelError, "REVISION_CHANGED"):
                system_settings.preview(runtime, "infrastructure", candidate)


class ConnectionAdmissionTests(unittest.IsolatedAsyncioTestCase):
    async def test_deployment_targets_dns_pinning_and_redirects(self):
        bundle = load_config(mode="yaml", config_dir=BASE, environ={})
        with self.assertRaisesRegex(ModelError, "PROBE_TARGET_UNKNOWN"):
            await connection_diagnostics.test_connection(bundle, None, "provider.unknown")

        loop = asyncio.get_running_loop()
        blocked_dns = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.13.9", 443))]
        with patch.object(loop, "getaddrinfo", AsyncMock(return_value=blocked_dns)):
            with self.assertRaisesRegex(ModelError, "PROBE_DNS_NOT_AUTHORIZED"):
                await connection_diagnostics._safe_get("https://configured.invalid/v1", "models", {})

        calls = []
        allowed_dns = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.0.2.10", 443))]
        client_type = httpx.AsyncClient

        def handler(request):
            calls.append(request)
            return httpx.Response(302, headers={"Location": "https://unapproved.invalid/models"})

        def make_client(**kwargs):
            return client_type(transport=httpx.MockTransport(handler), **kwargs)

        with patch.object(loop, "getaddrinfo", AsyncMock(return_value=allowed_dns)), patch(
            "app.services.connection_diagnostics.httpx.AsyncClient", make_client,
        ):
            with self.assertRaisesRegex(ModelError, "PROBE_HTTP_302"):
                await connection_diagnostics._safe_get("https://configured.invalid/v1", "models",
                                                       {"Authorization": "Bearer fixture-only"})
        request, = calls
        self.assertEqual((request.url.host, request.headers["host"], request.extensions["sni_hostname"]),
                         ("192.0.2.10", "configured.invalid", "configured.invalid"))


@unittest.skipUnless(os.environ.get("CDP_V41_DB_TEST") == "1", "requires a disposable 0013 database")
class ProfilesIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        from app.db.session import DatabaseManager
        from app.db.settings import get_database_settings

        settings = get_database_settings()
        self.assertEqual((settings.DATABASE_HOST, settings.DATABASE_PORT, settings.DATABASE_PASSWORD.get_secret_value()),
                         ("127.0.0.1", 15432, "cdp-isolated-fixture"))
        self.db = DatabaseManager(settings)
        self.addAsyncCleanup(self.db.dispose)
        self.settings = load_config(mode="yaml", config_dir=BASE, environ={"DEEPSEEK_API_KEY": "fixture-key"}).settings
        self.settings._provider_entries["deepseek"].enabled = True

    async def test_independent_bindings_snapshot_hidden_disable_and_observations(self):
        settings, db = self.settings, self.db
        calls = []

        def handler(request):
            calls.append(json.loads(request.content))
            return result({"content": "OK"})

        graph = "fixture-" + uuid4().hex
        async with db.engine.begin() as conn:
            deep = await directory.find_model(conn, "deepseek", "chat", "deepseek-flash")
            visual = await directory.find_model(conn, "deepseek", "vlm_caption", "deepseek-flash")
            self.assertEqual(deep["identity_id"], visual["identity_id"])
            local = await directory.create_model(conn, settings, "fixture", ModelDraft(
                provider_id="local", capability="chat", api_model_name=graph, display_name="Fixture Local"))
        async with transport(handler):
            for model_id in (deep["id"], local["id"]):
                verification = await directory.verify(db, settings, model_id, "fixture", uuid4())
                self.assertEqual(verification["attempt"]["status"], "verified")
                async with db.engine.begin() as conn:
                    await directory.patch_model(conn, settings, model_id, "fixture", ModelPatch(
                        row_version=verification["model"]["row_version"], enabled=True))
            self.assertEqual(len(calls), 2)
            async with db.engine.begin() as conn:
                base = dict(graph_key=graph, graph_version="legacy", profile_key="default", binding_key="primary",
                            capability="chat", lifecycle="active")
                first = await profiles.save_profile(conn, settings, "fixture", profiles.Profile(
                    **base, node_key="a", profile_name="A", model_id=deep["id"],
                    generation_options=GenerationOptions(thinking="enabled", reasoning_effort="low", max_tokens=16)))
                second = await profiles.save_profile(conn, settings, "fixture", profiles.Profile(
                    **base, node_key="b", profile_name="B", model_id=local["id"],
                    generation_options=GenerationOptions(temperature=0.3, max_tokens=35)))
                await profiles.save_profile(conn, settings, "fixture", profiles.Profile(
                    **base, node_key="c", profile_name="C", model_id=deep["id"],
                    generation_options=GenerationOptions(thinking="disabled", max_tokens=18)))
                unavailable = await profiles.validate_profile(conn, settings, {
                    **base, "model_id": visual["id"], "required_features": [], "generation_options": {},
                })
                self.assertEqual(unavailable["reason"], "MODEL_NOT_ALLOWED_FOR_PURPOSE")
                no_tools = await profiles.validate_profile(conn, settings, {
                    **base, "model_id": local["id"], "required_features": ["tool_calling"], "generation_options": {},
                })
                self.assertFalse(no_tools["ready"])
                self.assertEqual((await directory.get_model(conn, visual["id"]))["verification_status"], "pending")
            self.assertEqual(len(calls), 2)
            service = profiles.NodeModelService(db.engine, settings)
            a, b, c = await service.build_execution_model_snapshot(graph, "legacy", ("a", "b", "c"))
            self.assertEqual((a.provider_id, b.provider_id), ("deepseek", "local"))
            self.assertEqual(a.model_id, c.model_id)
            self.assertEqual(GenerationOptions.model_validate_json(c.generation_options_json).thinking, "disabled")
            messages = [Message(role="user", content="Hello")]
            ctx = InvocationContext(run_id="fixture-run", trace_id="fixture-trace")
            await service.invoke_node_model(a, messages, ctx)
            await service.invoke_node_model(b, messages, ctx)
            self.assertEqual((calls[-2]["max_tokens"], calls[-1]["max_tokens"]), (16, 35))
            self.assertEqual(chat.invocation_observations()[0]["node_key"], "b")
            self.assertEqual(chat.invocation_observations()[0]["trace_id"], "fixture-trace")
            updated = profiles.Profile(**base, node_key="a", profile_name="A", model_id=deep["id"],
                                       row_version=first["row_version"],
                                       generation_options=GenerationOptions(thinking="disabled", max_tokens=30))
            async with db.engine.begin() as conn:
                new = await profiles.save_profile(conn, settings, "fixture", updated, first["id"])
                self.assertGreater(new["config_version"], first["config_version"])
                with self.assertRaisesRegex(ModelError, "PROFILE_ROW_VERSION_MISMATCH"):
                    await profiles.save_profile(conn, settings, "fixture", updated, first["id"])
                current = await directory.get_model(conn, deep["id"])
                await directory.patch_model(conn, settings, deep["id"], "fixture", ModelPatch(
                    row_version=current["row_version"], visible=False))
            await service.invoke_node_model(a, messages)
            self.assertEqual(calls[-1]["thinking"], {"type": "enabled"})
            async with db.engine.begin() as conn:
                impact = await directory.disable_impact(conn, deep["id"])
                self.assertEqual(set(impact["affected_capabilities"]), {"chat", "vlm_caption"})
                self.assertEqual(impact["counts"]["agent_node_profiles"], 2)
                await directory.patch_model(conn, settings, deep["id"], "fixture", ModelPatch(
                    row_version=impact["row_version"], enabled=False, confirm_disable=True,
                    expected_impact_digest=impact["impact_digest"]))
                self.assertFalse((await directory.get_model(conn, visual["id"]))["enabled"])
            with self.assertRaisesRegex(ModelError, "MODEL_DISABLED"):
                await service.invoke_node_model(a, messages)
            self.assertEqual(len(calls), 5)
            async with db.engine.begin() as conn:
                current = await directory.get_model(conn, deep["id"])
                await directory.patch_model(conn, settings, deep["id"], "fixture", ModelPatch(
                    row_version=current["row_version"], enabled=True, visible=True))
                self.assertEqual((await conn.execute(text("SELECT count(*) FROM agent_node_model_profile_events WHERE profile_id=:id"),
                                                     {"id": second["id"]})).scalar_one(), 1)
            await service.invoke_node_model(a, messages)
            self.assertEqual(calls[-1]["thinking"], {"type": "enabled"})
