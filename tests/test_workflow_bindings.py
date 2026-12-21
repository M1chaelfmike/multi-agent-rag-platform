import asyncio
import json
import os
import unittest
from unittest.mock import patch
from uuid import uuid4

from sqlalchemy import text

from app.db.session import DatabaseManager
from app.db.settings import get_database_settings
from app.core.config_loader import load_config
from app.schemas.chat import GenerationOptions, InvocationContext, Message
from app.schemas.model_dispatch import ModelDraft, ModelPatch
from app.services import chat_gateway as chat, model_directory as directory, node_model_profiles as profiles
from app.services import workflow_manifests as workflows
from app.services.model_registry import ModelError
from tests.fixtures.workflows import descriptors
from tests.test_v4_1_agent_platform import BASE, result, transport


class ManifestTests(unittest.TestCase):
    def test_registration_and_non_model_nodes(self):
        with patch.dict(workflows._manifests, clear=True):
            self.assertEqual(workflows.list_workflows(), [])
            a, b = descriptors()
            workflows.register_workflow(a)
            workflows.register_workflow(b)
            self.assertEqual(workflows.get_workflow(a.graph_key, "v1"), a)
            self.assertEqual(a.nodes[1].model_slots, ())
            self.assertEqual(a.slot("query-rewrite", "review").capability, "chat")
            with self.assertRaisesRegex(ModelError, "WORKFLOW_MODEL_SLOT_NOT_DECLARED"):
                a.slot("tool", "primary")
            with self.assertRaises(ValueError):
                workflows.register_workflow(a)

            required = workflows.WorkflowManifest(graph_key="required", graph_version="v1", title="Fixture",
                kind="test", nodes=(workflows.WorkflowNode(node_key="model", model_slots=(
                    workflows.ModelSlot(capability="chat", required_features=("streaming",)),)),))
            workflows.register_workflow(required)
            draft = profiles.Profile(graph_key="required", graph_version="v1", node_key="model",
                                     profile_name="Fixture", capability="chat", required_features=("reasoning",))
            self.assertEqual(profiles._manifest_requirements(draft.model_dump())["required_features"],
                             ["reasoning", "streaming"])


@unittest.skipUnless(os.environ.get("CDP_V41_DB_TEST") == "1", "requires isolated PostgreSQL")
class WorkflowBindingTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        cfg = get_database_settings()
        self.assertEqual((cfg.DATABASE_HOST, cfg.DATABASE_PORT, cfg.DATABASE_PASSWORD.get_secret_value()),
                         ("127.0.0.1", 15432, "cdp-isolated-fixture"))
        self.db = DatabaseManager(cfg)
        self.addAsyncCleanup(self.db.dispose)
        self.settings = load_config(mode="yaml", config_dir=BASE, environ={"DEEPSEEK_API_KEY": "fixture-key"}).settings
        self.settings._provider_entries["deepseek"].enabled = True

    @unittest.skipUnless(os.environ.get("CDP_WORKFLOW_MIGRATION_FIXTURE") == "1", "requires a row written on 0013")
    async def test_migration_preserves_original_binding(self):
        async with self.db.engine.connect() as conn:
            row = (await conn.execute(text("SELECT * FROM agent_node_model_profiles WHERE graph_key='old-graph'"))).mappings().one()
            self.assertEqual(str(row["id"]), "11111111-1111-1111-1111-111111111111")
            self.assertEqual((row["node_key"], row["profile_name"], row["row_version"], row["config_version"]),
                             ("old-node", "Old binding", 1, 1))
            self.assertEqual((row["graph_version"], row["profile_key"], row["binding_key"]), ("legacy", "default", "primary"))

    async def test_scopes_versions_model_roles_and_live_availability(self):
        with patch.dict(workflows._manifests, clear=True):
            await self._check_scopes()

    async def _check_scopes(self):
        db, settings = self.db, self.settings
        calls = []

        def handler(request):
            calls.append(json.loads(request.content))
            return result({"content": "OK"})

        workflow_a, workflow_b = descriptors()
        for manifest in (workflow_a, workflow_b, workflow_a.model_copy(update={"graph_version": "v2"})):
            workflows.register_workflow(manifest)
        async with db.engine.begin() as conn:
            cloud = await directory.find_model(conn, "deepseek", "chat", "deepseek-v4-pro")
            local = await directory.create_model(conn, settings, "fixture", ModelDraft(
                provider_id="local", capability="chat", api_model_name="workflow-" + uuid4().hex, display_name="Local fixture"))
        async with transport(handler):
            for model in (local, cloud):
                verification = await directory.verify(db, settings, model["id"], "fixture", uuid4())
                self.assertEqual(verification["attempt"]["status"], "verified")
                async with db.engine.begin() as conn:
                    await directory.patch_model(conn, settings, model["id"], "fixture", ModelPatch(
                        row_version=verification["model"]["row_version"], enabled=True))
            base = dict(graph_version="v1", node_key="query-rewrite", capability="chat", lifecycle="active", profile_name="Fixture")
            a = profiles.Profile(**base, graph_key=workflow_a.graph_key, model_id=local["id"],
                                 generation_options=GenerationOptions(max_tokens=11, thinking="disabled"))
            b = profiles.Profile(**base, graph_key=workflow_b.graph_key, model_id=cloud["id"],
                                 generation_options=GenerationOptions(max_tokens=22, thinking="enabled"))
            review = b.model_copy(update={"graph_key": a.graph_key, "binding_key": "review"})
            async with db.engine.begin() as conn:
                created = await profiles.save_profile(conn, settings, "fixture", a)
                for draft in (b, review, a.model_copy(update={"profile_key": "alternate"})):
                    await profiles.save_profile(conn, settings, "fixture", draft)
                with self.assertRaisesRegex(ModelError, "WORKFLOW_MODEL_SLOT_NOT_DECLARED"):
                    await profiles.save_profile(conn, settings, "fixture", a.model_copy(update={"node_key": "tool"}))
            service = profiles.NodeModelService(db.engine, settings)
            a_old, b_old = await asyncio.gather(service.build_workflow_snapshot(a.graph_key, "v1"),
                                                service.build_workflow_snapshot(b.graph_key, "v1"))
            self.assertEqual(a_old.binding(a.node_key).model_id, local["id"])
            self.assertEqual(b_old.binding(a.node_key).model_id, cloud["id"])
            self.assertEqual(a_old.binding(a.node_key, "review").model_id, cloud["id"])
            for kwargs in ({"profile_key": "missing"}, {"binding_key": "missing"}):
                with self.assertRaisesRegex(ModelError, "PROFILE_NOT_FOUND"):
                    await service.resolve_node_model(a.graph_key, a.node_key, "v1", **kwargs)
            with self.assertRaisesRegex(ModelError, "PROFILE_NOT_FOUND"):
                await service.resolve_node_model(a.graph_key, a.node_key, "v2")
            async with db.engine.begin() as conn:
                updated = await profiles.save_profile(conn, settings, "fixture", a.model_copy(update={
                    "row_version": created["row_version"], "generation_options": GenerationOptions(max_tokens=41),
                }), created["id"])
            self.assertEqual(updated["config_version"], 2)
            a_new = await service.build_workflow_snapshot(a.graph_key, "v1")
            self.assertNotEqual(a_old.configuration_version, a_new.configuration_version)
            self.assertEqual(b_old, await service.build_workflow_snapshot(b.graph_key, "v1"))
            alternate = await service.resolve_node_model(a.graph_key, a.node_key, "v1", profile_key="alternate")
            self.assertEqual(alternate.profile_version, 1)
            messages = [Message(role="user", content="Hello")]
            first = b_old.binding(a.node_key)
            for execution in ("node-exec-1", "node-exec-2"):
                await service.invoke_node_model(first, messages, InvocationContext(
                    trace_id="trace", run_id="run", graph_execution_id="sub", parent_graph_execution_id="root",
                    node_execution_id=execution, node_path=("subgraph", a.node_key), attempt=2))
            observed = chat.invocation_observations()[:2]
            self.assertEqual({event["node_execution_id"] for event in observed}, {"node-exec-1", "node-exec-2"})
            self.assertEqual(len({event["invocation_id"] for event in observed}), 2)
            self.assertEqual((observed[0]["graph_key"], observed[0]["graph_version"], observed[0]["profile_key"],
                              observed[0]["profile_version"], observed[0]["binding_key"]),
                             (b.graph_key, "v1", "default", 1, "primary"))
            self.assertEqual((observed[0]["parent_graph_execution_id"], observed[0]["node_path"]),
                             ("root", ("subgraph", a.node_key)))
            async with db.engine.begin() as conn:
                impact = await directory.disable_impact(conn, cloud["id"])
                self.assertEqual(impact["counts"]["agent_node_profiles"], 2)
                await directory.patch_model(conn, settings, cloud["id"], "fixture", ModelPatch(
                    enabled=False, row_version=impact["row_version"], confirm_disable=True,
                    expected_impact_digest=impact["impact_digest"]))
            previous_requests = len(calls)
            for snapshot in (first, a_old.binding(a.node_key, "review")):
                with self.assertRaisesRegex(ModelError, "MODEL_DISABLED"):
                    await service.invoke_node_model(snapshot, messages)
            self.assertEqual(len(calls), previous_requests)
            async with db.engine.begin() as conn:
                row = await directory.get_model(conn, cloud["id"])
                await directory.patch_model(conn, settings, cloud["id"], "fixture", ModelPatch(
                    row_version=row["row_version"], enabled=True))
            self.assertEqual(b_old, await service.build_workflow_snapshot(b.graph_key, "v1"))
            await service.invoke_node_model(a_old.binding(a.node_key), messages)
            self.assertEqual(calls[-1]["max_tokens"], 11)
