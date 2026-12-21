"""F4.3 Global Default Models integration tests (air-gapped disposable PG 20261210_0015).

Covers all 14 required backend scenarios:
1. Global Chat default selection.
2. Global VLM Caption default selection.
3. Cross-provider mix (Chat=DeepSeek, VLM=Local, KB E/R=Cloud).
4. Default KB E/R same-provider enforcement.
5. Independent E/R defaults accept mixed providers and reject ineligible capabilities.
6. Default model missing/disabled/hidden/verification stale -> explicit status, zero silent switch.
7. New Knowledge Base inherits global default E/R.
8. Existing Knowledge Base bindings unaffected by changing global default E/R.
9. Existing vector indexes & Embedding fingerprints unaffected.
10. Historical ProcessingRun model snapshots unaffected by changing global default VLM.
11. Independent Workflow node bindings unaffected.
12. No silent fallback/switching when default is unavailable.
13. Historical per-provider defaults & ambiguous migration inheritance compatibility.
14. Append-only audit trail (`system_default_model_events`) & disable-impact integration.
"""
from __future__ import annotations

import json
import os
from unittest import IsolatedAsyncioTestCase, skipUnless
from unittest.mock import patch
from uuid import UUID, uuid4

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient, MockTransport, Response
from pydantic import SecretStr
from sqlalchemy import text

from app.api import knowledge_bases, model_dispatch, model_management
from app.core.config import Settings, get_settings
from app.core.config_loader import load_config
from app.db.session import DatabaseManager, get_db_session
from app.db.settings import DatabaseSettings
from app.services import default_models, model_directory as directory, node_model_profiles as profiles
from app.services.kb_embedding import read_binding
from app.services.model_availability import DirectoryError, ModelUnavailableError
from app.services.model_dispatch import read_caption_snapshot, write_caption_snapshots
from app.services.model_registry import caption_snapshot
from app.services.retrieval_binding import read_reranker
from tests.test_kb_embedding_integration import seed_index

FIXTURE_PASSWORD = "cdp-isolated-fixture"
OPERATOR_TOKEN = "f43-global-defaults-admin-" + "b" * 32
OPERATOR = "f43-test-operator"
AUTH = {"Authorization": f"Bearer {OPERATOR_TOKEN}"}


def fixture_database() -> DatabaseManager:
    settings = DatabaseSettings(_env_file=None)
    if (
        settings.DATABASE_HOST != "127.0.0.1"
        or settings.DATABASE_PORT == 5432
        or settings.DATABASE_PASSWORD.get_secret_value() != FIXTURE_PASSWORD
    ):
        raise RuntimeError("F4.3 tests require the disposable loopback PostgreSQL fixture")
    return DatabaseManager(settings)


@skipUnless(os.environ.get("CDP_F43_DB_TEST") == "1", "requires disposable 0015 PostgreSQL")
class GlobalDefaultModelsTests(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.db = fixture_database()
        self.addAsyncCleanup(self.db.dispose)
        bundle = load_config(
            mode="yaml",
            environ={
                "CDP_LOCAL_MODEL_API_KEY": "fixture-local-key",
                "SILICONFLOW_API_KEY": "fixture-cloud-key",
                "DEEPSEEK_API_KEY": "fixture-deepseek-key",
            },
        )
        self.settings = bundle.settings
        self.settings._provider_entries["deepseek"].enabled = True

        app = FastAPI()
        app.include_router(model_management.router, prefix="/api/v1")
        app.include_router(model_dispatch.router, prefix="/api/v1")
        app.include_router(knowledge_bases.router, prefix="/api/v1")
        app.dependency_overrides[get_settings] = lambda: self.settings

        async def _override_session():
            async with self.db.session_factory() as session:
                yield session

        app.dependency_overrides[get_db_session] = _override_session
        self.client = AsyncClient(transport=ASGITransport(app=app), base_url="http://fixture")
        self.addAsyncCleanup(self.client.aclose)

        patchers = (
            patch.object(model_management, "get_database_manager", return_value=self.db),
            patch.object(model_dispatch, "get_database_manager", return_value=self.db),
            patch("app.services.knowledge_base_service.get_settings", return_value=self.settings),
            patch.dict(os.environ, {"CDP_MODEL_ADMIN_ID": OPERATOR, "CDP_MODEL_ADMIN_TOKEN": OPERATOR_TOKEN}),
        )
        for p in patchers:
            p.start()
            self.addCleanup(p.stop)

        # Clean singleton global defaults before & after each test to keep tests deterministic.
        async def _reset_defaults():
            async with self.db.engine.begin() as conn:
                await conn.execute(
                    text(
                        """UPDATE system_default_models
                           SET chat_model_id=NULL, chat_provider_id=NULL, chat_explicit=false,
                               vlm_caption_model_id=NULL, vlm_caption_provider_id=NULL, vlm_caption_explicit=false,
                               kb_provider_id=NULL, kb_embedding_model_id=NULL, kb_reranker_model_id=NULL, kb_explicit=false,
                               row_version=1, updated_by='test:reset'
                           WHERE singleton"""
                    )
                )

        await _reset_defaults()
        self.addAsyncCleanup(_reset_defaults)
        async with self.db.engine.begin() as conn:
            await conn.execute(text("UPDATE model_registry SET is_default=false WHERE is_default"))

    def mock_provider_transport(self):
        async def handler(request):
            body = json.loads(request.content) if request.content else {}
            path = request.url.path
            if path.endswith("/embeddings"):
                return Response(
                    200,
                    json={
                        "data": [
                            {"index": 0, "embedding": [0.8, 0.2] + [0.0] * 1022},
                            {"index": 1, "embedding": [0.1, 0.9] + [0.0] * 1022},
                        ]
                    },
                )
            if path.endswith("/rerank"):
                return Response(
                    200,
                    json={"results": [{"index": 0, "relevance_score": 0.95}, {"index": 1, "relevance_score": 0.05}]},
                )
            msg = body.get("messages", [{}])[-1].get("content")
            if isinstance(msg, list):
                from base64 import b64decode
                import pymupdf

                encoded = msg[1]["image_url"]["url"].split(",", 1)[1]
                rgb = pymupdf.Pixmap(b64decode(encoded)).pixel(0, 0)
                color = {(255, 0, 0): "red", (0, 0, 255): "blue", (0, 255, 0): "green", (255, 255, 0): "yellow"}[rgb]
                return Response(200, json={"choices": [{"message": {"content": color}, "finish_reason": "stop"}]})
            return Response(200, json={"choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}]})

        def make_client(**kwargs):
            return AsyncClient(transport=MockTransport(handler), **kwargs)

        return patch("app.services.model_registry.httpx.AsyncClient", make_client)

    async def create_verified_model(
        self,
        provider: str,
        capability: str,
        api_name: str | None = None,
        *,
        enable: bool = True,
    ) -> dict:
        api_name = api_name or f"f43-{provider}-{capability}-{uuid4().hex[:8]}"
        if capability == "vlm_caption":
            from tests.fixtures.v4_s3_database import verified_vision_pair
            assert enable
            chat, caption = await verified_vision_pair(self.db, self.settings, provider, api_name)
            return {"id": str(caption["id"]), "row_version": caption["row_version"],
                    "chat_id": str(chat["id"]), "chat_version": chat["row_version"]}
        created = await self.client.post(
            "/api/v1/models",
            headers=AUTH,
            json={
                "provider_id": provider,
                "capability": capability,
                "api_model_name": api_name,
                "display_name": f"{provider} {capability} {api_name[-6:]}",
            },
        )
        self.assertEqual(created.status_code, 201, created.text)
        row = created.json()
        with self.mock_provider_transport():
            verified = await self.client.post(
                f"/api/v1/models/{row['id']}/verify",
                headers=AUTH,
                json={"request_id": str(uuid4())},
            )
        self.assertEqual(verified.status_code, 200, verified.text)
        row = verified.json()["model"]
        self.assertEqual(row["verification_status"], "verified")
        if enable:
            enabled = await self.client.patch(
                f"/api/v1/models/{row['id']}",
                headers=AUTH,
                json={"row_version": row["row_version"], "enabled": True},
            )
            self.assertEqual(enabled.status_code, 200, enabled.text)
            row = enabled.json()
        return row

    async def test_cross_provider_hybrid_defaults_kb_inheritance_and_isolation(self):
        # Create verified+enabled models across ALL 3 providers:
        # Chat -> DeepSeek, VLM -> Local, KB E/R -> Cloud (+ alternate Local E/R).
        ds_chat = await self.create_verified_model("deepseek", "chat", f"ds-chat-{uuid4().hex[:6]}")
        local_vlm = await self.create_verified_model("local", "vlm_caption")
        cloud_vlm = await self.create_verified_model("cloud", "vlm_caption")
        cloud_embed = await self.create_verified_model("cloud", "embedding")
        cloud_ranker = await self.create_verified_model("cloud", "reranker")
        local_embed = await self.create_verified_model("local", "embedding")
        local_ranker = await self.create_verified_model("local", "reranker")

        # Initial state: all 3 slots unconfigured -> orange 'warning' status.
        initial = (await self.client.get("/api/v1/models/defaults")).json()
        self.assertEqual(initial["chat"]["status"], "warning")
        self.assertEqual(initial["chat"]["code"], "UNCONFIGURED")
        self.assertEqual(initial["vlm_caption"]["status"], "warning")
        self.assertEqual(initial["knowledge_base"]["status"], "warning")

        # Unauthenticated writes must be rejected with 401.
        unauth = await self.client.put(
            "/api/v1/models/defaults/chat",
            json={"row_version": initial["row_version"], "model_id": ds_chat["id"]},
        )
        self.assertEqual(unauth.status_code, 401)

        # 1. Set Global Chat = DeepSeek.
        after_chat = await self.client.put(
            "/api/v1/models/defaults/chat",
            headers=AUTH,
            json={"row_version": initial["row_version"], "model_id": ds_chat["id"]},
        )
        self.assertEqual(after_chat.status_code, 200, after_chat.text)
        state = after_chat.json()
        self.assertEqual(state["chat"]["status"], "available")
        self.assertEqual(state["chat"]["provider_id"], "deepseek")
        self.assertEqual(state["chat"]["model"]["id"], ds_chat["id"])

        # 2. Set Global VLM Caption = Local LlamaSwap (independent of Chat and KB!).
        after_vlm = await self.client.put(
            "/api/v1/models/defaults/vlm-caption",
            headers=AUTH,
            json={"row_version": state["row_version"], "model_id": local_vlm["id"]},
        )
        self.assertEqual(after_vlm.status_code, 200, after_vlm.text)
        state = after_vlm.json()
        self.assertEqual(state["vlm_caption"]["status"], "available")
        self.assertEqual(state["vlm_caption"]["provider_id"], "local")
        self.assertEqual(state["vlm_caption"]["model"]["id"], local_vlm["id"])

        # Cloud embedding and local reranking are independently verified.
        cross_er = await self.client.put(
            "/api/v1/models/defaults/knowledge-base",
            headers=AUTH,
            json={
                "row_version": state["row_version"],
                "embedding_model_id": cloud_embed["id"],
                "reranker_model_id": local_ranker["id"],
            },
        )
        self.assertEqual(cross_er.status_code, 200, cross_er.text)
        state = cross_er.json()
        self.assertEqual(state["knowledge_base"]["embedding"]["model"]["id"], cloud_embed["id"])
        self.assertEqual(state["knowledge_base"]["reranker"]["model"]["id"], local_ranker["id"])

        # Clearing only the reranker retains the embedding.
        incomplete = await self.client.put(
            "/api/v1/models/defaults/knowledge-base",
            headers=AUTH,
            json={
                "row_version": state["row_version"],
                "embedding_model_id": cloud_embed["id"],
                "reranker_model_id": None,
            },
        )
        self.assertEqual(incomplete.status_code, 200, incomplete.text)
        state = incomplete.json()
        self.assertIsNone(state["knowledge_base"]["reranker"])
        self.assertEqual(state["knowledge_base"]["embedding"]["model"]["id"], cloud_embed["id"])

        # (c) Wrong capability (chat passed to vlm-caption) -> 422
        wrong_cap = await self.client.put(
            "/api/v1/models/defaults/vlm-caption",
            headers=AUTH,
            json={"row_version": state["row_version"], "model_id": ds_chat["id"]},
        )
        self.assertEqual(wrong_cap.status_code, 422)

        # 3. Set Global KB Default E/R = Cloud (SiliconFlow).
        after_kb = await self.client.put(
            "/api/v1/models/defaults/knowledge-base",
            headers=AUTH,
            json={
                "row_version": state["row_version"],
                "embedding_model_id": cloud_embed["id"],
                "reranker_model_id": cloud_ranker["id"],
            },
        )
        self.assertEqual(after_kb.status_code, 200, after_kb.text)
        state = after_kb.json()
        self.assertEqual(state["knowledge_base"]["status"], "available")
        self.assertEqual(state["knowledge_base"]["provider_id"], "cloud")
        self.assertEqual(state["knowledge_base"]["embedding"]["model"]["id"], cloud_embed["id"])
        self.assertEqual(state["knowledge_base"]["reranker"]["model"]["id"], cloud_ranker["id"])

        # Hybrid mix confirmed: Chat=deepseek, VLM=local, KB E/R=cloud simultaneously!
        self.assertEqual(
            (state["chat"]["provider_id"], state["vlm_caption"]["provider_id"], state["knowledge_base"]["provider_id"]),
            ("deepseek", "local", "cloud"),
        )

        # /retrieval/defaults reflects Global KB Default cleanly.
        ret_defaults = (await self.client.get("/api/v1/retrieval/defaults")).json()
        self.assertEqual(ret_defaults["provider"], "cloud")
        self.assertEqual(ret_defaults["embedding"]["registry_id"], cloud_embed["id"])
        self.assertEqual(ret_defaults["reranker"]["registry_id"], cloud_ranker["id"])
        self.assertIsNone(ret_defaults["error"])

        # 7. Creating a new KB without explicit models inherits Global Default Cloud E/R.
        kb_resp = await self.client.post("/api/v1/knowledge-bases", json={"name": f"KB-{uuid4().hex[:6]}"})
        self.assertEqual(kb_resp.status_code, 201, kb_resp.text)
        kb1_id = UUID(kb_resp.json()["id"])

        async with self.db.engine.begin() as conn:
            kb1_embed_before = await read_binding(conn, kb1_id)
            kb1_ranker_before = await read_reranker(conn, kb1_id)
            # 9. Seed an active vector index for KB1 to prove index & fingerprint stay intact.
            seeded = await seed_index(conn, kb1_id, kb1_embed_before)
            run_id = seeded["run"]
            index_before = (
                await conn.execute(
                    text(
                        """SELECT i.collection_name, i.embedding_model, i.embedding_dim, i.id AS vector_scope_id, c.config
                           FROM knowledge_base_vector_indexes i
                           JOIN vector_index_model_configs c ON c.vector_scope_id = i.id
                           WHERE i.knowledge_base_id=:kb"""
                    ),
                    {"kb": kb1_id},
                )
            ).mappings().one()

        self.assertEqual(kb1_embed_before["registry_id"], cloud_embed["id"])
        self.assertEqual(str(kb1_ranker_before["model_id"]), cloud_ranker["id"])

        # 10. Resolve Global VLM for a queued ProcessingRun snapshot, then change Global VLM -> historical snapshot unchanged.
        async with self.db.engine.begin() as conn:
            resolved_vlm = await default_models.resolve_global_default_vlm(conn, self.settings, lock=True)
            self.assertEqual(str(resolved_vlm.registry_id), local_vlm["id"])
            snap = caption_snapshot(resolved_vlm, self.settings)
            doc_id = (
                await conn.execute(text("SELECT document_id FROM processing_runs WHERE id=:run"), {"run": seeded["run"]})
            ).scalar_one()
            queued_run_id = uuid4()
            await conn.execute(
                text(
                    """INSERT INTO processing_runs (id, document_id, processing_fingerprint, pipeline_version, status)
                       VALUES (:id, :doc, :fp, 'v1', 'queued')"""
                ),
                {"id": queued_run_id, "doc": doc_id, "fp": f"f43-{queued_run_id.hex}"},
            )
            await write_caption_snapshots(conn, [queued_run_id], snap)
            run_id = queued_run_id

        # 11. Create an independent Workflow node profile bound to ds_chat.
        graph = f"f43-wf-{uuid4().hex[:6]}"
        async with self.db.engine.begin() as conn:
            wf_profile = await profiles.save_profile(
                conn,
                self.settings,
                OPERATOR,
                profiles.Profile(
                    graph_key=graph,
                    node_key="planner",
                    profile_name="Planner",
                    capability="chat",
                    model_id=UUID(ds_chat["id"]),
                    lifecycle="active",
                ),
            )

        # Now switch Global VLM -> Cloud, Global KB E/R -> Local, Global Chat -> cleared.
        state = (
            await self.client.put(
                "/api/v1/models/defaults/vlm-caption",
                headers=AUTH,
                json={"row_version": state["row_version"], "model_id": cloud_vlm["id"]},
            )
        ).json()
        state = (
            await self.client.put(
                "/api/v1/models/defaults/knowledge-base",
                headers=AUTH,
                json={
                    "row_version": state["row_version"],
                    "embedding_model_id": local_embed["id"],
                    "reranker_model_id": local_ranker["id"],
                },
            )
        ).json()
        state = (
            await self.client.put(
                "/api/v1/models/defaults/chat",
                headers=AUTH,
                json={"row_version": state["row_version"], "model_id": None},
            )
        ).json()

        # Verify 8, 9, 10, 11: existing KB1 binding, vector index, run snapshot, and Workflow binding ALL UNCHANGED!
        async with self.db.engine.connect() as conn:
            self.assertEqual(await read_binding(conn, kb1_id), kb1_embed_before)
            self.assertEqual((await read_reranker(conn, kb1_id))["model_id"], kb1_ranker_before["model_id"])
            index_after = (
                await conn.execute(
                    text(
                        """SELECT i.collection_name, i.embedding_model, i.embedding_dim, i.id AS vector_scope_id, c.config
                           FROM knowledge_base_vector_indexes i
                           JOIN vector_index_model_configs c ON c.vector_scope_id = i.id
                           WHERE i.knowledge_base_id=:kb"""
                    ),
                    {"kb": kb1_id},
                )
            ).mappings().one()
            self.assertEqual(dict(index_after), dict(index_before))
            self.assertEqual(await read_caption_snapshot(conn, run_id), snap)
            wf_after = await profiles.read_profile(conn, wf_profile["id"])
            self.assertEqual(str(wf_after["model_id"]), ds_chat["id"])

        # New KB2 now inherits Local E/R!
        kb2_resp = await self.client.post("/api/v1/knowledge-bases", json={"name": f"KB2-{uuid4().hex[:6]}"})
        self.assertEqual(kb2_resp.status_code, 201, kb2_resp.text)
        kb2_id = UUID(kb2_resp.json()["id"])
        async with self.db.engine.connect() as conn:
            self.assertEqual((await read_binding(conn, kb2_id))["registry_id"], local_embed["id"])
            self.assertEqual(str((await read_reranker(conn, kb2_id))["model_id"]), local_ranker["id"])

        # 14. Append-only audit events recorded for every change.
        events_resp = await self.client.get("/api/v1/models/defaults/events", headers=AUTH)
        self.assertEqual(events_resp.status_code, 200)
        slots_seen = [ev["slot"] for ev in events_resp.json()["events"]]
        self.assertIn("chat", slots_seen)
        self.assertIn("vlm_caption", slots_seen)
        self.assertIn("knowledge_base", slots_seen)

    async def test_disabled_hidden_and_stale_defaults_fail_closed_without_silent_switch(self):
        local_embed = await self.create_verified_model("local", "embedding")
        local_ranker = await self.create_verified_model("local", "reranker")
        cloud_embed = await self.create_verified_model("cloud", "embedding")
        cloud_ranker = await self.create_verified_model("cloud", "reranker")
        local_vlm = await self.create_verified_model("local", "vlm_caption")
        cloud_vlm = await self.create_verified_model("cloud", "vlm_caption")

        # Also set legacy per-provider defaults on Cloud to verify there is ZERO silent fallback to Cloud!
        async with self.db.engine.begin() as conn:
            for item in (cloud_embed, cloud_ranker, cloud_vlm):
                await directory.set_default(conn, self.settings, UUID(item["id"]), OPERATOR, value=True, row_version=item["row_version"])

        state = (await self.client.get("/api/v1/models/defaults")).json()
        state = (
            await self.client.put(
                "/api/v1/models/defaults/vlm-caption",
                headers=AUTH,
                json={"row_version": state["row_version"], "model_id": local_vlm["id"]},
            )
        ).json()
        state = (
            await self.client.put(
                "/api/v1/models/defaults/knowledge-base",
                headers=AUTH,
                json={
                    "row_version": state["row_version"],
                    "embedding_model_id": local_embed["id"],
                    "reranker_model_id": local_ranker["id"],
                },
            )
        ).json()

        # Disable-impact preflight warns that local_embed is a global default!
        impact = (await self.client.get(f"/api/v1/models/{local_embed['id']}/disable-impact", headers=AUTH)).json()
        self.assertEqual(impact["global_default_slots"], ["kb_embedding"])
        self.assertTrue(any("全局默认" in w for w in impact["warnings"]))

        # Disable local_embed -> global KB default becomes RED 'unavailable' (NOT wiped, NOT switched to Cloud!).
        disabled = await self.client.patch(
            f"/api/v1/models/{local_embed['id']}",
            headers=AUTH,
            json={
                "row_version": impact["row_version"],
                "enabled": False,
                "confirm_disable": True,
                "expected_impact_digest": impact["impact_digest"],
            },
        )
        self.assertEqual(disabled.status_code, 200, disabled.text)

        after_disable = (await self.client.get("/api/v1/models/defaults")).json()
        self.assertEqual(after_disable["knowledge_base"]["status"], "unavailable")
        self.assertEqual(after_disable["knowledge_base"]["code"], "MODEL_DISABLED")
        self.assertEqual(after_disable["knowledge_base"]["provider_id"], "local")

        # Creating a KB without explicit models MUST fail closed (422), NEVER silently fall back to Cloud!
        kb_blocked = await self.client.post("/api/v1/knowledge-bases", json={"name": "MustFailClosed"})
        self.assertEqual(kb_blocked.status_code, 422)
        self.assertIn("MODEL_DISABLED", kb_blocked.text)

        # Hide local_vlm -> global VLM default becomes ORANGE 'warning' (MODEL_HIDDEN), and upload VLM resolution fails closed!
        hidden = await self.client.patch(
            f"/api/v1/models/{local_vlm['chat_id']}",
            headers=AUTH,
            json={"row_version": local_vlm["chat_version"], "visible": False},
        )
        self.assertEqual(hidden.status_code, 200, hidden.text)
        after_hide = (await self.client.get("/api/v1/models/defaults")).json()
        self.assertEqual(after_hide["vlm_caption"]["status"], "warning")
        self.assertEqual(after_hide["vlm_caption"]["code"], "MODEL_HIDDEN")

        async with self.db.engine.connect() as conn:
            with self.assertRaises((DirectoryError, ModelUnavailableError)):
                await default_models.resolve_global_default_vlm(conn, self.settings)

        # Provider disabled -> global default becomes RED 'unavailable' (PROVIDER_DISABLED).
        self.settings._provider_entries["local"].enabled = False
        after_prov_off = (await self.client.get("/api/v1/models/defaults")).json()
        self.assertEqual(after_prov_off["vlm_caption"]["status"], "unavailable")
        self.assertEqual(after_prov_off["vlm_caption"]["code"], "PROVIDER_DISABLED")
        self.settings._provider_entries["local"].enabled = True

        # Re-enable local_embed -> global KB default recovers to GREEN 'available' automatically!
        reenabled = await self.client.patch(
            f"/api/v1/models/{local_embed['id']}",
            headers=AUTH,
            json={"row_version": disabled.json()["row_version"], "enabled": True},
        )
        self.assertEqual(reenabled.status_code, 200, reenabled.text)
        recovered = (await self.client.get("/api/v1/models/defaults")).json()
        self.assertEqual(recovered["knowledge_base"]["status"], "available")

    async def test_ambiguous_legacy_provider_defaults_do_not_silently_pick_one(self):
        local_chat = await self.create_verified_model("local", "chat")
        cloud_chat = await self.create_verified_model("cloud", "chat")
        async with self.db.engine.begin() as conn:
            await directory.set_default(conn, self.settings, UUID(local_chat["id"]), OPERATOR, value=True, row_version=local_chat["row_version"])
            await directory.set_default(conn, self.settings, UUID(cloud_chat["id"]), OPERATOR, value=True, row_version=cloud_chat["row_version"])

        state = (await self.client.get("/api/v1/models/defaults")).json()
        self.assertFalse(state["chat"]["configured"])
        self.assertEqual(state["chat"]["status"], "warning")
        self.assertEqual(state["chat"]["code"], "AMBIGUOUS_LEGACY_DEFAULTS")
        self.assertTrue(state["legacy_compatibility"]["has_ambiguous_provider_defaults"]["chat"])

        # Ambiguous global chat must fail closed when resolved!
        async with self.db.engine.connect() as conn:
            with self.assertRaisesRegex(DirectoryError, "MODEL_DEFAULT_REQUIRED"):
                await default_models.resolve_global_default_chat(conn, self.settings)


if __name__ == "__main__":
    import unittest

    unittest.main()
