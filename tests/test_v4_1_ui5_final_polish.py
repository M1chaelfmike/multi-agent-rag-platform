"""V4.1 UI-5 tests: persistent connection probes, per-target invalidation, Diagnostics, and Chunking contract."""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import AsyncMock, patch

from tests.release_identity_fixture import human_client, sign_in

from app.core.config_loader import load_config
from app.main import app
from app.services import (
    chunk_processor,
    connection_diagnostics as cd,
    connection_probe_store as probe_store,
    system_settings,
)

BASE_CONFIG = Path(__file__).resolve().parents[1] / "config"
TEST_ADMIN_TOKEN = "ui5-test-admin-token-0123456789abcdef0123456789"


def _make_scratch(temp_dir: str, *, secrets: dict[str, str] | None = None, overlay_extra: str = ""):
    cfg_dir = Path(temp_dir) / "config"
    copytree(BASE_CONFIG, cfg_dir)
    if overlay_extra:
        p = cfg_dir / "environments" / "docker.yaml"
        p.write_text(p.read_text(encoding="utf-8") + "\n" + overlay_extra, encoding="utf-8")
    sec_dir = Path(temp_dir) / "secrets"
    sec_dir.mkdir(parents=True, exist_ok=True)
    for k, v in (secrets or {}).items():
        (sec_dir / k).write_text(v + "\n", encoding="utf-8")
    data_dir = Path(temp_dir) / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    bundle = load_config(
        mode="yaml",
        config_dir=cfg_dir,
        profile="docker",
        secrets_dir=sec_dir,
        environ={"CDP_SECRETS_DIR": str(sec_dir), "DATA_DIR": str(data_dir)},
    )
    bundle.settings.DATA_DIR = data_dir
    return cfg_dir, sec_dir, data_dir, bundle


class PersistentConnectionProbeTests(unittest.IsolatedAsyncioTestCase):
    async def test_probe_persistence_survives_restart_and_corrupt_file_recovers(self):
        with TemporaryDirectory() as temp:
            _, sec_dir, data_dir, bundle = _make_scratch(
                temp,
                secrets={"DATABASE_PASSWORD": "ui5-real-db-secret-never-store"},
            )
            with patch.dict(os.environ, {"CDP_SECRETS_DIR": str(sec_dir)}, clear=True):
                with patch.object(
                    cd, "postgres_identity", AsyncMock(return_value={"name": "document_rag", "role": "cdp_app", "revision": "20261210_0014"}),
                ), patch.object(
                    cd, "_safe_get", AsyncMock(return_value={"http_status": 200}),
                ):
                    db_res = await cd.test_connection(bundle, lambda: object(), "database")
                    mineru_res = await cd.test_connection(bundle, lambda: object(), "mineru")

                self.assertEqual(db_res["probe_state"], "last_ok")
                self.assertTrue(db_res["valid_for_current"])
                self.assertEqual(mineru_res["probe_state"], "last_ok")

                state_file = data_dir / "state" / "connection_probes.json"
                self.assertTrue(state_file.is_file())
                raw = state_file.read_text(encoding="utf-8")
                self.assertNotIn("ui5-real-db-secret-never-store", raw)

                # Simulate fresh API process restart (empty process memory!)
                probe_store.clear_memory_cache()
                cd._RESULTS.clear()

                reloaded_probes = cd.latest_probes(bundle)
                self.assertEqual(reloaded_probes["database"]["probe_state"], "last_ok")
                self.assertTrue(reloaded_probes["database"]["valid_for_current"])
                self.assertEqual(reloaded_probes["database"]["details"]["revision"], "20261210_0014")
                self.assertEqual(reloaded_probes["mineru"]["probe_state"], "last_ok")

                # Corrupt state file -> recovers cleanly without raising
                state_file.write_text("{corrupt json", encoding="utf-8")
                probe_store.clear_memory_cache()
                self.assertEqual(cd.latest_probes(bundle), {})

    async def test_per_target_invalidation_and_unrelated_services_remain_valid(self):
        with TemporaryDirectory() as temp:
            cfg_dir, sec_dir, data_dir, bundle = _make_scratch(
                temp,
                secrets={
                    "DATABASE_PASSWORD": "db-pw-v1",
                    "MINIO_ACCESS_KEY": "minio-ak-v1",
                    "MINIO_SECRET_KEY": "minio-sk-v1",
                },
            )
            with patch.dict(os.environ, {"CDP_SECRETS_DIR": str(sec_dir)}, clear=True):
                # Save baseline probes for database, minio, mineru, provider.local
                probe_store.save_probe_result(bundle, "database", {"status": "ok", "service_type": "postgresql", "latency_ms": 3.1})
                probe_store.save_probe_result(bundle, "minio", {"status": "ok", "service_type": "minio", "latency_ms": 4.2})
                probe_store.save_probe_result(bundle, "mineru", {"status": "ok", "service_type": "mineru", "latency_ms": 5.3})
                probe_store.save_probe_result(bundle, "provider.local", {"status": "ok", "service_type": "provider", "latency_ms": 6.4})

                # 1. Rotate DATABASE_PASSWORD file -> ONLY database becomes retest_required!
                time.sleep(0.02)
                (sec_dir / "DATABASE_PASSWORD").write_text("db-pw-v2-rotated\n", encoding="utf-8")
                bundle_after_pw = load_config(
                    mode="yaml", config_dir=cfg_dir, profile="docker", secrets_dir=sec_dir,
                    environ={"CDP_SECRETS_DIR": str(sec_dir), "DATA_DIR": str(data_dir)},
                )
                bundle_after_pw.settings.DATA_DIR = data_dir
                evaluated = probe_store.load_evaluated_probes(bundle_after_pw)
                self.assertEqual(evaluated["database"]["probe_state"], "retest_required")
                self.assertFalse(evaluated["database"]["valid_for_current"])
                self.assertEqual(evaluated["database"]["stale_reason"], "config_changed")
                # Unrelated services MUST remain valid!
                self.assertEqual(evaluated["minio"]["probe_state"], "last_ok")
                self.assertEqual(evaluated["mineru"]["probe_state"], "last_ok")
                self.assertEqual(evaluated["provider.local"]["probe_state"], "last_ok")

                # 2. Bump secret generation for minio access key -> ONLY minio invalidates (mineru & provider.local stay ok!)
                probe_store.bump_secret_generations(data_dir, ["infrastructure.minio.access_key"])
                evaluated2 = probe_store.load_evaluated_probes(bundle_after_pw)
                self.assertEqual(evaluated2["minio"]["probe_state"], "retest_required")
                self.assertEqual(evaluated2["mineru"]["probe_state"], "last_ok")
                self.assertEqual(evaluated2["provider.local"]["probe_state"], "last_ok")

                # 3. Change provider.local base_url -> ONLY provider.local invalidates, mineru stays ok!
                bundle_after_local = load_config(
                    mode="yaml", config_dir=cfg_dir, profile="docker", secrets_dir=sec_dir,
                    yaml_patches={"providers": {"providers": {"local": {"base_url": "http://llama-swap-2:8080/v1"}}}},
                    environ={"CDP_SECRETS_DIR": str(sec_dir), "DATA_DIR": str(data_dir)},
                )
                bundle_after_local.settings.DATA_DIR = data_dir
                evaluated3 = probe_store.load_evaluated_probes(bundle_after_local)
                self.assertEqual(evaluated3["provider.local"]["probe_state"], "retest_required")
                self.assertEqual(evaluated3["mineru"]["probe_state"], "last_ok")

    async def test_draft_probe_never_overwrites_persisted_probe_and_never_persists_secrets(self):
        with TemporaryDirectory() as temp:
            _, sec_dir, data_dir, bundle = _make_scratch(
                temp,
                secrets={"DATABASE_PASSWORD": "db-pw-live-v1"},
            )
            with patch.dict(os.environ, {"CDP_SECRETS_DIR": str(sec_dir)}, clear=True):
                probe_store.save_probe_result(bundle, "database", {"status": "ok", "service_type": "postgresql", "latency_ms": 2.0})
                rev = system_settings.settings_revision(bundle)
                req = cd.DraftProbeRequest(
                    revision=rev,
                    changes={"infrastructure.database.host": "unauth-db.internal"},
                    credential_mode="replacement",
                    credentials={"infrastructure.database.password": {"action": "replace", "value": "UI5-CANDIDATE-SECRET-XYZ"}},
                )
                draft_res = await cd.test_draft_connection(bundle, "database", req)
                self.assertEqual(draft_res["status"], "failed")
                self.assertEqual(draft_res["mode"], "draft")

                # Persisted record MUST still be last_ok and contain ZERO secrets!
                persisted = cd.latest_probes(bundle)
                self.assertEqual(persisted["database"]["probe_state"], "last_ok")
                raw = (data_dir / "state" / "connection_probes.json").read_text(encoding="utf-8")
                self.assertNotIn("UI5-CANDIDATE-SECRET-XYZ", raw)
                self.assertNotIn("db-pw-live-v1", raw)


class SettingsReadDiagnosticsAndChunkingContractTests(unittest.TestCase):
    def test_settings_read_no_auto_probe_diagnostics_fields_and_chunking_contract(self):
        with TemporaryDirectory() as temp:
            _, sec_dir, data_dir, bundle = _make_scratch(
                temp,
                secrets={"DATABASE_PASSWORD": "real-db-pw-ui5"},
            )
            env = {
                "CDP_SECRETS_DIR": str(sec_dir),
                "DATA_DIR": str(data_dir),
                "CDP_MODEL_ADMIN_ID": "ui5-admin",
                "CDP_MODEL_ADMIN_TOKEN": TEST_ADMIN_TOKEN,
            }
            with patch.dict(os.environ, env, clear=True), patch(
                "app.api.system_settings.get_config_bundle", return_value=bundle,
            ), patch("app.api.model_management.get_settings", return_value=bundle.settings), patch(
                "app.api.system_settings.get_config_summary",
                return_value={"mode": "yaml", "schema_version": "v4.s1", "profile": "docker", "shared_config_digest": "a" * 64},
            ), patch.object(
                cd, "test_connection", side_effect=AssertionError("Auto-probe forbidden on GET!"),
            ), patch.object(
                cd, "_safe_get", side_effect=AssertionError("Outbound HTTP forbidden on GET!"),
            ), human_client(app) as client:
                headers = {"Authorization": f"Bearer {TEST_ADMIN_TOKEN}"}

                sign_in(client)
                # Persist one probe before reading
                probe_store.save_probe_result(bundle, "mineru", {"status": "ok", "service_type": "mineru", "latency_ms": 7.5})

                infra = client.get("/api/v1/settings/infrastructure", headers=headers)
                self.assertEqual(infra.status_code, 200)
                infra_json = infra.json()
                self.assertEqual(infra_json["connection_probes"]["mineru"]["probe_state"], "last_ok")
                self.assertNotIn("real-db-pw-ui5", infra.text)

                diag = client.get("/api/v1/settings/diagnostics", headers=headers)
                self.assertEqual(diag.status_code, 200)
                diag_json = diag.json()
                self.assertEqual(diag_json["configuration_state"], "applied")
                self.assertFalse(diag_json["restart_required"])
                self.assertFalse(diag_json["config_drift"])
                self.assertEqual(diag_json["connections"]["mineru"]["probe_state"], "last_ok")
                self.assertTrue(any(s["logical_name"] == "infrastructure.database.password" and s["configured"] for s in diag_json["secret_statuses"]))
                self.assertNotIn("real-db-pw-ui5", diag.text)

                chunking = client.get("/api/v1/settings/chunking", headers=headers)
                # V5 reserves this endpoint for PostgreSQL-managed configuration.
                self.assertEqual(chunking.status_code, 409)
                self.assertEqual(chunking.json()["detail"], "CONFIGURATION_SOURCE_DEPLOYMENT")
                self.assertEqual(chunking.headers["cache-control"], "no-store")
                cinfo = system_settings.read_section(bundle, "chunking")["chunking_info"]
                self.assertEqual(cinfo["active_version"], chunk_processor.CHUNKER_VERSION)
                self.assertEqual(cinfo["unit"], "unicode_chars")
                self.assertFalse(cinfo["min_chars_effective"])
                self.assertFalse(cinfo["overlap_supported"])
                self.assertFalse(cinfo["tokenizer_enabled"])

    def test_v1_4_chunking_output_unchanged_and_min_chars_inert_while_fingerprint_kept(self):
        md = "# Section 1\n\nShort para one.\n\nShort para two.\n\n| A | B |\n| --- | --- |\n| 1 | 2 |\n"
        c1 = chunk_processor.ChunkConfig(max_chars=1600, min_chars=100, version=chunk_processor.CHUNKER_VERSION)
        c2 = chunk_processor.ChunkConfig(max_chars=1600, min_chars=800, version=chunk_processor.CHUNKER_VERSION)
        chunks1 = chunk_processor.chunk_markdown(md, c1)
        chunks2 = chunk_processor.chunk_markdown(md, c2)
        self.assertEqual([c.text for c in chunks1], [c.text for c in chunks2])
        # Historical fingerprint still distinguishes min_chars for backward compatibility
        self.assertNotEqual(c1.fingerprint(), c2.fingerprint())


if __name__ == "__main__":
    unittest.main()
