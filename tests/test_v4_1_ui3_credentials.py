"""V4.1 UI-3 tests: secure credential metadata, replacement probes, atomic host apply, rollback, and audit."""
from __future__ import annotations

import asyncio
import json
import logging
import os
from pathlib import Path
from shutil import copytree
import socket
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock, patch

from tests.release_identity_fixture import human_client, sign_in
import httpx

from app.core.config_loader import load_config
from app.core.config_summary import build_config_summary
from app.main import app
from app.services import (
    connection_diagnostics as cd,
    credential_management as creds,
    system_settings,
)
from app.services.model_availability import DirectoryError
from scripts.v4_1_apply_settings import apply_candidate

BASE_CONFIG = Path(__file__).resolve().parents[1] / "config"
TEST_ADMIN_TOKEN = "ui3-test-admin-token-0123456789abcdef0123456789"


def _make_scratch_env(temp: str, *, profile: str = "docker", secrets: dict[str, str] | None = None):
    cfg_dir = Path(temp) / "config"
    sec_dir = Path(temp) / "secrets"
    data_dir = Path(temp) / "data"
    copytree(BASE_CONFIG, cfg_dir)
    sec_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    for ref, val in (secrets or {}).items():
        p = sec_dir / ref
        p.write_text(val + "\n", encoding="utf-8")
        try:
            p.chmod(0o600)
        except OSError:
            pass
    env = {"CDP_SECRETS_DIR": str(sec_dir)}
    bundle = load_config(mode="yaml", config_dir=cfg_dir, profile=profile, secrets_dir=sec_dir, environ=env)
    return cfg_dir, sec_dir, data_dir, bundle


class CredentialMetadataAndActionTests(unittest.TestCase):
    def setUp(self):
        creds._AUDIT_EVENTS.clear()

    def test_metadata_states_no_mineru_secret_and_zero_secret_echo(self):
        with TemporaryDirectory() as temp:
            secret_vals = {
                "DATABASE_PASSWORD": "ultra-secret-db-pw-999",
                "MINIO_ACCESS_KEY": "ultra-secret-minio-ak",
                "MINIO_SECRET_KEY": "ultra-secret-minio-sk",
                "SILICONFLOW_API_KEY": "sk-ultra-secret-sf-888",
            }
            _, sec_dir, _, bundle = _make_scratch_env(temp, secrets=secret_vals)
            with patch.dict(os.environ, {"CDP_SECRETS_DIR": str(sec_dir)}, clear=True):
                infra_view = system_settings.read_section(bundle, "infrastructure")
                prov_view = system_settings.read_section(bundle, "providers")

            infra_creds = {item["logical_name"]: item for item in infra_view["credential_fields"]}
            self.assertIn("infrastructure.database.password", infra_creds)
            self.assertIn("infrastructure.minio.access_key", infra_creds)
            self.assertIn("infrastructure.minio.secret_key", infra_creds)
            self.assertIn("infrastructure.milvus.token", infra_creds)
            # MinerU has NO authentication support -> zero MinerU credentials!
            self.assertFalse(any(item["service"] == "mineru" for item in infra_view["credential_fields"]))

            self.assertTrue(infra_creds["infrastructure.database.password"]["configured"])
            self.assertEqual(infra_creds["infrastructure.database.password"]["source_kind"], "secrets_dir")
            self.assertFalse(infra_creds["infrastructure.database.password"]["allow_clear"])
            self.assertFalse(infra_creds["infrastructure.milvus.token"]["configured"])
            self.assertTrue(infra_creds["infrastructure.milvus.token"]["allow_clear"])

            prov_creds = {item["logical_name"]: item for item in prov_view["credential_fields"]}
            self.assertTrue(prov_creds["providers.cloud.auth"]["configured"])
            self.assertFalse(prov_creds["providers.cloud.auth"]["allow_clear"])
            self.assertIn("providers.cloud.retrieval_override.auth", prov_creds)
            self.assertIn("providers.local.auth", prov_creds)
            self.assertTrue(prov_creds["providers.local.auth"]["allow_clear"])
            self.assertIn("providers.local.embedding_auth", prov_creds)
            self.assertIn("providers.deepseek.auth", prov_creds)

            # ZERO secret values echoed anywhere in read views
            blob = json.dumps({"infra": infra_view, "prov": prov_view}, default=str)
            for raw_secret in secret_vals.values():
                self.assertNotIn(raw_secret, blob)

    def test_secret_action_rules_clear_mask_empty_and_minio_pair(self):
        with TemporaryDirectory() as temp:
            _, sec_dir, _, bundle = _make_scratch_env(temp, secrets={
                "DATABASE_PASSWORD": "db-pw-1",
                "MINIO_ACCESS_KEY": "ak-1",
                "MINIO_SECRET_KEY": "sk-1",
                "CDP_MILVUS_TOKEN": "milvus-tok-1",
            })
            # Mask placeholder rejected
            with self.assertRaisesRegex(DirectoryError, "SETTINGS_SECRET_MASK_REJECTED"):
                creds.validate_secret_actions_for_probe(
                    bundle, target="database", credential_mode="replacement",
                    credentials={"infrastructure.database.password": creds.SecretAction(action="replace", value="••••••••")},
                )
            # Empty replacement rejected
            with self.assertRaisesRegex(DirectoryError, "SETTINGS_SECRET_VALUE_REQUIRED"):
                creds.validate_secret_actions_for_probe(
                    bundle, target="database", credential_mode="replacement",
                    credentials={"infrastructure.database.password": creds.SecretAction(action="replace", value="   ")},
                )
            # Required secret cannot be cleared
            with self.assertRaisesRegex(DirectoryError, "SETTINGS_SECRET_CLEAR_NOT_ALLOWED"):
                creds.validate_secret_actions_for_probe(
                    bundle, target="database", credential_mode="replacement",
                    credentials={"infrastructure.database.password": creds.SecretAction(action="clear", confirm_clear=True)},
                )
            # Optional secret clear requires explicit confirm_clear=True
            with self.assertRaisesRegex(DirectoryError, "SETTINGS_SECRET_CLEAR_CONFIRMATION_REQUIRED"):
                creds.validate_secret_actions_for_probe(
                    bundle, target="milvus", credential_mode="replacement",
                    credentials={"infrastructure.milvus.token": creds.SecretAction(action="clear", confirm_clear=False)},
                )
            # Optional secret clear with confirm_clear=True succeeds
            overrides, actions = creds.validate_secret_actions_for_probe(
                bundle, target="milvus", credential_mode="replacement",
                credentials={"infrastructure.milvus.token": creds.SecretAction(action="clear", confirm_clear=True)},
            )
            self.assertEqual(overrides["infrastructure.milvus.token"].get_secret_value(), "")
            self.assertEqual(actions, {"infrastructure.milvus.token": "clear"})

            # Cross-target credential rejected
            with self.assertRaisesRegex(DirectoryError, "SETTINGS_CREDENTIAL_TARGET_MISMATCH"):
                creds.validate_secret_actions_for_probe(
                    bundle, target="database", credential_mode="replacement",
                    credentials={"providers.cloud.auth": creds.SecretAction(action="replace", value="sk-other")},
                )

            # MinIO partial pair on changed endpoint rejected (no mixing old key + new key)
            with self.assertRaisesRegex(DirectoryError, "SETTINGS_MINIO_CREDENTIAL_PAIR_INCOMPLETE"):
                creds.validate_secret_actions_for_probe(
                    bundle, target="minio", credential_mode="replacement",
                    credentials={"infrastructure.minio.access_key": creds.SecretAction(action="replace", value="new-ak")},
                    destination_changed=True,
                )

    def test_preview_sanitized_secret_diff_and_zero_secrets_in_candidate_export(self):
        with TemporaryDirectory() as temp:
            _, sec_dir, _, bundle = _make_scratch_env(temp, secrets={
                "DATABASE_PASSWORD": "db-pw-original",
                "CDP_MILVUS_TOKEN": "milvus-tok-original",
            })
            with patch.dict(os.environ, {"CDP_SECRETS_DIR": str(sec_dir)}, clear=True):
                view = system_settings.read_section(bundle, "infrastructure")
                res = system_settings.preview(
                    bundle, "infrastructure",
                    system_settings.Draft(
                        revision=view["revision"],
                        secret_revision=view["secret_revision"],
                        changes={"infrastructure.database.user": "cdp_app_v2"},
                        secret_changes={
                            "infrastructure.database.password": creds.SecretPlanAction(action="replace"),
                            "infrastructure.milvus.token": creds.SecretPlanAction(action="clear", confirm_clear=True),
                        },
                    ),
                )
            self.assertEqual(res["state"], "validated_unapplied")
            self.assertTrue(res["requires_endpoint_confirmation"])
            self.assertTrue(res["requires_host_apply"])
            self.assertEqual(len(res["secret_diff"]), 2)
            by_name = {row["logical_name"]: row for row in res["secret_diff"]}
            self.assertEqual(by_name["infrastructure.database.password"]["status_label"], "待更新")
            self.assertEqual(by_name["infrastructure.milvus.token"]["status_label"], "待清除")
            # Candidate JSON contains metadata secret_plan ONLY — zero raw secrets!
            exported = json.dumps(res, ensure_ascii=False)
            self.assertNotIn("db-pw-original", exported)
            self.assertNotIn("milvus-tok-original", exported)
            for row in res["candidate"]["secret_plan"]:
                self.assertNotIn("value", row)


class CandidateCredentialProbeTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        cd._RESULTS.clear()
        creds._AUDIT_EVENTS.clear()

    async def test_replacement_postgres_password_and_wrong_password_without_mutating_runtime(self):
        with TemporaryDirectory() as temp:
            _, sec_dir, _, bundle = _make_scratch_env(temp, secrets={"DATABASE_PASSWORD": "old-runtime-pw"})
            with patch.dict(os.environ, {"CDP_SECRETS_DIR": str(sec_dir)}, clear=True):
                rev = system_settings.settings_revision(bundle)
                loop = asyncio.get_running_loop()
                dns = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("172.18.0.50", 5432))]
                seen_pw: list[str] = []
                closed = 0

                class FakeTx:
                    async def __aenter__(self):
                        return self

                    async def __aexit__(self, *args):
                        return False

                class FakeConn:
                    def transaction(self, *, readonly: bool = False):
                        return FakeTx()

                    async def fetchrow(self, sql):
                        return {"name": "document_rag", "role": "cdp_app_new"}

                    async def fetchval(self, sql):
                        return True if "to_regclass" in sql else "20261210_0014"

                    async def close(self):
                        nonlocal closed
                        closed += 1

                import asyncpg

                async def fake_connect(**kwargs):
                    seen_pw.append(kwargs["password"])
                    if kwargs["password"] != "candidate-new-pw-777":
                        raise asyncpg.InvalidPasswordError("password authentication failed")
                    return FakeConn()

                with patch.object(loop, "getaddrinfo", AsyncMock(return_value=dns)), patch(
                    "asyncpg.connect", side_effect=fake_connect,
                ):
                    # Good replacement password + new username on same host succeeds!
                    ok = await cd.test_draft_connection(
                        bundle, "database",
                        cd.DraftProbeRequest(
                            revision=rev,
                            changes={"infrastructure.database.user": "cdp_app_new"},
                            credential_mode="replacement",
                            credentials={
                                "infrastructure.database.password": creds.SecretAction(
                                    action="replace", value="candidate-new-pw-777",
                                )
                            },
                        ),
                    )
                    # Wrong replacement password rejected cleanly as SETTINGS_DATABASE_AUTH_FAILED!
                    bad = await cd.test_draft_connection(
                        bundle, "database",
                        cd.DraftProbeRequest(
                            revision=rev,
                            changes={"infrastructure.database.user": "cdp_app_new"},
                            credential_mode="replacement",
                            credentials={
                                "infrastructure.database.password": creds.SecretAction(
                                    action="replace", value="wrong-pw-123",
                                )
                            },
                        ),
                    )

            self.assertEqual(ok["status"], "ok")
            self.assertEqual(ok["credential_mode"], "replacement")
            self.assertEqual(ok["credential_actions"], {"infrastructure.database.password": "replace"})
            self.assertEqual(bad["status"], "failed")
            self.assertEqual(bad["error"], "SETTINGS_DATABASE_AUTH_FAILED")
            self.assertEqual(seen_pw, ["candidate-new-pw-777", "wrong-pw-123"])
            self.assertEqual(closed, 1)
            # Runtime secret & secret file remain UNTOUCHED!
            self.assertEqual(bundle.database_settings.DATABASE_PASSWORD.get_secret_value(), "old-runtime-pw")
            self.assertEqual((sec_dir / "DATABASE_PASSWORD").read_text(encoding="utf-8").strip(), "old-runtime-pw")
            self.assertEqual(cd.latest_probes(), {})
            # Never leaks candidate passwords in responses
            self.assertNotIn("candidate-new-pw-777", json.dumps(ok, default=str))
            self.assertNotIn("wrong-pw-123", json.dumps(bad, default=str))

    async def test_replacement_secret_still_blocked_on_unauthorized_endpoint_and_ssrf(self):
        with TemporaryDirectory() as temp:
            _, sec_dir, _, bundle = _make_scratch_env(temp, secrets={"SILICONFLOW_API_KEY": "old-sf-key"})
            with patch.dict(os.environ, {"CDP_SECRETS_DIR": str(sec_dir)}, clear=True):
                rev = system_settings.settings_revision(bundle)
                loop = asyncio.get_running_loop()
                dns_mock = AsyncMock(side_effect=AssertionError("Must block unauthorized endpoint before DNS"))
                with patch.object(loop, "getaddrinfo", dns_mock):
                    res = await cd.test_draft_connection(
                        bundle, "provider.cloud",
                        cd.DraftProbeRequest(
                            revision=rev,
                            changes={"providers.providers.cloud.base_url": "https://unauth-new.example.com/v1"},
                            credential_mode="replacement",
                            credentials={
                                "providers.cloud.auth": creds.SecretAction(
                                    action="replace", value="brand-new-candidate-key",
                                )
                            },
                        ),
                    )
                dns_mock.assert_not_awaited()
                self.assertEqual(res["status"], "failed")
                self.assertEqual(res["error"], "SETTINGS_PROBE_TARGET_NOT_AUTHORIZED")
                self.assertNotIn("brand-new-candidate-key", json.dumps(res, default=str))

            # Even when allowlisted, cloud resolving to private IP or metadata is blocked by SSRF check!
            with patch.dict(
                os.environ,
                {"CDP_SECRETS_DIR": str(sec_dir), "CDP_SETTINGS_PROBE_ALLOWED_HOSTS": "cloud-priv.example.com:443"},
                clear=True,
            ):
                priv_dns = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", 443))]
                with patch.object(loop, "getaddrinfo", AsyncMock(return_value=priv_dns)):
                    res_ssrf = await cd.test_draft_connection(
                        bundle, "provider.cloud",
                        cd.DraftProbeRequest(
                            revision=rev,
                            changes={"providers.providers.cloud.base_url": "https://cloud-priv.example.com/v1"},
                            credential_mode="replacement",
                            credentials={
                                "providers.cloud.auth": creds.SecretAction(
                                    action="replace", value="brand-new-candidate-key",
                                )
                            },
                        ),
                    )
                self.assertEqual(res_ssrf["status"], "failed")
                self.assertEqual(res_ssrf["error"], "SETTINGS_PROBE_DNS_NOT_AUTHORIZED")

    async def test_provider_replacement_key_calls_models_only_and_isolates_retrieval_key(self):
        with TemporaryDirectory() as temp:
            _, sec_dir, _, bundle = _make_scratch_env(temp, secrets={
                "SILICONFLOW_API_KEY": "old-main-sf-key",
                "CDP_CLOUD_RETRIEVAL_API_KEY": "old-retrieval-key",
            })
            env = {
                "CDP_SECRETS_DIR": str(sec_dir),
                "CDP_SETTINGS_PROBE_ALLOWED_HOSTS": "retrieval.example.com:443",
            }
            with patch.dict(os.environ, env, clear=True):
                rev = system_settings.settings_revision(bundle)
                loop = asyncio.get_running_loop()
                pub_dns = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]
                seen_headers: list[tuple[str, str]] = []
                client_type = httpx.AsyncClient

                def handler(request: httpx.Request):
                    seen_headers.append((request.url.path, request.headers.get("Authorization", "")))
                    return httpx.Response(200, json={"data": []})

                with patch.object(loop, "getaddrinfo", AsyncMock(return_value=pub_dns)), patch(
                    "app.services.connection_diagnostics.httpx.AsyncClient",
                    lambda **kw: client_type(transport=httpx.MockTransport(handler), **kw),
                ):
                    res = await cd.test_draft_connection(
                        bundle, "provider.cloud.retrieval",
                        cd.DraftProbeRequest(
                            revision=rev,
                            changes={"providers.providers.cloud.retrieval_override.base_url": "https://retrieval.example.com/v1"},
                            credential_mode="replacement",
                            credentials={
                                "providers.cloud.retrieval_override.auth": creds.SecretAction(
                                    action="replace", value="new-retrieval-key-555",
                                )
                            },
                        ),
                    )
            self.assertEqual(res["status"], "ok")
            # Called ONLY non-inference GET /v1/models with new retrieval key (NOT main SF key!)
            self.assertEqual(seen_headers, [("/v1/models", "Bearer new-retrieval-key-555")])


class AtomicHostApplyAndRollbackTests(unittest.TestCase):
    def test_atomic_apply_updates_yaml_and_secrets_dir_with_restart_detection_and_api_worker_parity(self):
        with TemporaryDirectory() as temp:
            cfg_dir, sec_dir, data_dir, runtime = _make_scratch_env(temp, secrets={
                "DATABASE_PASSWORD": "db-pw-v1",
                "CDP_MILVUS_TOKEN": "milvus-tok-v1",
            })
            with patch.dict(os.environ, {"CDP_SECRETS_DIR": str(sec_dir)}, clear=True):
                view = system_settings.read_section(runtime, "infrastructure")
                self.assertEqual(view["configuration_state"], "applied")
                prev = system_settings.preview(
                    runtime, "infrastructure",
                    system_settings.Draft(
                        revision=view["revision"],
                        secret_revision=view["secret_revision"],
                        changes={"infrastructure.database.user": "cdp_app_rotated"},
                        secret_changes={
                            "infrastructure.database.password": creds.SecretPlanAction(action="replace"),
                            "infrastructure.milvus.token": creds.SecretPlanAction(action="clear", confirm_clear=True),
                        },
                    ),
                )
                cand_path = Path(temp) / "candidate.json"
                cand_path.write_text(json.dumps(prev["candidate"]), encoding="utf-8")

                # Execute real host CLI with --secrets-stdin-json (secret never in argv or candidate file!)
                proc = subprocess.run(
                    [
                        sys.executable, "-m", "scripts.v4_1_apply_settings", str(cand_path),
                        "--config-dir", str(cfg_dir),
                        "--profile", "docker",
                        "--secrets-dir", str(sec_dir),
                        "--secrets-stdin-json",
                        "--confirm-endpoint",
                        "--confirm-data-compatibility",
                        "--audit-data-dir", str(data_dir),
                    ],
                    input=json.dumps({"DATABASE_PASSWORD": "db-pw-v2-rotated"}),
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)
                out = json.loads(proc.stdout)
                self.assertEqual(out["state"], "restart_required")
                self.assertEqual(out["restart_required"], ["api", "worker"])
                self.assertNotIn("db-pw-v2-rotated", proc.stdout)
                self.assertNotIn("db-pw-v2-rotated", proc.stderr)

                # Running API immediately sees restart_required before restart!
                after_view = system_settings.read_section(runtime, "infrastructure")
                self.assertEqual(after_view["configuration_state"], "restart_required")

                # Secret file written with 0o600 and cleared token removed; YAML has zero secrets!
                self.assertEqual((sec_dir / "DATABASE_PASSWORD").read_text(encoding="utf-8").strip(), "db-pw-v2-rotated")
                self.assertFalse((sec_dir / "CDP_MILVUS_TOKEN").exists())
                if os.name != "nt":
                    self.assertEqual(stat.S_IMODE((sec_dir / "DATABASE_PASSWORD").stat().st_mode), 0o600)
                self.assertNotIn("db-pw-v2-rotated", (cfg_dir / "environments" / "docker.yaml").read_text(encoding="utf-8"))

                # Reloading both API & Worker yields identical shared_config_digest and new credentials!
                reloaded = load_config(mode="yaml", config_dir=cfg_dir, profile="docker", secrets_dir=sec_dir,
                                       environ={"CDP_SECRETS_DIR": str(sec_dir)})
                self.assertEqual(reloaded.database_settings.DATABASE_USER, "cdp_app_rotated")
                self.assertEqual(reloaded.database_settings.DATABASE_PASSWORD.get_secret_value(), "db-pw-v2-rotated")
                self.assertEqual(reloaded.settings.CDP_MILVUS_TOKEN.get_secret_value(), "")
                api_sum = build_config_summary(reloaded, role="api")
                worker_sum = build_config_summary(reloaded, role="worker")
                self.assertEqual(api_sum["shared_config_digest"], worker_sum["shared_config_digest"])

                # Zero leftover lock / backup / temp files!
                self.assertFalse((cfg_dir / ".settings-apply.lock").exists())
                self.assertEqual(list(cfg_dir.glob(".cdp-apply-bak-*")), [])

                # Audit file recorded apply_started + apply_succeeded with ZERO secrets
                audit_events = creds.list_audit_events(data_dir=data_dir)
                ops = [ev["operation"] for ev in audit_events]
                self.assertIn("apply_started", ops)
                self.assertIn("apply_succeeded", ops)
                self.assertNotIn("db-pw-v2-rotated", json.dumps(audit_events))

    def test_failed_apply_rolls_back_both_yaml_and_secrets_atomically(self):
        with TemporaryDirectory() as temp:
            cfg_dir, sec_dir, data_dir, runtime = _make_scratch_env(temp, secrets={
                "DATABASE_PASSWORD": "db-pw-before-fail",
            })
            orig_yaml = (cfg_dir / "environments" / "docker.yaml").read_text(encoding="utf-8")
            with patch.dict(os.environ, {"CDP_SECRETS_DIR": str(sec_dir)}, clear=True):
                view = system_settings.read_section(runtime, "infrastructure")
                prev = system_settings.preview(
                    runtime, "infrastructure",
                    system_settings.Draft(
                        revision=view["revision"],
                        secret_revision=view["secret_revision"],
                        changes={"infrastructure.database.user": "cdp_app_broken"},
                        secret_changes={"infrastructure.database.password": creds.SecretPlanAction(action="replace")},
                    ),
                )
                cand_path = Path(temp) / "candidate.json"
                cand_path.write_text(json.dumps(prev["candidate"]), encoding="utf-8")

                def boom():
                    raise OSError("Simulated post-write disk failure")

                with self.assertRaises(RuntimeError) as ctx:
                    apply_candidate(
                        candidate_path=cand_path,
                        config_dir=cfg_dir,
                        profile="docker",
                        confirm_endpoint=True,
                        confirm_data_compatibility=True,
                        secrets_dir=sec_dir,
                        audit_data_dir=data_dir,
                        secret_values_override={"DATABASE_PASSWORD": "db-pw-never-committed"},
                        post_write_hook=boom,
                    )
                err_payload = json.loads(str(ctx.exception))
                self.assertEqual(err_payload["state"], "rolled_back")
                self.assertNotIn("db-pw-never-committed", str(ctx.exception))

                # BOTH YAML and secret file are restored bit-for-bit!
                self.assertEqual((cfg_dir / "environments" / "docker.yaml").read_text(encoding="utf-8"), orig_yaml)
                self.assertEqual((sec_dir / "DATABASE_PASSWORD").read_text(encoding="utf-8").strip(), "db-pw-before-fail")
                self.assertFalse((cfg_dir / ".settings-apply.lock").exists())
                self.assertEqual(list(cfg_dir.glob(".cdp-apply-bak-*")), [])
                audit_events = creds.list_audit_events(data_dir=data_dir)
                self.assertIn("rollback_succeeded", [ev["operation"] for ev in audit_events])

    def test_env_file_atomic_apply_secret_only_clear_and_rollback(self):
        with TemporaryDirectory() as temp:
            cfg_dir = Path(temp) / "config"
            copytree(BASE_CONFIG, cfg_dir)
            data_dir = Path(temp) / "data"
            data_dir.mkdir(parents=True)
            env_path = Path(temp) / "deploy.env"
            env_path.write_text(
                "# keep comment\nDATABASE_PASSWORD=old-env-pw\nCDP_MILVUS_TOKEN=old-milvus-tok\nUNRELATED_VAR=stay\n",
                encoding="utf-8",
            )
            runtime = load_config(mode="yaml", config_dir=cfg_dir, profile="docker", env_file=env_path, environ={})
            rev = system_settings.settings_revision(runtime)
            sec_rev = creds.secret_metadata_revision(runtime)

            # Secret-only candidate: replace DATABASE_PASSWORD and clear optional CDP_MILVUS_TOKEN
            prev = system_settings.preview(
                runtime, "infrastructure",
                system_settings.Draft(
                    revision=rev,
                    secret_revision=sec_rev,
                    changes={},
                    secret_changes={
                        "infrastructure.database.password": creds.SecretPlanAction(action="replace"),
                        "infrastructure.milvus.token": creds.SecretPlanAction(action="clear", confirm_clear=True),
                    },
                ),
                load_options={"env_file": env_path, "environ": {}},
            )
            self.assertEqual(prev["diff"], [])
            self.assertEqual(len(prev["secret_diff"]), 2)
            cand_path = Path(temp) / "candidate.json"
            cand_path.write_text(json.dumps(prev["candidate"]), encoding="utf-8")

            # 1. Simulate failure -> env file rolled back bit-for-bit
            orig_env = env_path.read_text(encoding="utf-8")
            with self.assertRaises(RuntimeError) as ctx:
                apply_candidate(
                    candidate_path=cand_path,
                    config_dir=cfg_dir,
                    profile="docker",
                    confirm_endpoint=True,
                    env_file=env_path,
                    audit_data_dir=data_dir,
                    secret_values_override={"DATABASE_PASSWORD": "env-pw-never-saved"},
                    post_write_hook=lambda: (_ for _ in ()).throw(OSError("disk full")),
                )
            self.assertEqual(json.loads(str(ctx.exception))["state"], "rolled_back")
            self.assertEqual(env_path.read_text(encoding="utf-8"), orig_env)

            # 2. Succeed cleanly from an empty host os.environ!
            with patch.dict(os.environ, {}, clear=True):
                res = apply_candidate(
                    candidate_path=cand_path,
                    config_dir=cfg_dir,
                    profile="docker",
                    confirm_endpoint=True,
                    env_file=env_path,
                    audit_data_dir=data_dir,
                    secret_values_override={"DATABASE_PASSWORD": "new-env-pw-v2"},
                )
            self.assertEqual(res["state"], "restart_required")
            self.assertIsNone(res["file"])
            updated_env = env_path.read_text(encoding="utf-8")
            self.assertIn("# keep comment", updated_env)
            self.assertIn("UNRELATED_VAR=stay", updated_env)
            self.assertIn("DATABASE_PASSWORD=new-env-pw-v2", updated_env)
            self.assertNotIn("CDP_MILVUS_TOKEN=", updated_env)
            reloaded = load_config(mode="yaml", config_dir=cfg_dir, profile="docker", env_file=env_path, environ={})
            self.assertEqual(reloaded.database_settings.DATABASE_PASSWORD.get_secret_value(), "new-env-pw-v2")
            self.assertEqual(reloaded.settings.CDP_MILVUS_TOKEN.get_secret_value(), "")


class CredentialApiSecurityAndAuditTests(unittest.TestCase):
    def test_auth_csrf_oversize_413_audit_and_zero_secret_logging(self):
        with TemporaryDirectory() as temp:
            _, sec_dir, data_dir, runtime = _make_scratch_env(temp, secrets={"DATABASE_PASSWORD": "real-db-pw"})
            env = {
                "CDP_SECRETS_DIR": str(sec_dir),
                "CDP_MODEL_ADMIN_ID": "ui3-admin",
                "CDP_MODEL_ADMIN_TOKEN": TEST_ADMIN_TOKEN,
            }
            with patch.dict(os.environ, env, clear=True), patch(
                "app.api.system_settings.get_config_bundle", return_value=runtime,
            ), patch("app.api.model_management.get_settings", return_value=runtime.settings):
                runtime.settings.DATA_DIR = data_dir
                rev = system_settings.settings_revision(runtime)
                client = self.enterContext(human_client(app))

                # Unauthenticated audit & draft probe blocked with 401
                self.assertEqual(client.get("/api/v1/settings/audit").status_code, 401)
                self.assertEqual(
                    client.post(
                        "/api/v1/settings/connections/database/draft",
                        json={"revision": rev, "changes": {}, "credential_mode": "replacement",
                              "credentials": {"infrastructure.database.password": {"action": "replace", "value": "secret-xyz"}}},
                        headers={"Origin": "https://testserver"},
                    ).status_code,
                    401,
                )

                # Current management routes require an authenticated human SA.
                sign_in(client)

                # CSRF cross-origin blocked -> 403
                self.assertEqual(
                    client.post(
                        "/api/v1/settings/connections/database/draft",
                        json={"revision": rev, "changes": {}},
                        headers={"Origin": "https://evil.example.com"},
                    ).status_code,
                    403,
                )

                # Oversized request body (> 64 KiB) rejected with 413 before Pydantic parse!
                huge = client.post(
                    "/api/v1/settings/connections/database/draft",
                    content=b"x" * (70 * 1024),
                    headers={
                        "Origin": "https://testserver",
                        "Sec-Fetch-Site": "same-origin",
                        "Content-Type": "application/json",
                    },
                )
                self.assertEqual(huge.status_code, 413)

                # Capture all app logs during an unauthorized replacement probe -> ZERO secret leak!
                records: list[str] = []

                class MemHandler(logging.Handler):
                    def emit(self, record):
                        records.append(self.format(record))

                h = MemHandler()
                root_logger = logging.getLogger("app")
                root_logger.addHandler(h)
                try:
                    probe = client.post(
                        "/api/v1/settings/connections/database/draft",
                        json={
                            "revision": rev,
                            "changes": {"infrastructure.database.host": "unauth-host"},
                            "credential_mode": "replacement",
                            "credentials": {
                                "infrastructure.database.password": {"action": "replace", "value": "NEVER-LOG-THIS-PW-42"}
                            },
                        },
                        headers={"Origin": "https://testserver", "Sec-Fetch-Site": "same-origin"},
                    )
                finally:
                    root_logger.removeHandler(h)

                self.assertEqual(probe.status_code, 200)
                self.assertEqual(probe.json()["error"], "SETTINGS_PROBE_TARGET_NOT_AUTHORIZED")
                self.assertEqual(probe.headers.get("cache-control"), "no-store")
                self.assertNotIn("NEVER-LOG-THIS-PW-42", probe.text)
                self.assertNotIn("NEVER-LOG-THIS-PW-42", "\n".join(records))

                # Malformed Pydantic payload containing a secret must NEVER echo the secret in 422 response
                bad_422 = client.post(
                    "/api/v1/settings/connections/database/draft",
                    json={
                        "revision": rev,
                        "changes": {},
                        "credential_mode": "replacement",
                        "unexpected_extra": "SUPER-SECRET-422-PAYLOAD",
                        "credentials": {
                            "infrastructure.database.password": {"action": "replace", "value": "SUPER-SECRET-422-PW"}
                        },
                    },
                    headers={"Origin": "https://testserver", "Sec-Fetch-Site": "same-origin"},
                )
                self.assertEqual(bad_422.status_code, 422)
                self.assertEqual(bad_422.headers.get("cache-control"), "no-store")
                self.assertNotIn("SUPER-SECRET-422-PAYLOAD", bad_422.text)
                self.assertNotIn("SUPER-SECRET-422-PW", bad_422.text)

                # Audit endpoint returns non-sensitive event without secret
                audit = client.get("/api/v1/settings/audit")
                self.assertEqual(audit.status_code, 200)
                self.assertEqual(audit.headers.get("cache-control"), "no-store")
                items = audit.json()["items"]
                self.assertTrue(any(ev["operation"] == "draft_probe" and ev["service"] == "database" for ev in items))
                self.assertNotIn("NEVER-LOG-THIS-PW-42", audit.text)


if __name__ == "__main__":
    unittest.main()
