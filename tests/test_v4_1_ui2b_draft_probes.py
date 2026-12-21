"""V4.1 UI-2B tests: safe draft connection probes, SSRF/secret boundaries, provider kind, Milvus trust."""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from shutil import copytree
import socket
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from tests.release_identity_fixture import human_client, sign_in
import httpx

from app.core.config_loader import load_config
from app.core.config_schema import MilvusConfig
from app.main import app
from app.services import connection_diagnostics as cd, system_settings
from app.services.model_availability import DirectoryError

BASE_CONFIG = Path(__file__).resolve().parents[1] / "config"
TEST_ADMIN_TOKEN = "ui2b-test-admin-token-0123456789abcdef0123456789"


def _make_scratch_bundle(temp: str, *, profile: str = "docker", environ: dict[str, str] | None = None):
    folder = Path(temp) / "config"
    copytree(BASE_CONFIG, folder)
    return folder, load_config(mode="yaml", config_dir=folder, profile=profile, environ=environ or {})


class ProviderKindAndMilvusTrustTests(unittest.TestCase):
    def test_provider_kind_exposed_readonly_and_not_editable(self):
        env = {"SILICONFLOW_API_KEY": "sk-secret-never-return-12345"}
        with TemporaryDirectory() as temp, patch.dict(os.environ, env, clear=True):
            _, runtime = _make_scratch_bundle(temp, environ=env)
            view = system_settings.read_section(runtime, "providers")
            self.assertEqual(view["provider_kinds"], {"local": "local", "cloud": "cloud", "deepseek": "cloud"})
            # Never expose raw secrets in settings view.
            serialized = json.dumps(view, default=str)
            self.assertNotIn("sk-secret-never-return-12345", serialized)
            # `kind` must remain non-editable.
            with self.assertRaisesRegex(DirectoryError, "SETTINGS_FIELD_NOT_EDITABLE"):
                system_settings.preview(
                    runtime, "providers",
                    system_settings.Draft(revision=view["revision"], changes={"providers.providers.cloud.kind": "local"}),
                )

    def test_milvus_trusted_http_hosts_validation_and_wildcard_rejection(self):
        with self.assertRaisesRegex(ValueError, "wildcard"):
            MilvusConfig(trusted_http_hosts=["*"])
        with self.assertRaisesRegex(ValueError, "wildcard"):
            MilvusConfig(trusted_http_hosts=["*.internal"])
        with self.assertRaisesRegex(ValueError, "bare hostnames"):
            MilvusConfig(trusted_http_hosts=["http://milvus:19530"])
        cfg = MilvusConfig(trusted_http_hosts=["Milvus-Staging", "milvus-staging", "10.0.0.5"])
        self.assertEqual(cfg.trusted_http_hosts, ["milvus-staging", "10.0.0.5"])

    def test_milvus_preview_requires_explicit_trusted_http_host_for_plaintext(self):
        with TemporaryDirectory() as temp:
            _, runtime = _make_scratch_bundle(temp)
            view = system_settings.read_section(runtime, "infrastructure")
            rev = view["revision"]
            trust_field = next(f for f in view["fields"] if f["path"] == "infrastructure.milvus.trusted_http_hosts")
            self.assertIn("milvus-standalone", trust_field["effective"])

            # Plaintext non-loopback Milvus host NOT in trusted_http_hosts is rejected,
            # even when an env override pins CDP_MILVUS_URI to loopback.
            with patch.dict(os.environ, {"CDP_MILVUS_URI": "http://127.0.0.1:39530"}, clear=False):
                with self.assertRaisesRegex(DirectoryError, "SETTINGS_MILVUS_HOST_NOT_TRUSTED"):
                    system_settings.preview(
                        runtime, "infrastructure",
                        system_settings.Draft(revision=rev, changes={"infrastructure.milvus.uri": "http://milvus-new:19530"}),
                    )

            # Wildcard in trusted_http_hosts is rejected.
            with self.assertRaises(DirectoryError):
                system_settings.preview(
                    runtime, "infrastructure",
                    system_settings.Draft(
                        revision=rev,
                        changes={
                            "infrastructure.milvus.uri": "http://milvus-new:19530",
                            "infrastructure.milvus.trusted_http_hosts": ["*"],
                        },
                    ),
                )

            # Explicitly adding bare host passes preview and surfaces in diff + requires_endpoint_confirmation.
            res = system_settings.preview(
                runtime, "infrastructure",
                system_settings.Draft(
                    revision=rev,
                    changes={
                        "infrastructure.milvus.uri": "http://milvus-new:19530",
                        "infrastructure.milvus.trusted_http_hosts": ["rag-llama-swap", "milvus-standalone", "milvus-new"],
                    },
                ),
            )
            self.assertTrue(res["requires_endpoint_confirmation"])
            self.assertTrue(res["requires_data_compatibility_review"])
            diff_paths = {row["path"] for row in res["diff"]}
            self.assertIn("infrastructure.milvus.trusted_http_hosts", diff_paths)

            # HTTPS and loopback do not require trusted_http_hosts.
            https_res = system_settings.preview(
                runtime, "infrastructure",
                system_settings.Draft(revision=rev, changes={"infrastructure.milvus.uri": "https://milvus-tls.example.com:19530"}),
            )
            self.assertEqual(https_res["state"], "validated_unapplied")
            loopback_res = system_settings.preview(
                runtime, "infrastructure",
                system_settings.Draft(revision=rev, changes={"infrastructure.milvus.uri": "http://127.0.0.1:19530"}),
            )
            self.assertEqual(loopback_res["state"], "validated_unapplied")


class DraftConnectionProbeTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        cd._RESULTS.clear()

    def tearDown(self):
        cd._RESULTS.clear()

    async def test_invalid_draft_and_stale_revision_make_zero_network_calls(self):
        with TemporaryDirectory() as temp:
            _, runtime = _make_scratch_bundle(temp)
            rev = system_settings.settings_revision(runtime)
            loop = asyncio.get_running_loop()
            dns_mock = AsyncMock(side_effect=AssertionError("DNS must not be called on invalid draft"))
            with patch.object(loop, "getaddrinfo", dns_mock):
                # Stale revision -> 409
                with self.assertRaisesRegex(DirectoryError, "SETTINGS_REVISION_CHANGED") as ctx:
                    await cd.test_draft_connection(
                        runtime, "database", cd.DraftProbeRequest(revision="0" * 64, changes={}),
                    )
                self.assertEqual(ctx.exception.status, 409)
                # Invalid port -> 422
                with self.assertRaises(DirectoryError) as ctx2:
                    await cd.test_draft_connection(
                        runtime, "database",
                        cd.DraftProbeRequest(revision=rev, changes={"infrastructure.database.port": 99999}),
                    )
                self.assertEqual(ctx2.exception.status, 422)
                # Non-editable password field -> 422
                with self.assertRaisesRegex(DirectoryError, "SETTINGS_FIELD_NOT_EDITABLE"):
                    await cd.test_draft_connection(
                        runtime, "database",
                        cd.DraftProbeRequest(revision=rev, changes={"infrastructure.database.password": "leaked"}),
                    )
                # Cloud HTTP URL -> 422
                with self.assertRaises(DirectoryError):
                    await cd.test_draft_connection(
                        runtime, "provider.cloud",
                        cd.DraftProbeRequest(
                            revision=rev,
                            changes={"providers.providers.cloud.base_url": "http://api.siliconflow.cn/v1"},
                        ),
                    )
            dns_mock.assert_not_awaited()
            self.assertEqual(cd.latest_probes(), {})

    async def test_secret_boundary_blocks_unauthorized_new_host_and_tls_downgrade(self):
        env = {
            "DATABASE_PASSWORD": "fixture-db-password",
            "MINIO_ACCESS_KEY": "fixture-ak",
            "MINIO_SECRET_KEY": "fixture-sk",
            "SILICONFLOW_API_KEY": "fixture-sf-key",
        }
        with TemporaryDirectory() as temp, patch.dict(os.environ, env, clear=True):
            _, runtime = _make_scratch_bundle(temp, environ=env)
            rev = system_settings.settings_revision(runtime)
            loop = asyncio.get_running_loop()
            dns_mock = AsyncMock(side_effect=AssertionError("Must block before DNS/network"))
            with patch.object(loop, "getaddrinfo", dns_mock):
                # New unauthorized DB host with existing password
                res_db = await cd.test_draft_connection(
                    runtime, "database",
                    cd.DraftProbeRequest(revision=rev, changes={"infrastructure.database.host": "attacker-db"}),
                )
                self.assertEqual(res_db["status"], "failed")
                self.assertEqual(res_db["mode"], "draft")
                self.assertTrue(res_db["draft"])
                self.assertEqual(res_db["error"], "SETTINGS_PROBE_SECRET_NOT_AUTHORIZED")
                self.assertNotIn("fixture-db-password", json.dumps(res_db, default=str))

                # New unauthorized Cloud Provider host with existing API key
                res_cloud = await cd.test_draft_connection(
                    runtime, "provider.cloud",
                    cd.DraftProbeRequest(
                        revision=rev,
                        changes={"providers.providers.cloud.base_url": "https://evil.example.com/v1"},
                    ),
                )
                self.assertEqual(res_cloud["status"], "failed")
                self.assertEqual(res_cloud["error"], "SETTINGS_PROBE_SECRET_NOT_AUTHORIZED")
                self.assertNotIn("fixture-sf-key", json.dumps(res_cloud, default=str))

                # New unauthorized MinerU host (no secret -> target not authorized, prevents internal scanning)
                res_mineru = await cd.test_draft_connection(
                    runtime, "mineru",
                    cd.DraftProbeRequest(
                        revision=rev,
                        changes={"infrastructure.mineru.api_base_url": "http://internal-admin:8080"},
                    ),
                )
                self.assertEqual(res_mineru["status"], "failed")
                self.assertEqual(res_mineru["error"], "SETTINGS_PROBE_TARGET_NOT_AUTHORIZED")
            dns_mock.assert_not_awaited()
            self.assertEqual(cd.latest_probes(), {})

    async def test_minio_tls_downgrade_blocked_even_on_same_host(self):
        env = {"MINIO_ACCESS_KEY": "fixture-ak", "MINIO_SECRET_KEY": "fixture-sk"}
        with TemporaryDirectory() as temp, patch.dict(os.environ, env, clear=True):
            folder = Path(temp) / "config"
            copytree(BASE_CONFIG, folder)
            # Configure runtime MinIO with secure=true
            docker_yaml = folder / "environments" / "docker.yaml"
            docker_yaml.write_text(
                docker_yaml.read_text(encoding="utf-8").replace("secure: false", "secure: true"),
                encoding="utf-8",
            )
            runtime = load_config(mode="yaml", config_dir=folder, profile="docker", environ=env)
            rev = system_settings.settings_revision(runtime)
            res = await cd.test_draft_connection(
                runtime, "minio",
                cd.DraftProbeRequest(revision=rev, changes={"infrastructure.minio.secure": False}),
            )
            self.assertEqual(res["status"], "failed")
            self.assertEqual(res["error"], "SETTINGS_PROBE_SECRET_NOT_AUTHORIZED")

    async def test_ssrf_blocks_cloud_metadata_and_private_ip_for_cloud_provider(self):
        env = {
            "SILICONFLOW_API_KEY": "fixture-sf-key",
            "CDP_SETTINGS_PROBE_ALLOWED_HOSTS": "mineru-meta:18080,cloud-private.example.com:443",
        }
        with TemporaryDirectory() as temp, patch.dict(os.environ, env, clear=True):
            _, runtime = _make_scratch_bundle(temp, environ=env)
            rev = system_settings.settings_revision(runtime)
            loop = asyncio.get_running_loop()

            # Allowlisted host resolving to cloud metadata 169.254.169.254 is still blocked!
            meta_dns = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", 18080))]
            with patch.object(loop, "getaddrinfo", AsyncMock(return_value=meta_dns)):
                res = await cd.test_draft_connection(
                    runtime, "mineru",
                    cd.DraftProbeRequest(
                        revision=rev,
                        changes={"infrastructure.mineru.api_base_url": "http://mineru-meta:18080"},
                    ),
                )
            self.assertEqual(res["status"], "failed")
            self.assertEqual(res["error"], "SETTINGS_PROBE_DNS_NOT_AUTHORIZED")

            # Cloud provider resolving to private IP 10.0.0.5 is blocked (public=True)!
            priv_dns = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.5", 443))]
            with patch.object(loop, "getaddrinfo", AsyncMock(return_value=priv_dns)):
                res_cloud = await cd.test_draft_connection(
                    runtime, "provider.cloud",
                    cd.DraftProbeRequest(
                        revision=rev,
                        changes={"providers.providers.cloud.base_url": "https://cloud-private.example.com/v1"},
                    ),
                )
            self.assertEqual(res_cloud["status"], "failed")
            self.assertEqual(res_cloud["error"], "SETTINGS_PROBE_DNS_NOT_AUTHORIZED")

    async def test_postgres_draft_probe_readonly_schema_not_ready_and_cleanup(self):
        env = {
            "DATABASE_PASSWORD": "fixture-db-password",
            "CDP_SETTINGS_PROBE_ALLOWED_HOSTS": "db-staging:5432",
        }
        with TemporaryDirectory() as temp, patch.dict(os.environ, env, clear=True):
            _, runtime = _make_scratch_bundle(temp, environ=env)
            rev = system_settings.settings_revision(runtime)
            loop = asyncio.get_running_loop()
            dns = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("172.18.0.22", 5432))]

            executed_sql: list[str] = []
            tx_readonly: list[bool] = []
            closed = False

            class FakeTx:
                def __init__(self, readonly: bool):
                    tx_readonly.append(readonly)

                async def __aenter__(self):
                    return self

                async def __aexit__(self, *args):
                    return False

            class FakeConn:
                def transaction(self, *, readonly: bool = False):
                    return FakeTx(readonly)

                async def fetchrow(self, sql: str):
                    executed_sql.append(sql)
                    return {"name": "document_rag", "role": "cdp_app"}

                async def fetchval(self, sql: str):
                    executed_sql.append(sql)
                    if "to_regclass" in sql:
                        return False  # Simulate empty DB without alembic_version!
                    raise AssertionError("Should not query alembic_version when table is absent")

                async def close(self):
                    nonlocal closed
                    closed = True

            connect_calls: list[dict] = []

            async def fake_connect(**kwargs):
                connect_calls.append(kwargs)
                return FakeConn()

            with patch.object(loop, "getaddrinfo", AsyncMock(return_value=dns)), patch(
                "asyncpg.connect", side_effect=fake_connect,
            ):
                res = await cd.test_draft_connection(
                    runtime, "database",
                    cd.DraftProbeRequest(
                        revision=rev,
                        changes={"infrastructure.database.host": "db-staging", "infrastructure.database.port": 5432},
                    ),
                )

            self.assertEqual(res["status"], "ok")
            self.assertEqual(res["mode"], "draft")
            self.assertTrue(res["draft"])
            self.assertEqual(res["service_type"], "postgresql")
            self.assertIsInstance(res["latency_ms"], float)
            self.assertFalse(res["details"]["schema_ready"])
            self.assertEqual(res["details"]["schema_status"], "schema_not_ready")
            self.assertIsNone(res["details"]["revision"])
            self.assertIn("Schema", res["details"]["note"])
            self.assertTrue(closed)
            self.assertEqual(tx_readonly, [True])
            self.assertEqual(connect_calls[0]["host"], "172.18.0.22")
            self.assertEqual(connect_calls[0]["server_settings"], {"default_transaction_read_only": "on"})
            self.assertEqual(cd.latest_probes(), {})
            # Never leaks password in result
            self.assertNotIn("fixture-db-password", json.dumps(res, default=str))

    async def test_minio_milvus_mineru_and_provider_draft_probes_are_readonly_and_clean_up(self):
        env = {
            "MINIO_ACCESS_KEY": "fixture-ak",
            "MINIO_SECRET_KEY": "fixture-sk",
            "CDP_SETTINGS_PROBE_ALLOWED_HOSTS": "minio2:9000,milvus2:19530,mineru2:18080,local2:8080",
        }
        with TemporaryDirectory() as temp, patch.dict(os.environ, env, clear=True):
            _, runtime = _make_scratch_bundle(temp, environ=env)
            rev = system_settings.settings_revision(runtime)
            loop = asyncio.get_running_loop()
            dns = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("172.18.0.30", 8080))]

            # 1. MinIO: checks bucket_exists only, reports missing_buckets cleanly
            minio_calls: list[str] = []
            with patch.object(loop, "getaddrinfo", AsyncMock(return_value=dns)), patch(
                "minio.Minio.bucket_exists", side_effect=lambda b: (minio_calls.append(b) or (b != "missing-b")),
            ):
                res_minio = await cd.test_draft_connection(
                    runtime, "minio",
                    cd.DraftProbeRequest(
                        revision=rev,
                        changes={
                            "infrastructure.minio.endpoint": "minio2:9000",
                            "infrastructure.minio.bucket": "missing-b",
                        },
                    ),
                )
            self.assertEqual(res_minio["status"], "missing_buckets")
            self.assertEqual(res_minio["mode"], "draft")
            self.assertFalse(res_minio["details"]["buckets"]["missing-b"])
            self.assertIn("missing-b", minio_calls)

            # 2. Milvus: untrusted plaintext host blocked FIRST, then passes when explicitly added to trusted_http_hosts
            res_milvus_blocked = await cd.test_draft_connection(
                runtime, "milvus",
                cd.DraftProbeRequest(
                    revision=rev,
                    changes={"infrastructure.milvus.uri": "http://milvus2:19530"},
                ),
            )
            self.assertEqual(res_milvus_blocked["status"], "failed")
            self.assertEqual(res_milvus_blocked["error"], "SETTINGS_MILVUS_HOST_NOT_TRUSTED")

            milvus_closed = False

            class FakeMilvus:
                def __init__(self, **kwargs):
                    self.kwargs = kwargs

                def list_collections(self, timeout=4):
                    return ["c1", "c2"]

                def close(self):
                    nonlocal milvus_closed
                    milvus_closed = True

            with patch.object(loop, "getaddrinfo", AsyncMock(return_value=dns)), patch(
                "pymilvus.MilvusClient", FakeMilvus,
            ):
                res_milvus = await cd.test_draft_connection(
                    runtime, "milvus",
                    cd.DraftProbeRequest(
                        revision=rev,
                        changes={
                            "infrastructure.milvus.uri": "http://milvus2:19530",
                            "infrastructure.milvus.trusted_http_hosts": ["rag-llama-swap", "milvus-standalone", "milvus2"],
                        },
                    ),
                )
            self.assertEqual(res_milvus["status"], "ok")
            self.assertEqual(res_milvus["details"]["collections"], 2)
            self.assertTrue(milvus_closed)

            # 3. MinerU & Local Provider: GET /health & GET /models only (no parse/inference), redirects blocked
            seen_requests: list[tuple[str, str]] = []
            client_type = httpx.AsyncClient

            def handler(request: httpx.Request):
                seen_requests.append((request.method, request.url.path))
                if request.url.path == "/health":
                    return httpx.Response(200, json={"status": "healthy"})
                if request.url.path == "/v1/models":
                    return httpx.Response(200, json={"data": []})
                return httpx.Response(404)

            with patch.object(loop, "getaddrinfo", AsyncMock(return_value=dns)), patch(
                "app.services.connection_diagnostics.httpx.AsyncClient",
                lambda **kw: client_type(transport=httpx.MockTransport(handler), **kw),
            ):
                res_mineru = await cd.test_draft_connection(
                    runtime, "mineru",
                    cd.DraftProbeRequest(
                        revision=rev,
                        changes={"infrastructure.mineru.api_base_url": "http://mineru2:18080"},
                    ),
                )
                res_prov = await cd.test_draft_connection(
                    runtime, "provider.local",
                    cd.DraftProbeRequest(
                        revision=rev,
                        changes={"providers.providers.local.base_url": "http://local2:8080/v1"},
                    ),
                )
            self.assertEqual(res_mineru["status"], "ok")
            self.assertEqual(res_prov["status"], "ok")
            self.assertEqual(res_prov["details"]["check_type"], "non_inference_models_list")
            self.assertIn("Verify", res_prov["details"]["limitation"])
            self.assertEqual(seen_requests, [("GET", "/health"), ("GET", "/v1/models")])
            # Draft probes never pollute latest_probes()
            self.assertEqual(cd.latest_probes(), {})

    async def test_timeout_and_concurrent_lock(self):
        with TemporaryDirectory() as temp:
            _, runtime = _make_scratch_bundle(temp)
            rev = system_settings.settings_revision(runtime)
            loop = asyncio.get_running_loop()
            dns = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("172.18.0.40", 18080))]

            async def slow_handler(request):
                await asyncio.sleep(5)
                return httpx.Response(200)

            client_type = httpx.AsyncClient
            real_timeout = asyncio.timeout
            with patch.object(loop, "getaddrinfo", AsyncMock(return_value=dns)), patch(
                "app.services.connection_diagnostics.httpx.AsyncClient",
                lambda **kw: client_type(transport=httpx.MockTransport(slow_handler), **kw),
            ), patch("app.services.connection_diagnostics.asyncio.timeout", side_effect=lambda _: real_timeout(0.05)):
                res = await cd.test_draft_connection(
                    runtime, "mineru",
                    cd.DraftProbeRequest(revision=rev, changes={}),
                )
            self.assertEqual(res["status"], "failed")
            self.assertEqual(res["error"], "SETTINGS_PROBE_TIMEOUT")

            # Single-flight lock returns 409 SETTINGS_PROBE_IN_PROGRESS
            async with cd._LOCK:
                with self.assertRaisesRegex(DirectoryError, "SETTINGS_PROBE_IN_PROGRESS") as ctx:
                    await cd.test_draft_connection(
                        runtime, "mineru",
                        cd.DraftProbeRequest(revision=rev, changes={}),
                    )
                self.assertEqual(ctx.exception.status, 409)


class DraftProbeApiSecurityTests(unittest.TestCase):
    def test_auth_csrf_cache_control_and_current_vs_draft_endpoints(self):
        env = {
            "CDP_MODEL_ADMIN_ID": "ui2b-admin",
            "CDP_MODEL_ADMIN_TOKEN": TEST_ADMIN_TOKEN,
        }
        with TemporaryDirectory() as temp, patch.dict(os.environ, env, clear=False):
            _, runtime = _make_scratch_bundle(temp, environ=env)
            rev = system_settings.settings_revision(runtime)
            with patch("app.api.system_settings.get_config_bundle", return_value=runtime), patch(
                "app.api.model_management.get_settings", return_value=runtime.settings,
            ), human_client(app) as client:
                # 1. Unauthenticated -> 401
                unauth = client.post(
                    "/api/v1/settings/connections/mineru/draft",
                    json={"revision": rev, "changes": {}},
                    headers={"Origin": "https://testserver"},
                )
                self.assertEqual(unauth.status_code, 401)
                self.assertEqual(unauth.headers.get("cache-control"), "no-store")

                # Current management routes require an authenticated human SA.
                sign_in(client)

                # 3. Cross-origin CSRF blocked -> 403
                csrf = client.post(
                    "/api/v1/settings/connections/mineru/draft",
                    json={"revision": rev, "changes": {}},
                    headers={"Origin": "https://evil.example.com"},
                )
                self.assertEqual(csrf.status_code, 403)

                # 4. Same-origin draft probe succeeds with no-store & mode=draft
                with patch(
                    "app.services.connection_diagnostics._safe_get",
                    AsyncMock(return_value={"http_status": 200}),
                ):
                    ok = client.post(
                        "/api/v1/settings/connections/mineru/draft",
                        json={"revision": rev, "changes": {}},
                        headers={"Origin": "https://testserver", "Sec-Fetch-Site": "same-origin"},
                    )
                self.assertEqual(ok.status_code, 200)
                self.assertEqual(ok.headers.get("cache-control"), "no-store")
                body = ok.json()
                self.assertEqual(body["mode"], "draft")
                self.assertTrue(body["draft"])
                self.assertEqual(body["status"], "ok")
                self.assertEqual(cd.latest_probes(), {})

                # 5. GET /api/v1/settings/providers returns provider_kinds
                prov = client.get("/api/v1/settings/providers")
                self.assertEqual(prov.status_code, 200)
                self.assertEqual(prov.json()["provider_kinds"], {"local": "local", "cloud": "cloud", "deepseek": "cloud"})

                # 6. Raw unknown credential fields rejected by strict schema
                bad_cred = client.post(
                    "/api/v1/settings/connections/database/draft",
                    json={"revision": rev, "changes": {}, "password": "nope"},
                    headers={"Origin": "https://testserver", "Sec-Fetch-Site": "same-origin"},
                )
                self.assertEqual(bad_cred.status_code, 422)


if __name__ == "__main__":
    unittest.main()
