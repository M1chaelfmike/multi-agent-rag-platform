"""V4 S2 infrastructure, Docker configuration, CLI, and failure-scenario tests.

Uses synthetic credentials, temporary config directories, and mock transports.
Never reads host private .env files, never touches production services, and
never triggers real model probes.
"""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch
from uuid import uuid4

from fastapi import FastAPI
from fastapi.testclient import TestClient
import httpx
import yaml

from app.api.assets import router as assets_router
from app.core.config import (
    PROJECT_ROOT,
    Settings,
    clear_config_caches,
    get_config_bundle,
    get_settings,
)
from app.core.config_loader import (
    ConfigLoadError,
    ConfigSecretConflictError,
    ConfigValidationError,
    load_config,
    load_database_config,
    validate_role_requirements,
)
from app.core.config_summary import (
    build_config_summary,
    build_database_config_summary,
    compare_config_summaries,
)
from app.db.session import DatabaseManager
from app.db.settings import DatabaseSettings, get_database_settings
from app.services.legacy_artifact_storage import artifacts_bucket_for
from app.services.markdown_asset_processor import _resolve_base_url
from app.services.mineru_client import MinerUClient
from app.services.model_registry import catalog
from app.services.original_pdf_storage import make_minio_client, originals_bucket_for
from app.services.p5_index_preflight import load_p5_cli_settings, probe_milvus
from app.services.p5_vector_index import (
    collection_for,
    ensure_collection,
    get_milvus,
    stable_index_id,
    stable_vector_id,
    verify_milvus_rows,
)
from app.services.p5_vector_search import search_milvus

SYNTH_SECRETS = {
    "DATABASE_PASSWORD": "synth-s2-db-pass-701",
    "MINIO_ACCESS_KEY": "synth-s2-minio-ak-702",
    "MINIO_SECRET_KEY": "synth-s2-minio-sk-703",
    "CDP_MILVUS_TOKEN": "synth-s2-milvus-tok-704",
    "SILICONFLOW_API_KEY": "synth-s2-sf-key-705",
    "CDP_LOCAL_MODEL_API_KEY": "synth-s2-local-key-706",
    "CDP_EMBEDDING_API_KEY": "synth-s2-emb-key-707",
}


def _copy_config(target: Path) -> Path:
    dest = target / "config"
    shutil.copytree(PROJECT_ROOT / "config", dest)
    return dest


class S2PostgresMigrationTests(unittest.TestCase):
    def setUp(self) -> None:
        clear_config_caches()

    def tearDown(self) -> None:
        clear_config_caches()

    def test_postgres_pool_ssl_and_masked_dsn_in_yaml_and_legacy(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _copy_config(Path(tmp))
            overlay = cfg / "environments" / "altpg.yaml"
            overlay.write_text(
                'schema_version: "v4.s1"\n'
                "infrastructure:\n"
                "  database:\n"
                '    host: "alt-pg-host"\n'
                "    port: 15432\n"
                '    ssl_mode: "prefer"\n'
                "    pool:\n"
                "      size: 6\n"
                "      max_overflow: 4\n"
                "      timeout_seconds: 15\n"
                "      connect_timeout_seconds: 8\n",
                encoding="utf-8",
            )
            db_bundle = load_database_config(
                config_dir=cfg,
                profile="altpg",
                environ={"DATABASE_PASSWORD": SYNTH_SECRETS["DATABASE_PASSWORD"]},
            )
            db = db_bundle.database_settings
            self.assertEqual(db.DATABASE_HOST, "alt-pg-host")
            self.assertEqual(db.DATABASE_PORT, 15432)
            self.assertEqual(db.DATABASE_NAME, "document_rag")
            self.assertEqual(db.DATABASE_USER, "cdp_app")
            self.assertEqual(db.DATABASE_SSL_MODE, "prefer")
            self.assertEqual(db.DATABASE_POOL_SIZE, 6)
            self.assertEqual(db.DATABASE_MAX_OVERFLOW, 4)
            self.assertEqual(db.DATABASE_POOL_TIMEOUT_SECONDS, 15)
            self.assertEqual(db.DATABASE_CONNECT_TIMEOUT_SECONDS, 8)
            self.assertEqual(db.build_connect_args(), {"timeout": 8, "ssl": "prefer"})

            dsn = db.masked_dsn()
            self.assertIn("postgresql+asyncpg://cdp_app:***@alt-pg-host:15432/document_rag", dsn)
            self.assertNotIn(SYNTH_SECRETS["DATABASE_PASSWORD"], dsn)
            summary = build_database_config_summary(db_bundle)
            self.assertEqual(summary["database"]["ssl_mode"], "prefer")
            self.assertNotIn(SYNTH_SECRETS["DATABASE_PASSWORD"], json.dumps(summary))

            # Default empty ssl_mode leaves asyncpg connect_args untouched (timeout only).
            default_db = DatabaseSettings(_env_file=None, DATABASE_PASSWORD=SYNTH_SECRETS["DATABASE_PASSWORD"])
            self.assertEqual(default_db.build_connect_args(), {"timeout": 5})

            with patch("app.db.session.create_async_engine") as make_engine, \
                 patch("app.db.session.async_sessionmaker"):
                DatabaseManager(db)
            kwargs = make_engine.call_args.kwargs
            self.assertEqual(kwargs["connect_args"], {"timeout": 8, "ssl": "prefer"})
            self.assertEqual(kwargs["pool_size"], 6)
            self.assertEqual(kwargs["max_overflow"], 4)


class S2MinioAndAssetsMigrationTests(unittest.TestCase):
    def setUp(self) -> None:
        clear_config_caches()

    def tearDown(self) -> None:
        clear_config_caches()

    def test_minio_buckets_and_endpoint_from_yaml_and_env_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _copy_config(Path(tmp))
            (cfg / "environments" / "altminio.yaml").write_text(
                'schema_version: "v4.s1"\n'
                "infrastructure:\n"
                "  minio:\n"
                '    endpoint: "alt-minio-svc:19000"\n'
                "    secure: true\n"
                '    bucket: "alt-images-bucket"\n'
                '    originals_bucket: "alt-originals"\n'
                '    artifacts_bucket: "alt-artifacts"\n'
                '    public_base_url: "https://minio-public.example.local"\n',
                encoding="utf-8",
            )
            bundle = load_config(config_dir=cfg, profile="altminio", environ=SYNTH_SECRETS)
            s = bundle.settings
            self.assertEqual(s.MINIO_ENDPOINT, "alt-minio-svc:19000")
            self.assertTrue(s.MINIO_SECURE)
            self.assertEqual(s.MINIO_BUCKET, "alt-images-bucket")
            self.assertEqual(originals_bucket_for(s), "alt-originals")
            self.assertEqual(artifacts_bucket_for(s), "alt-artifacts")
            self.assertEqual(s.MINIO_PUBLIC_BASE_URL, "https://minio-public.example.local")
            self.assertEqual(bundle.field_sources["infrastructure.minio.endpoint"], "yaml:environments/altminio.yaml")

            # Explicit env override wins and records source.
            over = load_config(
                config_dir=cfg,
                profile="altminio",
                environ={
                    **SYNTH_SECRETS,
                    "CDP_MINIO_ORIGINALS_BUCKET": "override-originals",
                    "CDP_MINIO_ARTIFACTS_BUCKET": "override-artifacts",
                },
            )
            self.assertEqual(originals_bucket_for(over.settings), "override-originals")
            self.assertEqual(artifacts_bucket_for(over.settings), "override-artifacts")
            self.assertEqual(
                over.field_sources["infrastructure.minio.originals_bucket"],
                "env:CDP_MINIO_ORIGINALS_BUCKET",
            )

    def test_asset_proxy_uses_current_minio_endpoint_without_mutating_historical_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            batch_id = "a" * 32
            doc_id = "b" * 32
            sha = "c" * 64
            filename = f"{sha}.png"
            object_key = f"documents/{batch_id}/{doc_id}/images/{filename}"
            manifest_dir = data_dir / "mineru" / batch_id / doc_id
            manifest_dir.mkdir(parents=True)
            manifest_payload = {
                "batch_id": batch_id,
                "document_id": doc_id,
                "bucket": "complex-document-assets",
                "image_count": 1,
                "images": [{"source": "images/fig1.png", "object_key": object_key, "sha256": sha, "size_bytes": 4}],
            }
            manifest_path = manifest_dir / "minio_manifest.json"
            original_manifest_text = json.dumps(manifest_payload)
            manifest_path.write_text(original_manifest_text, encoding="utf-8")

            # Simulate migrated MinIO internal endpoint (different host/port) with same bucket/key.
            migrated_settings = Settings(
                _env_file=None,
                DATA_DIR=data_dir,
                MINIO_ENDPOINT="migrated-minio:19000",
                MINIO_SECURE=False,
                MINIO_ACCESS_KEY=SYNTH_SECRETS["MINIO_ACCESS_KEY"],
                MINIO_SECRET_KEY=SYNTH_SECRETS["MINIO_SECRET_KEY"],
                MINIO_BUCKET="complex-document-assets",
            )

            class FakeResp:
                def stream(self, size):
                    yield b"\x89PNG"
                def close(self):
                    pass
                def release_conn(self):
                    pass

            captured_endpoint = {}

            class FakeMinio:
                def get_object(self, bucket_name, object_name):
                    captured_endpoint["bucket"] = bucket_name
                    captured_endpoint["key"] = object_name
                    return FakeResp()

            app = FastAPI()
            app.include_router(assets_router, prefix="/api/v1")
            app.dependency_overrides[get_settings] = lambda: migrated_settings

            def _fake_factory(s):
                captured_endpoint["endpoint"] = s.MINIO_ENDPOINT
                return FakeMinio()

            with patch("app.api.assets.make_minio_client", side_effect=_fake_factory):
                client = TestClient(app)
                resp = client.get(f"/api/v1/assets/documents/{batch_id}/{doc_id}/images/{filename}")
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.content, b"\x89PNG")
            self.assertEqual(captured_endpoint["endpoint"], "migrated-minio:19000")
            self.assertEqual(captured_endpoint["bucket"], "complex-document-assets")
            self.assertEqual(captured_endpoint["key"], object_key)
            # Historical manifest stays untouched byte-for-byte.
            self.assertEqual(manifest_path.read_text(encoding="utf-8"), original_manifest_text)

            # Unconfigured / unavailable MinIO endpoint returns explicit 502.
            broken_settings = migrated_settings.model_copy(update={"MINIO_ENDPOINT": ""})
            app.dependency_overrides[get_settings] = lambda: broken_settings
            resp_err = TestClient(app).get(f"/api/v1/assets/documents/{batch_id}/{doc_id}/images/{filename}")
            self.assertEqual(resp_err.status_code, 502)

    def test_markdown_asset_processor_does_not_bypass_settings_via_os_environ(self):
        settings = Settings(_env_file=None, ASSET_BASE_URL="http://configured-origin:18888")
        with patch.dict(os.environ, {"ASSET_BASE_URL": "http://env-hijack:9999"}):
            self.assertEqual(_resolve_base_url(settings, None), "http://configured-origin:18888")
            self.assertEqual(_resolve_base_url(SimpleNamespace(), None), "http://127.0.0.1:18181")
            self.assertEqual(_resolve_base_url(settings, "http://explicit-arg:17777"), "http://explicit-arg:17777")


class S2MilvusMigrationTests(unittest.TestCase):
    def setUp(self) -> None:
        clear_config_caches()

    def tearDown(self) -> None:
        clear_config_caches()

    def test_milvus_timeout_and_grpc_uri_read_from_yaml(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _copy_config(Path(tmp))
            (cfg / "environments" / "altmilvus.yaml").write_text(
                'schema_version: "v4.s1"\n'
                "infrastructure:\n"
                "  milvus:\n"
                '    uri: "http://alt-milvus:29530"\n'
                "    timeout_seconds: 42.5\n"
                "    trusted_http_hosts:\n"
                '      - "alt-milvus"\n',
                encoding="utf-8",
            )
            with patch.dict(
                os.environ,
                {
                    "CDP_CONFIG_DIR": str(cfg),
                    "CDP_CONFIG_PROFILE": "altmilvus",
                    **SYNTH_SECRETS,
                },
                clear=True,
            ):
                clear_config_caches()
                s = get_settings()
                self.assertEqual(s.CDP_MILVUS_URI, "http://alt-milvus:29530")
                self.assertEqual(s.CDP_MILVUS_TIMEOUT_SECONDS, 42.5)
                with patch("pymilvus.MilvusClient") as mock_client:
                    get_milvus(s.CDP_MILVUS_URI, s.CDP_MILVUS_TOKEN.get_secret_value())
                mock_client.assert_called_once_with(
                    uri="http://alt-milvus:29530",
                    timeout=42.5,
                    token=SYNTH_SECRETS["CDP_MILVUS_TOKEN"],
                )

    def test_missing_milvus_collection_fails_explicitly_never_silently_creates(self):
        kb = uuid4()
        src = uuid4()
        idx = stable_index_id(kb, src)
        coll = collection_for("qwen3-embedding-0.6b", 1024)

        class MissingCollectionMilvus:
            def __init__(self):
                self.created = False
            def has_collection(self, name):
                return False
            def create_collection(self, **kwargs):
                self.created = True
                raise AssertionError("Must NEVER silently create missing collection")

        client = MissingCollectionMilvus()
        with self.assertRaisesRegex(ValueError, "P5_MILVUS_COLLECTION_NOT_FOUND"):
            search_milvus(
                client,
                kb_id=kb,
                indexes=[{"index_id": idx, "source_file_id": src, "document_id": uuid4()}],
                collection=coll,
                vector=[0.1] * 1024,
                top_k=5,
            )
        with self.assertRaisesRegex(ValueError, "P5_MILVUS_COLLECTION_NOT_FOUND"):
            verify_milvus_rows(client, {"index_id": str(idx), "collection_name": coll, "_chunks": []})
        with self.assertRaisesRegex(ValueError, "P5_MILVUS_COLLECTION_NOT_FOUND"):
            ensure_collection(client, coll, 1024, require_existing=True)
        self.assertFalse(client.created)


class S2MinerUMigrationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        clear_config_caches()

    def tearDown(self) -> None:
        clear_config_caches()

    async def test_mineru_http_timeouts_and_server_url_without_v1(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _copy_config(Path(tmp))
            (cfg / "environments" / "altmineru.yaml").write_text(
                'schema_version: "v4.s1"\n'
                "infrastructure:\n"
                "  mineru:\n"
                '    api_base_url: "http://alt-mineru:18088"\n'
                '    vlm_server_url: "http://alt-llama:8088"\n'
                "    http_timeout:\n"
                "      connect_seconds: 7.0\n"
                "      read_seconds: 111.0\n"
                "      write_seconds: 133.0\n"
                "      pool_seconds: 9.0\n"
                "providers:\n"
                "  local:\n"
                '    base_url: "http://alt-llama:8088/v1"\n',
                encoding="utf-8",
            )
            bundle = load_config(config_dir=cfg, profile="altmineru", environ=SYNTH_SECRETS)
            s = bundle.settings
            # Preserve intentional separation: MinerU uses root URL; model API uses /v1.
            self.assertEqual(s.MINERU_VLM_SERVER_URL, "http://alt-llama:8088")
            self.assertEqual(s.LLAMA_SWAP_BASE_URL, "http://alt-llama:8088/v1")
            self.assertEqual(s.MINERU_HTTP_CONNECT_TIMEOUT_SECONDS, 7.0)
            self.assertEqual(s.MINERU_HTTP_READ_TIMEOUT_SECONDS, 111.0)
            self.assertEqual(s.MINERU_HTTP_WRITE_TIMEOUT_SECONDS, 133.0)
            self.assertEqual(s.MINERU_HTTP_POOL_TIMEOUT_SECONDS, 9.0)

            async with MinerUClient(
                s,
                transport=httpx.MockTransport(lambda req: httpx.Response(200, json={"status": "healthy"})),
            ) as client:
                self.assertEqual(str(client.client.base_url), "http://alt-mineru:18088")
                self.assertEqual(client.client.timeout.connect, 7.0)
                self.assertEqual(client.client.timeout.read, 111.0)
                self.assertEqual(client.client.timeout.write, 133.0)
                self.assertEqual(client.client.timeout.pool, 9.0)
                self.assertEqual((await client.health())["status"], "healthy")


class S2DockerComposeAndSecurityTests(unittest.TestCase):
    def setUp(self) -> None:
        clear_config_caches()

    def tearDown(self) -> None:
        clear_config_caches()

    def test_compose_yaml_uses_readonly_config_mount_and_never_injects_legacy_defaults(self):
        compose = yaml.safe_load((PROJECT_ROOT / "tests" / "fixtures" / "compatibility" / "compose.yaml").read_text(encoding="utf-8"))
        x_app = compose["x-app"]
        env_map = x_app["environment"]

        # Explicit YAML Mode selection in compose.yaml
        self.assertEqual(env_map["CDP_CONFIG_MODE"], "${CDP_CONFIG_MODE:-yaml}")
        self.assertEqual(env_map["CDP_CONFIG_DIR"], "${CDP_CONFIG_DIR:-/app/config}")
        self.assertEqual(env_map["CDP_CONFIG_PROFILE"], "${CDP_CONFIG_PROFILE:-docker}")

        # Every non-secret connection & business env var MUST be null (pass-through only),
        # so Compose never injects default values that shadow YAML.
        must_be_passthrough = (
            "APP_HOST", "APP_PORT", "ASSET_BASE_URL", "DATA_DIR", "CDP_P3_EXECUTION_MODE",
            "DATABASE_HOST", "DATABASE_PORT", "DATABASE_NAME", "DATABASE_USER",
            "MINIO_ENDPOINT", "MINIO_SECURE", "MINIO_BUCKET",
            "CDP_MILVUS_URI", "CDP_P5_TRUSTED_HTTP_HOSTS",
            "MINERU_API_BASE_URL", "MINERU_BACKEND", "MINERU_VLM_SERVER_URL",
            "LLAMA_SWAP_BASE_URL", "VLM_API_BASE_URL", "VLM_MODEL",
            "DATABASE_PASSWORD", "MINIO_ACCESS_KEY", "MINIO_SECRET_KEY",
            "SILICONFLOW_API_KEY", "VLM_API_KEY",
            "DATABASE_PASSWORD_FILE", "SILICONFLOW_API_KEY_FILE", "CDP_SECRETS_DIR",
        )
        for key in must_be_passthrough:
            self.assertIn(key, env_map, f"Expected pass-through key {key} in compose.yaml")
            self.assertIsNone(env_map[key], f"compose.yaml must NOT hardcode default for {key}")

        # Config directory bind mount is read-only; data directory bind mount is preserved.
        volumes = x_app["volumes"]
        config_mount = next(v for v in volumes if v.get("target") == "/app/config")
        data_mount = next(v for v in volumes if v.get("target") == "/app/data")
        self.assertTrue(config_mount["read_only"])
        self.assertEqual(data_mount["target"], "/app/data")

        # MinerU third-party service env vars and volumes remain intact.
        mineru = compose["services"]["mineru"]
        self.assertEqual(mineru["environment"]["MINERU_API_MAX_CONCURRENT_REQUESTS"], "1")
        self.assertEqual(mineru["environment"]["MINERU_DEVICE_MODE"], "cpu")
        self.assertIn("mineru-cache:/mineru/cache", mineru["volumes"])
        self.assertIn("mineru-tasks:/mineru/tasks", mineru["volumes"])

    def test_compose_legacy_overlay_restores_v3_legacy_mode(self):
        legacy = yaml.safe_load((PROJECT_ROOT / "tests" / "fixtures" / "compatibility" / "compose.legacy.yaml").read_text(encoding="utf-8"))
        self.assertEqual(legacy["x-legacy-env"]["CDP_CONFIG_MODE"], "legacy")
        self.assertEqual(legacy["x-legacy-env"]["CDP_P3_EXECUTION_MODE"], "durable")
        self.assertEqual(legacy["x-legacy-env"]["DATABASE_NAME"], "document_rag")
        self.assertEqual(legacy["services"]["api"]["environment"]["CDP_CONFIG_MODE"], "legacy")
        self.assertEqual(legacy["services"]["worker"]["environment"]["CDP_CONFIG_MODE"], "legacy")

    def test_dockerignore_allows_public_yaml_and_excludes_secrets_and_local_overrides(self):
        lines = [
            line.strip()
            for line in (PROJECT_ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        self.assertIn("!config/*.yaml", lines)
        self.assertIn("!config/environments/*.yaml", lines)
        for excluded in (
            "config/local.yaml",
            "config/*.local.yaml",
            "config/environments/*.local.yaml",
            "**/*.secret",
            "secrets/",
            "**/.env*",
        ):
            self.assertIn(excluded, lines)

    def test_docker_yaml_mode_with_only_secrets_keeps_all_non_secret_sources_in_yaml(self):
        # Simulates the exact container environment produced by compose.yaml when
        # .env.docker.secrets.local sets ONLY secrets (no legacy connection defaults).
        container_env = {
            "CDP_CONFIG_MODE": "yaml",
            "CDP_CONFIG_DIR": str(PROJECT_ROOT / "config"),
            "CDP_CONFIG_PROFILE": "docker",
            "DATABASE_PASSWORD": SYNTH_SECRETS["DATABASE_PASSWORD"],
            "MINIO_ACCESS_KEY": SYNTH_SECRETS["MINIO_ACCESS_KEY"],
            "MINIO_SECRET_KEY": SYNTH_SECRETS["MINIO_SECRET_KEY"],
            "SILICONFLOW_API_KEY": SYNTH_SECRETS["SILICONFLOW_API_KEY"],
        }
        bundle = load_config(environ=container_env)
        self.assertEqual(bundle.mode, "yaml")
        self.assertEqual(bundle.profile, "docker")
        self.assertEqual(bundle.execution_mode, "durable")
        for dotted in (
            "infrastructure.database.host",
            "infrastructure.minio.endpoint",
            "infrastructure.milvus.uri",
            "infrastructure.mineru.api_base_url",
            "infrastructure.mineru.vlm_server_url",
            "providers.providers.local.base_url",
            "processing.execution_mode",
        ):
            self.assertTrue(
                bundle.field_sources[dotted].startswith("yaml:"),
                f"Expected YAML source for {dotted}, got {bundle.field_sources.get(dotted)}",
            )


class S2CliAndFailureScenarioTests(unittest.TestCase):
    def setUp(self) -> None:
        clear_config_caches()

    def tearDown(self) -> None:
        clear_config_caches()

    def test_p5_cli_settings_read_yaml_docker_profile_and_support_legacy_env_override(self):
        yaml_env = {
            "CDP_CONFIG_MODE": "yaml",
            "CDP_CONFIG_DIR": str(PROJECT_ROOT / "config"),
            "CDP_CONFIG_PROFILE": "docker",
            **SYNTH_SECRETS,
        }
        p5 = load_p5_cli_settings(environ=yaml_env)
        self.assertEqual(p5.CDP_MILVUS_URI, "http://milvus-standalone:19530")
        self.assertEqual(p5.CDP_MILVUS_TOKEN.get_secret_value(), SYNTH_SECRETS["CDP_MILVUS_TOKEN"])
        self.assertEqual(p5.CDP_EMBEDDING_BASE_URL, "http://rag-llama-swap:8080/v1")
        self.assertEqual(p5.CDP_EMBEDDING_MODEL, "qwen3-embedding-0.6b")
        self.assertEqual(p5.CDP_EMBEDDING_API_KEY.get_secret_value(), SYNTH_SECRETS["CDP_EMBEDDING_API_KEY"])

        # Explicit legacy CLI env override still works.
        over = load_p5_cli_settings(
            environ={
                **yaml_env,
                "CDP_EMBEDDING_BASE_URL": "http://alt-emb:9191/v1",
                "CDP_EMBEDDING_MODEL": "custom-emb",
            }
        )
        self.assertEqual(over.CDP_EMBEDDING_BASE_URL, "http://alt-emb:9191/v1")
        self.assertEqual(over.CDP_EMBEDDING_MODEL, "custom-emb")

    def test_second_deployment_profile_switches_all_infra_without_code_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _copy_config(Path(tmp))
            (cfg / "environments" / "second_env.yaml").write_text(
                'schema_version: "v4.s1"\n'
                "infrastructure:\n"
                "  api:\n"
                '    host: "0.0.0.0"\n'
                "    port: 18282\n"
                '    asset_base_url: "http://127.0.0.1:28282"\n'
                "  storage:\n"
                '    data_dir: "/srv/cdp-alt/data"\n'
                "  database:\n"
                '    host: "pg-second"\n'
                "    port: 5433\n"
                "  minio:\n"
                '    endpoint: "minio-second:9009"\n'
                '    bucket: "second-images"\n'
                '    originals_bucket: "second-originals"\n'
                '    artifacts_bucket: "second-artifacts"\n'
                "  milvus:\n"
                '    uri: "http://milvus-second:19539"\n'
                "    timeout_seconds: 25.0\n"
                "    trusted_http_hosts:\n"
                '      - "milvus-second"\n'
                '      - "llama-second"\n'
                "  mineru:\n"
                '    api_base_url: "http://mineru-second:18089"\n'
                '    vlm_server_url: "http://llama-second:8089"\n'
                "providers:\n"
                "  local:\n"
                '    base_url: "http://llama-second:8089/v1"\n'
                "processing:\n"
                '  execution_mode: "durable"\n',
                encoding="utf-8",
            )
            bundle = load_config(config_dir=cfg, profile="second_env", environ=SYNTH_SECRETS)
            self.assertEqual(bundle.database_settings.DATABASE_HOST, "pg-second")
            self.assertEqual(bundle.database_settings.DATABASE_PORT, 5433)
            self.assertEqual(bundle.settings.MINIO_ENDPOINT, "minio-second:9009")
            self.assertEqual(bundle.settings.MINIO_ORIGINALS_BUCKET, "second-originals")
            self.assertEqual(bundle.settings.MINIO_ARTIFACTS_BUCKET, "second-artifacts")
            self.assertEqual(bundle.settings.CDP_MILVUS_URI, "http://milvus-second:19539")
            self.assertEqual(bundle.settings.MINERU_API_BASE_URL, "http://mineru-second:18089")
            self.assertEqual(bundle.settings.APP_PORT, 18282)
            self.assertEqual(bundle.settings.DATA_DIR, Path("/srv/cdp-alt/data"))
            api_sum = build_config_summary(bundle, role="api")
            worker_sum = build_config_summary(bundle, role="worker")
            self.assertTrue(compare_config_summaries(api_sum, worker_sum)["consistent"])

    def test_unreadable_config_dir_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _copy_config(Path(tmp))
            with patch.object(Path, "iterdir", side_effect=PermissionError("denied")):
                with self.assertRaisesRegex(ConfigLoadError, "not readable"):
                    load_config(config_dir=cfg, environ={})

    def test_p3_retry_exhausted_run_honors_yaml_durable_mode(self):
        import importlib.util
        path = PROJECT_ROOT / "scripts" / "p3_retry_exhausted_run.py"
        spec = importlib.util.spec_from_file_location("p3_retry_exhausted_s2", path)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        src = path.read_text(encoding="utf-8")
        self.assertIn("get_execution_mode()", src)
        self.assertNotIn("os.getenv('CDP_P3_EXECUTION_MODE'", src)

    def test_v1_model_snapshots_remain_identical_between_legacy_and_yaml(self):
        env_base = {
            "DATABASE_PASSWORD": SYNTH_SECRETS["DATABASE_PASSWORD"],
            "MINIO_ACCESS_KEY": SYNTH_SECRETS["MINIO_ACCESS_KEY"],
            "MINIO_SECRET_KEY": SYNTH_SECRETS["MINIO_SECRET_KEY"],
            "CDP_LOCAL_MODEL_API_KEY": SYNTH_SECRETS["CDP_LOCAL_MODEL_API_KEY"],
            "CDP_EMBEDDING_API_KEY": SYNTH_SECRETS["CDP_EMBEDDING_API_KEY"],
        }
        yaml_bundle = load_config(
            config_dir=PROJECT_ROOT / "config",
            profile="docker",
            environ={**env_base, "SILICONFLOW_API_KEY": SYNTH_SECRETS["SILICONFLOW_API_KEY"]},
        )
        legacy_bundle = load_config(
            mode="legacy",
            environ={
                **env_base,
                "VLM_API_KEY": SYNTH_SECRETS["SILICONFLOW_API_KEY"],
                "VLM_MODEL": "Qwen/Qwen3.8-27B",
                "LLAMA_SWAP_BASE_URL": "http://rag-llama-swap:8080/v1",
                "CDP_P5_TRUSTED_HTTP_HOSTS": "rag-llama-swap,milvus-standalone",
            },
            env_file=None,
        )
        self.assertEqual(
            [m.snapshot() for m in catalog(legacy_bundle.settings)],
            [m.snapshot() for m in catalog(yaml_bundle.settings)],
        )


if __name__ == "__main__":
    unittest.main()
