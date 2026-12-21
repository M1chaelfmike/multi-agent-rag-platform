"""V4 S1 unified configuration foundation, secret management, and V3 equivalence tests.

All tests use synthetic credentials and isolated temp directories. Never reads
private host .env files or triggers network/model probes.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch
import urllib.request

from dotenv import dotenv_values
from fastapi.testclient import TestClient
import httpx
from pydantic import SecretStr

from app.core.config import (
    PROJECT_ROOT,
    Settings,
    clear_config_caches,
    get_config_summary,
    get_settings,
)
from app.core.config_loader import (
    ConfigLoadError,
    ConfigSecretConflictError,
    ConfigValidationError,
    deep_merge,
    load_config,
    load_database_config,
    validate_role_requirements,
)
from app.core.config_summary import (
    build_config_summary,
    build_database_config_summary,
    compare_config_summaries,
)
from app.db.settings import DatabaseSettings, get_database_settings
from app.services.model_registry import catalog, select_model
from app.services.p3_execution_switch import get_execution_mode
from app.services.p5_index_preflight import validate_service_uri

SYNTHETIC_SECRETS = {
    "DATABASE_PASSWORD": "synth-db-pass-991-not-real",
    "MINIO_ACCESS_KEY": "synth-minio-ak-992-not-real",
    "MINIO_SECRET_KEY": "synth-minio-sk-993-not-real",
    "CDP_MILVUS_TOKEN": "synth-milvus-tok-994-not-real",
    "SILICONFLOW_API_KEY": "synth-sf-key-995-not-real",
    "CDP_CLOUD_RETRIEVAL_API_KEY": "synth-cloud-ret-996-not-real",
    "CDP_LOCAL_MODEL_API_KEY": "synth-local-key-997-not-real",
    "CDP_EMBEDDING_API_KEY": "synth-local-emb-998-not-real",
}


def _copy_repo_config(target: Path) -> Path:
    dest = target / "config"
    shutil.copytree(PROJECT_ROOT / "config", dest)
    return dest


class S1ConfigLoaderTests(unittest.TestCase):
    def setUp(self) -> None:
        clear_config_caches()

    def tearDown(self) -> None:
        clear_config_caches()

    # ---------- Legacy Mode & YAML Mode Selection ----------

    def test_legacy_mode_default_preserves_v3_defaults(self):
        bundle = load_config(environ={}, env_file=None)
        self.assertEqual(bundle.mode, "legacy")
        self.assertEqual(bundle.schema_version, "v3-legacy")
        self.assertEqual(bundle.profile, "legacy")
        self.assertEqual(bundle.execution_mode, "legacy")
        self.assertEqual(bundle.settings.MINERU_BACKEND, "pipeline")
        self.assertEqual(bundle.settings.MINERU_TASK_TIMEOUT_SECONDS, 900.0)
        self.assertEqual(bundle.settings.VLM_MODEL, "qwen3.5-4b")
        self.assertEqual(bundle.settings.VLM_TIMEOUT_SECONDS, 120.0)
        self.assertEqual(bundle.settings.MINIO_ENDPOINT, "")
        self.assertEqual(bundle.database_settings.DATABASE_NAME, "document_rag")

    def test_explicit_legacy_mode_ignores_config_dir_with_warning(self):
        bundle = load_config(
            environ={
                "CDP_CONFIG_MODE": "legacy",
                "CDP_CONFIG_DIR": str(PROJECT_ROOT / "config"),
            },
            env_file=None,
        )
        self.assertEqual(bundle.mode, "legacy")
        self.assertTrue(any("CDP_CONFIG_MODE" in w for w in bundle.compatibility_warnings))

    def test_invalid_config_mode_fails_closed(self):
        with self.assertRaises(ConfigValidationError):
            load_config(environ={"CDP_CONFIG_MODE": "auto-magic"})

    def test_explicit_missing_config_dir_never_falls_back_to_legacy(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "does-not-exist"
            with self.assertRaises(ConfigLoadError):
                load_config(environ={"CDP_CONFIG_DIR": str(missing)})
            with self.assertRaises(ConfigLoadError):
                load_database_config(environ={"CDP_CONFIG_DIR": str(missing)})

    def test_yaml_mode_missing_required_file_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _copy_repo_config(Path(tmp))
            (cfg / "providers.yaml").unlink()
            with self.assertRaisesRegex(ConfigLoadError, "providers.yaml"):
                load_config(config_dir=cfg, environ={})

    def test_yaml_mode_missing_profile_file_fails_closed(self):
        with self.assertRaisesRegex(ConfigLoadError, "environments/staging.yaml"):
            load_config(config_dir=PROJECT_ROOT / "config", profile="staging", environ={})

    def test_yaml_mode_invalid_profile_path_traversal_rejected(self):
        with self.assertRaises(ConfigValidationError):
            load_config(config_dir=PROJECT_ROOT / "config", profile="../infrastructure", environ={})

    # ---------- Safe YAML, Duplicate Keys, Unknown Fields, Type Errors ----------

    def test_malformed_yaml_fails_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _copy_repo_config(Path(tmp))
            (cfg / "processing.yaml").write_text("execution_mode: [unterminated\n", encoding="utf-8")
            with self.assertRaisesRegex(ConfigLoadError, "Invalid YAML"):
                load_config(config_dir=cfg, environ={})

    def test_unsafe_python_yaml_tag_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _copy_repo_config(Path(tmp))
            (cfg / "processing.yaml").write_text(
                'schema_version: "v4.s1"\n'
                'execution_mode: !!python/object/apply:os.system ["echo should-not-run"]\n',
                encoding="utf-8",
            )
            with self.assertRaises(ConfigLoadError):
                load_config(config_dir=cfg, environ={})

    def test_duplicate_yaml_keys_rejected_at_any_depth(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _copy_repo_config(Path(tmp))
            original = (cfg / "providers.yaml").read_text(encoding="utf-8")
            duplicated = original + "\n  local:\n    display_name: Dup\n"
            (cfg / "providers.yaml").write_text(duplicated, encoding="utf-8")
            with self.assertRaisesRegex(ConfigLoadError, "Duplicate YAML key 'local'"):
                load_config(config_dir=cfg, environ={})

    def test_unknown_yaml_field_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _copy_repo_config(Path(tmp))
            text = (cfg / "processing.yaml").read_text(encoding="utf-8")
            (cfg / "processing.yaml").write_text(text + "\nunknown_extra_flag: true\n", encoding="utf-8")
            with self.assertRaisesRegex(ConfigValidationError, "unknown_extra_flag"):
                load_config(config_dir=cfg, environ={})

    def test_raw_secret_key_in_yaml_rejected_without_leaking_value(self):
        secret_canary = "sk-raw-yaml-leak-test-0001"
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _copy_repo_config(Path(tmp))
            text = (cfg / "infrastructure.yaml").read_text(encoding="utf-8")
            text = text.replace(
                'password_secret_ref: "DATABASE_PASSWORD"',
                f'password_secret_ref: "DATABASE_PASSWORD"\n  password: "{secret_canary}"',
            )
            (cfg / "infrastructure.yaml").write_text(text, encoding="utf-8")
            with self.assertRaises(ConfigValidationError) as ctx:
                load_config(config_dir=cfg, environ={})
            self.assertNotIn(secret_canary, str(ctx.exception))
            self.assertIn("database.password", str(ctx.exception))

    def test_raw_secret_pasted_into_secret_ref_rejected_without_echoing_value(self):
        secret_canary = "sk-accidentally-pasted-into-ref-999"
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _copy_repo_config(Path(tmp))
            text = (cfg / "infrastructure.yaml").read_text(encoding="utf-8")
            text = text.replace('password_secret_ref: "DATABASE_PASSWORD"', f'password_secret_ref: "{secret_canary}"')
            (cfg / "infrastructure.yaml").write_text(text, encoding="utf-8")
            with self.assertRaises(ConfigValidationError) as ctx:
                load_config(config_dir=cfg, environ={})
            self.assertNotIn(secret_canary, str(ctx.exception))

    def test_schema_validation_catches_bad_port_url_timeout_mode_and_db_name(self):
        cases = [
            ("infrastructure.yaml", "port: 18181", "port: 70000"),
            ("infrastructure.yaml", 'name: "document_rag"', 'name: "other_database"'),
            ("infrastructure.yaml", 'uri: "http://127.0.0.1:19530"', 'uri: "http://user:pass@127.0.0.1:19530"'),
            ("processing.yaml", 'execution_mode: "legacy"', 'execution_mode: "invalid"'),
            ("processing.yaml", "task_timeout_seconds: 3600.0", "task_timeout_seconds: -10"),
            ("providers.yaml", 'base_url: "https://api.siliconflow.cn/v1"', 'base_url: "http://api.siliconflow.cn/v1"'),
        ]
        for filename, old, new in cases:
            with self.subTest(filename=filename, new=new), tempfile.TemporaryDirectory() as tmp:
                cfg = _copy_repo_config(Path(tmp))
                target = cfg / filename
                target.write_text(target.read_text(encoding="utf-8").replace(old, new, 1), encoding="utf-8")
                with self.assertRaises(ConfigValidationError) as ctx:
                    load_config(config_dir=cfg, environ={})
                self.assertNotIn("pass@", str(ctx.exception))

    def test_env_var_type_conversion_failure_is_sanitized(self):
        bad_canary = "definitely-not-an-int-secretlike"
        with self.assertRaises(ConfigValidationError) as ctx:
            load_config(
                config_dir=PROJECT_ROOT / "config",
                environ={"APP_PORT": bad_canary},
            )
        self.assertIn("APP_PORT", str(ctx.exception))
        self.assertNotIn(bad_canary, str(ctx.exception))

    # ---------- Deep Merge Semantics ----------

    def test_deep_merge_preserves_siblings_replaces_lists_and_rejects_type_mismatch(self):
        base = {
            "database": {"host": "127.0.0.1", "port": 5432, "pool": {"size": 3, "max_overflow": 2}},
            "trusted_http_hosts": ["alpha", "beta"],
        }
        overlay = {
            "database": {"host": "pg-docker", "pool": {"size": 6}},
            "trusted_http_hosts": ["gamma"],
        }
        merged = deep_merge(base, overlay)
        self.assertEqual(merged["database"]["host"], "pg-docker")
        self.assertEqual(merged["database"]["port"], 5432)
        self.assertEqual(merged["database"]["pool"], {"size": 6, "max_overflow": 2})
        self.assertEqual(merged["trusted_http_hosts"], ["gamma"])

        with self.assertRaises(ConfigLoadError):
            deep_merge({"database": {"host": "127.0.0.1"}}, {"database": "not-a-dict"})

    # ---------- Precedence & New vs Legacy Env Conflicts ----------

    def test_full_precedence_and_new_vs_legacy_env_conflict_warning(self):
        env = {
            "APP_PORT": "19001",
            "CDP_APP_PORT": "19002",
            "CDP_P3_EXECUTION_MODE": "legacy",
            "CDP_EXECUTION_MODE": "durable",
        }
        bundle = load_config(
            config_dir=PROJECT_ROOT / "config",
            profile="native",
            environ=env,
        )
        self.assertEqual(bundle.settings.APP_PORT, 19002)
        self.assertEqual(bundle.execution_mode, "durable")
        self.assertEqual(bundle.field_sources["infrastructure.api.port"], "env:CDP_APP_PORT")
        self.assertEqual(bundle.field_sources["processing.execution_mode"], "env:CDP_EXECUTION_MODE")
        joined_warnings = " | ".join(bundle.compatibility_warnings)
        self.assertIn("APP_PORT", joined_warnings)
        self.assertIn("CDP_APP_PORT", joined_warnings)
        self.assertNotIn("19001", joined_warnings)
        self.assertNotIn("19002", joined_warnings)

        # Layer 6 explicit override beats both YAML and new env var.
        overridden = load_config(
            config_dir=PROJECT_ROOT / "config",
            profile="native",
            environ=env,
            overrides={"APP_PORT": 19999, "processing.execution_mode": "legacy"},
        )
        self.assertEqual(overridden.settings.APP_PORT, 19999)
        self.assertEqual(overridden.execution_mode, "legacy")
        self.assertEqual(overridden.field_sources["infrastructure.api.port"], "override")

    # ---------- Secret Injection, Files, Conflicts, Provider Availability ----------

    def test_secret_file_and_secrets_dir_injection(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db_pw_file = tmp_path / "db_password.txt"
            db_pw_file.write_text("synth-file-db-pass-101\n", encoding="utf-8")
            sec_dir = tmp_path / "secrets"
            sec_dir.mkdir()
            (sec_dir / "SILICONFLOW_API_KEY").write_text("synth-dir-sf-key-202\r\n", encoding="utf-8")

            bundle = load_config(
                config_dir=PROJECT_ROOT / "config",
                environ={
                    "DATABASE_PASSWORD_FILE": str(db_pw_file),
                    "CDP_SECRETS_DIR": str(sec_dir),
                },
            )
            self.assertEqual(bundle.database_settings.DATABASE_PASSWORD.get_secret_value(), "synth-file-db-pass-101")
            self.assertEqual(bundle.settings.VLM_API_KEY.get_secret_value(), "synth-dir-sf-key-202")
            self.assertEqual(bundle.secret_statuses["infrastructure.database.password"].source_kind, "file")
            self.assertEqual(bundle.secret_statuses["providers.cloud.auth"].source_kind, "secrets_dir")
            self.assertTrue(bundle.provider_statuses["cloud"].available)

    def test_secret_conflict_env_vs_file_fails_closed_without_leaking(self):
        val_a = "synth-conflict-env-AAA-777"
        val_b = "synth-conflict-file-BBB-888"
        with tempfile.TemporaryDirectory() as tmp:
            pw_file = Path(tmp) / "pw.txt"
            pw_file.write_text(val_b, encoding="utf-8")
            with self.assertRaises(ConfigSecretConflictError) as ctx:
                load_config(
                    config_dir=PROJECT_ROOT / "config",
                    environ={
                        "DATABASE_PASSWORD": val_a,
                        "DATABASE_PASSWORD_FILE": str(pw_file),
                    },
                )
            msg = str(ctx.exception)
            self.assertIn("infrastructure.database.password", msg)
            self.assertNotIn(val_a, msg)
            self.assertNotIn(val_b, msg)

    def test_secret_conflict_legacy_vs_new_env_fails_closed_without_leaking(self):
        legacy_val = "synth-legacy-vlm-key-111"
        new_val = "synth-new-sf-key-222"
        with self.assertRaises(ConfigSecretConflictError) as ctx:
            load_config(
                config_dir=PROJECT_ROOT / "config",
                environ={
                    "VLM_API_KEY": legacy_val,
                    "SILICONFLOW_API_KEY": new_val,
                },
            )
        msg = str(ctx.exception)
        self.assertIn("providers.cloud.auth", msg)
        self.assertNotIn(legacy_val, msg)
        self.assertNotIn(new_val, msg)

    def test_disabled_and_optional_providers_missing_keys_behave_correctly(self):
        bundle = load_config(config_dir=PROJECT_ROOT / "config", environ={})
        # deepseek is disabled -> no key required, clearly marked disabled
        self.assertFalse(bundle.provider_statuses["deepseek"].enabled)
        self.assertFalse(bundle.provider_statuses["deepseek"].available)
        self.assertEqual(bundle.provider_statuses["deepseek"].availability_reason, "provider_disabled")
        # cloud is enabled but missing credentials -> marked unavailable, load still succeeds
        self.assertTrue(bundle.provider_statuses["cloud"].enabled)
        self.assertFalse(bundle.provider_statuses["cloud"].available)
        self.assertEqual(bundle.provider_statuses["cloud"].availability_reason, "missing_credentials")
        # local has auth.optional=true -> available without key
        self.assertTrue(bundle.provider_statuses["local"].enabled)
        self.assertTrue(bundle.provider_statuses["local"].available)
        self.assertIsNone(bundle.provider_statuses["local"].availability_reason)

    def test_required_infrastructure_secret_missing_fails_for_role(self):
        bundle = load_config(config_dir=PROJECT_ROOT / "config", profile="docker", environ={})
        with self.assertRaisesRegex(ConfigValidationError, "DATABASE_PASSWORD"):
            validate_role_requirements(bundle, "worker")
        with self.assertRaisesRegex(ConfigValidationError, "DATABASE_PASSWORD"):
            validate_role_requirements(bundle, "api")
        with self.assertRaisesRegex(ConfigValidationError, "DATABASE_PASSWORD"):
            validate_role_requirements(bundle, "alembic")

        # Native/legacy API does not require DB password up front.
        native_bundle = load_config(config_dir=PROJECT_ROOT / "config", profile="native", environ={})
        validate_role_requirements(native_bundle, "api")

    # ---------- CWD Independence & Caching ----------

    def test_config_loading_is_independent_of_working_directory(self):
        before = load_config(environ={"CDP_CONFIG_DIR": "config", "CDP_CONFIG_PROFILE": "native"})
        before_summary = build_config_summary(before, role="api")
        original_cwd = Path.cwd()
        with tempfile.TemporaryDirectory() as tmp:
            try:
                os.chdir(tmp)
                after = load_config(environ={"CDP_CONFIG_DIR": "config", "CDP_CONFIG_PROFILE": "native"})
                after_summary = build_config_summary(after, role="api")
            finally:
                os.chdir(original_cwd)
        self.assertEqual(before.settings.DATA_DIR, after.settings.DATA_DIR)
        self.assertEqual(before_summary["shared_config_digest"], after_summary["shared_config_digest"])

    def test_settings_and_database_settings_caching_and_clear(self):
        with patch.dict(
            os.environ,
            {"CDP_CONFIG_DIR": str(PROJECT_ROOT / "config"), "CDP_CONFIG_PROFILE": "docker", "APP_PORT": "18222"},
            clear=True,
        ):
            clear_config_caches()
            first = get_settings()
            second = get_settings()
            self.assertIs(first, second)
            self.assertEqual(first.APP_PORT, 18222)
            db1 = get_database_settings()
            db2 = get_database_settings()
            self.assertIs(db1, db2)
            self.assertEqual(db1.DATABASE_HOST, "agent-infra-postgres-1")

        with patch.dict(
            os.environ,
            {"CDP_CONFIG_DIR": str(PROJECT_ROOT / "config"), "CDP_CONFIG_PROFILE": "native", "APP_PORT": "18333"},
            clear=True,
        ):
            clear_config_caches()
            refreshed = get_settings()
            self.assertEqual(refreshed.APP_PORT, 18333)
            self.assertEqual(get_database_settings().DATABASE_HOST, "127.0.0.1")

    # ---------- Sanitized Summary, Secret Non-Leakage, Digest Independence ----------

    def test_summary_never_leaks_secrets_and_digest_ignores_secret_rotation(self):
        bundle_a = load_config(
            config_dir=PROJECT_ROOT / "config",
            profile="docker",
            environ=SYNTHETIC_SECRETS,
        )
        rotated_secrets = {k: f"{v}-rotated" for k, v in SYNTHETIC_SECRETS.items()}
        bundle_b = load_config(
            config_dir=PROJECT_ROOT / "config",
            profile="docker",
            environ=rotated_secrets,
        )
        summary_a = build_config_summary(bundle_a, role="api")
        summary_b = build_config_summary(bundle_b, role="api")
        db_bundle = load_database_config(
            config_dir=PROJECT_ROOT / "config",
            profile="docker",
            environ=SYNTHETIC_SECRETS,
        )
        db_summary = build_database_config_summary(db_bundle)

        serialized = json.dumps([summary_a, summary_b, db_summary, bundle_a.database_settings.safe_summary()])
        for secret_val in (*SYNTHETIC_SECRETS.values(), *rotated_secrets.values()):
            self.assertNotIn(secret_val, serialized)

        # Rotating secret values must not alter the non-secret shared config digest.
        self.assertEqual(summary_a["shared_config_digest"], summary_b["shared_config_digest"])

    # ---------- V3 Native & Docker Equivalence ----------

    def test_v3_native_equivalence_between_legacy_env_example_and_yaml_native(self):
        template = {
            k: v for k, v in dotenv_values(PROJECT_ROOT / "tests" / "fixtures" / "compatibility" / ".env.example", encoding="utf-8").items()
            if isinstance(k, str) and v is not None
        }
        legacy_env = {
            **template,
            "DATABASE_PASSWORD": SYNTHETIC_SECRETS["DATABASE_PASSWORD"],
            "MINIO_ACCESS_KEY": SYNTHETIC_SECRETS["MINIO_ACCESS_KEY"],
            "MINIO_SECRET_KEY": SYNTHETIC_SECRETS["MINIO_SECRET_KEY"],
            "VLM_API_KEY": SYNTHETIC_SECRETS["SILICONFLOW_API_KEY"],
        }
        yaml_env = {
            "DATABASE_PASSWORD": SYNTHETIC_SECRETS["DATABASE_PASSWORD"],
            "MINIO_ACCESS_KEY": SYNTHETIC_SECRETS["MINIO_ACCESS_KEY"],
            "MINIO_SECRET_KEY": SYNTHETIC_SECRETS["MINIO_SECRET_KEY"],
            "SILICONFLOW_API_KEY": SYNTHETIC_SECRETS["SILICONFLOW_API_KEY"],
        }
        legacy_bundle = load_config(mode="legacy", environ=legacy_env, env_file=None)
        yaml_bundle = load_config(
            config_dir=PROJECT_ROOT / "config",
            profile="native",
            environ=yaml_env,
        )

        compared_settings = (
            "APP_NAME", "APP_HOST", "APP_PORT", "ASSET_BASE_URL", "DATA_DIR",
            "MAX_FILES_PER_BATCH", "MAX_FILE_SIZE_MB",
            "MINERU_API_BASE_URL", "MINERU_BACKEND", "MINERU_VLM_SERVER_URL",
            "MINERU_POLL_INTERVAL_SECONDS", "MINERU_TASK_TIMEOUT_SECONDS", "MINERU_MAX_CONCURRENT",
            "VLM_API_BASE_URL", "VLM_MODEL", "VLM_TIMEOUT_SECONDS", "VLM_MAX_CONCURRENCY", "VLM_MAX_RETRIES",
            "LLAMA_SWAP_BASE_URL", "CDP_LOCAL_VLM_MODEL", "EMBEDDING_MODEL", "RERANK_MODEL",
            "CDP_MILVUS_URI", "CDP_CLOUD_RETRIEVAL_URL", "CDP_CLOUD_EMBEDDING_MODEL",
            "CDP_CLOUD_EMBEDDING_DIM", "CDP_CLOUD_RERANK_MODEL",
            "MINIO_ENDPOINT", "MINIO_SECURE", "MINIO_BUCKET", "MINIO_PUBLIC_BASE_URL",
        )
        for field_name in compared_settings:
            self.assertEqual(
                getattr(legacy_bundle.settings, field_name),
                getattr(yaml_bundle.settings, field_name),
                f"Native equivalence mismatch on Settings.{field_name}",
            )

        compared_db = (
            "DATABASE_HOST", "DATABASE_PORT", "DATABASE_NAME", "DATABASE_USER",
            "DATABASE_POOL_SIZE", "DATABASE_MAX_OVERFLOW",
            "DATABASE_POOL_TIMEOUT_SECONDS", "DATABASE_CONNECT_TIMEOUT_SECONDS",
        )
        for field_name in compared_db:
            self.assertEqual(
                getattr(legacy_bundle.database_settings, field_name),
                getattr(yaml_bundle.database_settings, field_name),
                f"Native equivalence mismatch on DatabaseSettings.{field_name}",
            )
        self.assertEqual(legacy_bundle.execution_mode, yaml_bundle.execution_mode)

        # Model catalog and historical snapshots remain byte-for-byte identical.
        legacy_snaps = [m.snapshot() for m in catalog(legacy_bundle.settings)]
        yaml_snaps = [m.snapshot() for m in catalog(yaml_bundle.settings)]
        self.assertEqual(legacy_snaps, yaml_snaps)

    def test_v3_docker_equivalence_between_compose_env_and_yaml_docker(self):
        docker_template = {
            k: v for k, v in dotenv_values(PROJECT_ROOT / "tests" / "fixtures" / "compatibility" / ".env.docker.example", encoding="utf-8").items()
            if isinstance(k, str) and v is not None
        }
        # Exact V3 Compose x-app.environment effective injection with synthetic credentials.
        legacy_docker_env = {
            **docker_template,
            "APP_HOST": "0.0.0.0",
            "APP_PORT": "18181",
            "DATA_DIR": "/app/data",
            "MAX_FILES_PER_BATCH": "10",
            "MAX_FILE_SIZE_MB": "50",
            "CDP_P3_EXECUTION_MODE": "durable",
            "DATABASE_NAME": "document_rag",
            "DATABASE_PASSWORD": SYNTHETIC_SECRETS["DATABASE_PASSWORD"],
            "MINIO_ACCESS_KEY": SYNTHETIC_SECRETS["MINIO_ACCESS_KEY"],
            "MINIO_SECRET_KEY": SYNTHETIC_SECRETS["MINIO_SECRET_KEY"],
            "MINERU_API_BASE_URL": "http://mineru:18080",
            "MINERU_BACKEND": "vlm-http-client",
            "MINERU_MAX_CONCURRENT": "1",
            "VLM_API_KEY": SYNTHETIC_SECRETS["SILICONFLOW_API_KEY"],
            "VLM_MAX_CONCURRENCY": "3",
            "VLM_MAX_RETRIES": "2",
            "CDP_LOCAL_MODEL_API_KEY": SYNTHETIC_SECRETS["CDP_LOCAL_MODEL_API_KEY"],
            "CDP_EMBEDDING_API_KEY": SYNTHETIC_SECRETS["CDP_EMBEDDING_API_KEY"],
            "CDP_CLOUD_RETRIEVAL_API_KEY": SYNTHETIC_SECRETS["CDP_CLOUD_RETRIEVAL_API_KEY"],
        }
        yaml_docker_env = {
            "DATABASE_PASSWORD": SYNTHETIC_SECRETS["DATABASE_PASSWORD"],
            "MINIO_ACCESS_KEY": SYNTHETIC_SECRETS["MINIO_ACCESS_KEY"],
            "MINIO_SECRET_KEY": SYNTHETIC_SECRETS["MINIO_SECRET_KEY"],
            "SILICONFLOW_API_KEY": SYNTHETIC_SECRETS["SILICONFLOW_API_KEY"],
            "CDP_LOCAL_MODEL_API_KEY": SYNTHETIC_SECRETS["CDP_LOCAL_MODEL_API_KEY"],
            "CDP_EMBEDDING_API_KEY": SYNTHETIC_SECRETS["CDP_EMBEDDING_API_KEY"],
            "CDP_CLOUD_RETRIEVAL_API_KEY": SYNTHETIC_SECRETS["CDP_CLOUD_RETRIEVAL_API_KEY"],
        }
        legacy_bundle = load_config(mode="legacy", environ=legacy_docker_env, env_file=None)
        yaml_bundle = load_config(
            config_dir=PROJECT_ROOT / "config",
            profile="docker",
            environ=yaml_docker_env,
        )

        compared_settings = (
            "APP_NAME", "APP_HOST", "APP_PORT", "ASSET_BASE_URL", "DATA_DIR",
            "MAX_FILES_PER_BATCH", "MAX_FILE_SIZE_MB",
            "MINERU_API_BASE_URL", "MINERU_BACKEND", "MINERU_VLM_SERVER_URL",
            "MINERU_POLL_INTERVAL_SECONDS", "MINERU_TASK_TIMEOUT_SECONDS", "MINERU_MAX_CONCURRENT",
            "VLM_API_BASE_URL", "VLM_MODEL", "VLM_TIMEOUT_SECONDS", "VLM_MAX_CONCURRENCY", "VLM_MAX_RETRIES",
            "LLAMA_SWAP_BASE_URL", "CDP_LOCAL_VLM_MODEL", "EMBEDDING_MODEL", "RERANK_MODEL",
            "CDP_MILVUS_URI", "CDP_CLOUD_RETRIEVAL_URL", "CDP_CLOUD_EMBEDDING_MODEL",
            "CDP_CLOUD_EMBEDDING_DIM", "CDP_CLOUD_RERANK_MODEL",
            "MINIO_ENDPOINT", "MINIO_SECURE", "MINIO_BUCKET", "MINIO_PUBLIC_BASE_URL",
        )
        for field_name in compared_settings:
            self.assertEqual(
                getattr(legacy_bundle.settings, field_name),
                getattr(yaml_bundle.settings, field_name),
                f"Docker equivalence mismatch on Settings.{field_name}",
            )
        self.assertEqual(legacy_bundle.execution_mode, "durable")
        self.assertEqual(yaml_bundle.execution_mode, "durable")
        self.assertEqual(set(legacy_bundle.trusted_http_hosts), set(yaml_bundle.trusted_http_hosts))

        # Intranet HTTP hosts (Milvus & LlamaSwap) remain accepted in YAML docker mode.
        with patch.dict(
            os.environ,
            {
                "CDP_CONFIG_DIR": str(PROJECT_ROOT / "config"),
                "CDP_CONFIG_PROFILE": "docker",
                **yaml_docker_env,
            },
            clear=True,
        ):
            clear_config_caches()
            self.assertEqual(get_execution_mode(), "durable")
            self.assertEqual(
                validate_service_uri("http://milvus-standalone:19530"),
                "http://milvus-standalone:19530",
            )
            self.assertEqual(
                validate_service_uri("http://rag-llama-swap:8080/v1", allow_api_path=True),
                "http://rag-llama-swap:8080/v1",
            )
            # Preserved model catalog & exact snapshots (including independent Local Embedding key).
            legacy_snaps = [m.snapshot() for m in catalog(legacy_bundle.settings)]
            yaml_snaps = [m.snapshot() for m in catalog(yaml_bundle.settings)]
            self.assertEqual(legacy_snaps, yaml_snaps)
            local_emb = select_model(yaml_bundle.settings, "embedding", "local", "qwen3-embedding-0.6b")
            self.assertEqual(local_emb.token.get_secret_value(), SYNTHETIC_SECRETS["CDP_EMBEDDING_API_KEY"])

    # ---------- API / Worker Consistency & Drift Diagnosis ----------

    def test_api_and_worker_shared_config_digest_matches_and_detects_drift(self):
        api_bundle = load_config(
            config_dir=PROJECT_ROOT / "config",
            profile="docker",
            environ={**SYNTHETIC_SECRETS, "APP_PORT": "18181"},
        )
        worker_bundle = load_config(
            config_dir=PROJECT_ROOT / "config",
            profile="docker",
            environ={**SYNTHETIC_SECRETS, "APP_PORT": "19999"},  # role-specific only
        )
        api_summary = build_config_summary(api_bundle, role="api")
        worker_summary = build_config_summary(
            worker_bundle,
            role="worker",
            role_context={"worker_id": "worker-a", "lease_seconds": 90, "poll_seconds": 5.0},
        )
        report = compare_config_summaries(api_summary, worker_summary)
        self.assertTrue(report["consistent"], report)
        self.assertEqual(report["drifted_fields"], [])

        # Introduce shared business config drift on worker.
        drifted_worker_bundle = load_config(
            config_dir=PROJECT_ROOT / "config",
            profile="docker",
            environ={**SYNTHETIC_SECRETS, "MAX_FILE_SIZE_MB": "25", "MINERU_BACKEND": "pipeline"},
        )
        drifted_worker_summary = build_config_summary(drifted_worker_bundle, role="worker")
        drift_report = compare_config_summaries(api_summary, drifted_worker_summary)
        self.assertFalse(drift_report["consistent"])
        drifted_names = {item["field"] for item in drift_report["drifted_fields"]}
        self.assertIn("shared.upload.max_file_size_mb", drifted_names)
        self.assertIn("shared.mineru.backend", drifted_names)

    # ---------- Alembic DB Subdomain Independence ----------

    def test_alembic_db_subdomain_does_not_require_provider_yaml_or_vlm_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "db-only-config"
            cfg.mkdir()
            shutil.copy2(PROJECT_ROOT / "config" / "infrastructure.yaml", cfg / "infrastructure.yaml")
            # Intentionally NO providers.yaml, processing.yaml, retrieval.yaml, and NO VLM/MinIO keys.
            db_bundle = load_database_config(
                config_dir=cfg,
                environ={"DATABASE_PASSWORD": SYNTHETIC_SECRETS["DATABASE_PASSWORD"]},
            )
            self.assertEqual(db_bundle.mode, "yaml")
            self.assertEqual(db_bundle.database_settings.DATABASE_NAME, "document_rag")
            self.assertEqual(db_bundle.database_settings.DATABASE_USER, "cdp_app")
            url = db_bundle.database_settings.build_url()
            self.assertEqual(url.database, "document_rag")
            self.assertEqual(url.username, "cdp_app")
            validate_role_requirements(db_bundle, "alembic")

    # ---------- No Real Model Probe / Network Calls ----------

    def test_loading_summary_and_health_never_trigger_network_or_model_probes(self):
        def _forbid_network(*args, **kwargs):
            raise AssertionError("Configuration loading/health must never issue network calls or model probes")

        with patch.object(httpx.Client, "post", side_effect=_forbid_network), \
             patch.object(httpx.AsyncClient, "post", side_effect=_forbid_network), \
             patch.object(urllib.request, "urlopen", side_effect=_forbid_network), \
             patch.dict(
                 os.environ,
                 {
                     "CDP_CONFIG_DIR": str(PROJECT_ROOT / "config"),
                     "CDP_CONFIG_PROFILE": "native",
                     **SYNTHETIC_SECRETS,
                 },
                 clear=True,
             ):
            clear_config_caches()
            bundle = load_config()
            summary = build_config_summary(bundle, role="api")
            _ = catalog(bundle.settings)

            from app.main import app

            client = TestClient(app)
            resp = client.get("/health")
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertEqual(body["status"], "ok")
            self.assertEqual(body["config"]["mode"], "yaml")
            self.assertEqual(body["config"]["profile"], "native")
            self.assertEqual(body["config"]["shared_config_digest"], summary["shared_config_digest"])
            for secret_val in SYNTHETIC_SECRETS.values():
                self.assertNotIn(secret_val, resp.text)


if __name__ == "__main__":
    unittest.main()
