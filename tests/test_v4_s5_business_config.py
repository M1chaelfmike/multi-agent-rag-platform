"""V4 S5 business parameter configuration & runtime unification tests."""
from __future__ import annotations

import asyncio
import copy
import io
import json
import logging
import os
from pathlib import Path
import shutil
import tempfile
from threading import Event
import unittest
from unittest.mock import AsyncMock, patch
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

from fastapi import HTTPException, Request, UploadFile
import httpx
from pydantic import SecretStr
import yaml

from app.api.model_dispatch import resolve_search_params, search
from app.core.config import Settings, clear_config_caches, configure_logging
from app.core.config_loader import (
    ConfigValidationError,
    load_config,
)
from app.core.config_summary import build_config_summary, compare_config_summaries
from app.schemas.model_dispatch import ModelSelection, SearchSelection
from app.services.chunk_processor import (
    CHUNKER_VERSION,
    ChunkConfig,
    chunk_config_from_settings,
    chunk_markdown,
)
from app.services.keyword_retrieval import reciprocal_rank_fusion
from app.services.document_pipeline_service import _run_sync_stage
from app.services.model_registry import (
    LEGACY_CAPTION_SNAPSHOT_DEFAULTS,
    Model,
    caption_settings,
    caption_snapshot,
    effective_caption_concurrency,
    embedding_binding_snapshot,
    select_model,
)
from app.services.p3_worker_runtime import (
    ClaimedRun,
    execute_claimed_run,
    processing_retryable,
    resolve_heartbeat_interval,
    worker_once,
)
from app.services.processing_fingerprint import (
    FingerprintProvenance,
    build_processing_fingerprint,
)
from app.services.table_caption_service import describe_markdown_tables
from app.services.upload_service import save_batch
from app.services.vector_index_jobs import collection_for_snapshot
from app.services.vlm_caption_parallel import caption_markdown_images_parallel
from app.services.vlm_caption_service import B4_PROMPT_VERSION


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = PROJECT_ROOT / "config"


def _copy_config_tree(dest: Path) -> Path:
    target = dest / "config"
    shutil.copytree(CONFIG_DIR, target)
    return target


class S5BusinessConfigSchemaAndLoaderTests(unittest.TestCase):
    def tearDown(self):
        clear_config_caches()

    def test_json_logging_escapes_messages_and_exceptions(self):
        logger = logging.Logger("app.test")
        output = io.StringIO()
        with patch("app.core.config.logging.getLogger", return_value=logger), patch("sys.stdout", output):
            settings = Settings(_env_file=None, CDP_LOG_FORMAT="json")
            configure_logging(settings)
            configure_logging(settings)
            try:
                raise ValueError('bad "input"')
            except ValueError:
                logger.exception('first line\nsecond line %s', 'C:\\test')

        lines = output.getvalue().splitlines()
        self.assertEqual(len(lines), 1)
        record = json.loads(lines[0])
        self.assertEqual(record["level"], "ERROR")
        self.assertIn('first line\nsecond line C:\\test', record["message"])
        self.assertIn('ValueError: bad "input"', record["message"])

    def test_yaml_and_legacy_s5_business_defaults_are_equivalent(self):
        yaml_bundle = load_config(
            mode="yaml",
            config_dir=CONFIG_DIR,
            profile="native",
            environ={},
        )
        legacy_bundle = load_config(mode="legacy", environ={})
        y = yaml_bundle.settings
        l = legacy_bundle.settings

        equivalent_fields = (
            "MAX_FILES_PER_BATCH",
            "MAX_FILE_SIZE_MB",
            "UPLOAD_READ_CHUNK_BYTES",
            "PIPELINE_STAGE_TIMEOUT_SECONDS",
            "WORKER_LEASE_SECONDS",
            "WORKER_HEARTBEAT_INTERVAL_SECONDS",
            "WORKER_POLL_SECONDS",
            "WORKER_MAX_ATTEMPTS",
            "WORKER_RETRY_DELAY_SECONDS",
            "WORKER_RECOVERY_BATCH_LIMIT",
            "WORKER_AUTO_INDEX_RETRY_DELAY_SECONDS",
            "WORKER_SHUTDOWN_GRACE_SECONDS",
            "WORKER_CONCURRENCY",
            "VLM_MAX_CONCURRENCY",
            "VLM_TABLE_MAX_CONCURRENCY",
            "VLM_RUNTIME_MAX_CONCURRENCY_CAP",
            "VLM_MAX_RETRIES",
            "VLM_CAPTION_LANGUAGE",
            "CHUNKER_VERSION",
            "CHUNK_MAX_CHARS",
            "CHUNK_MIN_CHARS",
            "CDP_EMBEDDING_BATCH_SIZE",
            "CDP_EMBEDDING_TIMEOUT_SECONDS",
            "CDP_EMBEDDING_MAX_RETRIES",
            "CDP_SEARCH_DEFAULT_MODE",
            "CDP_SEARCH_CANDIDATE_TOP_K",
            "CDP_SEARCH_KEYWORD_TOP_K",
            "CDP_SEARCH_FINAL_TOP_K",
            "CDP_SEARCH_MAX_CANDIDATE_TOP_K",
            "CDP_SEARCH_MAX_KEYWORD_TOP_K",
            "CDP_SEARCH_MAX_FINAL_TOP_K",
            "CDP_SEARCH_MAX_QUERY_CHARS",
            "CDP_SEARCH_MAX_READY_INDEXES",
            "CDP_RRF_K",
            "CDP_RRF_MAX_CANDIDATES",
            "CDP_RERANK_MAX_CANDIDATES",
            "CDP_RERANK_TIMEOUT_SECONDS",
            "CDP_LOG_LEVEL",
            "CDP_LOG_FORMAT",
        )
        for field in equivalent_fields:
            self.assertEqual(getattr(y, field), getattr(l, field), f"Mismatch on {field}")

    def test_env_overrides_and_field_sources_for_s5_parameters(self):
        env = {
            "CDP_UPLOAD_READ_CHUNK_BYTES": "262144",
            "CDP_PIPELINE_STAGE_TIMEOUT_SECONDS": "1800",
            "CDP_WORKER_LEASE_SECONDS": "120",
            "CDP_WORKER_HEARTBEAT_INTERVAL_SECONDS": "25",
            "CDP_WORKER_MAX_ATTEMPTS": "5",
            "CDP_WORKER_RETRY_DELAY_SECONDS": "45",
            "CDP_WORKER_RECOVERY_BATCH_LIMIT": "50",
            "CDP_WORKER_AUTO_INDEX_RETRY_DELAY_SECONDS": "20",
            "CDP_VLM_TABLE_MAX_CONCURRENCY": "2",
            "CDP_VLM_RUNTIME_MAX_CONCURRENCY_CAP": "4",
            "CDP_CHUNK_MAX_CHARS": "2000",
            "CDP_CHUNK_MIN_CHARS": "400",
            "CDP_V4_EMBEDDING_BATCH_SIZE": "8",
            "CDP_V4_SEARCH_DEFAULT_MODE": "hybrid",
            "CDP_V4_SEARCH_CANDIDATE_TOP_K": "15",
            "CDP_V4_SEARCH_KEYWORD_TOP_K": "12",
            "CDP_V4_SEARCH_FINAL_TOP_K": "7",
            "CDP_V4_RRF_K": "40",
            "CDP_V4_RRF_MAX_CANDIDATES": "40",
            "CDP_V4_RERANK_MAX_CANDIDATES": "25",
            "CDP_LOG_LEVEL": "DEBUG",
        }
        bundle = load_config(mode="yaml", config_dir=CONFIG_DIR, profile="docker", environ=env)
        s = bundle.settings
        self.assertEqual(s.UPLOAD_READ_CHUNK_BYTES, 262144)
        self.assertEqual(s.PIPELINE_STAGE_TIMEOUT_SECONDS, 1800.0)
        self.assertEqual(s.WORKER_LEASE_SECONDS, 120)
        self.assertEqual(s.WORKER_HEARTBEAT_INTERVAL_SECONDS, 25.0)
        self.assertEqual(s.WORKER_MAX_ATTEMPTS, 5)
        self.assertEqual(s.WORKER_RETRY_DELAY_SECONDS, 45)
        self.assertEqual(s.WORKER_RECOVERY_BATCH_LIMIT, 50)
        self.assertEqual(s.WORKER_AUTO_INDEX_RETRY_DELAY_SECONDS, 20)
        self.assertEqual(s.VLM_TABLE_MAX_CONCURRENCY, 2)
        self.assertEqual(s.VLM_RUNTIME_MAX_CONCURRENCY_CAP, 4)
        self.assertEqual((s.CHUNK_MAX_CHARS, s.CHUNK_MIN_CHARS), (2000, 400))
        self.assertEqual(s.CDP_EMBEDDING_BATCH_SIZE, 8)
        self.assertEqual(
            (s.CDP_SEARCH_DEFAULT_MODE, s.CDP_SEARCH_CANDIDATE_TOP_K, s.CDP_SEARCH_KEYWORD_TOP_K,
             s.CDP_SEARCH_FINAL_TOP_K, s.CDP_RRF_K, s.CDP_RRF_MAX_CANDIDATES, s.CDP_RERANK_MAX_CANDIDATES),
            ("hybrid", 15, 12, 7, 40, 40, 25),
        )
        self.assertEqual(s.CDP_LOG_LEVEL, "DEBUG")
        self.assertEqual(bundle.field_sources["processing.worker.lease_seconds"], "env:CDP_WORKER_LEASE_SECONDS")
        self.assertEqual(bundle.field_sources["retrieval.embedding.batch_size"], "env:CDP_V4_EMBEDDING_BATCH_SIZE")

    def test_invalid_business_constraints_fail_closed(self):
        bad_env_cases = [
            # Heartbeat exceeds half of lease
            {"CDP_WORKER_LEASE_SECONDS": "60", "CDP_WORKER_HEARTBEAT_INTERVAL_SECONDS": "45"},
            # Poll >= task timeout
            {"CDP_MINERU_POLL_INTERVAL_SECONDS": "100", "CDP_MINERU_TASK_TIMEOUT_SECONDS": "60"},
            # Non-numeric type
            {"CDP_WORKER_MAX_ATTEMPTS": "not-an-int"},
            # Negative / out-of-range retries & concurrency
            {"CDP_VLM_MAX_RETRIES": "-1"},
            {"CDP_VLM_MAX_RETRIES": "99"},
            {"CDP_VLM_MAX_CONCURRENCY": "6", "CDP_VLM_RUNTIME_MAX_CONCURRENCY_CAP": "3"},
            # Chunking min >= max and unsupported version
            {"CDP_CHUNK_MAX_CHARS": "500", "CDP_CHUNK_MIN_CHARS": "500"},
            {"CDP_CHUNKER_VERSION": "markdown-structure-v9.9"},
            # Retrieval candidate budgets
            {"CDP_V4_SEARCH_FINAL_TOP_K": "15", "CDP_V4_SEARCH_CANDIDATE_TOP_K": "10"},
            {"CDP_V4_SEARCH_CANDIDATE_TOP_K": "60", "CDP_V4_SEARCH_MAX_CANDIDATE_TOP_K": "50"},
            {"CDP_V4_RERANK_MAX_CANDIDATES": "40", "CDP_V4_RRF_MAX_CANDIDATES": "30"},
            # Invalid batch size & timeout
            {"CDP_V4_EMBEDDING_BATCH_SIZE": "32"},
            {"CDP_PIPELINE_STAGE_TIMEOUT_SECONDS": "-5"},
        ]
        for env in bad_env_cases:
            with self.subTest(env=env):
                with self.assertRaises(ConfigValidationError):
                    load_config(mode="yaml", config_dir=CONFIG_DIR, profile="native", environ=env)

    def test_config_summary_includes_business_params_detects_drift_and_never_leaks_secrets(self):
        secret = "s5-super-secret-value-999"
        base_env = {"DATABASE_PASSWORD": secret, "SILICONFLOW_API_KEY": secret}
        api_bundle = load_config(mode="yaml", config_dir=CONFIG_DIR, profile="docker", environ=base_env)
        worker_bundle = load_config(mode="yaml", config_dir=CONFIG_DIR, profile="docker", environ=base_env)
        drifted_worker = load_config(
            mode="yaml",
            config_dir=CONFIG_DIR,
            profile="docker",
            environ={**base_env, "CDP_CHUNK_MAX_CHARS": "2400"},
        )

        api_sum = build_config_summary(api_bundle, role="api")
        worker_sum = build_config_summary(worker_bundle, role="worker")
        drifted_sum = build_config_summary(drifted_worker, role="worker")

        self.assertNotIn(secret, json.dumps(api_sum))
        self.assertNotIn(secret, json.dumps(worker_sum))
        self.assertTrue(compare_config_summaries(api_sum, worker_sum)["consistent"])
        self.assertFalse(compare_config_summaries(api_sum, drifted_sum)["consistent"])
        self.assertEqual(api_sum["shared"]["chunking_defaults"]["max_chars"], 1600)
        self.assertEqual(api_sum["shared"]["indexing_defaults"]["embedding_batch_size"], 4)
        self.assertEqual(worker_sum["role_specific"]["heartbeat_interval_seconds"], 30.0)
        self.assertEqual(worker_sum["role_specific"]["retry_delay_seconds"], 60)

    def test_compose_yaml_keeps_s5_overrides_as_null_passthroughs(self):
        compose = yaml.safe_load((PROJECT_ROOT / "tests" / "fixtures" / "compatibility" / "compose.yaml").read_text(encoding="utf-8"))
        env_map = compose["services"]["api"]["environment"]
        for key in (
            "CDP_WORKER_LEASE_SECONDS",
            "CDP_WORKER_HEARTBEAT_INTERVAL_SECONDS",
            "CDP_WORKER_MAX_ATTEMPTS",
            "CDP_CHUNK_MAX_CHARS",
            "CDP_V4_EMBEDDING_BATCH_SIZE",
            "CDP_V4_SEARCH_FINAL_TOP_K",
            "CDP_VLM_RUNTIME_MAX_CONCURRENCY_CAP",
        ):
            self.assertIn(key, env_map)
            self.assertIsNone(env_map[key], f"compose.yaml must not inject a default for {key}")


class S5TaskSnapshotAndCaptionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.data_dir = Path(self.tmp.name) / "data"
        self.settings = Settings(
            _env_file=None,
            DATA_DIR=self.data_dir,
            VLM_API_KEY=SecretStr("test-cloud-key"),
            VLM_API_BASE_URL="https://example.invalid/v1",
            LLAMA_SWAP_BASE_URL="http://127.0.0.1:19292/v1",
            VLM_MODEL="Qwen/Qwen3.8-27B",
            VLM_MAX_CONCURRENCY=3,
            VLM_MAX_RETRIES=2,
            VLM_TIMEOUT_SECONDS=120.0,
        )

    def _seed_caption_doc(self, settings: Settings, image_count: int = 4) -> tuple[str, str]:
        bid, did = uuid4().hex, uuid4().hex
        result_dir = settings.mineru_dir / bid / did
        img_dir = result_dir / "extracted" / "images"
        img_dir.mkdir(parents=True)
        refs = []
        md_lines = ["# Paper\n"]
        for i in range(image_count):
            ref = f"images/{i}.png"
            (img_dir / f"{i}.png").write_bytes(f"img-bytes-{i}".encode())
            refs.append(ref)
            md_lines.append(f"![]({ref})\nFigure {i + 1}: Sample chart {i}.\n")
        (result_dir / "extracted" / "paper.md").write_text("\n".join(md_lines), encoding="utf-8")
        (result_dir / "result_manifest.json").write_text(
            json.dumps({
                "batch_id": bid,
                "document_id": did,
                "markdown": "paper.md",
                "markdown_image_references": refs,
            }),
            encoding="utf-8",
        )
        return bid, did

    def test_env_vars_cannot_override_locked_caption_task_snapshot(self):
        model = select_model(self.settings, "vlm_caption", "local", "qwen3.5-4b")
        snap = caption_snapshot(model, self.settings, concurrency=3, retries=2)
        run_settings = caption_settings(self.settings, snap)
        bid, did = self._seed_caption_doc(run_settings, image_count=6)

        state = {"active": 0, "peak": 0, "img0_calls": 0}

        real_sleep = asyncio.sleep

        async def handler(request: httpx.Request) -> httpx.Response:
            state["active"] += 1
            state["peak"] = max(state["peak"], state["active"])
            payload = json.loads(request.content)
            text_part = payload["messages"][0]["content"][0]["text"]
            await real_sleep(0.04)
            state["active"] -= 1
            if "Figure 1:" in text_part and state["img0_calls"] < 2:
                state["img0_calls"] += 1
                return httpx.Response(429, json={"error": "rate limit"})
            return httpx.Response(
                200,
                json={"choices": [{"finish_reason": "stop", "message": {"content": "A clear chart description."}}]},
            )

        async def fast_retry_sleep(delay: float) -> None:
            await real_sleep(0)

        # Process env tries to force concurrency=1 and retries=0; must NOT override snapshot!
        with (
            patch.dict(os.environ, {"VLM_MAX_CONCURRENCY": "1", "VLM_MAX_RETRIES": "0"}),
            patch("app.services.vlm_caption_parallel.asyncio.sleep", side_effect=fast_retry_sleep),
        ):
            out = caption_markdown_images_parallel(
                run_settings, bid, did, transport=httpx.MockTransport(handler)
            )

        self.assertEqual(out["captioned_images"], 6)
        self.assertEqual(state["peak"], 3, "os.environ must not override locked snapshot concurrency")
        self.assertEqual(state["img0_calls"], 2, "os.environ must not override locked snapshot retries")

    def test_runtime_safety_cap_limits_execution_without_mutating_snapshot(self):
        model = select_model(self.settings, "vlm_caption", "local", "qwen3.5-4b")
        snap = caption_snapshot(model, self.settings, concurrency=6, retries=1)
        original_snap = copy.deepcopy(snap)

        # Operator lowers process runtime cap to 2 after task was already submitted with concurrency=6.
        capped_process = self.settings.model_copy(update={"VLM_RUNTIME_MAX_CONCURRENCY_CAP": 2})
        run_settings = caption_settings(capped_process, snap)
        self.assertEqual(snap, original_snap, "Stored snapshot must never be mutated")
        self.assertEqual(run_settings.VLM_MAX_CONCURRENCY, 6, "Task promised parameter stays intact")
        effective, cap = effective_caption_concurrency(
            run_settings, requested=run_settings.VLM_MAX_CONCURRENCY, provider_id="local"
        )
        self.assertEqual((effective, cap), (2, 2))

        bid, did = self._seed_caption_doc(run_settings, image_count=6)
        state = {"active": 0, "peak": 0}

        async def handler(request: httpx.Request) -> httpx.Response:
            state["active"] += 1
            state["peak"] = max(state["peak"], state["active"])
            await asyncio.sleep(0.03)
            state["active"] -= 1
            return httpx.Response(
                200,
                json={"choices": [{"finish_reason": "stop", "message": {"content": "Bounded concurrency ok."}}]},
            )

        out = caption_markdown_images_parallel(run_settings, bid, did, transport=httpx.MockTransport(handler))
        self.assertEqual(out["captioned_images"], 6)
        self.assertLessEqual(state["peak"], 2, "In-flight requests must obey runtime safety cap")
        self.assertEqual(snap["concurrency"], 6, "Original snapshot remains unchanged after execution")

    async def test_table_caption_respects_runtime_cap_and_table_concurrency(self):
        source = Path(self.tmp.name) / "assets.md"
        output = Path(self.tmp.name) / "out.md"
        tables_md = "\n\n".join(
            f"## Section {i}\n\n| ColA | ColB |\n| --- | --- |\n| {i} | val{i} |"
            for i in range(4)
        )
        source.write_text(tables_md, encoding="utf-8")

        capped = self.settings.model_copy(
            update={"VLM_TABLE_MAX_CONCURRENCY": 2, "VLM_RUNTIME_MAX_CONCURRENCY_CAP": 2}
        )
        state = {"active": 0, "peak": 0}

        async def handler(request: httpx.Request) -> httpx.Response:
            state["active"] += 1
            state["peak"] = max(state["peak"], state["active"])
            await asyncio.sleep(0.03)
            state["active"] -= 1
            return httpx.Response(
                200,
                json={"choices": [{"finish_reason": "stop", "message": {"content": "Table summary."}}]},
            )

        await describe_markdown_tables(capped, source, output, transport=httpx.MockTransport(handler))
        self.assertLessEqual(state["peak"], 2)
        self.assertIn("**Table description:** Table summary.", output.read_text(encoding="utf-8"))

    def test_historical_snapshot_missing_execution_fields_uses_explicit_legacy_fallback(self):
        model = select_model(self.settings, "vlm_caption", "local", "qwen3.5-4b")
        full_snap = caption_snapshot(model, self.settings, concurrency=2, retries=1)
        historical_snap = {
            k: v for k, v in full_snap.items()
            if k not in {"concurrency", "retries", "timeout", "caption_language"}
        }
        snapshot_before = copy.deepcopy(historical_snap)

        # Even if current process defaults changed drastically, historical snapshot uses explicit legacy defaults.
        drifted_settings = self.settings.model_copy(
            update={
                "VLM_MAX_CONCURRENCY": 7,
                "VLM_MAX_RETRIES": 5,
                "VLM_TIMEOUT_SECONDS": 60.0,
                "VLM_CAPTION_LANGUAGE": "en",
            }
        )
        resumed = caption_settings(drifted_settings, historical_snap)
        self.assertEqual(historical_snap, snapshot_before)
        self.assertEqual(resumed.VLM_MAX_CONCURRENCY, LEGACY_CAPTION_SNAPSHOT_DEFAULTS["concurrency"])
        self.assertEqual(resumed.VLM_MAX_RETRIES, LEGACY_CAPTION_SNAPSHOT_DEFAULTS["retries"])
        self.assertEqual(resumed.VLM_TIMEOUT_SECONDS, LEGACY_CAPTION_SNAPSHOT_DEFAULTS["timeout"])
        self.assertEqual(resumed.VLM_CAPTION_LANGUAGE, LEGACY_CAPTION_SNAPSHOT_DEFAULTS["caption_language"])

        # Meanwhile, a brand-new task snapshot picks up the new system defaults.
        new_snap = caption_snapshot(model, drifted_settings)
        self.assertEqual(new_snap["concurrency"], 7)
        self.assertEqual(new_snap["retries"], 5)
        self.assertEqual(new_snap["timeout"], 60.0)
        self.assertEqual(new_snap["caption_language"], "en")

    def test_recaption_snapshot_preserves_language_and_source_across_config_change(self):
        model = select_model(self.settings, "vlm_caption", "local", "qwen3.5-4b")
        source_run_id = str(uuid4())
        recaption_snap = {
            **caption_snapshot(model, self.settings, concurrency=2, retries=1),
            "caption_language": "zh",
            "regenerated_from_run_id": source_run_id,
        }
        new_defaults = self.settings.model_copy(
            update={"VLM_CAPTION_LANGUAGE": "en", "VLM_MAX_CONCURRENCY": 5, "VLM_MAX_RETRIES": 4}
        )
        resumed = caption_settings(new_defaults, recaption_snap)
        self.assertEqual(resumed.VLM_CAPTION_LANGUAGE, "zh")
        self.assertEqual(resumed.VLM_RECAPTION_SOURCE, source_run_id)
        self.assertEqual((resumed.VLM_MAX_CONCURRENCY, resumed.VLM_MAX_RETRIES), (2, 1))

    def test_upload_read_chunk_bytes_preserves_pdf_validation_and_limits(self):
        s = self.settings.model_copy(update={"UPLOAD_READ_CHUNK_BYTES": 65536, "MAX_FILE_SIZE_MB": 1})
        valid_pdf = UploadFile(filename="sample.pdf", file=io.BytesIO(b"%PDF-1.7\n" + b"a" * 100))
        batch = save_batch([valid_pdf], s)
        self.assertEqual(batch.total_documents, 1)

        bad_header = UploadFile(filename="fake.pdf", file=io.BytesIO(b"NOTPDF"))
        with self.assertRaises(HTTPException) as ctx:
            save_batch([bad_header], s)
        self.assertEqual(ctx.exception.status_code, 400)


class S5FingerprintAndIdentityCompatTests(unittest.TestCase):
    def test_legacy_and_yaml_produce_identical_fingerprints_and_chunk_identities(self):
        yaml_bundle = load_config(mode="yaml", config_dir=CONFIG_DIR, profile="native", environ={})
        legacy_bundle = load_config(
            mode="legacy",
            environ={
                "MINERU_BACKEND": "vlm-http-client",
                "VLM_MODEL": "Qwen/Qwen3.5-4B",
            },
        )
        prov = FingerprintProvenance(
            P1_FP_MINERU_MODEL_REVISION="mineru-3.1.0",
            P1_FP_VLM_MODEL_REVISION="qwen3.5-4b-r1",
            P1_FP_VLM_PROVIDER_ID="cloud",
            P1_FP_PROMPT_VERSION=B4_PROMPT_VERSION,
            P1_FP_VLM_PARAMETERS_JSON='{"temperature":0}',
        )
        fp_yaml = build_processing_fingerprint(root=PROJECT_ROOT, settings=yaml_bundle.settings, provenance=prov)
        fp_legacy = build_processing_fingerprint(root=PROJECT_ROOT, settings=legacy_bundle.settings, provenance=prov)
        self.assertTrue(fp_yaml.complete)
        self.assertEqual(fp_yaml.value, fp_legacy.value)

        # ChunkConfig & ChunkBuild IDs must be identical across config sources.
        c_yaml = chunk_config_from_settings(yaml_bundle.settings)
        c_legacy = chunk_config_from_settings(legacy_bundle.settings)
        self.assertEqual(c_yaml, ChunkConfig())
        self.assertEqual(c_yaml.fingerprint(), c_legacy.fingerprint())

        run_id = uuid4()
        build_yaml = uuid5(NAMESPACE_URL, f"cdp:p5:chunk-build:{run_id}:{c_yaml.version}:{c_yaml.fingerprint()}")
        build_legacy = uuid5(NAMESPACE_URL, f"cdp:p5:chunk-build:{run_id}:{c_legacy.version}:{c_legacy.fingerprint()}")
        self.assertEqual(build_yaml, build_legacy)

        md = "# Intro\n\nThis is a deterministic test document with enough text to produce stable chunks.\n"
        chunks_y = chunk_markdown(md, c_yaml)
        chunks_l = chunk_markdown(md, c_legacy)
        self.assertEqual([(c.index, c.content_sha256) for c in chunks_y], [(c.index, c.content_sha256) for c in chunks_l])

        # Pure execution params (embedding batch size, worker poll, log level) do NOT change identities.
        tuned_bundle = load_config(
            mode="yaml",
            config_dir=CONFIG_DIR,
            profile="native",
            environ={
                "CDP_V4_EMBEDDING_BATCH_SIZE": "16",
                "CDP_WORKER_POLL_SECONDS": "12",
                "CDP_LOG_LEVEL": "DEBUG",
            },
        )
        self.assertEqual(chunk_config_from_settings(tuned_bundle.settings).fingerprint(), c_yaml.fingerprint())
        fp_tuned = build_processing_fingerprint(root=PROJECT_ROOT, settings=tuned_bundle.settings, provenance=prov)
        self.assertEqual(fp_tuned.value, fp_yaml.value)

        # V1 & V2 embedding fingerprints and collection names stay identical.
        m_y = select_model(yaml_bundle.settings, "embedding", "local", "qwen3-embedding-0.6b")
        m_t = select_model(tuned_bundle.settings, "embedding", "local", "qwen3-embedding-0.6b")
        self.assertEqual(m_y.snapshot()["fingerprint"], m_t.snapshot()["fingerprint"])
        self.assertEqual(collection_for_snapshot(m_y.snapshot()), collection_for_snapshot(m_t.snapshot()))

        reg_id = uuid4()
        v2_y = embedding_binding_snapshot(
            Model("local", "qwen3-embedding-0.6b", "embedding", "openai_embedding", m_y.endpoint, m_y.token, 1024, registry_id=reg_id)
        )
        v2_t = embedding_binding_snapshot(
            Model("local", "qwen3-embedding-0.6b", "embedding", "openai_embedding", m_t.endpoint, m_t.token, 1024, registry_id=reg_id)
        )
        self.assertEqual(v2_y["fingerprint"], v2_t["fingerprint"])
        self.assertEqual(collection_for_snapshot(v2_y), collection_for_snapshot(v2_t))

        # Changing actual chunking parameters triggers a new versioned ChunkBuild identity.
        changed_bundle = load_config(
            mode="yaml",
            config_dir=CONFIG_DIR,
            profile="native",
            environ={"CDP_CHUNK_MAX_CHARS": "1200"},
        )
        c_changed = chunk_config_from_settings(changed_bundle.settings)
        self.assertNotEqual(c_changed.fingerprint(), c_yaml.fingerprint())
        build_changed = uuid5(NAMESPACE_URL, f"cdp:p5:chunk-build:{run_id}:{c_changed.version}:{c_changed.fingerprint()}")
        self.assertNotEqual(build_changed, build_yaml)


class S5WorkerLifecycleConfigTests(unittest.IsolatedAsyncioTestCase):
    def test_heartbeat_interval_resolution_and_validation(self):
        s = Settings(_env_file=None, WORKER_LEASE_SECONDS=90, WORKER_HEARTBEAT_INTERVAL_SECONDS=20.0)
        self.assertEqual(resolve_heartbeat_interval(lease_seconds=90, settings=s), 20.0)
        # When caller overrides lease_seconds below configured lease, heartbeat scales safely.
        self.assertEqual(resolve_heartbeat_interval(lease_seconds=30, settings=s), 10.0)
        self.assertEqual(resolve_heartbeat_interval(lease_seconds=60, heartbeat_interval_seconds=30.0), 30.0)
        with self.assertRaises(ValueError):
            resolve_heartbeat_interval(lease_seconds=60, heartbeat_interval_seconds=31.0)
        with self.assertRaises(ValueError):
            resolve_heartbeat_interval(lease_seconds=60, heartbeat_interval_seconds=0.0)

    async def test_invalid_heartbeat_is_rejected_before_a_worker_can_claim(self):
        settings = Settings(_env_file=None)
        with self.assertRaisesRegex(ValueError, "at most half"):
            await worker_once(db=object(), settings=settings, worker_id="test", heartbeat_interval_seconds=46)

    async def test_pipeline_timeout_waits_for_workspace_writes_before_retry(self):
        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        finished = Event()
        release = Event()

        def write_stage():
            loop.call_soon_threadsafe(started.set)
            release.wait()
            finished.set()

        pending = asyncio.create_task(_run_sync_stage(0.01, write_stage))
        try:
            await asyncio.wait_for(started.wait(), 1)
            await asyncio.sleep(0.05)
            self.assertFalse(pending.done())
        finally:
            release.set()
            with self.assertRaises(TimeoutError):
                await pending
        self.assertTrue(finished.is_set())

    async def test_execute_claimed_run_uses_configured_retry_delay_and_non_retryable_classification(self):
        captured = {}

        class _Tx:
            async def __aenter__(self): return self
            async def __aexit__(self, *a): return False

        class _Sess:
            def begin(self): return _Tx()
            async def __aenter__(self): return self
            async def __aexit__(self, *a): return False

        class _DB:
            def session_factory(self): return _Sess()

        async def fake_fail_run(session, **kwargs):
            captured.update(kwargs)
            return "QUEUED"

        async def failing_pipeline(**kwargs):
            raise RuntimeError("transient-stage-error")

        with tempfile.TemporaryDirectory() as tmp:
            s = Settings(_env_file=None, DATA_DIR=Path(tmp), WORKER_RETRY_DELAY_SECONDS=42)
            claim = ClaimedRun(uuid4(), uuid4(), uuid4(), "w1", 1, None, "p3-live-unpinned-v1")
            with (
                patch("app.services.p3_worker_runtime.resolve_claim_occurrence", AsyncMock(return_value=(uuid4(), uuid4()))),
                patch("app.services.p3_worker_runtime.heartbeat_run", AsyncMock(return_value=True)),
                patch("app.services.p3_worker_runtime.fail_run", side_effect=fake_fail_run),
            ):
                res = await execute_claimed_run(
                    db=_DB(),
                    settings=s,
                    claim=claim,
                    lease_seconds=90,
                    pipeline_runner=failing_pipeline,
                )
        self.assertEqual(res.status, "QUEUED")
        self.assertEqual(captured["retry_delay_seconds"], 42)
        self.assertTrue(captured["retryable"])
        self.assertFalse(processing_retryable(ValueError("P3_FINGERPRINT_MISMATCH")))


class S5RetrievalConfigAndEquivalenceTests(unittest.IsolatedAsyncioTestCase):
    def test_partial_search_overrides_are_validated_against_the_configured_mode_and_limits(self):
        settings = Settings(
            _env_file=None, CDP_SEARCH_DEFAULT_MODE="keyword", CDP_SEARCH_FINAL_TOP_K=2,
        )
        for payload in (
            SearchSelection(query="ECG", candidate_top_k=3, final_top_k=5),
            SearchSelection(query="ECG", mode="vector", candidate_top_k=3),
        ):
            with self.subTest(payload=payload.model_dump(exclude_unset=True)):
                self.assertEqual(resolve_search_params(payload, settings)["candidate_top_k"], 3)

        payload = SearchSelection(query="ECG", mode="keyword", keyword_top_k=1)
        with self.assertRaisesRegex(HTTPException, "SEARCH_FINAL_TOP_K_EXCEEDS_KEYWORD_TOP_K"):
            resolve_search_params(payload, settings)

    def test_resolve_search_params_uses_config_defaults_and_enforces_safety_caps(self):
        s = Settings(
            _env_file=None,
            CDP_SEARCH_DEFAULT_MODE="hybrid",
            CDP_SEARCH_CANDIDATE_TOP_K=15,
            CDP_SEARCH_KEYWORD_TOP_K=12,
            CDP_SEARCH_FINAL_TOP_K=6,
            CDP_SEARCH_MAX_CANDIDATE_TOP_K=25,
            CDP_SEARCH_MAX_KEYWORD_TOP_K=20,
            CDP_SEARCH_MAX_FINAL_TOP_K=10,
            CDP_SEARCH_MAX_QUERY_CHARS=500,
            CDP_RRF_K=45,
            CDP_RRF_MAX_CANDIDATES=30,
            CDP_RERANK_MAX_CANDIDATES=15,
        )
        # Omitted query fields inherit configured retrieval defaults.
        default_payload = SearchSelection(query="cardiac rhythm")
        resolved = resolve_search_params(default_payload, s)
        self.assertEqual(resolved["mode"], "hybrid")
        self.assertEqual(resolved["candidate_top_k"], 15)
        self.assertEqual(resolved["keyword_top_k"], 12)
        self.assertEqual(resolved["final_top_k"], 6)
        self.assertEqual(resolved["rrf_k"], 45)
        self.assertEqual(resolved["rrf_max_candidates"], 30)
        self.assertEqual(resolved["rerank_max_candidates"], 15)

        # Explicit legal query overrides take precedence.
        override_payload = SearchSelection(
            query="cardiac rhythm",
            mode="vector",
            candidate_top_k=20,
            final_top_k=8,
            rrf_k=70,
        )
        resolved_override = resolve_search_params(override_payload, s)
        self.assertEqual(resolved_override["mode"], "vector")
        self.assertEqual(resolved_override["candidate_top_k"], 20)
        self.assertEqual(resolved_override["final_top_k"], 8)
        self.assertEqual(resolved_override["rrf_k"], 70)

        # Out-of-bounds overrides rejected with HTTP 422.
        for bad in (
            SearchSelection(query="x" * 501),
            SearchSelection(query="ok", candidate_top_k=30),
            SearchSelection(query="ok", mode="keyword", keyword_top_k=25),
            SearchSelection(query="ok", candidate_top_k=15, final_top_k=12),
        ):
            with self.assertRaises(HTTPException) as ctx:
                resolve_search_params(bad, s)
            self.assertEqual(ctx.exception.status_code, 422)

    async def test_hybrid_search_respects_rrf_and_rerank_candidate_caps_without_implicit_probe(self):
        kb_id = uuid4()
        settings = Settings(
            _env_file=None,
            CDP_SEARCH_DEFAULT_MODE="hybrid",
            CDP_SEARCH_CANDIDATE_TOP_K=6,
            CDP_SEARCH_KEYWORD_TOP_K=6,
            CDP_SEARCH_FINAL_TOP_K=3,
            CDP_RRF_K=50,
            CDP_RRF_MAX_CANDIDATES=4,
            CDP_RERANK_MAX_CANDIDATES=2,
            VLM_API_KEY=SecretStr("test-key"),
        )
        dense_matches = [
            {"rank": i + 1, "score": 1.0 - i * 0.1, "chunk_id": f"c{i}", "text": f"doc {i}"}
            for i in range(6)
        ]
        kw_matches = [
            {"rank": i + 1, "keyword_rank": i + 1, "keyword_score": 5.0 - i, "chunk_id": f"c{5 - i}", "text": f"doc {5 - i}"}
            for i in range(6)
        ]
        scope = {
            "kb_id": str(kb_id),
            "index_count": 1,
            "indexes": [{"index_id": str(uuid4())}],
            "config": {"collection": "col", "model": "qwen3-embedding-0.6b", "dimension": 1024},
            "model_config": {
                "provider": "local",
                "model": "qwen3-embedding-0.6b",
                "purpose": "embedding",
                "adapter": "openai_embedding",
                "endpoint": "http://127.0.0.1:19292/v1",
                "dimension": 1024,
                "fingerprint": "fp1",
            },
        }
        ranker = Model(
            "local", "qwen3-reranker-0.6b", "reranker", "llama_cpp_rerank",
            "http://127.0.0.1:19292/v1", SecretStr(""),
        )
        seen_rerank_docs: list[str] = []

        async def fake_rerank(model, query, documents, timeout=None, *, max_candidates=50):
            seen_rerank_docs.extend(documents)
            self.assertEqual(max_candidates, 2)
            return [(idx, 1.0 - idx * 0.1) for idx in range(len(documents))]

        req = Request({"type": "http", "headers": []})
        with (
            patch("app.api.model_dispatch.get_database_manager", return_value=object()),
            patch("app.api.model_dispatch.load_scope", AsyncMock(return_value=scope)),
            patch("app.api.model_dispatch.search_reranker", AsyncMock(return_value=ranker)),
            patch("app.api.model_dispatch.retrieve", AsyncMock(return_value={
                "stage": "P5-03", "kb_id": str(kb_id), "ready_index_count": 1,
                "matches": dense_matches, "result": "SEARCHED", "write_actions_performed": False,
                "timings_ms": {"embedding": 1.0, "dense": 1.0},
            })),
            patch("app.api.model_dispatch.keyword_search", AsyncMock(return_value=kw_matches)),
            patch("app.api.model_dispatch.rerank", side_effect=fake_rerank),
        ):
            result = await search(kb_id, SearchSelection(query="ECG"), req, settings)

        self.assertEqual(result["mode"], "hybrid")
        self.assertEqual(len(seen_rerank_docs), 2, "Reranker pool must be capped by CDP_RERANK_MAX_CANDIDATES")
        self.assertEqual(result["candidate_count"], 2)
        self.assertEqual(len(result["matches"]), 2)

        # Verify RRF determinism with explicit k & limit directly.
        fused_a = reciprocal_rank_fusion(
            [{"chunk_id": "a", "vector_rank": 1}, {"chunk_id": "b", "vector_rank": 2}],
            [{"chunk_id": "b", "keyword_rank": 1, "keyword_score": 2.0}, {"chunk_id": "c", "keyword_rank": 2, "keyword_score": 1.0}],
            k=60,
            limit=2,
        )
        self.assertEqual([item["chunk_id"] for item in fused_a], ["b", "a"])


@unittest.skipUnless(os.environ.get("P3_RUN_DB_INTEGRATION") == "1", "P3_RUN_DB_INTEGRATION not enabled")
class S5PostgresTaskSnapshotIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        from app.db.session import DatabaseManager
        from app.db.settings import get_database_settings

        clear_config_caches()
        self.db = DatabaseManager(get_database_settings())
        await self.db.probe()
        self.created_batches: list[UUID] = []
        self.created_docs: list[UUID] = []
        self.created_sources: list[UUID] = []

    async def asyncTearDown(self):
        from sqlalchemy import delete
        from app.models.business import BatchDocument, Document, ProcessingRun, SourceFile, UploadBatch

        async with self.db.session_factory() as session:
            async with session.begin():
                if self.created_docs:
                    await session.execute(delete(ProcessingRun).where(ProcessingRun.document_id.in_(self.created_docs)))
                if self.created_batches:
                    await session.execute(delete(BatchDocument).where(BatchDocument.batch_id.in_(self.created_batches)))
                    await session.execute(delete(UploadBatch).where(UploadBatch.id.in_(self.created_batches)))
                if self.created_docs:
                    await session.execute(delete(Document).where(Document.id.in_(self.created_docs)))
                if self.created_sources:
                    await session.execute(delete(SourceFile).where(SourceFile.id.in_(self.created_sources)))
        await self.db.dispose()
        clear_config_caches()

    async def _seed_registered_batch(self) -> tuple[UUID, UUID]:
        from app.models.business import BatchDocument, Document, SourceFile, UploadBatch

        source_id, doc_id, batch_id, occ_id = uuid4(), uuid4(), uuid4(), uuid4()
        self.created_sources.append(source_id)
        self.created_docs.append(doc_id)
        self.created_batches.append(batch_id)
        async with self.db.session_factory() as session:
            async with session.begin():
                session.add(SourceFile(id=source_id, sha256=source_id.hex * 2, size_bytes=128))
                await session.flush()
                session.add(Document(id=doc_id, source_file_id=source_id, title="s5-fixture.pdf"))
                session.add(UploadBatch(id=batch_id, status="local_registered", total_documents=1))
                await session.flush()
                session.add(
                    BatchDocument(
                        id=occ_id,
                        batch_id=batch_id,
                        document_id=doc_id,
                        original_filename="s5-fixture.pdf",
                        position=0,
                        status="local_registered",
                    )
                )
        return batch_id, occ_id

    async def test_enqueue_snapshots_worker_max_attempts_without_altering_existing_runs(self):
        from app.models.business import ProcessingRun
        from app.services.p3_durable_queue import enqueue_registered_live_batch

        batch_a, _ = await self._seed_registered_batch()
        with patch.dict(os.environ, {"WORKER_MAX_ATTEMPTS": "2"}):
            clear_config_caches()
            async with self.db.session_factory() as session:
                async with session.begin():
                    sum_a = await enqueue_registered_live_batch(session, batch_id=batch_a)

        batch_b, _ = await self._seed_registered_batch()
        with patch.dict(os.environ, {"WORKER_MAX_ATTEMPTS": "5"}):
            clear_config_caches()
            async with self.db.session_factory() as session:
                async with session.begin():
                    sum_b = await enqueue_registered_live_batch(session, batch_id=batch_b)

        async with self.db.session_factory() as session:
            run_a = await session.get(ProcessingRun, sum_a.run_ids[0])
            run_b = await session.get(ProcessingRun, sum_b.run_ids[0])
        self.assertEqual(run_a.max_attempts, 2, "Existing run must retain its snapshotted max_attempts")
        self.assertEqual(run_b.max_attempts, 5, "New run must pick up updated WORKER_MAX_ATTEMPTS")


if __name__ == "__main__":
    unittest.main()
