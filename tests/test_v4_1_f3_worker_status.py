"""V4.1 F3 targeted tests for Worker instance liveness, config consistency, and task aggregation."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from tests.release_identity_fixture import human_client, sign_in

from app.core.config import get_config_bundle, get_settings
from app.db.session import get_database_manager
from app.db.settings import get_database_settings
from app.main import app


def clear_settings_cache() -> None:
    get_config_bundle.cache_clear()
    get_settings.cache_clear()
    get_database_settings.cache_clear()
    get_database_manager.cache_clear()
from app.services.worker_runtime_status import (
    INSTANCE_HEARTBEAT_TTL_SECONDS,
    evaluate_worker_liveness,
    load_worker_instances,
    mark_worker_instance_stopped,
    query_worker_task_overview,
    write_worker_instance_heartbeat,
)


class WorkerRuntimeLivenessUnitTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.data_dir = Path(self.tmp.name)
        self.now = datetime(2026, 12, 10, 12, 0, 0, tzinfo=timezone.utc)
        self.api_digest = "a" * 64

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_idle_and_busy_worker_heartbeats_report_healthy(self) -> None:
        write_worker_instance_heartbeat(
            data_dir=self.data_dir,
            worker_id="cdp-worker-idle1",
            shared_config_digest=self.api_digest,
            role="active",
            activity="idle",
            now=self.now - timedelta(seconds=10),
        )
        instances = load_worker_instances(self.data_dir, api_shared_digest=self.api_digest, now=self.now)
        res = evaluate_worker_liveness(instances=instances, db_worker_config=None, api_shared_digest=self.api_digest)
        self.assertEqual(res["status"], "healthy")
        self.assertEqual(res["instance_count"], 1)
        self.assertEqual(res["basis"], "worker_instance_heartbeat")
        self.assertEqual(res["config_consistency"], "matched")
        self.assertEqual(res["instances"][0]["activity"], "idle")

        # Update to busy while executing a job -> still healthy with activity=busy
        write_worker_instance_heartbeat(
            data_dir=self.data_dir,
            worker_id="cdp-worker-idle1",
            shared_config_digest=self.api_digest,
            role="active",
            activity="busy",
            now=self.now - timedelta(seconds=2),
        )
        instances = load_worker_instances(self.data_dir, api_shared_digest=self.api_digest, now=self.now)
        res = evaluate_worker_liveness(instances=instances, db_worker_config=None, api_shared_digest=self.api_digest)
        self.assertEqual(res["status"], "healthy")
        self.assertEqual(res["instances"][0]["activity"], "busy")

    def test_expired_and_stopped_heartbeats_report_abnormal_never_healthy_even_if_digest_matches(self) -> None:
        write_worker_instance_heartbeat(
            data_dir=self.data_dir,
            worker_id="cdp-worker-crashed",
            shared_config_digest=self.api_digest,  # matches API digest, yet expired!
            role="active",
            activity="idle",
            now=self.now - timedelta(seconds=INSTANCE_HEARTBEAT_TTL_SECONDS + 15),
        )
        instances = load_worker_instances(self.data_dir, api_shared_digest=self.api_digest, now=self.now)
        res = evaluate_worker_liveness(
            instances=instances,
            db_worker_config={"state": "stale", "shared_digest": self.api_digest},
            api_shared_digest=self.api_digest,
        )
        self.assertEqual(res["status"], "abnormal")
        self.assertEqual(res["reason"], "heartbeat_expired")
        self.assertEqual(res["instance_count"], 0)
        # Config match must NEVER make a stale/dead worker healthy
        self.assertNotEqual(res["config_consistency"], "matched")

        # Clean planned stop also reports abnormal with distinct reason=worker_stopped
        mark_worker_instance_stopped(
            data_dir=self.data_dir,
            worker_id="cdp-worker-crashed",
            shared_config_digest=self.api_digest,
            now=self.now - timedelta(seconds=1),
        )
        instances = load_worker_instances(self.data_dir, api_shared_digest=self.api_digest, now=self.now)
        res = evaluate_worker_liveness(instances=instances, db_worker_config=None, api_shared_digest=self.api_digest)
        self.assertEqual(res["status"], "abnormal")
        self.assertEqual(res["reason"], "worker_stopped")
        self.assertEqual(res["instance_count"], 0)

    def test_missing_worker_status_reports_unknown_and_stale_db_fallback_reports_abnormal(self) -> None:
        res = evaluate_worker_liveness(instances=[], db_worker_config=None, api_shared_digest=self.api_digest)
        self.assertEqual(res["status"], "unknown")
        self.assertIsNone(res["instance_count"])
        self.assertIsNone(res["last_heartbeat_at"])

        # Fallback DB stale row with matching digest MUST still be abnormal!
        stale_res = evaluate_worker_liveness(
            instances=[],
            db_worker_config={
                "state": "stale",
                "shared_digest": self.api_digest,
                "last_seen": self.now - timedelta(seconds=120),
            },
            api_shared_digest=self.api_digest,
        )
        self.assertEqual(stale_res["status"], "abnormal")
        self.assertEqual(stale_res["reason"], "heartbeat_expired")
        self.assertEqual(stale_res["instance_count"], 0)

    def test_multi_worker_isolation_config_mismatch_and_corrupt_file_resilience(self) -> None:
        write_worker_instance_heartbeat(
            data_dir=self.data_dir,
            worker_id="cdp-worker-alpha",
            shared_config_digest=self.api_digest,
            role="active",
            activity="idle",
            now=self.now - timedelta(seconds=5),
        )
        write_worker_instance_heartbeat(
            data_dir=self.data_dir,
            worker_id="cdp-worker-beta",
            shared_config_digest="b" * 64,  # mismatch!
            role="standby",
            activity="standby",
            now=self.now - timedelta(seconds=8),
        )
        # Drop a corrupt JSON file into workers dir -> must be ignored safely
        (self.data_dir / "state" / "workers" / "corrupt.json").write_text("{not-json", encoding="utf-8")

        instances = load_worker_instances(self.data_dir, api_shared_digest=self.api_digest, now=self.now)
        res = evaluate_worker_liveness(instances=instances, db_worker_config=None, api_shared_digest=self.api_digest)
        self.assertEqual(res["status"], "healthy")
        self.assertEqual(res["instance_count"], 2)
        self.assertEqual(res["config_consistency"], "mismatch")
        ids = {item["worker_id"] for item in res["instances"]}
        self.assertEqual(ids, {"cdp-worker-alpha", "cdp-worker-beta"})

    def test_worker_status_endpoint_requires_admin_and_returns_no_store(self) -> None:
        token = "f3-secret-token-1234567890abcdef"
        env = {
            "CDP_MODEL_ADMIN_ID": "f3-op",
            "CDP_MODEL_ADMIN_TOKEN": token,
            "DATA_DIR": str(self.data_dir),
        }
        write_worker_instance_heartbeat(
            data_dir=self.data_dir,
            worker_id="cdp-worker-api-test",
            shared_config_digest=self.api_digest,
            role="active",
            activity="idle",
        )
        fake_tasks = {
            "available": True,
            "scope": "processing_runs (p3-live-unpinned-v1 / p3-live-recaption-v1)",
            "scope_label": "Durable Worker 文档处理任务（PDF 解析与图片重解读）",
            "failed_scope_note": "累计终态失败数",
            "waiting_claim": 2,
            "running": 1,
            "waiting_retry": 3,
            "failed": 4,
            "expired_lease": 1,
            "secondary_queues": {},
        }
        with patch.dict(os.environ, env, clear=False):
            clear_settings_cache()
            client = self.enterContext(human_client(app))
            # Unauthenticated blocked
            unauth = client.get("/api/v1/settings/worker-status")
            self.assertIn(unauth.status_code, (401, 403))

            with patch("app.api.system_settings.get_database_manager", return_value=object()), \
                 patch("app.api.system_settings.connections.postgres_identity", new=AsyncMock(return_value={"revision": "20261210_0014"})), \
                 patch("app.services.worker_runtime_status.compare_worker_config", new=AsyncMock(return_value={"state": "matched"})), \
                 patch("app.services.worker_runtime_status.query_worker_task_overview", new=AsyncMock(return_value=fake_tasks)):
                sign_in(client)
                resp = client.get(
                    "/api/v1/settings/worker-status",
                    headers={"Authorization": f"Bearer {token}"},
                )
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.headers.get("cache-control"), "no-store")
            body = resp.json()
            self.assertEqual(body["worker"]["status"], "healthy")
            self.assertEqual(body["worker"]["instance_count"], 1)
            self.assertEqual(body["tasks"]["waiting_claim"], 2)
            self.assertEqual(body["tasks"]["waiting_retry"], 3)
            self.assertEqual(body["tasks"]["running"], 1)
            self.assertEqual(body["tasks"]["expired_lease"], 1)
            self.assertEqual(body["tasks"]["failed"], 4)
            # Zero secret leakage
            self.assertNotIn(token, resp.text)
            clear_settings_cache()


@unittest.skipUnless(os.getenv("DATABASE_URL"), "Requires isolated PostgreSQL DATABASE_URL")
class WorkerTaskAggregationIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_sql_aggregation_mutex_claim_vs_retry_and_expired_lease_isolation(self) -> None:
        from types import SimpleNamespace
        from sqlalchemy import text
        from sqlalchemy.ext.asyncio import create_async_engine
        from tests.test_s7_3_final_integration import _test_database
        from app.services.live_artifact_publication import UNPINNED_PREFIX
        from app.services.p3_durable_queue import PIPELINE_VERSION

        # The legacy manager reads separate DATABASE_* fields and ignores DATABASE_URL.
        # Only seed the explicitly marked, disposable PG used by run_s73_isolated.ps1.
        db = SimpleNamespace(engine=create_async_engine(_test_database()))
        self.addAsyncCleanup(db.engine.dispose)
        async with db.engine.connect() as conn:
            self.assertEqual(await conn.scalar(text("SELECT current_setting('cdp.isolated', true)")), "s710")
        src_id = uuid4()
        doc_id = uuid4()
        run_ids = [uuid4() for _ in range(7)]
        try:
            async with db.engine.begin() as conn:
                await conn.execute(
                    text("""
                        INSERT INTO source_files (id, sha256, size_bytes, mime_type, storage_status, bucket, object_key)
                        VALUES (:id, :sha, 123, 'application/pdf', 'available', 'b', :key)
                    """),
                    {"id": src_id, "sha": uuid4().hex + uuid4().hex, "key": f"f3/{src_id.hex}.pdf"},
                )
                await conn.execute(
                    text("INSERT INTO documents (id, source_file_id, title) VALUES (:id, :sid, 'F3 Test Doc')"),
                    {"id": doc_id, "sid": src_id},
                )
                # 0: waiting_claim (queued, next_retry_at NULL)
                await conn.execute(
                    text("""
                        INSERT INTO processing_runs (id, document_id, processing_fingerprint, pipeline_version, status, attempt_count, max_attempts, next_retry_at)
                        VALUES (:id, :doc, :fp, :pv, 'queued', 0, 3, NULL)
                    """),
                    {"id": run_ids[0], "doc": doc_id, "fp": UNPINNED_PREFIX + run_ids[0].hex[:20], "pv": PIPELINE_VERSION},
                )
                # 1: waiting_claim (queued, next_retry_at in past -> eligible for claim now!)
                await conn.execute(
                    text("""
                        INSERT INTO processing_runs (id, document_id, processing_fingerprint, pipeline_version, status, attempt_count, max_attempts, next_retry_at)
                        VALUES (:id, :doc, :fp, :pv, 'queued', 1, 3, clock_timestamp() - interval '10 seconds')
                    """),
                    {"id": run_ids[1], "doc": doc_id, "fp": UNPINNED_PREFIX + run_ids[1].hex[:20], "pv": PIPELINE_VERSION},
                )
                # 2: waiting_retry (queued, next_retry_at in future -> MUST NOT be counted in waiting_claim!)
                await conn.execute(
                    text("""
                        INSERT INTO processing_runs (id, document_id, processing_fingerprint, pipeline_version, status, attempt_count, max_attempts, next_retry_at)
                        VALUES (:id, :doc, :fp, :pv, 'queued', 1, 3, clock_timestamp() + interval '120 seconds')
                    """),
                    {"id": run_ids[2], "doc": doc_id, "fp": UNPINNED_PREFIX + run_ids[2].hex[:20], "pv": PIPELINE_VERSION},
                )
                # 3: running with valid lease -> counted in running
                await conn.execute(
                    text("""
                        INSERT INTO processing_runs (id, document_id, processing_fingerprint, pipeline_version, status, attempt_count, max_attempts, worker_id, lease_token, heartbeat_at, lease_expires_at)
                        VALUES (:id, :doc, :fp, :pv, 'running', 1, 3, 'w1', :tok, clock_timestamp(), clock_timestamp() + interval '60 seconds')
                    """),
                    {"id": run_ids[3], "doc": doc_id, "fp": UNPINNED_PREFIX + run_ids[3].hex[:20], "pv": PIPELINE_VERSION, "tok": uuid4()},
                )
                # 4: running with EXPIRED lease -> MUST be in expired_lease, NOT running!
                await conn.execute(
                    text("""
                        INSERT INTO processing_runs (id, document_id, processing_fingerprint, pipeline_version, status, attempt_count, max_attempts, worker_id, lease_token, heartbeat_at, lease_expires_at)
                        VALUES (:id, :doc, :fp, :pv, 'running', 1, 3, 'w-dead', :tok, clock_timestamp() - interval '120 seconds', clock_timestamp() - interval '30 seconds')
                    """),
                    {"id": run_ids[4], "doc": doc_id, "fp": UNPINNED_PREFIX + run_ids[4].hex[:20], "pv": PIPELINE_VERSION, "tok": uuid4()},
                )
                # 5: failed in Durable pipeline -> counted in failed
                await conn.execute(
                    text("""
                        INSERT INTO processing_runs (id, document_id, processing_fingerprint, pipeline_version, status, attempt_count, max_attempts)
                        VALUES (:id, :doc, :fp, :pv, 'failed', 3, 3)
                    """),
                    {"id": run_ids[5], "doc": doc_id, "fp": UNPINNED_PREFIX + run_ids[5].hex[:20], "pv": PIPELINE_VERSION},
                )
                # 6: failed in LEGACY non-durable pipeline -> excluded from Durable Worker count!
                await conn.execute(
                    text("""
                        INSERT INTO processing_runs (id, document_id, processing_fingerprint, pipeline_version, status, attempt_count, max_attempts)
                        VALUES (:id, :doc, :fp, 'legacy-v0', 'failed', 1, 1)
                    """),
                    {"id": run_ids[6], "doc": doc_id, "fp": "legacy-" + run_ids[6].hex[:20]},
                )

            agg = await query_worker_task_overview(db)
            self.assertTrue(agg["available"])
            self.assertEqual(agg["waiting_claim"], 2)
            self.assertEqual(agg["waiting_retry"], 1)
            self.assertEqual(agg["running"], 1)
            self.assertEqual(agg["expired_lease"], 1)
            self.assertEqual(agg["failed"], 1)
        finally:
            async with db.engine.begin() as conn:
                await conn.execute(text("DELETE FROM processing_runs WHERE document_id = :doc"), {"doc": doc_id})
                await conn.execute(text("DELETE FROM documents WHERE id = :doc"), {"doc": doc_id})
                await conn.execute(text("DELETE FROM source_files WHERE id = :sid"), {"sid": src_id})


if __name__ == "__main__":
    unittest.main()
