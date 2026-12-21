"""Isolated acceptance tests for V4.1 Release-0 controlled business data reset.

Covers all 16 Section 10 scenarios on disposable air-gapped PostgreSQL (20261210_0015)
with synthetic MinIO/Milvus/DATA_DIR/ConfigHistory fixtures and zero real model calls.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase, skipUnless
from unittest.mock import patch
from uuid import uuid4

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from minio.error import S3Error
from pydantic import SecretStr
from sqlalchemy import bindparam, text
from sqlalchemy.dialects.postgresql import JSONB

from app.api import knowledge_bases, model_dispatch
from app.core.config import get_settings
from app.core.config_loader import load_config
from app.db.session import get_db_session
from app.services import business_data_reset as reset_svc
from app.services import default_models, model_directory as registry, worker_runtime_status
from app.services.legacy_batch_service import LegacyBatch, LegacyUpload
from app.services.live_upload_registration import register_live_batch
from app.services.model_registry import select_model
from tests.test_kb_embedding_integration import seed_index
from tests.test_v4_s3_model_registry import OPERATOR, fixture_database


BASE_CONFIG = Path(__file__).resolve().parents[1] / "config"


@dataclass
class _FakeBucket:
    name: str


@dataclass
class _FakeObject:
    object_name: str


class FakeMinioClient:
    """In-memory MinIO fixture supporting shared/external buckets and fault injection."""

    def __init__(self, initial: dict[str, dict[str, bytes]]):
        self.buckets: dict[str, dict[str, bytes]] = {b: dict(objs) for b, objs in initial.items()}
        self.fail_on_key: str | None = None
        self.removed_buckets: list[str] = []

    def list_buckets(self):
        return [_FakeBucket(name) for name in sorted(self.buckets)]

    def list_objects(self, bucket: str, recursive: bool = True):
        return [_FakeObject(k) for k in sorted(self.buckets.get(bucket, {}))]

    def remove_object(self, bucket: str, key: str):
        if self.fail_on_key == key:
            raise RuntimeError("INJECTED_MINIO_TRANSIENT_FAILURE")
        if bucket not in self.buckets or key not in self.buckets[bucket]:
            raise S3Error("NoSuchKey", "not found", key, "req", "host", None)
        del self.buckets[bucket][key]

    def remove_bucket(self, bucket: str):
        self.removed_buckets.append(bucket)
        raise AssertionError("Reset must NEVER delete MinIO buckets!")


class FakeMilvusClient:
    """In-memory Milvus fixture supporting CDP + external collections and fault injection."""

    def __init__(self, initial: dict[str, int]):
        self.collections: dict[str, int] = dict(initial)
        self.fail_on_collection: str | None = None

    def list_collections(self, timeout: int = 5):
        return sorted(self.collections)

    def get_collection_stats(self, name: str):
        return {"row_count": self.collections[name]}

    def drop_collection(self, name: str):
        if self.fail_on_collection == name:
            raise RuntimeError("INJECTED_MILVUS_TRANSIENT_FAILURE")
        self.collections.pop(name, None)


@skipUnless(os.environ.get("CDP_RESET_DB_TEST") == "1", "requires disposable 0015 PostgreSQL")
class BusinessDataResetAcceptanceTests(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.db = fixture_database()
        self.addAsyncCleanup(self.db.dispose)
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config_dir = self.root / "config"
        self.data_dir = self.root / "data"
        copytree(BASE_CONFIG, self.config_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        # Preserve a config history marker file in config_dir and state/experiments in data_dir.
        (self.config_dir / ".settings-history.json").write_text('{"schema_version":1,"profiles":{}}', encoding="utf-8")
        (self.data_dir / "state").mkdir(parents=True, exist_ok=True)
        (self.data_dir / "state" / "connection_probes.json").write_text('{"schema_version":1,"probes":{}}', encoding="utf-8")
        (self.data_dir / "experiments").mkdir(parents=True, exist_ok=True)
        (self.data_dir / "experiments" / "notes.md").write_text("keep me", encoding="utf-8")
        self.outside_secret_file = self.root / "outside_target.txt"
        self.outside_secret_file.write_text("NEVER DELETE OUTSIDE DATA_DIR", encoding="utf-8")

        env = {
            "CDP_CONFIG_MODE": "yaml",
            "CDP_CONFIG_DIR": str(self.config_dir),
            "CDP_DATA_DIR": str(self.data_dir),
            "DATABASE_HOST": "127.0.0.1",
            "DATABASE_PORT": "15432",
            "DATABASE_USER": "cdp_app",
            "DATABASE_NAME": "document_rag",
            "DATABASE_PASSWORD": "cdp-isolated-fixture",
            "VLM_API_KEY": "fixture-cloud-key",
            "MINIO_ACCESS_KEY": "fixture-minio-ak",
            "MINIO_SECRET_KEY": "fixture-minio-sk",
        }
        self.bundle = load_config(mode="yaml", config_dir=self.config_dir, environ=env)
        self.settings = self.bundle.settings

        # Clean existing business data if any before seeding a rich test world.
        async with self.db.engine.begin() as conn:
            for table in reset_svc.BUSINESS_DELETE_ORDER:
                await conn.execute(text(f'DELETE FROM "{table}"'))
            await conn.execute(text("DELETE FROM agent_node_model_profile_events"))
            await conn.execute(text("DELETE FROM agent_node_model_profiles"))
            # Reset system_default_models to clean state.
            await conn.execute(
                text(
                    """UPDATE system_default_models
                       SET chat_model_id=NULL, chat_provider_id=NULL, chat_explicit=false,
                           vlm_caption_model_id=NULL, vlm_caption_provider_id=NULL, vlm_caption_explicit=false,
                           kb_provider_id=NULL, kb_embedding_model_id=NULL, kb_reranker_model_id=NULL, kb_explicit=false"""
                )
            )

        # Preserve the orphan seed and use a separate verified pair for new bindings.
        from tests.fixtures.v4_s3_database import verified_vision_pair
        self.vision_name = "reset-" + uuid4().hex
        _, caption = await verified_vision_pair(self.db, self.settings, "local", self.vision_name)
        async with self.db.engine.begin() as conn:
            self.registry_before = set((await conn.execute(text("SELECT id FROM model_registry"))).scalars())
            self.assertGreaterEqual(len(self.registry_before), 11)
            self.local_ids: dict[str, object] = {"vlm_caption": caption["id"]}
            for cap, name, dim in (
                ("embedding", "qwen3-embedding-0.6b", 1024),
                ("reranker", "qwen3-reranker-0.6b", None),
            ):
                row = await registry.find_model(conn, "local", cap, name)
                meta = dict(row["model_metadata"] or {})
                if dim:
                    meta["dimension"] = dim
                from app.services.model_availability import model_policy_digest
                m = registry.to_model(self.settings, {**row, "model_metadata": meta}, dimension=dim)
                await conn.execute(
                    text(
                        """UPDATE model_registry
                           SET enabled=true, visible=true, is_default=true, verification_status='verified',
                               verified_at=now(), verified_policy=:p, model_metadata=:meta
                           WHERE id=:id"""
                    ).bindparams(bindparam("meta", type_=JSONB)),
                    {"p": model_policy_digest(m), "meta": meta, "id": row["id"]},
                )
                await conn.execute(
                    text("UPDATE model_identities SET enabled=true, visible=true WHERE id=:id"),
                    {"id": row["identity_id"]},
                )
                self.local_ids[cap] = row["id"]

            # Configure Global Default Models (VLM + KB E/R) and a Workflow profile!
            row_ver = (await conn.execute(text("SELECT row_version FROM system_default_models WHERE singleton"))).scalar_one()
            await default_models.set_vlm_caption_default(
                conn, self.settings, OPERATOR, model_id=self.local_ids["vlm_caption"], row_version=row_ver
            )
            row_ver = (await conn.execute(text("SELECT row_version FROM system_default_models WHERE singleton"))).scalar_one()
            await default_models.set_knowledge_base_default(
                conn, self.settings, OPERATOR,
                embedding_model_id=self.local_ids["embedding"],
                reranker_model_id=self.local_ids["reranker"],
                row_version=row_ver,
            )
            wf_id = uuid4()
            await conn.execute(
                text(
                    """INSERT INTO agent_node_model_profiles
                       (id, graph_key, graph_version, profile_key, node_key, binding_key, profile_name,
                        model_id, identity_id, capability, required_features, generation_options, lifecycle)
                       VALUES (:id, 'paper_agent', 'v1', 'default', 'vision_node', 'primary', 'Vision Node',
                               :mid, :identity, 'vlm_caption', '[]'::jsonb, '{}'::jsonb, 'active')"""
                ),
                {"id": wf_id, "mid": self.local_ids["vlm_caption"], "identity": caption["identity_id"]},
            )
            await conn.execute(
                text(
                    """INSERT INTO agent_node_model_profile_events
                       (id, profile_id, actor, row_version, config_version, lifecycle)
                       VALUES (:eid, :pid, :actor, 1, 1, 'active')"""
                ),
                {"eid": uuid4(), "pid": wf_id, "actor": OPERATOR},
            )

            # Seed rich business world: 2 KBs, shared SourceFile + SHA256, 2 docs, upload batch,
            # completed + failed runs, stage run, artifacts, chunks, BM25 keyword projection,
            # vector indexes, vector_index_jobs, rebuild, auto_index_requests, reranker binding!
            self.kb1, self.kb2 = uuid4(), uuid4()
            await conn.execute(text("INSERT INTO knowledge_bases (id, name) VALUES (:k1, 'KB One'), (:k2, 'KB Two')"),
                               {"k1": self.kb1, "k2": self.kb2})
            embed_snap = select_model(self.settings, "embedding", "local", "qwen3-embedding-0.6b").snapshot()
            await conn.execute(
                text("INSERT INTO knowledge_base_embedding_configs (kb_id, config) VALUES (:k1, :c), (:k2, :c)")
                .bindparams(bindparam("c", type_=JSONB)),
                {"k1": self.kb1, "k2": self.kb2, "c": embed_snap},
            )
            await conn.execute(
                text("INSERT INTO knowledge_base_reranker_bindings (kb_id, model_id, source) VALUES (:k1, :rm, 'default')"),
                {"k1": self.kb1, "rm": self.local_ids["reranker"]},
            )
            seeded = await seed_index(conn, self.kb1, embed_snap)
            self.shared_sha = (
                await conn.execute(text("SELECT sha256 FROM source_files WHERE id=:id"), {"id": seeded["source"]})
            ).scalar_one()
            # Update seed_index fixture artifact to live in cdp-artifacts (not fake 'fixture' bucket).
            await conn.execute(
                text("UPDATE document_artifacts SET bucket='cdp-artifacts', object_key='live-instances/run1/seed.md' WHERE id=:id"),
                {"id": seeded["artifact"]},
            )
            await conn.execute(
                text("UPDATE source_files SET storage_status='available', bucket='cdp-originals', object_key='sources/shared/paper.pdf' WHERE id=:id"),
                {"id": seeded["source"]},
            )
            await conn.execute(
                text("INSERT INTO knowledge_base_documents (kb_id, document_id) VALUES (:k2, :d)"),
                {"k2": self.kb2, "d": seeded["doc"]},
            )
            sf2, doc2 = uuid4(), uuid4()
            await conn.execute(
                text(
                    """INSERT INTO source_files (id, sha256, size_bytes, storage_status, bucket, object_key)
                       VALUES (:id, :sha, 2048, 'available', 'cdp-originals', 'sources/doc2/paper2.pdf')"""
                ),
                {"id": sf2, "sha": "b" * 64},
            )
            await conn.execute(
                text("INSERT INTO documents (id, source_file_id, title) VALUES (:d, :sf, 'Second Paper')"),
                {"d": doc2, "sf": sf2},
            )
            await conn.execute(
                text("INSERT INTO knowledge_base_documents (kb_id, document_id) VALUES (:k2, :d)"),
                {"k2": self.kb2, "d": doc2},
            )
            batch_id = uuid4()
            await conn.execute(
                text("INSERT INTO upload_batches (id, total_documents, completed_documents, failed_documents) VALUES (:b, 2, 1, 1)"),
                {"b": batch_id},
            )
            await conn.execute(
                text(
                    """INSERT INTO batch_documents (id, batch_id, document_id, original_filename, position)
                       VALUES (:id1, :b, :d1, 'paper1.pdf', 0), (:id2, :b, :d2, 'paper2.pdf', 1)"""
                ),
                {"id1": uuid4(), "id2": uuid4(), "b": batch_id, "d1": seeded["doc"], "d2": doc2},
            )
            failed_run = uuid4()
            await conn.execute(
                text(
                    """INSERT INTO processing_runs (id, document_id, processing_fingerprint, pipeline_version, status, attempt_count, max_attempts)
                       VALUES (:r, :d, :fp, 'v4-test', 'failed', 3, 3)"""
                ),
                {"r": failed_run, "d": doc2, "fp": "e" * 64},
            )
            await conn.execute(
                text(
                    """INSERT INTO processing_stage_runs (id, processing_run_id, stage_name, attempt, status)
                       VALUES (:id, :r, 'mineru', 1, 'failed')"""
                ),
                {"id": uuid4(), "r": failed_run},
            )
            await conn.execute(
                text("INSERT INTO processing_run_model_configs (run_id, config) VALUES (:r, :cfg)").bindparams(bindparam("cfg", type_=JSONB)),
                {"r": seeded["run"], "cfg": {"provider": "local", "model": self.vision_name, "purpose": "vlm_caption"}},
            )
            await conn.execute(
                text(
                    """INSERT INTO document_artifacts
                       (id, document_id, processing_run_id, artifact_type, bucket, object_key, sha256, size_bytes, status)
                       VALUES (:a1, :d, :r, 'final_markdown', 'cdp-artifacts', 'live-instances/run1/final.md', :s1, 100, 'available'),
                              (:a2, :d, :r, 'extracted_image', 'complex-document-assets', 'documents/doc1/fig1.png', :s2, 200, 'available')"""
                ),
                {"a1": uuid4(), "a2": uuid4(), "d": seeded["doc"], "r": seeded["run"], "s1": "1" * 64, "s2": "2" * 64},
            )
            await conn.execute(
                text(
                    """INSERT INTO vector_index_jobs (id, kb_id, source_file_id, run_id, chunk_build_id, config, status, phase)
                       VALUES (:id, :kb, :sf, :r, :b, :cfg, 'completed', 'complete')"""
                ).bindparams(bindparam("cfg", type_=JSONB)),
                {"id": uuid4(), "kb": self.kb1, "sf": seeded["source"], "r": seeded["run"], "b": seeded["build"], "cfg": embed_snap},
            )
            await conn.execute(
                text(
                    """INSERT INTO auto_index_requests (kb_id, run_id, status)
                       VALUES (:kb, :r, 'ready')"""
                ),
                {"kb": self.kb1, "r": seeded["run"]},
            )
            await conn.execute(
                text(
                    """INSERT INTO knowledge_base_embedding_rebuilds (id, kb_id, source_fingerprint, config, targets, status, total_chunks)
                       VALUES (:id, :kb, :fp, :cfg, '[]'::jsonb, 'failed', 1)"""
                ).bindparams(bindparam("cfg", type_=JSONB)),
                {"id": uuid4(), "kb": self.kb1, "fp": "f" * 64, "cfg": embed_snap},
            )
            self.seeded = seeded

        # Populate business files in DATA_DIR (all 5 subdirs).
        for subdir, rel in (
            ("uploads", "batch1/paper.pdf"),
            ("mineru", "batch1/doc1/result.zip"),
            ("outputs", "batch1/doc1/final.md"),
            ("tasks", "batch1/state.json"),
            ("vlm_checkpoints", "batch1/doc1/cp.json"),
        ):
            p = self.data_dir / subdir / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("synthetic business payload", encoding="utf-8")

        # Populate fake MinIO with CDP objects + orphan CDP objects + Milvus's internal a-bucket + another project's bucket!
        self.minio = FakeMinioClient({
            "a-bucket": {"files/milvus-segment-001.bin": b"MILVUS_INTERNAL_DO_NOT_TOUCH"},
            "other-project-bucket": {"reports/2026.pdf": b"OTHER_PROJECT_DO_NOT_TOUCH"},
            "cdp-originals": {
                "sources/shared/paper.pdf": b"%PDF-1.4",
                "sources/doc2/paper2.pdf": b"%PDF-1.4-2",
            },
            "cdp-artifacts": {
                "live-instances/run1/seed.md": b"# seed",
                "live-instances/run1/final.md": b"# md",
                "legacy-instances/old/stale.md": b"# orphan",
            },
            "complex-document-assets": {
                "documents/doc1/fig1.png": b"PNG",
                "documents/orphan/fig2.png": b"PNG2",
            },
        })

        # Populate fake Milvus with referenced CDP collection + orphan CDP collection + another project's collection!
        ref_col = (
            await self._scalar("SELECT collection_name FROM knowledge_base_vector_indexes LIMIT 1")
        )
        self.milvus = FakeMilvusClient({
            ref_col: 12,
            "cdp_v5_d1024_953a1f9f2dadcb5d3e12f8aa": 6,  # orphan CDP collection
            "other_project_embeddings_v1": 500,          # non-CDP collection MUST survive!
        })

        # Create a verified dummy backup file + manifest.
        self.backup_file = self.root / "document_rag-pre-reset.dump"
        self.backup_file.write_bytes(b"PGDMP-SYNTHETIC-BACKUP-PAYLOAD-123456")
        self.backup_sha = sha256(self.backup_file.read_bytes()).hexdigest()
        self.backup_manifest = self.root / "backup-manifest.json"
        self.backup_manifest.write_text(
            json.dumps({
                "pg_dump_file": self.backup_file.name,
                "pg_dump_sha256": self.backup_sha,
                "created_at": "2026-12-10T15:00:00Z",
                "alembic_version": "20261210_0015",
            }),
            encoding="utf-8",
        )

    async def _scalar(self, sql: str):
        async with self.db.engine.connect() as conn:
            return (await conn.execute(text(sql))).scalar_one()

    async def test_all_16_reset_acceptance_scenarios(self):
        # === Scenario 1: Dry-run produces ZERO changes ===
        plan = await reset_svc.build_reset_plan(
            bundle=self.bundle, db=self.db, minio_client=self.minio, milvus_client=self.milvus
        )
        self.assertEqual(plan["blocking_issues"], [])
        self.assertEqual(plan["postgresql"]["business_counts"]["knowledge_bases"], 2)
        self.assertEqual(plan["postgresql"]["business_counts"]["source_files"], 2)
        self.assertEqual(plan["postgresql"]["business_counts"]["documents"], 2)
        self.assertEqual(plan["postgresql"]["preserved_counts"]["model_registry"], len(self.registry_before))
        self.assertEqual(plan["postgresql"]["preserved_counts"]["agent_node_model_profiles"], 1)
        self.assertEqual(plan["minio"]["preserved_external_buckets"], ["a-bucket", "other-project-bucket"])
        self.assertEqual(len(plan["minio"]["planned_objects"]), 7)
        self.assertEqual(len(plan["milvus"]["planned_collections"]), 2)
        self.assertEqual(
            [c["collection"] for c in plan["milvus"]["preserved_external_collections"]],
            ["other_project_embeddings_v1"],
        )
        # Confirm dry-run mutated NOTHING.
        self.assertEqual(await self._scalar("SELECT count(*) FROM knowledge_bases"), 2)
        self.assertEqual(len(self.minio.buckets["cdp-originals"]), 2)
        self.assertEqual(len(self.milvus.collections), 3)

        plan_path = self.root / "reset-plan.json"
        reset_svc.save_plan(plan, plan_path)

        base_exec = dict(
            plan_path=plan_path,
            plan_id=plan["plan_id"],
            confirm_env=plan["expected_env_confirm"],
            confirm_phrase=plan["expected_confirm_phrase"],
            confirm_writes_frozen=True,
            backup_manifest=self.backup_manifest,
            bundle=self.bundle,
            db=self.db,
            minio_client=self.minio,
            milvus_client=self.milvus,
        )

        # === Scenario 2: Active task / running worker rejects execution ===
        queued_run = uuid4()
        async with self.db.engine.begin() as conn:
            await conn.execute(
                text(
                    """INSERT INTO processing_runs (id, document_id, processing_fingerprint, pipeline_version, status)
                       VALUES (:r, :d, :fp, 'v4-test', 'running')"""
                ),
                {"r": queued_run, "d": self.seeded["doc"], "fp": "9" * 64},
            )
        with self.assertRaises(reset_svc.ResetGuardError) as ctx:
            await reset_svc.execute_reset(**base_exec)
        self.assertEqual(ctx.exception.code, "ACTIVE_TASKS_PRESENT")
        async with self.db.engine.begin() as conn:
            await conn.execute(text("DELETE FROM processing_runs WHERE id=:r"), {"r": queued_run})

        # Also check fresh worker heartbeat blocks execution!
        shared_digest = plan["identity"]["shared_config_digest"]
        worker_runtime_status.write_worker_instance_heartbeat(
            data_dir=self.data_dir,
            worker_id="active-worker-1",
            shared_config_digest=shared_digest,
            ttl_seconds=60,
        )
        with self.assertRaises(reset_svc.ResetGuardError) as ctx:
            await reset_svc.execute_reset(**base_exec)
        self.assertEqual(ctx.exception.code, "ACTIVE_WORKERS_DETECTED")
        worker_runtime_status.mark_worker_instance_stopped(
            data_dir=self.data_dir,
            worker_id="active-worker-1",
            shared_config_digest=shared_digest,
        )

        # === Scenario 3: Missing / checksum-mismatched backup rejects execution ===
        with self.assertRaises(reset_svc.ResetGuardError) as ctx:
            await reset_svc.execute_reset(**{**base_exec, "backup_manifest": None, "backup_file": None, "backup_sha256": None})
        self.assertEqual(ctx.exception.code, "BACKUP_NOT_VERIFIED")

        with self.assertRaises(reset_svc.ResetGuardError) as ctx:
            await reset_svc.execute_reset(
                **{**base_exec, "backup_manifest": None, "backup_file": self.backup_file, "backup_sha256": "0" * 64}
            )
        self.assertEqual(ctx.exception.code, "BACKUP_CHECKSUM_MISMATCH")

        # === Scenario 4: Wrong env / wrong confirmation phrase / unfrozen writes rejects execution ===
        with self.assertRaises(reset_svc.ResetGuardError) as ctx:
            await reset_svc.execute_reset(**{**base_exec, "confirm_env": "wrong_db@127.0.0.1:5432"})
        self.assertEqual(ctx.exception.code, "ENV_CONFIRM_MISMATCH")

        with self.assertRaises(reset_svc.ResetGuardError) as ctx:
            await reset_svc.execute_reset(**{**base_exec, "confirm_phrase": "WRONG PHRASE"})
        self.assertEqual(ctx.exception.code, "CONFIRMATION_PHRASE_MISMATCH")

        with self.assertRaises(reset_svc.ResetGuardError) as ctx:
            await reset_svc.execute_reset(**{**base_exec, "confirm_writes_frozen": False})
        self.assertEqual(ctx.exception.code, "WRITES_FREEZE_NOT_CONFIRMED")

        # === Scenario 13: Partial deletion failure (MinIO mid-stage failure) persists progress & resumes safely ===
        self.minio.fail_on_key = "live-instances/run1/final.md"
        with self.assertRaisesRegex(RuntimeError, "INJECTED_MINIO_TRANSIENT_FAILURE"):
            await reset_svc.execute_reset(**base_exec)

        state_file = plan_path.with_name(plan_path.name + ".state.json")
        partial_state = json.loads(state_file.read_text(encoding="utf-8"))
        self.assertEqual(partial_state["status"], "failed")
        self.assertEqual(partial_state["stages"]["postgresql"]["status"], "completed")
        self.assertEqual(partial_state["stages"]["milvus"]["status"], "completed")
        self.assertEqual(partial_state["stages"]["minio"]["status"], "failed")

        # Clear injected fault and resume -> completes cleanly using persisted plan manifest!
        self.minio.fail_on_key = None
        completed = await reset_svc.execute_reset(**{**base_exec, "resume": True})
        self.assertEqual(completed["status"], "completed")
        self.assertEqual(completed["stages"]["verify"]["status"], "completed")

        # === Scenarios 5–12: Verify business cleared, system preserved, external untouched ===
        for table in reset_svc.BUSINESS_DELETE_ORDER:
            self.assertEqual(await self._scalar(f'SELECT count(*) FROM "{table}"'), 0, f"Residual rows in {table}")
        # SHA256 dedup cleared (Scenario 6)
        self.assertEqual(await self._scalar("SELECT count(*) FROM source_files"), 0)
        # MinIO CDP objects cleared, buckets NOT deleted, external buckets untouched (Scenarios 7, 12)
        self.assertEqual(self.minio.removed_buckets, [])
        self.assertEqual(self.minio.buckets["cdp-originals"], {})
        self.assertEqual(self.minio.buckets["cdp-artifacts"], {})
        self.assertEqual(self.minio.buckets["complex-document-assets"], {})
        self.assertEqual(self.minio.buckets["a-bucket"], {"files/milvus-segment-001.bin": b"MILVUS_INTERNAL_DO_NOT_TOUCH"})
        self.assertEqual(self.minio.buckets["other-project-bucket"], {"reports/2026.pdf": b"OTHER_PROJECT_DO_NOT_TOUCH"})
        # Milvus CDP collections dropped, external collection untouched (Scenarios 8, 12)
        self.assertEqual(list(self.milvus.collections.keys()), ["other_project_embeddings_v1"])
        self.assertEqual(self.milvus.collections["other_project_embeddings_v1"], 500)
        # Local DATA_DIR business subdirs emptied, state/experiments/config history/outside files preserved (Scenarios 9, 12)
        for subdir in reset_svc.BUSINESS_DATA_SUBDIRS:
            self.assertEqual(list((self.data_dir / subdir).iterdir()), [])
        self.assertTrue((self.data_dir / "state" / "connection_probes.json").is_file())
        self.assertTrue((self.data_dir / "experiments" / "notes.md").is_file())
        self.assertTrue((self.config_dir / ".settings-history.json").is_file())
        self.assertEqual(self.outside_secret_file.read_text(encoding="utf-8"), "NEVER DELETE OUTSIDE DATA_DIR")
        # Model registry, global defaults, Workflows, and audit events 100% preserved (Scenarios 10, 11)
        async with self.db.engine.connect() as conn:
            self.assertEqual(set((await conn.execute(text("SELECT id FROM model_registry"))).scalars()),
                             self.registry_before)
        self.assertEqual(await self._scalar("SELECT count(*) FROM agent_node_model_profiles"), 1)
        self.assertEqual(await self._scalar("SELECT count(*) FROM agent_node_model_profile_events"), 1)
        self.assertIsNotNone(await self._scalar("SELECT kb_embedding_model_id FROM system_default_models WHERE singleton"))
        self.assertEqual(completed["stages"]["verify"]["preserved_table_drift"], {})

        # === Scenario 14: Repeat execution is idempotent ===
        repeated = await reset_svc.execute_reset(**{**base_exec, "resume": True})
        self.assertEqual(repeated["status"], "completed")
        second_plan = await reset_svc.build_reset_plan(
            bundle=self.bundle, db=self.db, minio_client=self.minio, milvus_client=self.milvus
        )
        self.assertEqual(sum(second_plan["postgresql"]["business_counts"].values()), 0)
        self.assertEqual(len(second_plan["minio"]["planned_objects"]), 0)
        self.assertEqual(len(second_plan["milvus"]["planned_collections"]), 0)

        # === Scenarios 15 & 16: Can create new KB and re-upload SAME PDF SHA256 without reusing old artifacts ===
        app = FastAPI()
        app.include_router(knowledge_bases.router, prefix="/api/v1")
        app.include_router(model_dispatch.router, prefix="/api/v1")
        app.dependency_overrides[get_settings] = lambda: self.settings

        async def db_session():
            async with self.db.session_factory() as session:
                yield session

        app.dependency_overrides[get_db_session] = db_session
        with patch.object(model_dispatch, "get_database_manager", return_value=self.db), \
             patch.object(knowledge_bases.service, "get_settings", side_effect=lambda: self.settings):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://fixture") as client:
                created_kb = await client.post("/api/v1/knowledge-bases", json={"name": "Fresh Post-Reset KB"})
                self.assertEqual(created_kb.status_code, 201, created_kb.text)
                kb_state = (await client.get(f"/api/v1/knowledge-bases/{created_kb.json()['id']}/embedding")).json()
                self.assertEqual(kb_state["binding"]["provider"], "local")
                self.assertEqual(kb_state["reranker_binding"]["model_id"], str(self.local_ids["reranker"]))

        # Re-upload a PDF with the EXACT same SHA256 as the previously cleared source_file:
        # must insert a brand-new SourceFile (not deduped to old history) with zero reused runs/artifacts!
        async with self.db.session_factory() as session:
            existing_old = (
                await session.execute(text("SELECT count(*) FROM source_files WHERE sha256=:s"), {"s": self.shared_sha})
            ).scalar_one()
            self.assertEqual(existing_old, 0)
            fresh_batch = LegacyBatch(
                batch_id=uuid4(),
                uploads=(LegacyUpload(uuid4(), "paper_reupload.pdf", 0, self.shared_sha, 1024),),
            )
            inserted = await register_live_batch(session, fresh_batch, commit=True)
            self.assertEqual(inserted["source_files"], 1)
            self.assertEqual(inserted["documents"], 1)
            self.assertEqual(await self._scalar("SELECT count(*) FROM source_files"), 1)
            self.assertEqual(await self._scalar("SELECT count(*) FROM processing_runs"), 0)
            self.assertEqual(await self._scalar("SELECT count(*) FROM document_artifacts"), 0)

    async def test_rejects_ambiguous_minio_object_and_concurrent_lock(self):
        # Put an unreferenced object with unknown prefix inside CDP's bucket -> must block!
        self.minio.buckets["complex-document-assets"]["foreign-app/secret.bin"] = b"FOREIGN"
        plan = await reset_svc.build_reset_plan(
            bundle=self.bundle, db=self.db, minio_client=self.minio, milvus_client=self.milvus
        )
        codes = [i["code"] for i in plan["blocking_issues"]]
        self.assertIn("AMBIGUOUS_MINIO_OBJECTS", codes)
        plan_path = self.root / "ambig-plan.json"
        reset_svc.save_plan(plan, plan_path)
        with self.assertRaises(reset_svc.ResetGuardError) as ctx:
            await reset_svc.execute_reset(
                plan_path=plan_path,
                plan_id=plan["plan_id"],
                confirm_env=plan["expected_env_confirm"],
                confirm_phrase=plan["expected_confirm_phrase"],
                confirm_writes_frozen=True,
                backup_manifest=self.backup_manifest,
                bundle=self.bundle,
                db=self.db,
                minio_client=self.minio,
                milvus_client=self.milvus,
            )
        self.assertEqual(ctx.exception.code, "AMBIGUOUS_MINIO_OBJECTS")
        # Remove foreign object and verify concurrent advisory lock is rejected!
        del self.minio.buckets["complex-document-assets"]["foreign-app/secret.bin"]
        clean_plan = await reset_svc.build_reset_plan(
            bundle=self.bundle, db=self.db, minio_client=self.minio, milvus_client=self.milvus
        )
        clean_path = self.root / "clean-plan.json"
        reset_svc.save_plan(clean_plan, clean_path)
        async with self.db.engine.connect() as holder:
            self.assertTrue(
                (await holder.execute(text("SELECT pg_try_advisory_lock(:k)"), {"k": reset_svc.RESET_ADVISORY_LOCK_KEY})).scalar_one()
            )
            try:
                with self.assertRaises(reset_svc.ResetGuardError) as ctx:
                    await reset_svc.execute_reset(
                        plan_path=clean_path,
                        plan_id=clean_plan["plan_id"],
                        confirm_env=clean_plan["expected_env_confirm"],
                        confirm_phrase=clean_plan["expected_confirm_phrase"],
                        confirm_writes_frozen=True,
                        backup_manifest=self.backup_manifest,
                        bundle=self.bundle,
                        db=self.db,
                        minio_client=self.minio,
                        milvus_client=self.milvus,
                    )
                self.assertEqual(ctx.exception.code, "RESET_ALREADY_IN_PROGRESS")
            finally:
                await holder.execute(text("SELECT pg_advisory_unlock(:k)"), {"k": reset_svc.RESET_ADVISORY_LOCK_KEY})


if __name__ == "__main__":
    import unittest
    unittest.main()
