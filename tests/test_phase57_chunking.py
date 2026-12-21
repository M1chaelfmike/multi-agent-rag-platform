"""Uses the dedicated Phase 4 PG17 fixture, in-memory object storage and real chunkers."""
import json
import os
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.db import bootstrap_runtime
from app.db.bootstrap_store import Candidate

from app.api import dynamic_configuration as management, chunk_builds
from app.api.infrastructure_runtime import dependencies
from app.services.chunking import configuration as cfg
from app.services.document_storage import DocumentBlobStore
from app.services.chunk_builds import ChunkBuildService
from app.services.chunking.contracts import StrategyUnavailableError
from app.services.chunking.compact_native import CompactNative
from app.services.document_update_worker import DocumentUpdateCoordinator, PrincipalContext, _JobAssets
from app.services.dynamic_configuration import DynamicConfiguration
from tests.test_phase4_pipeline_task_center import (
    DOCUMENTS, TASKS, FakeMinio, create_kb, create_account, ensure_super_admin, integration,
    phase4_client, store, upload,
)

PATH = "/api/v1/settings/chunking"
NATIVE = dict(min_tokens=32, target_tokens=80, max_tokens=100, overlap_tokens=10)
PARAMS = {
    "cdp_native": {"max_chars": 360},
    "recursive": {"chunk_size": 80, "overlap": 10},
    "token_window": {"token_size": 36, "token_overlap": 4},
}


@pytest.mark.parametrize("sid,params", [
    ("cdp_native", {"max_chars": 300}), ("cdp_native", {"min_chars": 100}),
    ("recursive", {"chunk_size": 0}), ("recursive", {"overlap": 1200}),
    ("token_window", {"token_size": 20001}), ("token_window", {"token_overlap": 400}),
    ("recursive", {"fake": 1}), ("cdp_native", {"version": 2}),
])
def test_reject_invalid_overrides(sid, params):
    with pytest.raises(cfg.ConfigurationError):
        cfg.accept(cfg.defaults(), [cfg.Selection(
            strategy_id=sid, strategy_revision=cfg.REGISTRY.info(sid).strategy_rev, params=params,
        )])


def test_tokenizer_unavailable_and_corrupt_configuration(monkeypatch):
    assert dependencies("PUT", PATH) == dependencies("POST", PATH + "/restore") == ()
    strategy = cfg.REGISTRY.get("token_window")
    monkeypatch.setattr(strategy, "available", False)
    monkeypatch.setattr(strategy, "unavailable_reason", "/private/path")
    # The archived three-strategy policy remains independently replayable.
    settings = cfg.legacy_defaults()
    assert "token_window" not in cfg.legacy_accept(settings)
    assert "/private" not in str(cfg.management(0, cfg.defaults()))
    with pytest.raises(cfg.ConfigurationError):
        cfg._validate(settings, cfg.REGISTRY.list_strategies(), restoring=True)
    settings.default_strategy = "token_window"
    with pytest.raises(cfg.ConfigurationError):
        cfg._validate(settings, cfg.REGISTRY.list_strategies(), saving=True)
    with pytest.raises(cfg.ConfigurationError):
        cfg.decode(1, {})


def test_only_usable_default_and_exact_versions():
    settings = cfg.defaults()
    for policy in settings.strategies.values():
        policy.enabled = False
    with pytest.raises(cfg.ConfigurationError):
        cfg.validate(settings, saving=True)
    with pytest.raises(cfg.ConfigurationError):
        cfg.candidates(settings)
    settings = cfg.defaults()
    with pytest.raises(cfg.ConfigurationError):
        cfg.accept(settings, [cfg.Selection(strategy_id="recursive", strategy_revision="fake")])
    snapshot = cfg.legacy_accept(cfg.legacy_defaults())
    assert snapshot["cdp_native"]["params"]["min_chars"] == 300
    for sid, spec in snapshot.items():
        assert cfg.execution_params(cfg.REGISTRY.info(sid), spec) == cfg.REGISTRY.get(sid).normalize_config(
            cfg.fixed(cfg.REGISTRY.info(sid)))
        with pytest.raises(cfg.StrategyConfigError):
            cfg.execution_params(cfg.REGISTRY.info(sid), {**spec, "implementation_rev": "different"})


@integration
async def test_policy_and_accepted_job(app_factory, mig_factory, store, monkeypatch):
    monkeypatch.setenv("CDP_V5_MAX_OPEN_STAGE", "CHUNK")
    blobs = DocumentBlobStore(store.root, minio_client=FakeMinio(), bucket="phase57-originals",
                              artifact_bucket="phase57-artifacts")
    service = DynamicConfiguration(SimpleNamespace(engine=app_factory.kw["bind"]), None)
    monkeypatch.setattr(management, "get_dynamic_configuration", lambda: service)
    sa_id, employee, secret = await ensure_super_admin(app_factory)

    def register(http):
        app = http._transport.app
        app.include_router(management.chunking_router, prefix="/api/v1")
        app.include_router(chunk_builds.router, prefix="/api/v1")

    for role in ("USER", "ADMIN"):
        account, pw = await create_account(app_factory, sa_id, "p57-" + role.lower(), role=role)
        async with phase4_client(app_factory, store, account.employee_id, pw, monkeypatch, blobs) as http:
            register(http)
            choices = await http.get("/api/v1/chunking/strategies")
            assert choices.status_code == 200 and len(choices.json()) == 1
            choice, = choices.json()
            assert (choice["strategy_id"], choice["strategy_rev"]) == ("cdp_native", "1+s7.9f1.2")
            assert set(choice["config_fields"]) == set(NATIVE)
            assert all("enabled" not in item and "revision" not in item for item in choices.json())
            for method, suffix in [("GET", ""), ("GET", "/history"), ("PUT", ""), ("POST", "/restore")]:
                assert (await http.request(method, PATH + suffix, json={})).status_code == 403

    credentials = json.loads(Path(os.environ["CDP_USER_ADMIN_TEST_CREDENTIALS"]).read_text(encoding="utf-8-sig"))
    engine = bootstrap_runtime._temporary(Candidate(
        host="127.0.0.1", port=int(os.getenv("CDP_USER_ADMIN_TEST_PORT", "25432")),
        database=os.environ["CDP_S12_TEST_DATABASE"], username="cdp_v5_worker",
        password=credentials["worker"], ssl_mode="disable",
    ))
    worker_factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    async with mig_factory.begin() as db:
        await DocumentUpdateCoordinator(mig_factory, store, blobs, adapter=None)._internal_service(db)
    async with worker_factory() as db:
        assert await db.scalar(text("SELECT current_user")) == "cdp_v5_worker"
        assert not await db.scalar(text("SELECT has_table_privilege('dynamic_configuration','SELECT')"))
    async with phase4_client(app_factory, store, employee, secret, monkeypatch, blobs) as http:
        register(http)
        initial = (await http.get(PATH)).json()
        assert initial.get("revision") == 0, initial
        assert initial["settings"] == cfg.defaults().model_dump()
        assert initial["settings"]["strategies"]["cdp_native"]["params"] == dict(
            min_tokens=120, target_tokens=768, max_tokens=1536, overlap_tokens=32)
        settings = initial["settings"]
        settings["strategies"]["cdp_native"]["params"] = dict(NATIVE)
        body = dict(expected_revision=0, settings=settings)
        saved = await http.put(PATH, json=body)
        assert saved.status_code == 200, saved.text
        assert (await http.get(PATH)).json()["settings"] == settings
        assert (await http.put(PATH, json=body)).status_code == 409
        content = ("# " + uuid4().hex + "\n\n" + "A simple paragraph of sample text. " * 80).encode()
        kb = await create_kb(http, "p57-" + uuid4().hex[:8], "public", False)
        response = await upload(http, "sample.md", content, kb_ids=[kb["kb_id"]], confidential=False, stage="CHUNK")
        assert response.status_code == 201, response.text
        doc = response.json()
        async with mig_factory() as db:
            run_id = await db.scalar(text("SELECT job_id FROM v5_document_update_jobs WHERE document_id=:doc"),
                                     {"doc": doc["document_id"]})
        assert run_id
        body["expected_revision"] = 1
        settings["strategies"]["cdp_native"]["enabled"] = False
        assert (await http.put(PATH, json=body)).status_code == 422
        settings["strategies"]["cdp_native"]["enabled"] = True
        settings["default_strategy"] = "recursive"
        assert (await http.put(PATH, json=body)).status_code == 422
        settings["default_strategy"] = "cdp_native"
        settings["strategies"]["cdp_native"]["params"].update(target_tokens=160, max_tokens=220)
        assert (await http.put(PATH, json=body)).status_code == 200
        worker = DocumentUpdateCoordinator(worker_factory, store, blobs, adapter=None)
        assert await worker.run_once()

        async def builds():
            async with mig_factory() as db:
                return (await db.execute(text("""
                    SELECT b.build_id,b.count,a.snapshot->'compute' AS spec
                    FROM v5_chunk_builds b JOIN v5_artifacts a ON a.artifact_id=b.build_id
                    JOIN v5_documents v ON v.processing_doc_id=b.doc_id
                    WHERE v.document_id=:doc
                """), {"doc": doc["document_id"]})).mappings().all()

        detail = await http.get(f"{TASKS}/runs/{run_id}")
        assert detail.json()["run"]["state"] == "succeeded", detail.text[:500]
        first = await builds()
        assert len(first) == 1
        for row in first:
            spec = row["spec"]
            sid = spec["model"]["strategy_id"]
            assert sid == "cdp_native" and spec["implementation"] == "s7.9f1.2"
            assert NATIVE.items() <= spec["options"].items()
            assert row["count"] > 1
        context = await worker._job_context({"job_id": run_id, "source_version_id": UUID(doc["source_version_id"])})
        service_id, _ = await worker._service_id_and_epoch()
        md = first[0]["spec"]["parents"][0][1]

        async def standalone(sid, params=None, force=False):
            async with mig_factory() as db:
                assets = _JobAssets(db, PrincipalContext(sa_id, context["auth_epoch"]), store,
                                    anchor_kb_id=context["anchor_kb_id"], processing_doc_id=context["processing_doc_id"])
                return await ChunkBuildService(assets).build(
                    kb_id=context["anchor_kb_id"], doc_id=context["processing_doc_id"], markdown_id=UUID(md),
                    strategy_id=sid, request_key=uuid4().hex, service_id=service_id, params=params, force=force,
                )

        for retired in ("recursive", "token_window"):
            for force_build in (True, False):
                with pytest.raises(StrategyUnavailableError):
                    await standalone(retired, force=force_build)
        same = await standalone("cdp_native", NATIVE)
        assert same.build_id in {r["build_id"] for r in first}
        choices = (await http.get("/api/v1/chunking/strategies")).json()
        assert [item["strategy_id"] for item in choices] == ["cdp_native"]
        assert choices[0]["is_default"] and choices[0]["config_fields"]["target_tokens"]["default"] == 160
        configs = (await http.get(DOCUMENTS + "/configurations")).json()
        assert [item["strategy_id"] for item in configs["chunkers"]] == ["cdp_native"]
        historical = (await http.get(DOCUMENTS + "/configurations?historical=true")).json()
        assert len(historical["chunkers"]) == 3
        force = f"{TASKS}/runs/{run_id}/reprocess"
        selection = dict(strategy_id="cdp_native", strategy_revision="1")
        request = dict(target_stage="CHUNK", start_stage="CHUNK", chunkers=[selection])
        assert (await http.post(force, json=request)).status_code == 422
        start = dict(document_id=doc["document_id"], source_version_id=doc["source_version_id"],
                     target_stage="CHUNK", chunkers=[selection])
        assert (await http.post(f"{TASKS}/runs/start", json=start)).status_code == 422
        selection.update(strategy_id="recursive", params={"overlap": 20})
        assert (await http.post(force, json=request)).status_code == 422
        selection.update(strategy_id="cdp_native", strategy_revision="1+s7.9f1.2", params={"overlap_tokens": 20})
        accepted = await http.post(force, json=request)
        assert accepted.status_code == 202, accepted.text
        assert await worker.run_once()
        after = await builds()
        assert len(after) == 2
        new = next(row for row in after if row not in first)
        assert new["spec"]["options"] == dict(first[0]["spec"]["options"],
                                                target_tokens=160, max_tokens=220, overlap_tokens=20)
        assert new["count"] < first[0]["count"]
        # A transient runtime failure preserves the accepted job across policy changes.
        selection.update(params={})
        retryable = await http.post(force, json=request)
        assert retryable.status_code == 202
        retry_id = retryable.json()["run"]["run_id"]
        with monkeypatch.context() as scope:
            scope.setattr(CompactNative, "available", False)
            assert not await worker.run_once()
        history = (await http.get(PATH + "/history")).json()
        assert history[0]["actor"] == employee and history[0]["revision"] == 2
        assert history[0]["changes"]["strategies"]["before"]["cdp_native"]["params"] == NATIVE
        restored = await http.post(PATH + "/restore", json=dict(expected_revision=2, source_revision=1))
        assert restored.status_code == 200 and restored.json()["settings"] == saved.json()["settings"]
        assert len(await builds()) == 2

        retry = await http.post(f"{TASKS}/runs/{retry_id}/retry")
        assert retry.status_code == 202 and retry.json()["run"]["run_id"] == retry_id
        assert await worker.run_once()
        retried = next(r for r in await builds() if r not in after)
        assert retried["spec"]["options"] == dict(new["spec"]["options"], overlap_tokens=10)

        # Changing only policy metadata leaves the original computation reusable.
        assert (await standalone("cdp_native")).build_id == same.build_id
        assert (await standalone("cdp_native", force=True)).build_id != same.build_id
        for sid in settings["strategies"]:
            base = cfg.defaults().strategies[sid].params
            default_build = await standalone(sid, base)
            previous = next(r for r in first if r["spec"]["model"]["strategy_id"] == sid)
            assert default_build.chunk_count < previous["count"]
            assert default_build.build_id != previous["build_id"]

        # Verify one-strategy resets do not change any other effective values.
        settings = restored.json()["settings"]
        revision = restored.json()["revision"]
        for sid in settings["strategies"]:
            settings["strategies"][sid]["params"] = cfg.defaults().strategies[sid].params
            result = await http.put(PATH, json=dict(expected_revision=revision, settings=settings))
            assert result.status_code == 200 and result.json()["settings"] == settings
            revision += 1
        assert (await http.get(PATH)).json()["settings"] == cfg.defaults().model_dump()
        # Simulate a pre-upgrade accepted job. Only the historical DB fixture removes the new field.
        request.pop("chunkers")
        legacy = await http.post(force, json=request)
        assert legacy.status_code == 202
        async with mig_factory.begin() as db:
            await db.execute(text("""
                UPDATE v5_document_processing_entries e SET details=e.details-'chunk_snapshot'-'document_rules'
                  FROM v5_document_update_jobs j WHERE j.entry_id=e.entry_id AND j.job_id=:job
            """), {"job": legacy.json()["run"]["run_id"]})
        settings["strategies"]["cdp_native"]["params"] = dict(NATIVE)
        result = await http.put(PATH, json=dict(expected_revision=revision, settings=settings))
        assert result.status_code == 200
        before_legacy = await builds()
        assert not await worker.run_once()
        assert await builds() == before_legacy
        retired = legacy.json()["run"]["run_id"]
        rejected = await http.post(f"{TASKS}/runs/{retired}/retry")
        assert rejected.status_code == 409
        assert "OBSOLETE_PROCESSING_RULES_REPROCESS_REQUIRED" in rejected.text
        assert not await worker.run_once()
        assert await builds() == before_legacy
    await engine.dispose()
