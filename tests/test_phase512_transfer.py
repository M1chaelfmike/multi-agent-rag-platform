"""Offline transfer contract. The database test only runs in the dedicated disposable launcher."""
import asyncio
import base64
import copy
import json
import os
import zlib
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
from pydantic import SecretStr
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from app.db.bootstrap_store import BootstrapStore
from app.schemas.model_dispatch import ModelDraft, ModelPatch
from app.services import provider_transport
from deployment.release import transfer as t


def storage(target):
    return {
        "minio": {"endpoint": "http://10.75.1.5:9000", "originals_bucket": target + "-orig",
                  "assets_bucket": target + "-assets", "artifacts_bucket": target + "-artifacts",
                  "access_key": uuid4().hex, "secret_key": uuid4().hex},
        "milvus": {"endpoint": "http://10.75.1.5:19530", "database": "cdp_" + target,
                   "token": target + "-user:" + uuid4().hex},
    }


def test_authenticated_delivery(tmp_path):
    key = os.urandom(32)
    data = {"only": uuid4().hex}
    sealed = t.seal(key, data)
    assert data["only"].encode() not in sealed
    assert t.unseal(key, sealed) == data
    assert t.seal(key, data) != sealed
    for supplied, bundle in [(os.urandom(32), sealed), (key, sealed[:-1]), (key, b"")]:
        with pytest.raises(t.Rejected, match="TRANSFER_AUTHENTICATION_FAILED"):
            t.unseal(supplied, bundle)
    if os.name == "posix":
        file = tmp_path / "bundle"
        t.create(file, sealed)
        assert t.read(file) == sealed and file.stat().st_mode & 0o077 == 0
        with pytest.raises(FileExistsError):
            t.create(file, sealed)
        link = tmp_path / "link"
        link.symlink_to(file)
        with pytest.raises(OSError):
            t.read(link)


def test_refuse_unrecognized_evidence_and_duplicate_fields():
    with pytest.raises(t.Rejected, match="MODEL_EVIDENCE_UNKNOWN"):
        t.sanitize_metadata({"capability_verification": {"response_body": {}}})
    with pytest.raises(t.Rejected, match="DUPLICATE_FIELD"):
        json.loads('{"token":true,"token":false}', object_pairs_hook=t.unique)
    info = {"capability_verification": {"usage": {"total_tokens": 10}}, "feature_last_attempt": {}}
    t.sanitize_metadata(info)
    assert info == {"capability_verification": {}}


def test_report_failure_redacts(monkeypatch, capsys):
    marker = uuid4().hex

    async def fail(args):
        raise RuntimeError(marker)

    monkeypatch.setattr(t, "run", fail)
    monkeypatch.setattr(t.sys, "argv", ["transfer", "inspect"])
    monkeypatch.setattr(t.logging, "disable", lambda *_: None)
    assert t.main() == 1
    out = capsys.readouterr()
    assert marker not in out.err + out.out and "RuntimeError" in out.err


async def seed(db, store, initial, monkeypatch):
    key = await t.master_key(db, store, initialize=True)
    for name, supplied in {
        "infrastructure.minio": initial["minio"],
        "infrastructure.milvus": initial["milvus"],
        "infrastructure.mineru": {"endpoint": "http://10.75.1.5:8000", "backend": "vlm-http-client",
                                  "vlm_server_url": "http://10.75.1.5:8010", "token": uuid4().hex},
        "provider.siliconflow": {"endpoint": t.PROVIDERS["cloud"].endpoint, "api_key": uuid4().hex},
    }.items():
        spec = t.definition(name)
        raw = {k: v for k, v in supplied.items() if k not in dict(spec.slots)}
        record = t._settings(name, 2, dict(raw, enabled=True, timeout_seconds=20.0))
        await t.Repository.write_record(db, name, spec.namespace, 7, record.model_dump(mode="json"),
                                        "source-admin", schema_version=2)
        for slot, kind in spec.slots:
            identity = t.CredentialIdentity(name, slot, kind, str(record.endpoint))
            await t.Repository.write_credential(db, t.encrypt(key, identity, SecretStr(supplied[slot])))
    await t.Repository.write_record(db, t.retrieval_configuration.CONFIG_ID, "infrastructure", 4,
                                    t.retrieval_configuration.defaults().model_dump(mode="json"),
                                    "source-admin", schema_version=1)
    # Use the real managed provider and probe validators with an in-process transport.
    def mock_completion(request):
        if request.url.path.endswith("/embeddings"):
            return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0, 0.0]},
                                                      {"index": 1, "embedding": [0.0, 1.0]}]})
        if request.url.path.endswith("/rerank"):
            return httpx.Response(200, json={"results": [{"index": 0, "relevance_score": .9},
                                                         {"index": 1, "relevance_score": .1}]})
        assert request.url.path.endswith("/chat/completions")
        content = json.loads(request.content)["messages"][-1]["content"]
        answer = "OK"
        if isinstance(content, list):
            url = next(part["image_url"]["url"] for part in content if part["type"] == "image_url")
            png = base64.b64decode(url.split(",", 1)[1])
            pixels = zlib.decompress(png.split(b"IDAT", 1)[1])
            answer = {(255, 0, 0): "red", (0, 0, 255): "blue", (0, 255, 0): "green",
                      (255, 255, 0): "yellow"}[tuple(pixels[1:4])]
        return httpx.Response(200, json={"choices": [{"index": 0, "finish_reason": "stop",
                                                      "message": {"role": "assistant", "content": answer}}]})

    monkeypatch.setattr(provider_transport, "model_transport", lambda: httpx.MockTransport(mock_completion))
    settings, _ = await t.provider_configuration.capture_settings(t.get_settings(), db=db)
    actor = "source-admin"
    directory = t.model_directory
    ids = {}
    for purpose in t.SLOTS:
        request = uuid4()
        parent = ids.get("chat") if purpose == "vlm_caption" else None
        name = "isolated-" + ("chat" if parent else purpose)
        metadata = {"model_revision": "v2"}
        if purpose in {"chat", "vlm_caption"}:
            metadata.update(input_modalities=["text", "image"])
        if purpose == "embedding":
            metadata.update(vector_contract="space2", embedding_metric="cosine")
        draft = ModelDraft(provider_id="cloud", capability=purpose, api_model_name=name,
                           display_name=name, identity_id=parent, model_metadata=metadata)
        model = await directory.create_model(db, settings, actor, draft)
        mid = ids[purpose] = model["id"]
        probe, result, version = await directory.start_verification(db, settings, mid, actor, request)
        assert probe is not None and result is None
        telemetry = {}
        dimension = await directory.verify_capability(probe, request_id=request, telemetry=telemetry)
        checked = await directory.finish_verification(db, probe, actor, request, version, dimension=dimension,
                                                      settings=settings, telemetry=telemetry)
        assert checked["status"] == "verified"
        row = await directory.get_model(db, mid)
        if not row["enabled"]:
            await directory.patch_model(db, settings, mid, actor, ModelPatch(row_version=row["row_version"], enabled=True))
    await t.default_models.set_chat_default(db, settings, actor, model_id=ids["chat"], row_version=1)
    await t.default_models.set_canonical_caption_default(db, settings, actor, model_id=ids["chat"], row_version=2)
    await t.default_models.set_knowledge_base_default(db, settings, actor, embedding_model_id=ids["embedding"],
                                                    reranker_model_id=ids["reranker"], row_version=3)
    await directory.create_model(db, settings, actor, ModelDraft(provider_id="cloud", capability="chat",
                                 api_model_name="abandoned-model", display_name="Inactive registration"))
    return ids["chat"]


@pytest.mark.skipif(os.getenv("CDP_TRANSFER_TEST") != "s512", reason="requires isolated PG17 launcher")
def test_transfer_pg17(tmp_path, monkeypatch):
    asyncio.run(exercise(tmp_path, monkeypatch))


async def exercise(tmp_path, monkeypatch):
    monkeypatch.setenv("CDP_INFRASTRUCTURE_TARGETS", "minio=10.75.1.5:9000,milvus=10.75.1.5:19530,"
                       "mineru=10.75.1.5:8000,mineru_vlm=10.75.1.5:8010")
    monkeypatch.setenv("CDP_INFRASTRUCTURE_NETWORKS", "10.75.1.5/32")
    monkeypatch.setenv("CDP_INFRASTRUCTURE_BUCKETS", "prod-assets,prod-orig,prod-artifacts,dev-assets,dev-orig,dev-artifacts")
    monkeypatch.setenv("CDP_INFRASTRUCTURE_MILVUS_DATABASES", "cdp_prod,cdp_dev")
    monkeypatch.setenv("CDP_V5_MAX_OPEN_STAGE", "PUBLISHED")
    engine = create_async_engine("postgresql+asyncpg://cdp_v5_app@127.0.0.1:5432/cdp_v5_s6_check",
                                 hide_parameters=True)
    try:
        async with engine.begin() as db:
            assert await db.scalar(text("""SELECT current_database()='cdp_v5_s6_check'
                AND current_user='cdp_v5_app' AND current_setting('cdp.isolated',true)='s512'"""))
            status = await t.pg.inspect_connection(db, validation=True)
            assert status.state == "DATABASE_READY" and status.revision == t.REVISION
            await roundtrip(db, tmp_path, monkeypatch)
            await db.rollback()
    finally:
        await engine.dispose()


async def roundtrip(db, root, monkeypatch):
    stores = [BootstrapStore(root / name) for name in ("original", "prod", "dev")]
    for store in stores:
        store.root.mkdir(parents=True, mode=0o700)
    original, prod, dev = stores
    dynamic = t.DynamicConfiguration(SimpleNamespace(engine=db.engine), original)
    monkeypatch.setattr(t.provider_configuration, "get_dynamic_configuration", lambda: dynamic)
    initial, target = storage("dev"), storage("prod")
    key = os.urandom(32)
    source = await db.begin_nested()
    model = await seed(db, original, initial, monkeypatch)
    # A saved 0042 policy must remain decodable after an export and a second import.
    old_policy = t.chunking.legacy_defaults().model_dump(mode="json")
    await t.Repository.write_record(db, t.chunking.CONFIG_ID, "infrastructure", 3, old_policy,
                                    "source-admin", schema_version=1)
    data = t.unseal(key, t.seal(key, await t.snapshot(db, original, "cdp_v5_dev", key)))
    policy = data["config"][t.chunking.CONFIG_ID]
    assert policy["version"] == t.chunking.SCHEMA and policy["revision"] == 3
    assert t.chunking.decode(policy["version"], policy["settings"]) == t.chunking.defaults()
    assert t.report(data)["defaults"] == list(t.SLOTS)
    assert initial["minio"]["access_key"].encode() not in t.encode(data)
    assert initial["milvus"]["token"].encode() not in t.encode(data)
    assert b"source-admin" not in t.encode(data)
    assert b"abandoned-model" not in t.encode(data)
    await source.rollback()
    dynamic.store = prod
    for bad, code in [(initial, "SOURCE_STORAGE_REUSED"),
                      (dict(target, milvus=dict(target["milvus"], token="dev-user:" + uuid4().hex)),
                       "SOURCE_STORAGE_REUSED"),
                      (dict(target, extra=True), "STORAGE_INVALID")]:
        with pytest.raises(t.Rejected, match=code):
            await t.prepare(data, key, "cdp_v5_prod", bad)
    with pytest.raises(t.Rejected, match="DIRECTION_INVALID"):
        await t.prepare(data, key, "cdp_v5_dev", target)
    ready = await t.prepare(data, key, "cdp_v5_prod", target)
    legacy = copy.deepcopy(data)
    legacy["config"][t.chunking.CONFIG_ID].update(version=1, settings=old_policy)
    converted = await t.prepare(legacy, key, "cdp_v5_prod", target)
    assert converted["config"][t.chunking.CONFIG_ID] == ready["config"][t.chunking.CONFIG_ID]
    for store, code in [(original, "MASTER_KEY_NOT_INDEPENDENT"), (prod, "MODEL_REVERIFICATION_REQUIRED")]:
        trial = await db.begin_nested()
        stale = copy.deepcopy(ready)
        stale["model_registry"][0]["model_metadata"]["model_revision"] = "v3"
        with pytest.raises(t.Rejected, match=code):
            await t.install(db, store, stale, key)
        await trial.rollback()
        assert await db.scalar(text("SELECT count(*) FROM dynamic_configuration")) == 0
    production = await db.begin_nested()
    result = await t.install(db, prod, ready, key)
    assert result["identities"] == 3 and result["capabilities"] == result["verified"] == 4
    assert result["defaults"] == list(t.SLOTS)
    assert result["config_revisions"]["infrastructure.minio"] == 8
    assert result["config_revisions"]["provider.siliconflow"] == 7
    assert result["config_revisions"][t.processing_defaults.CONFIG_ID] == 0
    assert await db.scalar(text("SELECT count(*) FROM dynamic_config_events")) == 6
    assert await t.chunking.load(db) == (3, t.chunking.defaults())
    assert await db.scalar(text("SELECT count(*) FROM model_registry_events")) == 4
    assert await db.scalar(text("SELECT count(*) FROM system_default_model_events")) == 2
    assert await db.scalar(text("SELECT chat_model_id FROM system_default_models")) == model
    assert original.read_master_key() != prod.read_master_key()
    with pytest.raises(t.Rejected, match="TARGET_DEFAULTS_NOT_EMPTY"):
        await t.install(db, prod, ready, key)
    reverse_key = os.urandom(32)
    reverse = t.unseal(reverse_key, t.seal(reverse_key, await t.snapshot(db, prod, "cdp_v5_prod", reverse_key)))
    shared = t.unseal(reverse_key, t.seal(reverse_key, await t.snapshot(db, prod, "cdp_v5_prod", reverse_key, True)))
    cloud = "provider.siliconflow"
    assert data["config"][cloud]["credentials"] == shared["config"][cloud]["credentials"]
    assert not reverse["config"][cloud]["credentials"]
    with pytest.raises(t.Rejected, match="SHARING_NOT_AUTHORIZED"):
        await t.prepare(shared, reverse_key, "cdp_v5_dev", initial)
    await production.rollback()
    dynamic.store = dev
    for contents, share in [(reverse, False), (shared, True)]:
        trial = await db.begin_nested()
        candidate = await t.prepare(contents, reverse_key, "cdp_v5_dev", initial, share)
        report = await t.install(db, dev, candidate, reverse_key)
        assert report["verified"] == (4 if share else 0)
        assert report["defaults"] == (list(t.SLOTS) if share else [])
        assert report["withheld"] == ([] if share else [cloud])
        assert await db.scalar(text("SELECT count(*) FROM model_registry WHERE enabled")) == (4 if share else 0)
        assert await db.scalar(text("SELECT count(*) FROM model_registry WHERE verified_at IS NOT NULL")) == (4 if share else 0)
        assert bool(await db.scalar(text("SELECT count(*) FROM dynamic_credentials WHERE config_id='provider.siliconflow'"))) is share
        await trial.rollback()


@pytest.mark.skipif(os.getenv("CDP_TRANSFER_TEST") != "s512", reason="requires isolated PG17 launcher")
def test_restart_after_saving_all_policies(tmp_path, monkeypatch):
    """The same readiness call as the API/Worker preflight, on a re-opened pool."""
    monkeypatch.setenv("CDP_V5_MAX_OPEN_STAGE", "PUBLISHED")
    asyncio.run(check_restart(tmp_path))


async def check_restart(root):
    from app.schemas.dynamic_configuration import ConfigurationError

    store = BootstrapStore(root)
    store.root.mkdir(mode=0o700)
    engine = create_async_engine("postgresql+asyncpg://cdp_v5_app@127.0.0.1:5432/cdp_v5_s6_check",
                                 hide_parameters=True)
    try:
        async with engine.begin() as db:
            assert await db.scalar(text("""SELECT current_database()='cdp_v5_s6_check'
                AND current_user='cdp_v5_app' AND current_setting('cdp.isolated',true)='s512'"""))
            await t.master_key(db, store, initialize=True)
        service = t.DynamicConfiguration(SimpleNamespace(engine=engine), store)
        expected = {}
        for policy in t.POLICIES.values():
            async with engine.begin() as db:
                version, defaults = await policy.load(db)
            assert version == 0
            await policy.save(service, policy.Save(expected_revision=0, settings=defaults), "isolated-admin")
            expected[policy.CONFIG_ID] = 1
        await engine.dispose()
        reopened = t.DynamicConfiguration(SimpleNamespace(engine=engine), BootstrapStore(root))
        assert await reopened.readiness() == {"state": "KEY_READY", "revisions": expected}
        for cid in expected:
            with pytest.raises(ConfigurationError, match="CONFIGURATION_ID_UNKNOWN"):
                await reopened.read(cid)
        async with engine.begin() as db:
            await db.execute(text("UPDATE dynamic_configuration SET config='{}'::jsonb WHERE config_id=:id"),
                             {"id": t.retrieval_configuration.CONFIG_ID})
        with pytest.raises(ConfigurationError, match="RETRIEVAL_CONFIGURATION_INVALID"):
            await reopened.readiness()
    finally:
        await engine.dispose()
