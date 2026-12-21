"""Native V2 admission, frozen replay and in-memory worker integration."""
import asyncio
from contextlib import asynccontextmanager
from hashlib import sha256
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from app.services import document_management as dm, document_update_worker as worker
from app.services import lexical_index, retrieval_text as rt, structure_bundle as sb, task_center
from app.services.chunking import configuration as cfg
from app.services.chunking.build_identity import BuildIdentity, build_request_signature
from app.services.chunking.build_identity import computation_digest
from app.services.chunking.contracts import COMPACT_REV, COMPACT_STRATEGY_REV, TokenizerUnavailableError
from app.services.chunking.markdown_input import MarkdownInput
from app.services.document_bulk_update import DocumentUpdateScanner
from app.services.document_stages import DocumentStage
from tests.test_s79e_chunking import CASES_E, BudgetExceeded, check, corpus, inputs_e

E4 = dict(min_tokens=120, target_tokens=768, max_tokens=1536, overlap_tokens=32)
SID = "cdp_native"


def selection(**params):
    return cfg.Selection(strategy_id=SID, strategy_revision=COMPACT_STRATEGY_REV, params=params)


def test_admission_and_legacy_decode():
    legacy = cfg.legacy_defaults()
    legacy.default_strategy = "recursive"
    legacy.strategies[SID].params["max_chars"] = 703
    raw = legacy.model_dump()
    settings = cfg.decode(1, raw)
    assert legacy.model_dump() == raw
    assert cfg.decode(2, settings.model_dump()) == settings == cfg.defaults()
    assert settings.strategies[SID].params == E4
    assert list(settings.strategies) == [settings.default_strategy] == [SID]
    info, = cfg.candidates(settings)
    assert info.display_name == "CDP Native V2"
    assert cfg.management(9, settings)["registry"][0]["strategy_revision"] == "1+s7.9f1.2"
    assert len(dm.historical_chunkers()) == 3
    snapshot = cfg.accept(settings)
    assert list(snapshot) == [SID] and snapshot == cfg.accept(settings, [selection()])
    assert sb.quality_selection(sb.BUDGET_RULES, snapshot)
    assert sb.quality_selection(sb.BUDGET_RULES, None, before_chunk=True)
    with pytest.raises(ValueError):
        sb.quality_selection(sb.BUDGET_RULES, None)
    with pytest.raises(ValueError):
        sb.quality_selection(sb.RULES, snapshot)
    spec = snapshot[SID]
    assert spec["implementation_rev"] == COMPACT_REV
    settings.strategies[SID].params["min_tokens"] = 99
    assert cfg.accept(settings)[SID]["params"]["min_tokens"] == 99
    frozen = cfg.execution_params(info, spec)
    assert frozen == cfg.REGISTRY.get(SID, COMPACT_REV).normalize_config(E4)
    assert frozen["tokenizer"].startswith("Qwen/Qwen3-Embedding-0.6B@97b0c614")
    assert not {"provider", "dimension", "model", "max_chars"}.intersection(frozen)
    with pytest.raises(cfg.StrategyConfigError):
        cfg.execution_params(info, dict(spec, params=dict(frozen, tokenizer="other")))
    for bad in [[], [selection(), selection()], [selection(max_chars=768)], [selection(min_chars=120)],
                [selection(target_tokens=98)], [selection(overlap_tokens=768)], [selection(max_tokens=767)],
                [cfg.Selection(strategy_id=i.strategy_id, strategy_revision=i.strategy_rev)
                 for i in cfg.REGISTRY.list_strategies()]]:
        with pytest.raises(cfg.ConfigurationError):
            cfg.accept(settings, bad)
    for info in cfg.REGISTRY.list_strategies():
        with pytest.raises(cfg.ConfigurationError):
            cfg.accept(settings, [cfg.Selection(strategy_id=info.strategy_id, strategy_revision=info.strategy_rev)])
    raw["strategies"][SID]["params"]["max_chars"] = 1
    with pytest.raises(cfg.ConfigurationError):
        cfg.decode(1, raw)


def test_tokenizer_unavailable_cannot_fall_back(monkeypatch):
    settings = cfg.defaults()
    monkeypatch.setattr(rt, "tokenizer", MagicMock(side_effect=TokenizerUnavailableError("/private")))
    with pytest.raises(cfg.ConfigurationError):
        cfg.accept(settings)
    assert "/private" not in str(cfg.management(1, settings))
    assert not cfg.management(1, settings)["registry"][0]["available"]


def test_resource_identity_and_matrix():
    params = cfg.accept(cfg.defaults())[SID]
    def signature(doc, md, force=False, spec=params):
        return build_request_signature(doc, md, SID, spec["strategy_revision"], spec["params"], force)
    doc, md = uuid4(), uuid4()
    old = cfg.legacy_accept(cfg.legacy_defaults())[SID]
    sig = signature(doc, md)
    assert sig == signature(doc, md)
    assert sig not in [signature(doc, md, True), signature(uuid4(), md), signature(doc, uuid4()),
                       signature(doc, md, spec=old)]
    source = MarkdownInput(doc, md, "hello", sha256(b"hello").digest())
    identity = BuildIdentity(source, SID, COMPACT_STRATEGY_REV, params["params"], COMPACT_REV)
    assert identity.spec["schema"] == "chunk/1" and identity.spec["parents"][0][1] == str(md)
    current = dict(strategy_id=SID, strategy_revision=COMPACT_STRATEGY_REV,
                   implementation_rev=COMPACT_REV, build_options=params["params"],
                   projection=dict(version=rt.BUDGET, parameters=rt.parameters(rt.BUDGET)))
    assert dm._current_rules(current, params)
    for change in [dict(strategy_revision="1"), dict(implementation_rev="s7.58k.2"),
                   dict(build_options=old["params"]), dict(projection=dict(version=rt.VERSION,
                                                                          parameters=rt.PARAMETERS))]:
        assert not dm._current_rules(dict(current, **change), params)


def test_frozen_e4_corpus():
    params = cfg.accept(cfg.defaults())[SID]["params"]
    engine = cfg.REGISTRY.get(SID, COMPACT_REV)
    count = rejected = 0
    for key, md, opts in corpus():
        check(md, engine.chunk(md, params, **opts), maximum=1536)
        count += 1
    assert count == 143
    for key in CASES_E:
        md, opts = inputs_e(key)
        if key in ("headers", "invalid"):
            kind, reason = ((BudgetExceeded, "TABLE_CONTEXT") if key == "headers"
                            else (ValueError, "invalid retrieval input"))
            with pytest.raises(kind, match=reason):
                engine.chunk(md, params, **opts)
            rejected += 1
        else:
            check(md, engine.chunk(md, params, **opts), maximum=1536)
        count += 1
    assert (count, rejected) == (176, 2)


def test_admission_paths(monkeypatch):
    monkeypatch.setenv('CDP_V5_MAX_OPEN_STAGE', 'PUBLISHED')
    from app.core import config

    async def run():
        monkeypatch.setattr(config, "get_settings", lambda: NS(VLM_CAPTION_LANGUAGE="auto",
                                                               VLM_PROMPT_VERSION="test"))
        monkeypatch.setattr(cfg.Repository, "record", AsyncMock(return_value=None))
        monkeypatch.setattr(task_center, "initialize_run_stages", AsyncMock())
        monkeypatch.setattr(task_center, "record_processing_event", AsyncMock())
        monkeypatch.setattr(task_center, "resolve_actor_map", AsyncMock(return_value={}))
        db = NS(scalar=AsyncMock(return_value=0), execute=AsyncMock(return_value=MagicMock()))
        center = NS(db=db, api=NS(owner=uuid4()), _serialize_run=lambda *a, **kw: kw["entry_details"],
                    _load_stages_for_jobs=AsyncMock(return_value={}))
        stages = DocumentStage
        chain = dict(document_id=uuid4(), source_version_id=uuid4(), extension="md", uploaded_at=None)
        snapshot = cfg.accept(cfg.defaults())
        for kind in ["initial", "continue", "reprocess"]:
            accepted = await task_center.TaskCenterService._create_run_record(
                center, chain_row=chain, run_kind=kind, parent_job_id=None, start_stage=stages.CHUNK,
                target_stage=stages.CHUNK, force_rebuild=kind == "reprocess", is_sa=False,
                analyze_images=False, frozen_embeddings=[],
            )
            assert accepted["chunk_snapshot"] == snapshot
            assert sb.quality_selection(accepted["document_rules"], snapshot)
        assert (await sb.accepted_rules(db, None, refresh=True))["projection"] == rt.BUDGET
        model_id = uuid4()
        db.scalar.side_effect = lambda statement, *args: (
            model_id if "vlm_caption_model_id" in str(statement) else 0
        )
        accepted = await task_center.TaskCenterService._create_run_record(
            center, chain_row=chain, run_kind="start", parent_job_id=None, start_stage=stages.MARKDOWN,
            target_stage=stages.CHUNK, force_rebuild=False, is_sa=False, analyze_images=True,
            frozen_embeddings=[],
        )
        assert accepted["vlm_model_id"] == str(model_id)
        rules = accepted["document_rules"]
        assert (rules["prompt"], rules["language"], rules["vlm_max_tokens"],
                rules["vlm_thinking"], rules["vlm_temperature"]) == ("G1-P1", "en", 2048, "disabled", 0.1)
        option, = await dm.enabled_chunkers(db)
        assert (option.strategy_id, option.strategy_revision) == (SID, COMPACT_STRATEGY_REV)
        cells = [NS(chunker_id=SID, chunker_revision=option.strategy_revision,
                    embedding_identity=model, status="stale") for model in ("a", "b")]
        db.execute.return_value.mappings.return_value.one_or_none.return_value = None
        docs = NS(db=db, api=center.api, _matrix=AsyncMock(return_value=NS(cells=cells)),
                  _entry=AsyncMock(), _embedding_configs=AsyncMock(return_value=[]))
        await DocumentUpdateScanner(docs)._queue_document(
            dict(document_id=chain["document_id"], current_source_version_id=chain["source_version_id"],
                 extension="md"), kind="upload",
        )
        details = docs._entry.await_args.args[-1]
        assert details["chunk_snapshot"] == snapshot
        assert sb.quality_selection(details["document_rules"], snapshot)
        assert details["vlm_model_id"] == str(model_id)
        assert details["document_rules"] == rules
    asyncio.run(run())


@pytest.mark.parametrize("historical,force", [(False, False), (False, True), (True, False)])
def test_worker_consumes_only_frozen_selection(monkeypatch, historical, force):
    monkeypatch.setenv("CDP_V5_MAX_OPEN_STAGE", "PUBLISHED")
    @asynccontextmanager
    async def session():
        yield NS(scalar=AsyncMock(return_value=1), begin=session)
    session.begin = session
    frozen = cfg.legacy_accept(cfg.legacy_defaults()) if historical else cfg.accept(cfg.defaults())
    rules = sb.RULES if historical else sb.BUDGET_RULES
    job = dict(job_id=uuid4(), requested_by=uuid4(), document_id=uuid4(), source_version_id=uuid4(),
               target_stage="CHUNK", start_stage="CHUNK", force_rebuild=force, missing=[])
    ctx = dict(entry_details=dict(document_rules=rules, chunk_snapshot=frozen, analyze_images=False),
               anchor_kb_id=uuid4(), processing_doc_id=uuid4())
    w = worker.DocumentUpdateCoordinator(session, None, None, adapter=None)
    for name, result in [("_service_id_and_epoch", (uuid4(), 1)), ("_check_actor_process_permission", True),
                         ("_ensure_stages_initialized", None), ("_resolve_dense_anchor_actor", uuid4()),
                         ("_check_cancelled", None), ("_heartbeat", None), ("_get_stage_row", None),
                         ("_materialize_markdown", NS(markdown_id=uuid4(), reused=False,
                                                      reused_from_job_id=None, reused_from_run_number=None,
                                                      kind="markdown", structure=None)),
                         ("_begin_stage_attempt", (uuid4(), uuid4(), 1, None)), ("_complete_stage_attempt", None)]:
        monkeypatch.setattr(w, name, AsyncMock(return_value=result))
    monkeypatch.setattr(worker, "_JobAssets", MagicMock())
    monkeypatch.setattr(worker, "record_processing_event", AsyncMock())
    monkeypatch.setattr(cfg, "load", AsyncMock(side_effect=AssertionError("live settings read")))
    async def build(**kw):
        sid = kw["strategy_id"]
        assert kw["accepted_snapshot"] == frozen[sid] and kw["force"] == force
        return NS(strategy_id=sid, build_id=uuid4(), chunk_count=1)
    builder = AsyncMock(side_effect=build)
    publish = AsyncMock()
    monkeypatch.setattr(worker, "ChunkBuildService", MagicMock(return_value=NS(build=builder)))
    monkeypatch.setattr(lexical_index, "publish", publish)
    if historical:
        with pytest.raises(worker.DocumentWorkerError, match="DOCUMENT_RULES_UNAVAILABLE"):
            asyncio.run(w._execute_pipeline(job, ctx, token=uuid4()))
        w._materialize_markdown.assert_not_awaited()
        builder.assert_not_awaited()
        publish.assert_not_awaited()
        return
    asyncio.run(w._execute_pipeline(job, ctx, token=uuid4()))
    assert [c.kwargs["strategy_id"] for c in builder.await_args_list] == [SID]
    assert [c.kwargs["projection"] for c in publish.await_args_list] == [rules["projection"]] * len(frozen)


def test_one_effective_v2_per_source_and_reference_replay():
    from app.services import document_lineage as lineage

    async def run():
        doc, source, processing = uuid4(), uuid4(), uuid4()
        params = cfg.accept(cfg.defaults())[SID]["params"]
        def entry(sid, rev):
            return dict(document_id=doc, processing_doc_id=processing, source_version_id=source,
                        build_id=uuid4(), markdown_id=uuid4(), strategy_id=sid, strategy_rev=rev,
                        algorithm_version=rev, implementation_rev=COMPACT_REV, snapshot_impl=COMPACT_REV,
                        build_options=params, params_hash=computation_digest(params),
                        count=2, verified_at=None, markdown_created_at=None)
        old = [entry(i.strategy_id, i.strategy_rev) for i in cfg.REGISTRY.list_strategies()]
        new = [entry(SID, COMPACT_STRATEGY_REV) for _ in range(2)]
        response = MagicMock()
        db = NS(execute=AsyncMock(return_value=response))
        scope = dict(document_id=doc, source_version_id=source, processing_doc_id=processing)
        response.mappings.return_value.all.return_value = old
        assert not await lineage.effective_builds(db, **scope)
        assert not await lineage.effective_builds_batch(db, document_ids=[doc])
        for change in (dict(implementation_rev="s7.58k.2"), dict(algorithm_version="1"),
                       dict(params_hash=b"x" * 32), dict(snapshot_impl="s7.58k.2")):
            response.mappings.return_value.all.return_value = [*old, dict(new[0], **change)]
            assert not await lineage.effective_builds(db, **scope)
            assert not await lineage.effective_builds_batch(db, document_ids=[doc])
        response.mappings.return_value.all.return_value = [*old, *new]
        builds = await lineage.verified_builds(db, **scope)
        assert len(builds) == 5
        selected, = [x for x in builds if x.is_effective]
        assert selected.build_id == new[0]["build_id"]
        assert selected.strategy_display_name == "CDP Native V2"
        batch = await lineage.effective_builds_batch(db, document_ids=[doc])
        assert batch[doc] == [selected]
        for row in old:
            historical = await lineage.verified_build_by_id(db, build_id=row["build_id"], **scope)
            assert historical and not historical.is_effective
        def projection(v):
            return {"compute": {"source": dict(projection=dict(version=v, parameters=rt.parameters(v)))}}
        assert rt.current(projection(rt.VERSION), strategy_revision="1")
        assert not rt.current(projection(rt.VERSION), strategy_revision=COMPACT_STRATEGY_REV)
        assert rt.current(projection(rt.BUDGET), strategy_revision=COMPACT_STRATEGY_REV)
        assert not rt.current(projection(rt.BUDGET), strategy_revision="1")
    asyncio.run(run())


def test_migration_read_only_and_audited_save(monkeypatch):
    legacy = cfg.legacy_defaults().model_dump()
    db = NS()
    @asynccontextmanager
    async def transaction(**kwargs):
        yield db
    repo = cfg.Repository
    record = dict(schema_version=1, config=legacy, namespace="infrastructure", revision=8)
    for k in ("write_event", "write_record", "record"):
        monkeypatch.setattr(repo, k, AsyncMock(return_value=record))
    revision, settings = asyncio.run(cfg.load(db))
    assert revision == 8 and settings == cfg.defaults()
    repo.write_record.assert_not_awaited()
    service = NS(_transaction=transaction, lock_record=AsyncMock())
    command = cfg.Save(expected_revision=8, settings=settings)
    result = asyncio.run(cfg.save(service, command, uuid4()))
    assert result["revision"] == 9
    assert repo.write_record.await_args.kwargs["schema_version"] == 2
    assert repo.write_event.await_args.args[4] == legacy
    with pytest.raises(cfg.ConfigurationError):
        asyncio.run(cfg.save(service, command.model_copy(update={"expected_revision": 7}), uuid4()))
    repo.write_record.assert_awaited_once()


def test_refresh_rechecks_each_build_projection():
    async def run():
        source = uuid4()
        job = dict(document_id=uuid4(), source_version_id=source, projection=rt.BUDGET)
        ctx = {"processing_doc_id": uuid4()}
        params = cfg.accept(cfg.defaults())[SID]["params"]
        rows = [dict(source_version_id=source, build_id=uuid4(), count=4, implementation_rev=rev,
                     document_id=job["document_id"], processing_doc_id=ctx["processing_doc_id"],
                     markdown_id=uuid4(), verified_at=None, markdown_created_at=None, strategy_id=SID,
                     algorithm_version=COMPACT_STRATEGY_REV, strategy_rev=COMPACT_STRATEGY_REV,
                     snapshot_impl=rev, build_options=params, params_hash=computation_digest(params))
                for rev in ("s7.58k.2", COMPACT_REV)]
        result = MagicMock()
        result.mappings.return_value.all.return_value = rows
        @asynccontextmanager
        async def session():
            yield NS(execute=AsyncMock(return_value=result))
        w = worker.DocumentUpdateCoordinator(session, None, None, adapter=None)
        refresh = {"builds": [dict(build_id=r["build_id"], strategy_id=SID,
                                  strategy_revision=COMPACT_STRATEGY_REV, chunk_count=4) for r in rows]}
        with pytest.raises(worker.DocumentWorkerError):
            await w._validate_refresh_builds(job, ctx, refresh)
        refresh["builds"].pop(0)
        checked, = await w._validate_refresh_builds(job, ctx, refresh)
        assert checked["projection"] == rt.BUDGET
        refresh["builds"][0]["strategy_revision"] = "1"
        with pytest.raises(worker.DocumentWorkerError):
            await w._validate_refresh_builds(job, ctx, refresh)
    asyncio.run(run())


def test_ready_requires_same_lexical_and_dense_inputs():
    from app.repositories.index_versions import InvalidIndexVersion, _verify_native_projection
    from app.services.embedding_contract import Space, computation

    doc, build = uuid4(), uuid4()
    engine = cfg.REGISTRY.get(SID, COMPACT_REV)
    chunks = engine.chunk("# Root\n\nText.\n\n## Next\n\nMore.", E4)
    physical = [NS(seq=c.seq, chunk_id=uuid4(), build_id=build, text=c.text, sha=c.sha,
                   metadata_json=c.metadata) for c in chunks]
    source = computation(NS(doc_id=doc, build_id=build, count=len(chunks), artifact_sha=bytes(32)),
                         physical, Space(16, 0), projection=rt.BUDGET)["source"]
    digest = sha256()
    for c in physical:
        value, version, _ = rt.resolve(dict(text=c.text, sha=c.sha, metadata=c.metadata_json), None)
        assert version == rt.BUDGET
        digest.update(c.chunk_id.bytes + c.sha + sha256(value.encode()).digest())
    row = dict(doc_id=doc, build_id=build, implementation_rev=COMPACT_REV,
               strategy_rev=COMPACT_STRATEGY_REV, source=source, count=len(chunks),
               chunk_count=len(chunks), term_count=len(chunks), digest=digest.digest())
    _verify_native_projection(row, {build})
    with pytest.raises(InvalidIndexVersion):
        _verify_native_projection(row, {build, uuid4()})
    for bad in [dict(chunk_count=None), dict(term_count=0), dict(digest=bytes(32)), dict(doc_id=uuid4()),
                dict(source=dict(source, projection={})), dict(implementation_rev="s7.58k.2")]:
        with pytest.raises(InvalidIndexVersion):
            _verify_native_projection(dict(row, **bad), {build})
