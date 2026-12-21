from copy import deepcopy
from hashlib import sha256
import json
import struct
import subprocess
import sys
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from pydantic import SecretStr
from sqlalchemy import text

from app.api.authentication import COOKIE
from app.repositories.assets import Conflict, Hidden
from app.services import embedding_mock as mock, embedding_storage as storage, retrieval_text
from app.services.asset_storage import Unavailable
from app.services.authentication import resolve_context
from app.services.embedding_contract import Space, computation, fingerprint, manifest
from app.services.embedding_foundation import MockEmbeddings, render
from app.services.parse_bundle import Bundles
from app.services.private_assets import Assets
from tests.test_s7_3_final_integration import SMALL_NATIVE, build, sample
from tests.test_v5_assets import store
from tests.test_v5_processing import sql


def inputs():
    b = SimpleNamespace(doc_id=uuid4(), build_id=uuid4(), artifact_sha=b"a"*32, count=5)
    chunks = [SimpleNamespace(chunk_id=uuid4(), build_id=b.build_id, seq=i, text=str(i),
                              sha=sha256(str(i).encode()).digest()) for i in range(5)]
    return b, chunks, Space(9, 1, 2)


def test_t1_identity():
    b, chunks, space = inputs()
    spec = computation(b, chunks, space)
    fp = fingerprint(spec)
    assert fp == fingerprint(computation(b, chunks, space))
    for key, field in [("model", "revision"), ("model", "provider"), ("options", "metric"),
                       ("options", "dimension"), ("options", "binding_rev"), ("options", "shard_size"),
                       ("source", "doc_id"), ("source", "chunk_build_id")]:
        changed = deepcopy(spec)
        changed[key][field] = "different"
        assert fp != fingerprint(changed)
    chunks.reverse()
    with pytest.raises(ValueError):
        computation(b, chunks, space)
    for i, chunk in enumerate(chunks):
        chunk.seq = i
    assert fp != fingerprint(computation(b, chunks, space))
    chunks[0].text = "changed"
    with pytest.raises(ValueError):
        computation(b, chunks, space)
    chunks[0].sha = sha256(b"changed").digest()
    assert fp != fingerprint(computation(b, chunks, space))
    with pytest.raises(ValueError):
        computation(b, [], space)
    with pytest.raises(ValueError):
        Space(9.0, 1)


def test_t1_target(monkeypatch):
    from app.services import model_directory, model_availability, model_registry
    model = model_registry.Model("test", "target", "embedding", "test", "local", SecretStr(""),
                                 dimension=9, registry_id=uuid4(), provider_revision=2)
    monkeypatch.setattr(model_availability, "evaluate_model_row", lambda *a, **kw: model)
    monkeypatch.setattr(model_directory, "require_eligible", lambda *a: model)
    row = dict(enabled=True, capability="embedding", id=model.registry_id)
    args = dict(settings=None, row=row, binding=model_registry.embedding_binding_snapshot(model),
                generation=2, dimension=9, confidential=False, outbound_allowed=True)
    assert mock.target_status(**args) == dict(revision="UNKNOWN / NOT VERIFIED",
                                              execution="NOT EXECUTED", reusable=False)
    for change in [dict(binding={}), dict(generation=3), dict(dimension=10), dict(confidential=True),
                   dict(outbound_allowed=False), dict(row=dict(row, enabled=False)),
                   dict(row=dict(row, capability="chat")), dict(row=dict(row, id=uuid4()))]:
        with pytest.raises((PermissionError, ValueError)):
            mock.target_status(**(args | change))


def test_t2_cross_process():
    spec = computation(*inputs())
    raw, sha = render(spec)
    assert render(spec) == (raw, sha)
    mock.validate_bundle(spec, raw, sha)
    code = """import sys,json
from app.services.embedding_foundation import render
sys.stdout.buffer.write(render(json.load(sys.stdin))[0])"""
    assert subprocess.check_output([sys.executable, "-c", code], input=json.dumps(spec).encode()) == raw


def test_t3_integrity():
    spec = computation(*inputs())
    parts = list(mock.generate(spec))
    header = manifest(spec, parts)
    sha = sha256(header).digest()
    assert [len(x) for x in parts] == [72, 72, 36]
    mock.validate(spec, header, parts, sha)
    for bad in [parts[:-1], parts + parts[:1], parts[::-1], [parts[1], parts[1], parts[2]]]:
        with pytest.raises(ValueError):
            mock.validate(spec, header, bad, sha)
    for first in [parts[0][4:], parts[0][36:] + parts[0][:36],
                  *(struct.pack("<f", v) + parts[0][4:] for v in (float("nan"), float("inf"), 1.0))]:
        bad = [first, *parts[1:]]
        forged = manifest(spec, bad)
        with pytest.raises(ValueError):
            mock.validate(spec, forged, bad, sha256(forged).digest())
    for key in ("doc_id", "chunk_build_id", "total_chunk_count", "vector_dimension"):
        bad = json.dumps(dict(json.loads(header), **{key: 0}), sort_keys=True, separators=(",", ":")).encode()
        with pytest.raises(ValueError):
            mock.validate(spec, bad, parts, sha256(bad).digest())
    with pytest.raises(ValueError):
        mock.validate(spec, header, parts, bytes(32))
    with pytest.raises(ValueError):
        mock.validate(spec, header + b" ", parts, sha256(header + b" ").digest())
    spec["model"]["revision"] = "real"
    with pytest.raises(ValueError):
        render(spec)


async def embedding_build(ctx):
    result = await build(ctx, "build", params=SMALL_NATIVE)
    assert result.chunk_count > 2  # Space(..., shard_size=2) must span more than one payload.
    return result.build_id


async def execute(ctx, bid, label, **changes):
    kb = UUID(ctx.kb.split("/")[-1])
    rev = await sql(ctx, "SELECT binding_rev,config_rev FROM v5_knowledge_bases WHERE kb_id=:k", k=kb)
    args = dict(kb_id=kb, doc_id=ctx.scope.doc, build_id=bid, request_key=ctx.test_run_id + label,
                space=Space(9, rev.binding_rev, 2), config_rev=rev.config_rev, service_id=ctx.binding.service,
                projection=retrieval_text.BUDGET)
    async with ctx.factory() as db:
        token = ctx.http.cookies[COOKIE]
        async with db.begin():
            principal = await resolve_context(db, token)
        service = MockEmbeddings(Assets(db, principal, token, ctx.store))
        return await service.execute(**(args | changes))


@pytest.mark.asyncio
async def test_t4_roundtrip(sample):
    bid = await embedding_build(sample)
    aid = await execute(sample, bid, "first")
    async with sample.factory.begin() as reader:
        record = (await reader.execute(text("""SELECT a.snapshot,e.manifest_sha,i.parent_id,
            r.publish_eligible,r.completed_mask,t.publication_digest FROM v5_artifacts a
            JOIN v5_embeddings e ON e.embedding_id=a.artifact_id
            JOIN v5_artifact_inputs i ON i.child_id=a.artifact_id
            JOIN v5_stages s ON s.stage_id=a.producer_id JOIN v5_runs r USING(run_id)
            JOIN v5_attempts t ON t.attempt_id=s.winner_id
            WHERE a.artifact_id=:id"""), dict(id=aid))).one()
        spec = record.snapshot["compute"]
        assert retrieval_text.version_of(record.snapshot) == retrieval_text.BUDGET
        node, sha = await storage.load(reader, Bundles(sample.store), UUID(sample.uid), spec, aid)
        assert node.id == aid and sha == record.manifest_sha and record.parent_id == bid
        assert not record.publish_eligible and record.completed_mask == 7
        assert render(spec) == (node.data, sha)
        with pytest.raises(Unavailable):
            await storage.load(reader, Bundles(sample.store), uuid4(), spec, aid)


@pytest.mark.asyncio
async def test_t5_reuse(sample):
    bid = await embedding_build(sample)
    first = await execute(sample, bid, "first")
    assert await execute(sample, bid, "reuse") == first
    with pytest.raises(Conflict):
        await execute(sample, bid, "drift", config_rev=-1)
    with pytest.raises(Hidden):
        await execute(sample, bid, "service", service_id=uuid4())
    forced = await execute(sample, bid, "force", force=True)
    assert forced != first and await execute(sample, bid, "force", force=True) == forced
    assert await execute(sample, bid, "latest") == forced
    assert await execute(sample, bid, "first") == first
    await sql(sample, """UPDATE v5_embeddings SET manifest_sha=:bad WHERE embedding_id=:id""",
              bad=bytes(32), id=forced)
    assert await execute(sample, bid, "fallback") == first
    obj = await sql(sample, """SELECT o.object_key FROM stored_objects o JOIN v5_artifacts a
        USING(object_id) WHERE artifact_id=:a""", a=first)
    Bundles(sample.store).path(obj.object_key).unlink()
    assert await execute(sample, bid, "replace") not in (first, forced)


@pytest.mark.asyncio
async def test_t6_retry(sample, monkeypatch):
    bid = await embedding_build(sample)
    generate = mock.generate
    calls = []

    def fail(spec):
        calls.append(1)
        yield next(generate(spec))
        if len(calls) != 2:
            raise TimeoutError
        yield from list(generate(spec))[1:]

    monkeypatch.setattr(mock, "generate", fail)
    aid = await execute(sample, bid, "retry")
    assert len(calls) == 2 and await execute(sample, bid, "retry") == aid
    with pytest.raises(Unavailable):
        await execute(sample, bid, "exhaust", force=True)
    assert len(calls) == 4
    monkeypatch.setattr(mock, "generate", lambda spec: [b"bad"])
    with pytest.raises(Unavailable):
        await execute(sample, bid, "corrupt", force=True)
    assert await execute(sample, bid, "reuse") == aid
    counts = await sql(sample, """SELECT count(*) FILTER (WHERE a.error_code='temporary'),
        count(*) FILTER (WHERE a.error_code='invalid_output'),
        count(*) FILTER (WHERE e.direction='output'),
        count(DISTINCT r.run_id) FILTER (WHERE r.run_state='failed')
        FROM v5_runs r JOIN v5_stages s USING(run_id) JOIN v5_attempts a USING(run_id,stage_id)
        LEFT JOIN v5_stage_artifacts e ON e.stage_id=s.stage_id AND e.direction='output'
          AND a.attempt_id=s.winner_id WHERE r.doc_id=:d AND s.step='embedding_index'""",
        d=sample.scope.doc)
    assert tuple(counts) == (3, 1, 1, 2)


@pytest.mark.asyncio
async def test_t6_seal_failure(sample, monkeypatch):
    bid = await embedding_build(sample)
    original = Bundles.seal
    files = []

    def interrupted(store, key, data):
        original(store, key, data)
        files.append(store.path(key))
        raise TimeoutError

    with monkeypatch.context() as patch:
        patch.setattr(Bundles, "seal", interrupted)
        with pytest.raises(Unavailable):
            await execute(sample, bid, "seal")
    assert len(files) == 2 and not any(path.exists() for path in files)
    counts = await sql(sample, """SELECT count(o.object_id),count(v.artifact_id)
        FROM v5_runs r JOIN v5_stages s USING(run_id) JOIN v5_attempts a USING(run_id,stage_id)
        LEFT JOIN stored_objects o ON o.attempt_id=a.attempt_id
        LEFT JOIN v5_artifacts v ON v.producer_id=s.stage_id
        WHERE r.doc_id=:d AND s.step='embedding_index'""", d=sample.scope.doc)
    assert tuple(counts) == (0, 0)
    assert await execute(sample, bid, "recovery")


@pytest.mark.asyncio
async def test_t5_producer_and_space(sample):
    bid = await embedding_build(sample)
    first = await execute(sample, bid, "first")
    proof = await sql(sample, """SELECT s.winner_id,a.snapshot FROM v5_artifacts a
        JOIN v5_stages s ON a.producer_id=s.stage_id WHERE a.artifact_id=:id""", id=first)
    binding = proof.snapshot["compute"]["options"]["binding_rev"]
    other = await execute(sample, bid, "dim", space=Space(10, binding, 2))
    assert other != first
    with pytest.raises(Conflict):
        await execute(sample, bid, "binding", space=Space(9, binding + 1, 2))
    await sql(sample, "UPDATE v5_attempts SET publication_digest=:bad WHERE attempt_id=:a",
              bad=bytes(32), a=proof.winner_id)
    assert await execute(sample, bid, "new") not in (first, other)
