"""Offline hits through the real read, budget, evidence and citation paths."""
import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
from hashlib import sha256
import json
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from app.schemas.workflow import ContextOptions, Rank
from app.services import retrieval_text as rt
from app.services.chunking import configuration as cfg
from app.services.chunking.captions import enhance
from app.services.chunking.contracts import COMPACT_REV
from app.services.workflow.algorithms.fusion import Candidate, Hit, QueryHit
from app.services.workflow.algorithms.neighbors import ChunkKey, Scope, plan_neighbors
from app.services.workflow.nodes import context as node


def fixture_rows():
    # Exactly 2048 tokens per occurrence, two different assets and a repeated A.
    def caption(word):
        title = f"{word}起点。"
        end = f"{word}终点。"
        text = title + (word + "产量增长。") * 1000
        enc = rt.tokenizer().encode
        text = text[:enc(text)[2030].end]
        value = text + "0" * (2048 - len(enc(text + end))) + end
        assert len(enc(value)) == 2048
        return value

    base = ("![](a.png)\n\n图1 松树\n\n![](b.png)\n\n图2 柏树\n\n![](a.png)\n\n图3 重复图\n\n"
            "## 其他章节\n\n末尾正文与图像无关。")
    md, manifest = enhance(base, {"a.png": caption("松"), "b.png": caption("柏")})
    strategy = cfg.REGISTRY.get("cdp_native", COMPACT_REV)
    chunks = strategy.chunk(md, cfg.accept(cfg.defaults())["cdp_native"]["params"], manifest=manifest)
    scope = Scope(*(uuid4() for _ in range(4)))
    rows = [dict(chunk_id=uuid4(), build_id=scope.build_id, seq=c.seq, name="文档", text=c.text,
                 sha=c.sha, span=c.span, metadata=c.metadata) for c in chunks]
    source = dict(chunk_build_id=str(scope.build_id), ordered_chunk_identity=[
        dict(chunk_id=str(r["chunk_id"]), seq=r["seq"], sha256=r["sha"].hex()) for r in rows])
    rt.bind(source, chunks, rt.BUDGET)
    groups = []
    for item in manifest["items"]:
        owner, = (r["seq"] for r in rows if item in [
            {k: a[k] for k in item} for a in r["metadata"].get("deferred_vlm", [])])
        parts = [r["seq"] for r in rows if r["metadata"].get("vlm_source", {}).get("start") == item["start"]]
        assert len(parts) >= 3
        groups.append((owner, parts))
    return scope, rows, {"compute": {"source": source}}, groups


class Reader:
    def __init__(self, rows):
        self.rows = rows
        self.db = self
        self.calls = 0

    @asynccontextmanager
    async def transaction(self):
        yield

    async def execute(self, sql, params):
        self.calls += 1
        assert "v5_chunk_builds" in str(sql)
        spans = json.loads(params["windows"])
        if "first_seq" in spans[0]:
            rows = [r for r in self.rows if any(w['first_seq'] <= r['seq'] <= w['last_seq'] for w in spans)]
        else:
            rows = [r for r in self.rows if any(
                all(field.get(k) == v for k, v in w["attachment"].items())
                for w in spans for field in [*r["metadata"].get("deferred_vlm", []),
                                             r["metadata"].get("vlm_source", {})])]
        return NS(mappings=lambda: NS(all=lambda: rows))


async def exercise(monkeypatch, scope, rows, snapshot, hits, *, budget=8192, api=None, guard=None,
                   neighbors=True, radius=1, counter=None, plan_scope=None):
    api = api or Reader(rows)
    build = NS(**vars(plan_scope or scope), chunk_count=len(rows))
    resource = NS(build=build, artifact=NS(snapshot=snapshot))
    plans = [NS(resources=[resource])]
    candidates = []
    for i, seq in enumerate(hits, 1):
        key = ChunkKey(scope, seq, rows[seq]["chunk_id"])
        hit = Hit(key, Rank(query_id="q", space="s", rank=i), uuid4(), (uuid4(),))
        candidates.append(Candidate(key, i, None, (QueryHit("q", key, i, None, (hit,)),)))
    ctx = NS(api=api, config=NS(context=ContextOptions(budget=budget, neighbors=neighbors, before=radius, after=radius)),
             snapshot=NS(bindings={"generation": {"context_tokens": None, "parameters": {"max_tokens": 512}}}),
             counter=counter, resources=(), intent=NS(model_dump=lambda **_: {}), question="产量")
    monkeypatch.setattr(node, "messages", lambda *_: (NS(content=""), NS(content="")))
    monkeypatch.setattr(node, "recheck", guard or AsyncMock())
    step = await node.prepare(ctx, node.Ranked(NS(plans=plans), tuple(candidates), {}, False))
    if isinstance(api, Reader):
        assert api.calls <= 2
    context = step.data.context
    encoded = json.dumps(context.preview, ensure_ascii=False)[1:-1]
    assert context.tokens == (counter(encoded) if counter else len(encoded.encode())) <= budget
    for p, e in zip(context.passages, step.evidence, strict=True):
        assert e.seq in hits
        assert e.provenance.hit_chunks == [t.key.chunk_id for t in p.parts if t.hit_rank is not None]
        for t, r in zip(p.parts, e.provenance.chunk_ranges, strict=True):
            assert r.chunk_id == t.key.chunk_id
            assert r.passage_start == t.begin
            assert p.body[t.begin:t.end] == rows[t.key.seq]["text"][r.start:r.end]
    return step


def included(step):
    return [t.key.seq for p in step.data.context.passages for t in p.parts]


@pytest.mark.asyncio
async def test_native_occurrence_recovery_and_seams(monkeypatch):
    scope, rows, snap, groups = fixture_rows()
    owner, parts = groups[0]
    result = await exercise(monkeypatch, scope, rows, snap, [owner], budget=65536)
    assert set(parts) <= set(included(result))
    assert result.display["associations_selected"] == len(parts)
    for n, (owner, parts) in enumerate(groups):
        foreign = {s for j, (o, g) in enumerate(groups) if j != n for s in [o, *g]}
        for seq in (owner, parts[0], parts[1], parts[-1]):
            step = await exercise(monkeypatch, scope, rows, snap, [seq], budget=65536)
            picked = included(step)
            assert all(picked.count(s) == 1 for s in [owner, *parts])
            assert not foreign.intersection(picked)
            assert [s for s in picked if s in parts] == parts
            assert not step.display["association_missing"]
    last = groups[0][1][0] - 1
    end = await exercise(monkeypatch, scope, rows, snap, [last])
    assert not set(included(end)).intersection(range(last + 1, len(rows)))
    assert last - 1 in included(end)


@pytest.mark.asyncio
async def test_interval_reader_compatibility():
    scope, rows, snap, groups = fixture_rows()
    owner, _ = groups[0]
    hit = ChunkKey(scope, owner, rows[owner]["chunk_id"])
    windows = plan_neighbors([hit], {scope: len(rows)}, ContextOptions(neighbors=False))
    reader = Reader(rows)
    resources = [NS(build=NS(**vars(scope)), artifact=NS(snapshot=snap))]
    result = await node.read_chunks(NS(api=reader), windows, [NS(resources=resources)])
    assert [r.key for r in result] == [hit] and reader.calls == 1


@pytest.mark.asyncio
async def test_adjacent_groups_have_independent_provenance(monkeypatch):
    scope, rows, snap, groups = fixture_rows()
    step = await exercise(monkeypatch, scope, rows, snap, [groups[0][1][-1]])
    assert groups[1][1][0] not in included(step)


@pytest.mark.asyncio
async def test_real_hits_first_and_account_for_omissions(monkeypatch):
    scope, rows, snap, groups = fixture_rows()
    hits = [groups[1][1][0], groups[0][1][-1]]
    step = await exercise(monkeypatch, scope, rows, snap, hits, budget=6500)
    assert step.display["hits_full"] == 2
    assert step.display["associations_omitted"] + step.display["associations_partial"] > 0
    assert any(o["reason"] == "budget" and o["association"] for o in step.display["omitted"])
    assert not set(groups[2][1]).intersection(included(step))
    assert [p.ref for p in step.data.context.passages] == [1, 2]
    assert [e.seq for e in step.evidence] == hits
    assert len(set(included(step))) == len(included(step))
    assert all(p.truncated for p in step.data.context.passages)
    adequate = await exercise(monkeypatch, scope, rows, snap, hits, budget=65536)
    assert set(included(adequate)) == {seq for owner, parts in groups[:2] for seq in [owner, *parts]}


@pytest.mark.asyncio
async def test_incomplete_group_keeps_core_and_fails_closed_on_changed_delivery(monkeypatch):
    scope, rows, snap, groups = fixture_rows()
    owner, parts = groups[0]
    reader = Reader([r for r in rows if r["seq"] != parts[1]])
    step = await exercise(monkeypatch, scope, rows, snap, [owner], api=reader)
    assert owner in included(step) and set(parts).isdisjoint(included(step))
    assert step.display["association_missing"] and step.evidence[0].provenance.truncated
    changed = rows[parts[1]]
    changed["sha"] = sha256(b"altered").digest()
    with pytest.raises(node.NodeError, match="RETRIEVAL_RESOURCE_CHANGED"):
        await exercise(monkeypatch, scope, rows, snap, [owner])


@pytest.mark.asyncio
async def test_scoped_batch_and_second_access_check(monkeypatch):
    scope, rows, snap, groups = fixture_rows()
    owner, parts = groups[0]
    for field in ("document_id", "source_version_id", "markdown_id", "build_id"):
        reader = Reader(rows)
        with pytest.raises(node.NodeError, match="RETRIEVAL_RESOURCE_CHANGED"):
            await exercise(monkeypatch, scope, rows, snap, [owner], api=reader,
                           plan_scope=replace(scope, **{field: uuid4()}))
        assert reader.calls == 0
    for error in (node.NodeError("RETRIEVAL_SCOPE_CHANGED"), asyncio.CancelledError()):
        reader = Reader(rows)
        guard = AsyncMock(side_effect=[None, error])
        with pytest.raises(type(error)) as caught:
            await exercise(monkeypatch, scope, rows, snap, [parts[-1]], api=reader, guard=guard)
        assert caught.value is error and guard.await_count == reader.calls == 2


@pytest.mark.asyncio
async def test_real_fragment_survives_missing_owner(monkeypatch):
    scope, rows, snap, groups = fixture_rows()
    owner, parts = groups[0]
    reader = Reader([r for r in rows if r["seq"] != owner])
    step = await exercise(monkeypatch, scope, rows, snap, [parts[-1]], api=reader)
    assert included(step) == [parts[-1]]
    assert step.display["association_missing"] == [
        dict(chunk_id=str(rows[parts[-1]]["chunk_id"]), reason="incomplete_mapping")]
    assert step.evidence[0].provenance.truncated
