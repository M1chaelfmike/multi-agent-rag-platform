"""Projection identities, immutable checkpoints and document-only cleaning."""
from contextlib import asynccontextmanager
from copy import deepcopy
from hashlib import sha256
from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.services import embedding_real_contract as provider, retrieval_text as rt
from app.services.embedding_contract import computation, fingerprint, Space
from app.services.structure_bundle import annotate, extract, prepare
from app.services.chunking.registry import build_default_registry


def sample():
    body = "原始证据 **85%**"
    build = SimpleNamespace(build_id=uuid4(), doc_id=uuid4(), count=1, artifact_sha=b"s"*32)
    chunk = SimpleNamespace(build_id=build.build_id, chunk_id=uuid4(), seq=0, text=body,
                            sha=sha256(body.encode()).digest(), metadata_json={"heading_path": ["实验"]})
    return build, chunk


@pytest.mark.parametrize("compute,space", [(computation, Space(64, 1)), (provider.computation, provider.Space(64))])
def test_input_and_identity_legacy_and_versioned(compute, space):
    build, chunk = sample()
    modern = compute(build, [chunk], space)
    old = compute(build, [chunk], space, rt.LEGACY)
    assert modern["model"] == old["model"] and modern["options"] == old["options"]
    assert fingerprint(modern) != fingerprint(old)
    row = {**vars(chunk), "metadata": chunk.metadata_json}
    assert rt.detail(row)["status"] == "preview"
    assert rt.detail(row, {"compute": old}, uuid4())["retrieval_text"] == chunk.text
    saved = rt.detail(row, {"compute": modern}, uuid4())
    assert saved["status"] == "verified" and saved["retrieval_text"] == "实验\n原始证据 85%"
    assert saved["body_tokens"] == len(rt.tokenizer().encode(chunk.text))
    assert saved["retrieval_tokens"] == saved["token_count"] == len(rt.tokenizer().encode(saved["retrieval_text"]))
    assert rt.rerank(row, SimpleNamespace(snapshot={"compute": modern})) == saved["retrieval_text"]
    assert chunk.text == row["text"] and "**" in row["text"]
    chunk.metadata_json["pages"] = [2]
    assert compute(build, [chunk], space) == modern
    chunk.metadata_json["heading_path"] = ["新章节"]
    assert compute(build, [chunk], space) != modern
    assert rt.detail(row, {"compute": modern}, uuid4())["status"] == "unavailable"
    assert compute(build, [chunk], space, rt.LEGACY) == old
    changed = deepcopy(modern)
    changed["source"]["projection"]["version"] = "unknown"
    assert rt.detail(row, {"compute": changed}, uuid4())["retrieval_text"] is None
    with pytest.raises(ValueError):
        rt.inputs([chunk], "unknown")


def test_images_generated_evidence_table_formula_and_business_identifiers():
    filename = "a"*64 + ".jpg"
    ref = "http://127.0.0.1:18181/api/v1/assets/documents/" + "b"*32 + "/" + "c"*32 + "/images/" + filename
    raw = ("# 方法\n![原图](" + ref + ")\n> **Image description:** 约 4 cm\n"
           "<details><summary>chart</summary>错误推算 99 cm</details>\n"
           "<table><tr><th>速度</th><th>时间</th></tr><tr><td>3 m/s</td><td>4 s</td></tr></table>\n"
           "[RFC](https://example.com/ref) $a < b$ A-10 4a3b2c11-fb6c-46e9-896d-ea061f7f1120")
    value, warnings = rt.project(raw)
    for token in ("原图", "VLM", "约 4 cm", "速度 | 时间", "3 m/s | 4 s", "RFC", "https://example.com/ref",
                  "$a < b$", "A-10", "4a3b2c11-fb6c-46e9-896d-ea061f7f1120"):
        assert token in value
    assert all(token not in value for token in ("99 cm", filename, "18181", "api/v1", ">"))
    assert "<table" not in value
    assert set(warnings) == {"vlm_unverified", "mineru_derived_unverified"}
    assert rt.project("abc/" + "1"*32 + "/images/" + filename + ")证据")[0] == "证据"
    value, warnings = rt.project(ref[-49:], {"exclude_spans": [[0, 49]]})
    assert value.strip() and "no_semantic_body" in warnings and "aaa" not in value
    assert rt.project("\x60\x60\x60py\n__name__ = '<td>'\n\x60\x60\x60")[0] == "__name__ = '<td>'"


def test_context_budget_and_structured_fragment():
    build, chunk = sample()
    assert rt.project("body", chunk.metadata_json, context="A")[0] == "body"
    assert rt.project("body", chunk.metadata_json, context="C", title="Doc")[0] == "Doc\n实验\nbody"
    chunk.text = "x"*32768
    chunk.sha = sha256(chunk.text.encode()).digest()
    with pytest.raises(ValueError):
        provider.computation(build, [chunk], provider.Space(64))
    assert rt.inputs([chunk], rt.LEGACY) == [chunk.text]
    value, _ = rt.project("<td>11", {"table_fragment": dict(row=2, cell=3, continuation=True)})
    assert "第2行" in value and "第3单元格续" in value and "11" in value


def test_envelope_keeps_raw_and_maps_caption_insertions():
    text = "![图](a.jpg)  \n\n第二页"
    normalized, summary, data = prepare(text, None)
    assert normalized == text == extract(data, "base.md").decode()
    assert summary["status"] == "insufficient" and summary["warnings"]
    enhanced = text.replace(")", ")\n\n> **图片解读：** 趋势")
    report = dict(version=summary["version"], blocks=[
        dict(start=0, end=11, raw_start=8, raw_end=19, page=1, id="a", before=1),
        dict(start=15, end=len(text), raw_start=0, raw_end=3, page=2, id="b", before=0)])
    rows = annotate(build_default_registry().chunk("recursive", enhanced), report, enhanced)
    assert rows[-1].metadata["normalized_span"][-1] == len(text)
    assert 2 in rows[-1].metadata["pages"]


@pytest.mark.asyncio
async def test_worker_request_checkpoint_retry_and_changed_projection(tmp_path, monkeypatch):
    from app.services import document_update_worker as worker
    from app.services.siliconflow_embedding import EmbeddingBatch, input_sha256
    from app.services.vlm_prompts import chart_prompt
    from unittest.mock import AsyncMock
    prompt = chart_prompt("base")
    assert all(term in prompt for term in ("图例", "估计", "对数", "箭头", "单位", "无法辨识"))
    build, chunk = sample()
    chunk.count = 1
    active = False

    @asynccontextmanager
    async def transaction():
        nonlocal active
        active = True
        yield SimpleNamespace(execute=AsyncMock(return_value=SimpleNamespace(all=lambda: [chunk])))
        active = False

    coordinator = worker.DocumentUpdateCoordinator(SimpleNamespace(begin=transaction), None, None, adapter=None)
    embedding = SimpleNamespace(identity="siliconflow/provider-managed", dimension=64, metric="cosine",
                                target_space="test", revision=provider.REVISION, extra_options={})
    runtime = SimpleNamespace(key=SimpleNamespace(get_secret_value=lambda: "fake"), transport=lambda: None, timeout=5)
    monkeypatch.setattr(worker, "embedding_execution", AsyncMock(return_value=runtime))
    monkeypatch.setattr(worker, "get_settings", lambda: SimpleNamespace(DATA_DIR=tmp_path))
    seen = []

    async def fake_embed(texts, **kwargs):
        assert not active
        seen.append(texts)
        return EmbeddingBatch(provider.PROVIDER, provider.MODEL, provider.MODEL, provider.REVISION,
                              provider.REVISION_STATUS, False, False, 64, input_sha256(texts),
                              ((1.0,)*64,), {}, None)

    monkeypatch.setattr(worker, "embed_many", fake_embed)
    job = {"job_id": uuid4(), "projection": rt.VERSION}
    args = (job, build.build_id, embedding)
    first = await coordinator._provider_batch(*args)
    assert (await coordinator._provider_batch(*args))[1] == first[1]
    assert seen == [["实验\n原始证据 85%"]]
    chunk.metadata_json["heading_path"] = ["不同"]
    assert (await coordinator._provider_batch(*args))[1] != first[1]
    job["projection"] = rt.LEGACY
    await coordinator._provider_batch(*args)
    assert len(seen) == 3 and seen[-1] == [chunk.text]
