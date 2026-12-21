"""S7.7 adapter and real-artifact contracts. Every HTTP call uses MockTransport."""
from hashlib import sha256
import json
import math
import struct
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest

from app.services.embedding_real_checkpoint import load, save
from app.services.embedding_real_contract import (
    ENDPOINT,
    MODEL,
    REVISION,
    Space,
    artifact_fp,
    computation,
    fingerprint,
    input_size_allowed,
    manifest,
    pack,
    payload_parts,
    validate_bundle,
)
from app.services.siliconflow_embedding import (
    EmbeddingBatch,
    EmbeddingProviderError,
    _input_sha256,
    embed_once,
    embed_many,
)


SECRET = "s7.7-synthetic-key-never-print"
TEXTS = ["Synthetic alpha.", "Synthetic beta.", "Synthetic gamma."]


TEST_DIMENSION = 1024


def response_body(*, model=MODEL, dimension=TEST_DIMENSION, count=3, indexes=None):
    indexes = list(range(count)) if indexes is None else indexes
    return {
        "object": "list",
        "model": model,
        "data": [
            {
                "object": "embedding",
                "index": index,
                "embedding": [float(index + 1) / 7.0] * dimension,
            }
            for index in indexes
        ],
        "usage": {"prompt_tokens": 12, "total_tokens": 12},
    }


@pytest.mark.asyncio
async def test_single_post_contract_restores_index_order_and_records_trace():
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(
            200,
            headers={"x-siliconcloud-trace-id": "trace-synthetic-77"},
            json=response_body(indexes=[2, 0, 1]),
        )

    batch = await embed_once(
        TEXTS,
        api_key=SECRET,
        dimension=TEST_DIMENSION,
        transport=httpx.MockTransport(handler),
    )

    assert len(requests) == 1
    request = requests[0]
    assert request.method == "POST"
    assert str(request.url) == ENDPOINT
    body = json.loads(request.content)
    assert body == {
        "model": MODEL,
        "input": TEXTS,
        "encoding_format": "float",
        "dimensions": 1024,
    }
    assert request.headers["authorization"] == "Bearer " + SECRET
    assert batch.returned_model == MODEL
    assert batch.revision == REVISION
    assert batch.revision_status == "provider_managed_unpinned"
    assert batch.revision_verified is False
    assert batch.reusable is False
    assert batch.dimension == 1024
    assert batch.http_requests == 1
    assert batch.input_sha256 == _input_sha256(TEXTS)
    assert batch.trace_id == "trace-synthetic-77"
    assert dict(batch.usage) == {"prompt_tokens": 12, "total_tokens": 12}
    assert [vector[0] for vector in batch.vectors] == pytest.approx(
        [1 / 7, 2 / 7, 3 / 7]
    )


@pytest.mark.asyncio
async def test_multi_batch_execution_supports_documents_larger_than_four_chunks(tmp_path):
    inputs = [f"Synthetic document chunk {index}." for index in range(9)]
    requests = []

    def handler(request):
        payload = json.loads(request.content)
        requests.append(payload["input"])
        return httpx.Response(200, json=response_body(count=len(payload["input"])))

    batch = await embed_many(
        inputs,
        api_key=SECRET,
        dimension=TEST_DIMENSION,
        batch_size=4,
        transport=httpx.MockTransport(handler),
    )

    assert [len(items) for items in requests] == [4, 4, 1]
    assert [item for items in requests for item in items] == inputs
    assert batch.http_requests == 3
    assert len(batch.vectors) == len(inputs)
    assert batch.input_sha256 == _input_sha256(inputs)
    assert dict(batch.usage)["total_tokens"] == 36

    checkpoint = tmp_path / "multi-batch-checkpoint.json"
    save(checkpoint, batch)
    restored = load(checkpoint)
    assert restored.batch.http_requests == 3
    assert len(restored.batch.vectors) == len(inputs)
    assert restored.batch.input_sha256 == batch.input_sha256

    build_id, doc_id = uuid4(), uuid4()
    chunks = []
    for seq, text in enumerate(inputs):
        raw = text.encode("utf-8")
        chunks.append(SimpleNamespace(
            build_id=build_id,
            doc_id=doc_id,
            chunk_id=uuid4(),
            seq=seq,
            text=text,
            sha=sha256(raw).digest(),
        ))
    build = SimpleNamespace(
        build_id=build_id,
        doc_id=doc_id,
        count=len(chunks),
        artifact_sha=sha256(b"nine-chunk-build").digest(),
    )
    spec = computation(build, chunks, Space(TEST_DIMENSION))
    assert spec["source"]["total_chunk_count"] == 9
    parts = payload_parts(batch.vectors)
    header = manifest(spec, parts)
    raw = pack(header, parts)
    validate_bundle(spec, raw, sha256(header).digest())


def test_identity_keeps_provider_model_revision_dimension_and_space_separate():
    build_id, doc_id = uuid4(), uuid4()
    text = b"Synthetic chunk."
    chunk = SimpleNamespace(
        build_id=build_id,
        doc_id=doc_id,
        chunk_id=uuid4(),
        seq=0,
        text=text.decode(),
        sha=sha256(text).digest(),
    )
    build = SimpleNamespace(
        build_id=build_id,
        doc_id=doc_id,
        count=1,
        artifact_sha=sha256(b"chunk-build").digest(),
    )
    first = computation(build, [chunk], Space(1024, 7))
    second = computation(build, [chunk], Space(768, 7))

    assert first["model"]["provider"] == "siliconflow"
    assert first["model"]["model"] == MODEL
    assert first["model"]["revision"] == "provider_managed_unpinned"
    assert first["model"]["revision_verified"] is False
    assert first["options"]["dimension"] == 1024
    assert first["options"]["truncation"] == "none"
    assert "tokenizer" not in json.dumps(first).lower()
    assert fingerprint(first) != fingerprint(second)
    assert first["parents"][0][1] == str(build_id)


def test_provider_archive_roundtrip_detects_tamper_and_preserves_f32():
    build_id, doc_id = uuid4(), uuid4()
    chunks = []
    for seq, text in enumerate(("one", "two")):
        raw = text.encode()
        chunks.append(
            SimpleNamespace(
                build_id=build_id,
                doc_id=doc_id,
                chunk_id=uuid4(),
                seq=seq,
                text=text,
                sha=sha256(raw).digest(),
            )
        )
    build = SimpleNamespace(
        build_id=build_id,
        doc_id=doc_id,
        count=2,
        artifact_sha=sha256(b"build").digest(),
    )
    spec = computation(build, chunks, Space(TEST_DIMENSION))
    parts = payload_parts(((0.1,) * 1024, (-0.2,) * 1024))
    header = manifest(spec, parts)
    manifest_sha = sha256(header).digest()
    raw = pack(header, parts)

    validate_bundle(spec, raw, manifest_sha)
    assert len(artifact_fp(spec, manifest_sha)) == 64
    assert struct.unpack("<f", parts[0][:4])[0] == pytest.approx(0.1, rel=1e-6)

    changed = bytearray(parts[0])
    changed[-1] ^= 1
    with pytest.raises(ValueError, match="manifest"):
        validate_bundle(spec, raw, sha256(header).digest())
        validate_bundle(spec, pack(header, [bytes(changed)]), sha256(header).digest())


def test_input_length_gate_is_conservative_and_never_truncates():
    assert input_size_allowed("Synthetic ASCII")
    assert input_size_allowed("合成测试文本")
    assert not input_size_allowed("")
    assert not input_size_allowed("x" * 32769)
    with pytest.raises(ValueError):
        computation(
            SimpleNamespace(
                build_id=uuid4(),
                doc_id=uuid4(),
                count=1,
                artifact_sha=b"x" * 32,
            ),
            [
                SimpleNamespace(
                    build_id=uuid4(),
                    doc_id=uuid4(),
                    chunk_id=uuid4(),
                    seq=0,
                    text="x",
                    sha=sha256(b"x").digest(),
                )
            ],
            Space(TEST_DIMENSION),
        )


def test_checkpoint_is_secret_free_exact_and_refuses_overwrite(tmp_path):
    vector = tuple((index % 17 - 8) / 19 for index in range(1024))
    batch = EmbeddingBatch(
        provider="siliconflow",
        requested_model=MODEL,
        returned_model=MODEL,
        revision=REVISION,
        revision_status="provider_managed_unpinned",
        revision_verified=False,
        reusable=False,
        dimension=1024,
        input_sha256=_input_sha256(["synthetic checkpoint"]),
        vectors=(vector,),
        usage={"total_tokens": 8},
        trace_id="trace-checkpoint",
    )
    path = tmp_path / "outside-repository" / "response.json"
    saved = save(path, batch)
    raw = path.read_bytes()
    assert SECRET.encode() not in raw
    assert "input" not in json.loads(raw)
    assert b"synthetic checkpoint" not in raw
    assert saved.sha256 == sha256(raw).hexdigest()
    restored = load(path)
    assert restored.sha256 == saved.sha256
    expected = tuple(
        struct.unpack("<1024f", struct.pack("<1024f", *vector))
    )
    assert restored.batch.vectors == (expected,)
    with pytest.raises(FileExistsError):
        save(path, batch)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, json=response_body(model="other/model")),
        httpx.Response(200, json=response_body(indexes=[2, 0, 0])),
        httpx.Response(200, json=response_body(dimension=768)),
        httpx.Response(200, json=response_body(count=2)),
        httpx.Response(
            200,
            content=(
                '{"model":"' + MODEL + '","data":[{"index":0,'
                '"embedding":[NaN]}],"usage":{}}'
            ).encode(),
            headers={"content-type": "application/json"},
        ),
        httpx.Response(
            200,
            content=(
                '{"model":"' + MODEL + '","data":[{"index":0,'
                '"embedding":[Infinity]}],"usage":{}}'
            ).encode(),
            headers={"content-type": "application/json"},
        ),
    ],
)
async def test_invalid_provider_outputs_are_rejected_without_retry(response):
    calls = 0

    def handler(request):
        nonlocal calls
        calls += 1
        return response

    with pytest.raises(EmbeddingProviderError) as caught:
        await embed_once(
            ["one"],
            api_key=SECRET,
            dimension=TEST_DIMENSION,
            transport=httpx.MockTransport(handler),
        )
    assert caught.value.request_attempted is True
    assert calls == 1
    assert SECRET not in str(caught.value)


@pytest.mark.asyncio
async def test_redirect_is_an_error_and_is_not_followed():
    calls = 0

    def handler(request):
        nonlocal calls
        calls += 1
        return httpx.Response(
            307,
            headers={"location": "https://example.invalid/redirected"},
        )

    with pytest.raises(EmbeddingProviderError) as caught:
        await embed_once(
            ["one"],
            api_key=SECRET,
            dimension=TEST_DIMENSION,
            transport=httpx.MockTransport(handler),
        )
    assert caught.value.code == "redirect_forbidden"
    assert caught.value.status == 307
    assert calls == 1


@pytest.mark.asyncio
async def test_missing_credential_and_oversized_input_make_zero_http_calls():
    calls = 0

    def handler(request):
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=response_body(count=1))

    transport = httpx.MockTransport(handler)
    with pytest.raises(ValueError, match="credential"):
        await embed_once(["one"], api_key="", dimension=TEST_DIMENSION, transport=transport)
    with pytest.raises(ValueError, match="token limit"):
        await embed_once(["x" * 32769], api_key="synthetic", dimension=TEST_DIMENSION, transport=transport)
    assert calls == 0
