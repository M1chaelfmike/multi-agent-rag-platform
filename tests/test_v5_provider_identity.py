"""Provider-backed Vector Space identity and Dense evidence consistency."""
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
import struct
from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.repositories.dense_resources import stored_object_values
from app.services import dense_provider_verify
from app.services import dense_verify
from app.services import embedding_contract as mock_contract
from app.services import embedding_real_contract as provider_contract
from app.services.dense_contract import Payload, Target, Verified
from app.services.dense_receipt import build_receipt, verification_digest
from app.services.index_version_contract import (
    IncompatibleVectorSpace,
    MOCK_CONTRACT_VERSION,
    PROVIDER_CONTRACT_VERSION,
    VectorSpaceIdentity,
)
from app.services.processing_worker import Claim


def _build_and_chunks(count=2):
    build_id, doc_id = uuid4(), uuid4()
    texts = (
        "# Provider identity\n\nAlpha synthetic paragraph.\n\n",
        "Beta synthetic paragraph.\n",
    )[:count]
    chunks = []
    for seq, text in enumerate(texts):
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
        artifact_sha=sha256(b"provider-build").digest(),
    )
    return build, chunks


def _provider_spec():
    build, chunks = _build_and_chunks()
    return provider_contract.computation(
        build, chunks, provider_contract.Space(1024),
    )


def test_provider_identity_is_versioned_complete_and_roundtrips():
    spec = _provider_spec()
    vector = VectorSpaceIdentity.from_compute(spec)

    assert vector.contract_version == PROVIDER_CONTRACT_VERSION
    assert vector.identity == mock_contract.fingerprint([
        spec["model"], spec["options"],
    ])
    assert vector.model["provider"] == "siliconflow"
    assert vector.model["model"] == "Qwen/Qwen3-Embedding-8B"
    assert vector.model["revision"] == "provider_managed_unpinned"
    assert vector.model["revision_status"] == "provider_managed_unpinned"
    assert vector.model["revision_verified"] is False
    assert vector.model["reusable"] is False
    assert vector.options["dimension"] == vector.dimension == 1024
    assert vector.options["metric"] == vector.metric == "cosine"
    assert vector.options["normalization"] == "none"
    assert vector.options["truncation"] == "none"
    assert vector.binding_rev == 0
    assert vector.target_space == "siliconflow-provider-managed/1"

    restored = VectorSpaceIdentity.from_persisted(vector.model, vector.options)
    assert restored == vector
    assert restored.compatible_with(vector)


def test_mock_identity_contract_remains_backward_compatible():
    build, chunks = _build_and_chunks()
    spec = mock_contract.computation(build, chunks, mock_contract.Space(8, 0))
    vector = VectorSpaceIdentity.from_compute(spec)

    assert vector.contract_version == MOCK_CONTRACT_VERSION
    assert vector.identity == mock_contract.fingerprint([
        spec["model"], spec["options"],
    ])
    restored = VectorSpaceIdentity.from_persisted(vector.model, vector.options)
    assert restored == vector
    assert restored.compatible_with(vector)


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("model", "revision"), "pinned-by-model-name"),
        (("model", "revision_status"), "pinned"),
        (("model", "revision_verified"), True),
        (("model", "reusable"), True),
        (("options", "normalization"), "l2"),
        (("options", "truncation"), "provider-default"),
    ],
)
def test_provider_identity_rejects_weakened_or_falsified_contract(path, value):
    with pytest.raises(IncompatibleVectorSpace):
        spec = _provider_spec()
        if path[0] == "model":
            spec = deepcopy(spec)
            spec["model"][path[1]] = value
        else:
            spec = deepcopy(spec)
            spec["options"][path[1]] = value
        VectorSpaceIdentity.from_compute(spec)


def test_provider_dense_receipt_stored_object_and_index_identity_agree():
    spec = _provider_spec()
    vector = VectorSpaceIdentity.from_compute(spec)
    vectors = tuple(
        tuple((seq + index % 5) / 13 for index in range(vector.dimension))
        for seq in range(2)
    )
    parts = provider_contract.payload_parts(vectors)
    manifest_sha = sha256(provider_contract.manifest(spec, parts)).digest()
    payload = Payload(spec, manifest_sha, parts)
    run, stage, attempt = (uuid4() for _ in range(3))
    claim = Claim(
        run, stage, attempt, 1,
        f"{run.hex}/{stage.hex}/{attempt.hex}/1",
    )
    target = Target(
        "cdp_v5_test_" + uuid4().hex,
        uuid4(),
        uuid4(),
        1,
        claim,
        payload,
    )
    rows = [
        dict(
            target.metadata(seq),
            vector=list(struct.unpack("<1024f", payload.vector(seq))),
        )
        for seq in range(2)
    ]

    coverage = dense_provider_verify.verify_provider(target, rows)
    assert coverage.ok
    assert dense_verify.verify(target, rows).ok
    receipt_bytes = verification_digest(target, coverage, collection_id=98765)
    verified = Verified(target, coverage, 98765, receipt_bytes)
    receipt = build_receipt(
        verified,
        verified_at=datetime(2026, 12, 16, tzinfo=timezone.utc),
    )

    assert target.identity["space_fp"] == vector.identity
    assert receipt.space_fp == vector.identity
    assert receipt.compute_fp == target.identity["compute_fp"]
    assert receipt.manifest_sha == manifest_sha.hex()
    assert receipt.payload_sha256 == sha256(b"".join(parts)).hexdigest()
    stored = stored_object_values(receipt)
    assert stored["backend"] == "milvus"
    assert stored["object_key"] == receipt.object_key
    assert stored["object_version"] == "98765"
    assert stored["attempt_id"] == attempt
    assert stored["checksum"] == receipt.digest
