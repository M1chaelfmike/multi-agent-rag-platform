"""Offline coverage checks for provider-backed vectors; no PG, Milvus, or network."""
from hashlib import sha256
import struct
from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.services.dense_contract import CoverageError, Payload, Target
from app.services.dense_provider_verify import verify_provider
from app.services.embedding_real_contract import (
    Space,
    computation,
    manifest,
    payload_parts,
)
from app.services.processing_worker import Claim


def target_fixture():
    build_id, doc_id, kb_id, embedding_id = (uuid4() for _ in range(4))
    chunks = []
    for seq, text in enumerate(("Synthetic alpha.", "Synthetic beta.")):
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
    spec = computation(build, chunks, Space(1024))
    vectors = tuple(
        tuple((seq + index % 7) / 11 for index in range(spec["options"]["dimension"]))
        for seq in range(2)
    )
    parts = payload_parts(vectors)
    manifest_sha = sha256(manifest(spec, parts)).digest()
    payload = Payload(spec, manifest_sha, parts)
    run, stage, attempt = uuid4(), uuid4(), uuid4()
    claim = Claim(run, stage, attempt, 1, f"{run.hex}/{stage.hex}/{attempt.hex}/1")
    target = Target(
        "cdp_v5_test_" + uuid4().hex,
        kb_id,
        embedding_id,
        1,
        claim,
        payload,
    )
    rows = []
    for seq in range(2):
        raw = payload.vector(seq)
        rows.append(
            dict(
                target.metadata(seq),
                vector=list(struct.unpack("<1024f", raw)),
            )
        )
    return target, rows


def test_provider_coverage_matches_every_metadata_field_and_vector():
    target, rows = target_fixture()
    report = verify_provider(target, rows)
    assert report.ok
    assert report.expected == report.actual == 2
    assert report.expected_sha == report.actual_sha
    assert report.expected_vectors == report.actual_vectors


@pytest.mark.parametrize("field", ["chunk_sha", "scope", "vector"])
def test_provider_coverage_rejects_changed_readback(field):
    target, rows = target_fixture()
    if field == "vector":
        rows[1]["vector"][0] += 0.125
    else:
        rows[1][field] = "0" * 64 if field == "chunk_sha" else "0" * 64
    with pytest.raises(CoverageError) as caught:
        verify_provider(target, rows)
    assert not caught.value.report.ok
