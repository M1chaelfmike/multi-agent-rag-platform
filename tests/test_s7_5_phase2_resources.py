"""Focused unit tests for Dense Receipt, StoredObject mapping and lifecycle."""
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import struct
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest

from app.repositories import dense_resources
from app.repositories.dense_resources import (
    DenseAttemptContext, DenseIdentityMismatch, DenseRegistrationConflict,
    RegisteredDenseObject, next_seal_state, stored_object_values,
    validate_attempt_context, validate_registered_object,
)
from app.services.dense_contract import Target, Verified
from app.services.dense_receipt import (
    InvalidReceipt, build_receipt, payload_digest, validate_receipt,
    verification_digest,
)
from app.services.dense_resources import DenseResourceService
from app.services.dense_verify import unpack, verify
from app.services.embedding_contract import Space, computation, manifest
from app.services.embedding_mock import pack
from app.services.parse_bundle import digest
from app.services.processing_worker import Claim


VERIFIED_AT = datetime(2026, 12, 15, 4, 0, tzinfo=timezone.utc)


@pytest.fixture
def verified_target():
    build = SimpleNamespace(
        doc_id=uuid4(), build_id=uuid4(), artifact_sha=b"a" * 32, count=5,
    )
    chunks = [
        SimpleNamespace(
            chunk_id=uuid4(), build_id=build.build_id, seq=i,
            text=str(i), sha=sha256(str(i).encode()).digest(),
        )
        for i in range(5)
    ]
    spec = computation(build, chunks, Space(9, 1, 2))
    parts = tuple(
        struct.pack("<9f", -0.0, *([i + 1.0] * 8)) * count
        for i, count in enumerate((2, 2, 1))
    )
    header = manifest(spec, parts)
    payload = unpack(spec, pack(header, parts), sha256(header).digest())
    run, stage, attempt = uuid4(), uuid4(), uuid4()
    target = Target(
        "cdp_v5_test_" + run.hex, uuid4(), uuid4(), 1,
        Claim(run, stage, attempt, 1, run.hex), payload,
    )
    rows = [
        dict(target.metadata(i), vector=list(struct.unpack("<9f", target.payload.vector(i))))
        for i in range(target.payload.count)
    ]
    coverage = verify(target, rows)
    collection_id = 471155305246510998
    verified = Verified(
        target, coverage, collection_id,
        verification_digest(target, coverage, collection_id),
    )
    return target, verified


def _context(target, verified):
    identity = target.identity
    doc = UUID(identity["doc_id"])
    service = uuid4()
    snapshot = dict(
        kind="cdp-dense/1",
        database=target.database,
        embedding_id=str(target.embedding_id),
        manifest_sha=target.payload.manifest_sha.hex(),
        compute=target.payload.spec,
        authority=dict(kb_id=str(target.kb_id), doc_id=str(doc)),
    )
    return DenseAttemptContext(
        attempt_id=target.claim.attempt,
        namespace=target.claim.namespace,
        attempt_state="succeeded",
        publication_digest=verified.receipt,
        attempt_worker_id=service,
        stage_id=target.claim.stage,
        stage_step="embedding_index",
        stage_state="succeeded",
        winner_id=target.claim.attempt,
        run_id=target.claim.run,
        run_doc_id=doc,
        run_generation=target.generation,
        run_state="succeeded",
        run_target=4,
        run_service_id=service,
        snapshot=snapshot,
        embedding_id=target.embedding_id,
        embedding_doc_id=doc,
        build_id=UUID(identity["build_id"]),
        embedding_dim=target.payload.dimension,
        embedding_manifest_sha=target.payload.manifest_sha,
        model_rev=target.payload.spec["model"]["revision"],
        chunk_count=target.payload.count,
        build_doc_id=doc,
    )


def _registered(receipt, *, state="staged", rev=0):
    return RegisteredDenseObject(
        object_id=uuid4(), generation=1, state=state, rev=rev,
        **stored_object_values(receipt),
    )


def test_receipt_binds_server_verification_and_is_deterministic(verified_target):
    target, verified = verified_target
    assert verified.receipt == digest([
        "verified-dense/1", target.database, target.collection, verified.collection_id,
        target.identity, verified.coverage.actual, verified.coverage.actual_sha,
        verified.coverage.actual_vectors,
    ])
    receipt = build_receipt(verified, verified_at=VERIFIED_AT)
    replay = build_receipt(
        verified, verified_at=VERIFIED_AT + timedelta(minutes=5),
    )

    assert receipt.schema == "cdp-dense-receipt/1"
    assert receipt.status == "verified"
    assert receipt.attempt_uuid == target.claim.attempt
    assert receipt.generation == target.generation
    assert receipt.build_id == target.identity["build_id"]
    assert receipt.embedding_id == str(target.embedding_id)
    assert receipt.manifest_sha == target.payload.manifest_sha.hex()
    assert receipt.payload_sha256 == sha256(b"".join(target.payload.parts)).hexdigest()
    assert receipt.payload_size == sum(map(len, target.payload.parts))
    assert receipt.coverage.actual == target.payload.count
    assert receipt.coverage.differences == ()
    assert receipt.digest == replay.digest
    assert receipt.verified_at != replay.verified_at
    validate_receipt(receipt, verified)


@pytest.mark.parametrize("field,value", [
    ("payload_sha256", "0" * 64),
    ("attempt_id", str(uuid4())),
    ("collection", "d1_" + ("0" * 64)),
    ("collection_id", 1),
])
def test_registration_rejects_tampered_receipt(verified_target, field, value):
    _, verified = verified_target
    receipt = build_receipt(verified, verified_at=VERIFIED_AT)
    with pytest.raises(InvalidReceipt):
        validate_receipt(replace(receipt, **{field: value}), verified)


@pytest.mark.parametrize("change", ["receipt", "coverage", "collection", "payload"])
def test_receipt_rejects_forged_or_inconsistent_evidence(verified_target, change):
    target, verified = verified_target
    if change == "receipt":
        bad = replace(verified, receipt=bytes(32))
    elif change == "coverage":
        bad = replace(verified, coverage=replace(
            verified.coverage, actual=verified.coverage.actual - 1,
        ))
    elif change == "collection":
        bad = replace(verified, collection_id=0)
    else:
        bad_payload = replace(target.payload, manifest_sha=bytes(32))
        bad_target = Target(
            target.database, target.kb_id, target.embedding_id, target.generation,
            target.claim, bad_payload,
        )
        bad = replace(verified, target=bad_target)
    with pytest.raises(InvalidReceipt):
        build_receipt(bad, verified_at=VERIFIED_AT)


@pytest.mark.parametrize("field,value", [
    ("run_generation", 2),
    ("embedding_id", uuid4()),
    ("chunk_count", 99),
    ("publication_digest", bytes(32)),
])
def test_attempt_lineage_rejects_wrong_identity(verified_target, field, value):
    target, verified = verified_target
    context = _context(target, verified)
    validate_attempt_context(context, target, verified)
    with pytest.raises(DenseIdentityMismatch):
        validate_attempt_context(replace(context, **{field: value}), target, verified)


def test_attempt_lineage_rejects_wrong_source_snapshot(verified_target):
    target, verified = verified_target
    context = _context(target, verified)
    snapshot = deepcopy(context.snapshot)
    snapshot["database"] = "cdp_v5_test_" + ("0" * 32)
    with pytest.raises(DenseIdentityMismatch):
        validate_attempt_context(
            replace(context, snapshot=snapshot), target, verified,
        )


def test_stored_object_mapping_and_sealing_transitions(verified_target):
    target, verified = verified_target
    receipt = build_receipt(verified, verified_at=VERIFIED_AT)
    values = stored_object_values(receipt)

    assert values == dict(
        backend="milvus",
        object_key=(
            f"cdp-dense/1/{target.database}/g{target.generation}/"
            + target.collection
        ),
        object_version=str(verified.collection_id),
        checksum=receipt.digest,
        size=receipt.payload_size,
        attempt_id=target.claim.attempt,
    )
    staged = _registered(receipt)
    validate_registered_object(staged, receipt)
    assert not staged.sealed
    assert next_seal_state(staged, receipt) == "live"

    live = replace(staged, state="live", rev=1)
    validate_registered_object(live, receipt)
    assert live.sealed
    assert next_seal_state(live, receipt) == "live"

    with pytest.raises(DenseRegistrationConflict):
        validate_registered_object(replace(staged, checksum=bytes(32)), receipt)
    with pytest.raises(DenseRegistrationConflict):
        next_seal_state(replace(staged, state="marked"), receipt)


class _Transaction:
    def __init__(self, factory):
        self.factory = factory

    async def __aenter__(self):
        self.factory.opened += 1
        return object()

    async def __aexit__(self, kind, value, traceback):
        if kind is None:
            self.factory.committed += 1
        else:
            self.factory.rolled_back += 1
        return False


class _Factory:
    def __init__(self):
        self.opened = self.committed = self.rolled_back = 0

    def begin(self):
        return _Transaction(self)


@pytest.mark.asyncio
async def test_registration_is_idempotent_and_transactional(
        verified_target, monkeypatch):
    target, verified = verified_target
    receipt = build_receipt(verified, verified_at=VERIFIED_AT)
    staged = _registered(receipt)
    calls = []

    async def register(db, supplied_verified, supplied_receipt):
        calls.append((supplied_verified, supplied_receipt.digest))
        return staged

    monkeypatch.setattr(dense_resources, "register", register)
    factory = _Factory()
    times = iter((VERIFIED_AT, VERIFIED_AT + timedelta(seconds=1)))
    service = DenseResourceService(factory, clock=lambda: next(times))

    first = await service.register(verified)
    replay = await service.register(verified)

    assert first.stored_object == replay.stored_object == staged
    assert first.receipt.digest == replay.receipt.digest
    assert first.receipt.verified_at != replay.receipt.verified_at
    assert len(calls) == 2
    assert factory.opened == factory.committed == 2
    assert factory.rolled_back == 0


@pytest.mark.asyncio
async def test_sealing_is_one_transaction_and_failure_rolls_back(
        verified_target, monkeypatch):
    _, verified = verified_target
    receipt = build_receipt(verified, verified_at=VERIFIED_AT)
    live = _registered(receipt, state="live", rev=1)

    async def seal(db, supplied_verified, supplied_receipt):
        assert supplied_verified is verified
        assert supplied_receipt.digest == receipt.digest
        return live

    monkeypatch.setattr(dense_resources, "seal", seal)
    factory = _Factory()
    service = DenseResourceService(factory, clock=lambda: VERIFIED_AT)
    result = await service.seal(verified)
    assert result.stored_object == live and result.sealed
    assert factory.opened == factory.committed == 1
    assert factory.rolled_back == 0

    async def fail(db, supplied_verified, supplied_receipt):
        raise DenseRegistrationConflict("simulated write failure")

    monkeypatch.setattr(dense_resources, "seal", fail)
    with pytest.raises(DenseRegistrationConflict):
        await service.seal(verified)
    assert factory.opened == 2
    assert factory.committed == 1
    assert factory.rolled_back == 1


@pytest.mark.asyncio
async def test_lookup_returns_the_registered_milvus_locator(
        verified_target, monkeypatch):
    _, verified = verified_target
    receipt = build_receipt(verified, verified_at=VERIFIED_AT)
    live = _registered(receipt, state="live", rev=1)

    async def lookup(db, attempt_id):
        assert attempt_id == receipt.attempt_uuid
        return live

    monkeypatch.setattr(dense_resources, "lookup", lookup)
    factory = _Factory()
    service = DenseResourceService(factory, clock=lambda: VERIFIED_AT)
    result = await service.lookup(receipt.attempt_uuid)
    assert result == live
    assert result.backend == "milvus"
    assert result.object_key.endswith("/" + receipt.collection)
    assert result.object_version == str(receipt.collection_id)
    assert factory.opened == factory.committed == 1
