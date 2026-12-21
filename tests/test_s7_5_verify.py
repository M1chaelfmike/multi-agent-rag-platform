from dataclasses import replace
from hashlib import sha256
import struct
from uuid import uuid4

import pytest

from app.services.dense_contract import CoverageError, InvalidDense, Target
from app.services.dense_verify import unpack, verify
from app.services.embedding_contract import computation, manifest
from app.services.embedding_mock import pack
from app.services.processing_worker import Claim
from tests.test_s7_4_embeddings import inputs


@pytest.fixture
def target():
    build, chunks, space = inputs()
    spec = computation(build, chunks, space)
    parts = tuple(struct.pack("<9f", -0., *([i + 1.] * 8)) * n for i, n in enumerate((2, 2, 1)))
    header = manifest(spec, parts)
    payload = unpack(spec, pack(header, parts), sha256(header).digest())
    run = uuid4()
    return Target("cdp_v5_test_" + run.hex, uuid4(), uuid4(), 1,
                  Claim(run, uuid4(), uuid4(), 1, run.hex), payload)


def rows(t):
    return [dict(t.metadata(i), vector=list(struct.unpack("<9f", t.payload.vector(i))))
            for i in range(t.payload.count)]


def test_stream(target):
    data = rows(target)
    assert verify(target, reversed(data)) == verify(target, iter(data))
    def interrupted():
        yield from data
        raise ConnectionError
    with pytest.raises(ConnectionError):
        verify(target, interrupted())
    for changed, cause in [(data[:-1], "missing"), (data[:-1]+data[:1], "duplicate"),
                           (data+[dict(data[0], pk=6)], "extra")]:
        with pytest.raises(CoverageError) as exc:
            verify(target, changed)
        assert exc.value.report.differences[cause] == 1
    for key, val in target.metadata(0).items():
        changed = dict(data[0], **{key: val + 1 if type(val) is int else "other"})
        with pytest.raises(CoverageError):
            verify(target, [changed, *data[1:]])
    with pytest.raises(CoverageError):
        verify(replace(target, generation=2), data)


@pytest.mark.parametrize("value,cause", [(0., "vector"), (2**-149, "vector"),
                                         (float("nan"), "nonfinite"), (float("inf"), "nonfinite"),
                                         (-float("inf"), "nonfinite"), (None, "dimension")])
def test_bits(target, value, cause):
    data = rows(target)
    data[-1]["vector"][:1] = [] if value is None else [value]
    with pytest.raises(CoverageError) as exc:
        verify(target, iter(data))
    assert exc.value.report.differences == {cause: 1}


def test_bundle(target):
    p = target.payload
    h = manifest(p.spec, p.parts)
    for raw in (pack(h, p.parts)+b"x", pack(h, p.parts[::-1]), pack(h, p.parts[:-1]),
                pack(h, (bytes(len(p.parts[0])), *p.parts[1:])), pack(h+b" ", p.parts)):
        with pytest.raises(InvalidDense):
            unpack(p.spec, raw, p.manifest_sha)
    for prefix in (b"", struct.pack("<f", float("inf")), struct.pack("<f", float("nan"))):
        parts = (prefix+p.parts[0][4:], *p.parts[1:])
        header = manifest(p.spec, parts)
        with pytest.raises(InvalidDense):
            unpack(p.spec, pack(header, parts), sha256(header).digest())
    items = p.spec["source"]["ordered_chunk_identity"]
    items[1]["chunk_id"] = items[0]["chunk_id"]
    header = manifest(p.spec, p.parts)
    with pytest.raises(InvalidDense):
        unpack(p.spec, pack(header, p.parts), sha256(header).digest())
