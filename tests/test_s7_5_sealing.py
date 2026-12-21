"""Session B probes for S7.5-CV. Only the Dense v1 row contract is frozen."""

import re
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path
from struct import unpack
from typing import TYPE_CHECKING
from uuid import uuid4

import grpc
import pytest
from pymilvus import MilvusClient
from pymilvus.exceptions import MilvusException

if TYPE_CHECKING:
    from app.services.dense_contract import Target

TIMEOUT = 45
RBAC = "BLOCKED: independent, effective collection grants and enforced Milvus auth required"
SEAL = "BLOCKED: S7.5-C Authority and fencing contract not frozen"
TRUST = "BLOCKED: no frozen signed bytes, algorithm, trusted public key or digest binding"


@pytest.fixture(scope="module")
def database():
    # The future provisioner must create this fresh DB exclusively or abort.
    return "cdp_v5_test_" + uuid4().hex


@dataclass(frozen=True)
class _Run:
    target: "Target"
    uri: str = field(repr=False)
    writer_token: str = field(repr=False)
    reader_token: str = field(repr=False)


@pytest.fixture(scope="module")
def isolated_target(database):
    # Bind only after checking direct, inherited, public, wildcard and admin
    # privileges, including grant/re-grant paths. Names alone prove nothing.
    # Provision a loaded, empty v1 collection from persisted bytes. Cleanup must
    # use a separate principal and only resources created by this run.
    pytest.skip(RBAC)


@pytest.fixture(scope="module")
def connect_client(isolated_target):
    run: _Run = isolated_target
    with ExitStack() as stack:
        def connect(database, *, reader=False):
            assert database == run.target.database
            token = run.reader_token if reader else run.writer_token
            if not token or not token.strip():
                pytest.skip(RBAC)
            return _dedicated(stack, run.uri, database, token)

        yield connect


def _write(client, collection, operation, row):
    if operation == "delete":
        return client.delete(collection, ids=[row["pk"]], timeout=TIMEOUT)
    if operation == "insert":
        return client.insert(collection, data=[row], timeout=TIMEOUT)
    if operation == "upsert":
        return client.upsert(collection, data=[row], timeout=TIMEOUT)
    raise ValueError(operation)


def _rpc_status(exc):
    # PyMilvus 2.6.18 may re-raise a wrapper "from" itself.
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, grpc.RpcError):
            return exc.code(), exc.details() or ""
        cause = exc.__cause__
        exc = exc.__context__ if cause is exc else cause
    return None, ""


def _rpc_operation(exc, operation, detail):
    # Some proxies omit the privilege from their error detail. Look only
    # for the underlying gRPC method, never log exception text or arguments.
    tb = exc.__traceback__
    while tb:
        frame = tb.tb_frame
        if frame.f_globals.get("__name__", "").startswith("grpc."):
            method = getattr(frame.f_locals.get("self"), "_method", None)
            if isinstance(method, bytes):
                method = method.decode("ascii", errors="replace")
            if isinstance(method, str) and ".MilvusService/" in method:
                return method.rsplit("/", 1)[1].lower() == operation
        tb = tb.tb_next
    return bool(re.search(rf"\b(?:Privilege)?{re.escape(operation)}\b", detail, re.I))


@contextmanager
def _denied(identity, operation, *, anonymous=False):
    try:
        yield
    except (grpc.RpcError, MilvusException) as exc:
        status, detail = _rpc_status(exc)
        if status == grpc.StatusCode.PERMISSION_DENIED:
            # Avoid crediting a denied SDK schema lookup as a denied write.
            if not anonymous and not _rpc_operation(exc, operation, detail):
                pytest.fail(f"{identity}: RPC denial not attributable to {operation}")
        elif not (anonymous and status == grpc.StatusCode.UNAUTHENTICATED):
            raise
        print(f"{identity} {operation} {status.name}")
        return
    pytest.fail(f"Milvus allowed {identity} {operation}")


def _require_denied(client, collection, operation, row, *, identity="writer"):
    with _denied(identity, operation):
        _write(client, collection, operation, row)


def _dedicated(stack, uri, database, token):
    client = MilvusClient(uri=uri, db_name=database, token=token,
                          dedicated=True, timeout=TIMEOUT)
    stack.callback(client.close)
    return client


B_DATABASE = "cdp_v5_test_718f8e10db334dbf93699432b4fe61b2"
B_COLLECTION = "rbac_b_6c31_02"
B_COLLECTION_ID = 471155305243155920


def _verify_id(observer):
    info = observer.describe_collection(B_COLLECTION, timeout=TIMEOUT)
    assert int(info["collection_id"]) == B_COLLECTION_ID


@pytest.fixture
def rbac_access():
    # Only the isolated Compose service b has this read-only access module
    # and its B-specific mounts. Never use defaults or create a replacement.
    if not Path("/access/access.py").is_file():
        pytest.skip("BLOCKED: requires the S7.5-CV isolated b runner")
    import access as a

    assert Path(a.__file__).resolve() == Path("/access/access.py")
    assert version("pymilvus") == "2.6.18"
    assert a.URI == "http://vector:19530"
    assert a.SCOPES["b"] == (B_DATABASE, B_COLLECTION)
    with ExitStack() as stack:
        def connect(key):
            client = a.connect(key, B_DATABASE)
            stack.callback(client.close)
            return client

        observer = connect("observer")
        _verify_id(observer)
        print("pymilvus 2.6.18", a.account("observer"), B_DATABASE, B_COLLECTION, B_COLLECTION_ID)
        try:
            yield a, observer, connect, stack
        finally:
            # Even on failure only the pinned B target may be consumed.
            _verify_id(observer)
            a.request_cleanup("b")
            assert not observer.has_collection(B_COLLECTION, timeout=TIMEOUT)
            print("b_cleanup socket OK, observer has_collection=False")


def _read_probe(client, name, operation):
    if operation == "query":
        return client.query(name, filter="pk >= 0", output_fields=["pk", "vector"],
                            consistency_level="Strong", timeout=TIMEOUT)
    if operation == "search":
        return client.search(name, data=[[0.0, 1.0]], anns_field="vector", limit=2,
                             consistency_level="Strong", timeout=TIMEOUT)
    raise ValueError(operation)


def _check_reader(reader, name):
    rows = _read_probe(reader, name, "query")
    assert len(rows) == 1 and rows[0]["pk"] == 1
    assert list(rows[0]["vector"]) == [0.0, 1.0]
    hits = _read_probe(reader, name, "search")
    # PyMilvus 2.6.18 keys Hit by the primary field name on this collection.
    assert len(hits) == 1 and [hit["pk"] for hit in hits[0]] == [1]


def _anonymous(stack, uri, database, name, probes):
    try:
        client = _dedicated(stack, uri, database, "")
    except (grpc.RpcError, MilvusException) as exc:
        status, _ = _rpc_status(exc)
        if status != grpc.StatusCode.UNAUTHENTICATED:
            raise
        print("anonymous Connect UNAUTHENTICATED (no DML or reads issued)")
        return
    for op in ("query", "search"):
        with _denied("anonymous", op, anonymous=True):
            _read_probe(client, name, op)
    for op, row in probes.items():
        with _denied("anonymous", op, anonymous=True):
            _write(client, name, op, row)


def _check_grants(observer, users, *, revoked):
    # Check both wildcard and target grants, including the public role.
    public = {"IndexDetail", "DescribeCollection", "ListAliases"}
    read = {"Query", "Search"}
    dml = {"Insert", "Upsert", "Delete"}
    expected = {"writer": read if revoked else read | dml, "reader": read,
                "sealer": {"Query"}, "cleanup": set()}
    assert len(set(users.values())) == 4
    for key, user in users.items():
        assert user == "s75_b_" + key
        role = user + "_role"
        info = observer.describe_user(user, timeout=TIMEOUT)
        assert info["user_name"] == user
        assert set(info["roles"]) - {"public"} == {role}
        actual, inherited = set(), set()
        for current in ("public", role):
            for db in ("*", B_DATABASE):
                result = observer.describe_role(current, db_name=db, timeout=TIMEOUT)
                for item in result["privileges"]:
                    if current == "public":
                        inherited.add(item["privilege"])
                    else:
                        actual.add((item.get("db_name"), item["object_name"], item["privilege"]))
        assert inherited == public
        assert actual == {(B_DATABASE, B_COLLECTION, p) for p in expected[key]}
        print("after" if revoked else "before", user, role,
              sorted(p for _, _, p in actual), "public", sorted(inherited))


def test_rbac_revocation(rbac_access):
    """One native RBAC round trip. No application guard or receipt issuance."""
    a, observer, connect, stack = rbac_access
    name = B_COLLECTION
    users = {key: a.account("b_" + key) for key in ("writer", "reader", "sealer", "cleanup")}
    _check_grants(observer, users, revoked=False)

    # Constant two-dimensional DML probe values. No model or Dense build.
    initial = {"pk": 1, "vector": [1.0, 0.0]}
    updated = {"pk": 1, "vector": [0.0, 1.0]}
    spare = {"pk": 2, "vector": [1.0, 0.0]}
    probes = {"insert": spare, "upsert": initial, "delete": updated}
    _anonymous(stack, a.URI, B_DATABASE, name, probes)
    writer = connect("b_writer")
    reader = connect("b_reader")
    sealer = connect("b_sealer")
    cleanup = connect("b_cleanup")
    for op, row in (("insert", initial), ("insert", spare),
                    ("upsert", updated), ("delete", spare)):
        ack = _write(writer, name, op, row)
        assert ack[f"{op}_count"] == 1
        print("b_writer", op, row["pk"], "ack=1")
    _check_reader(reader, name)
    print("b_reader Query Search OK, pk=1 vector=[0,1]")
    assert [r["pk"] for r in _read_probe(sealer, name, "query")] == [1]
    print("b_sealer Query OK")
    for label, client in (("b_reader", reader), ("b_sealer", sealer), ("b_cleanup", cleanup)):
        for op, row in probes.items():
            _require_denied(client, name, op, row, identity=label)

    _verify_id(observer)
    a.request_revoke("b")
    print("b_sealer revoke socket OK")
    _check_grants(observer, users, revoked=True)
    for label in ("original", "fresh"):
        client = writer if label == "original" else connect("b_writer")
        for op, row in probes.items():
            _require_denied(client, name, op, row, identity=f"b_writer-{label}")
    _check_reader(reader, name)
    _verify_id(observer)
    print("after revoke b_reader Query Search OK, pk=1 vector=[0,1], same physical ID")


def _coverage(reader, target, collection_id):
    from app.services.dense_verify import verify

    def check_id():
        info = reader.describe_collection(target.collection, timeout=TIMEOUT)
        assert int(info["collection_id"]) == collection_id > 0

    def rows():
        fields = [*target.metadata(0), "vector"]
        iterator = reader.query_iterator(
            target.collection, filter="", batch_size=128, output_fields=fields,
            consistency_level="Strong", timeout=TIMEOUT,
        )
        try:
            while page := iterator.next():
                yield from page
        finally:
            iterator.close()

    check_id()
    report = verify(target, rows())
    total = reader.query(target.collection, filter="", output_fields=["count(*)"],
                         consistency_level="Strong", timeout=TIMEOUT)
    assert report.ok and int(total[0]["count(*)"]) == report.actual
    check_id()
    return report


@pytest.fixture(scope="module")
def original_writer(database, connect_client, isolated_target):
    target = isolated_target.target
    assert target.database == database and target.payload.count > 0
    writer = connect_client(database)
    # Use existing Float32 bytes. Exercise the same valid DML before revocation.
    row = dict(target.metadata(0), vector=list(unpack(
        f"<{target.payload.dimension}f", target.payload.vector(0))))
    for op in ("insert", "upsert", "delete", "insert"):
        ack = _write(writer, target.collection, op, row)
        assert ack[f"{op}_count"] == 1
        if op != "delete":
            assert list(ack["ids"]) == [row["pk"]]
    return writer, target, row


def test_before_seal(original_writer, connect_client, database):
    _, target, row = original_writer
    reader = connect_client(database, reader=True)
    result = reader.query(target.collection, filter="pk == 1", output_fields=["pk", "scope"],
                          consistency_level="Strong", timeout=TIMEOUT)
    assert list(result) == [{"pk": row["pk"], "scope": target.scope}]


@pytest.fixture(scope="module")
def sealed(original_writer):
    # Finish loading the persisted rows, pin collection_id, check full coverage,
    # call the actual Authority, then recheck effective privileges. No v1
    # Verified.receipt substitution. Keep the original writer open throughout.
    pytest.skip(SEAL)


@pytest.fixture(scope="module")
def writers(sealed, original_writer, connect_client, database):
    fresh = connect_client(database)
    assert fresh is not original_writer[0]
    return {"original": original_writer[0], "fresh": fresh}


@pytest.mark.parametrize("operation", ["insert", "upsert", "delete"])
@pytest.mark.parametrize("connection", ["original", "fresh"])
def test_sealed_dml(writers, original_writer, connection, operation):
    _, target, row = original_writer
    _require_denied(writers[connection], target.collection, operation, row)


@pytest.mark.parametrize("case", ["old-worker-shared-writer", "expired-attempt-pg-fence"])
def test_stale_worker(sealed, case):
    # Replay stale rows through the raw writer. Check stale PG ownership
    # separately. The Milvus server never receives the PG lease as a credential.
    pytest.skip(SEAL)


def test_reader_and_full_coverage(sealed, original_writer, connect_client, database):
    _, target, _ = original_writer
    collection_id, before = sealed
    after = _coverage(connect_client(database, reader=True), target, collection_id)
    assert after == before


@pytest.mark.parametrize("case", [
    "independent-public-key-and-post-seal-integrity",
    "manifest-sha", "collection-identity", "generation", "attempt",
    "expired-attempt", "forged-authority", "unknown-signing-key",
    "actual-data-digest-mismatch",
])
def test_trusted_receipt(case):
    # Signature validity and matching the independently observed scope/data
    # are separate checks. No wire format or key is inferred from Dense v1.
    pytest.skip(TRUST)
