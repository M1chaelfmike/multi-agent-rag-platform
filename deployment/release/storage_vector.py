"""Authenticated Milvus 3.0.3 administration for isolated CDP namespaces."""
from __future__ import annotations

from contextlib import contextmanager
from hashlib import sha256
from types import SimpleNamespace
from uuid import uuid4

import grpc
from pymilvus import MilvusClient
from pymilvus.exceptions import MilvusException

from app.services.dense_milvus import MilvusDense

# All grants are database-qualified. No instance-wide privileges or aliases.
PRIVILEGES = (
    "CreateCollection", "DropCollection", "ShowCollections", "DescribeCollection",
    "ShowPartitions", "Upsert", "Delete", "Flush", "GetFlushState", "CreateIndex",
    "IndexDetail", "Load", "GetLoadState", "GetLoadingProgress", "Query", "Search",
)
DEFAULT_PUBLIC = {"DescribeCollection", "IndexDetail", "ListAliases"}


class Blocked(Exception):
    pass


def require(ok, reason):
    if not ok:
        raise Blocked(reason)


@contextmanager
def connect(config, database="default"):
    client = MilvusClient(uri=config["endpoint"], token=config["token"],
                          db_name=database, dedicated=True, timeout=10)
    try:
        yield client
    finally:
        client.close()


def denied(action, expected=grpc.StatusCode.PERMISSION_DENIED):
    try:
        action()
    except (MilvusException, grpc.RpcError) as exc:
        seen = set()
        while exc and id(exc) not in seen:
            seen.add(id(exc))
            if isinstance(exc, grpc.RpcError) and exc.code() == expected:
                return
            exc = exc.__cause__ or exc.__context__
        raise Blocked("UNCONFIRMED_MILVUS_DENIAL") from None
    raise Blocked("UNEXPECTED_MILVUS_ACCESS")


def public_grants(admin):
    return {(r["privilege"], r["db_name"], r["object_name"])
            for r in admin.describe_role("public", db_name="*")["privileges"]}


def check_instance(admin, config, harden=False):
    require(admin.get_server_version() == "3.0.3", "CHECK_SERVER_VERSION")

    def anonymous():
        with connect(dict(config, token="")) as client:
            client.list_collections(timeout=6)

    denied(anonymous, grpc.StatusCode.UNAUTHENTICATED)
    if harden:
        grants = public_grants(admin)
        require(set(admin.list_databases()) == {"default"} and not admin.list_collections()
                and not admin.list_aliases()["aliases"] and set(admin.list_users()) == {"root"}
                and set(admin.list_roles()) == {"admin", "public"}
                and grants <= {(p, "*", "*") for p in DEFAULT_PUBLIC}, "NOT_PRISTINE_MILVUS")
        for privilege, db, name in sorted(grants):
            admin.revoke_privilege_v2("public", privilege, name, db_name=db, timeout=10)
    require(not public_grants(admin), "CHECK_MILVUS_PUBLIC_METADATA_GRANTS")


def account(vector):
    user, password = vector["token"].split(":", 1)
    return user, password, user + "_access"


def vacant(admin, vector):
    user, _, role = account(vector)
    require(vector["database"] not in admin.list_databases() and user not in admin.list_users()
            and role not in admin.list_roles(), "EXISTING_MILVUS_RESOURCE")


def provision(admin, vector):
    database = vector["database"]
    user, password, role = account(vector)
    vacant(admin, vector)
    admin.create_database(database)
    admin.create_role(role)
    for privilege in PRIVILEGES:
        admin.grant_privilege_v2(role, privilege, "*", db_name=database, timeout=10)
    admin.create_user(user, password)
    admin.grant_role(user, role)


def audit(admin, vector):
    database = vector["database"]
    user, _, role = account(vector)
    require(database in admin.list_databases() and tuple(admin.describe_user(user)["roles"]) == (role,),
            "MILVUS_ROLE_MISMATCH")
    entries = admin.describe_role(role, db_name="*")["privileges"]
    actual = {(p["privilege"], p["db_name"], p["object_name"]) for p in entries}
    require(actual == {(p, database, "*") for p in PRIVILEGES}, "MILVUS_GRANT_MISMATCH")


def _probe(dense, target):
    # One synthetic vector exercises the formal CDP schema and physical index.
    dense.ensure(target)
    dense.upsert(target, 0, 1)
    dense.flush(target)
    dense.index(target)
    dense.inspect(target)
    require(len(list(dense.rows(target))) == 1, "MILVUS_ROW_COUNT")


def verify(admin_config, vector, peer=None):
    import struct

    db = vector["database"]
    scope = sha256(uuid4().bytes).hexdigest()
    name = "d1_" + scope
    from app.services.dense_milvus import STRINGS
    row = dict(pk=1, seq=0, generation=1, **{k: scope for k in STRINGS})
    payload = SimpleNamespace(dimension=2, count=1, spec={"options": {"metric": "cosine"}},
                              vector=lambda _: struct.pack("<2f", 0.5, 1.0))
    target = SimpleNamespace(collection=name, scope=scope, payload=payload, database=db,
                             metadata=lambda _: row)
    with connect(admin_config, db) as admin, connect(vector, db) as client:
        before = set(admin.list_collections())
        require(name not in before and set(client.list_collections()) == before, "MILVUS_VISIBILITY")
        try:
            _probe(MilvusDense(vector["endpoint"], db, client=client), target)
            if peer:
                with connect(peer, db) as other:
                    denied(lambda: other.describe_collection(name, timeout=8))
                    denied(lambda: other.query(name, filter="pk == 1", timeout=8))
                    denied(lambda: other.upsert(name, [dict(row, vector=[0.5, 1.0])], timeout=8))
            client.delete(name, filter="pk == 1", timeout=10)
            client.flush(name, timeout=30)
            require(not client.query(name, filter="pk == 1", consistency_level="Strong"),
                    "MILVUS_DELETE_FAILED")
            client.drop_collection(name, timeout=30)
        finally:
            if name in admin.list_collections():
                admin.drop_collection(name, timeout=30)
        require(name not in admin.list_collections(), "MILVUS_PROBE_REMAINS")


def destroy_empty_dev(admin, vector):
    require(vector["database"] == "cdp_dev", "DEV_ONLY")
    user, _, role = account(vector)
    admin.revoke_role(user, role)
    admin.drop_user(user)
    for privilege in PRIVILEGES:
        admin.revoke_privilege_v2(role, privilege, "*", db_name="cdp_dev", timeout=10)
    admin.drop_role(role)
    admin.drop_database("cdp_dev")
