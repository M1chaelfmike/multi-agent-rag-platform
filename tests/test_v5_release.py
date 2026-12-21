from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import pytest
import yaml

from deployment.release import migrate, trial_migration

RELEASE = Path(__file__).resolve().parents[1] / "deployment" / "release"


def uid():
    return str(uuid4())


@pytest.fixture
def snapshot(tmp_path):
    raw = b"%PDF-1.4\nsynthetic\n%%EOF"
    digest = sha256(raw).hexdigest()
    (tmp_path / digest).write_bytes(raw)
    libraries = [dict(id=uid(), name=name, description=None, status=state)
                 for name, state in (("A", "active"), ("B", "archived"))]
    doc = dict(id=uid(), source_file_id=uid(), sha256=digest, filename="测试.pdf",
               size_bytes=len(raw), storage_status="available", mime_type="application/pdf",
               bucket="fixture", object_key="obj", kb_ids=[k["id"] for k in libraries])
    return dict(schema="20261212_0017", libraries=libraries, documents=[doc],
                counts=dict(libraries=2, documents=1, files=1, links=2,
                            runs=4, artifacts=7, bytes=len(raw)))


def test_read_only_snapshot_and_delta(snapshot, tmp_path):
    sql = (RELEASE / "snapshot.sql").read_text(encoding="utf-8")
    assert "REPEATABLE READ READ ONLY" in sql
    assert "model_calls" not in sql and "password" not in sql
    assert migrate.validate(snapshot, tmp_path)["links"] == 2
    old = deepcopy(snapshot)
    old["documents"][0]["kb_ids"].pop()
    old["counts"]["artifacts"] -= 3
    changes = migrate.changes(old, snapshot)
    assert changes["documents"] == dict(added=0, removed=0, changed=1)
    assert changes["history_count_delta"] == dict(runs=0, artifacts=3)


@pytest.mark.parametrize("case", ["file", "name", "links", "missing", "schema", "count",
                                  "orphan", "duplicate", "oversize", "path"])
def test_block_incomplete_or_unsafe_snapshot(snapshot, tmp_path, case):
    doc = snapshot["documents"][0]
    if case == "file":
        (tmp_path / doc["sha256"]).write_bytes(b"A" * doc["size_bytes"])
    if case == "name":
        doc["filename"] = "../foo.pdf"
    if case == "links":
        doc["kb_ids"].append(uid())
    if case == "missing":
        doc["storage_status"] = "failed"
    if case == "schema":
        snapshot["schema"] = "20261218_0041"
    if case == "count":
        snapshot["counts"]["links"] += 1
    if case == "orphan":
        doc["kb_ids"].clear()
    if case == "duplicate":
        snapshot["documents"].append(doc)
    if case == "oversize":
        doc["size_bytes"] = 64 * 1024 * 1024 + 1
    if case == "path":
        doc["sha256"] = "../other"
    with pytest.raises(migrate.Blocked):
        migrate.validate(snapshot, tmp_path)


class IsolatedAPI:
    def __init__(self, role):
        self.owner, self.role, self.libs = uid(), role, {}
        self.doc, self.source = uid(), uid()
        self.writes = []
        self.corrupt = False

    def call(self, method, path, status=200, binary=False, **kwargs):
        if method != "GET":
            self.writes.append((method, path))
        if path == "/auth/session":
            return dict(principal_id=self.owner, role=self.role, can_view_confidential=True)
        if path == "/v5/documents?limit=1":
            assert self.role == "SUPER_ADMIN"
            return {"total": 0}
        if path == "/knowledge":
            if method == "GET":
                return list(self.libs.values())
            data = kwargs["json"]
            assert data["visibility"] == "private" and data["confidentiality"] is True
            assert method == "POST" and status == 201 and "settings" not in data
            key = uid()
            self.libs[key] = dict(kb_id=key, owner_id=self.owner, state="active", rev=0,
                                  name=data["name"], visibility="private", confidential=True)
            return self.libs[key]
        if path.startswith("/knowledge/"):
            item = self.libs[path.split("/")[-1]]
            if method == "PATCH":
                assert kwargs["json"] == {"rev": 0, "state": "archived"}
                item["state"] = "archived"
            return item
        if path == "/v5/documents":
            assert method == "POST" and status == 201
            self.file, self.raw, mime = kwargs["files"]["file"]
            assert kwargs["data"] == dict(kb_ids=list(self.libs), confidential="true",
                                           target_stage="UPLOAD", analyze_images="false")
            return dict(document_id=self.doc, source_version_id=self.source,
                        target_stage="UPLOAD", confidential=True, auto_started=False,
                        run_id=None, kb_ids=list(self.libs))
        if path.startswith("/v5/kb/"):
            assert path.split("/")[3] in self.libs
            return dict(total=1, items=[dict(document_id=self.doc)])
        assert path.startswith("/v5/documents/" + self.doc) and method == "GET"
        if binary:
            assert "/source-versions/" + self.source + "/content?kb_id=" in path
            return b"wrong" if self.corrupt else self.raw
        links = list(self.libs.values()) if self.role == "SUPER_ADMIN" else []
        source = dict(source_version_id=self.source, sha256=sha256(self.raw).hexdigest(),
                      revision=1, filename=self.file)
        return dict(confidential=True, current_source=source, knowledge_bases=links)


@pytest.mark.parametrize("role", ["ADMIN", "SUPER_ADMIN"])
def test_rehearsal_via_authenticated_api_keeps_link_identity(snapshot, tmp_path, role):
    api = IsolatedAPI(role)
    events = []
    record = lambda event, **fields: events.append((event, fields))
    migrate.apply(api, snapshot, tmp_path, api.owner, record)
    assert api.writes.count(("POST", "/v5/documents")) == 1
    assert [kb["state"] for kb in api.libs.values()] == ["active", "archived"]
    assert events[-1] == ("complete", dict(libraries=2, documents=1))
    with pytest.raises(migrate.Blocked, match="FRESH_REHEARSAL"):
        migrate.apply(api, snapshot, tmp_path, api.owner, record)


def test_no_writes_on_principal_mismatch_and_no_completion_on_corruption(snapshot, tmp_path):
    api = IsolatedAPI("USER")
    events = []
    record = lambda event, **fields: events.append(event)
    with pytest.raises(migrate.Blocked, match="OWNER"):
        migrate.apply(api, snapshot, tmp_path, api.owner, record)
    api.role = "ADMIN"
    with pytest.raises(migrate.Blocked, match="OWNER"):
        migrate.apply(api, snapshot, tmp_path, uid(), record)
    assert api.writes == []
    api.corrupt = True
    with pytest.raises(migrate.Blocked, match="RESTORED_FILE_MISMATCH"):
        migrate.apply(api, snapshot, tmp_path, api.owner, record)
    assert "complete" not in events and "verified" not in events


def test_synthetic_migration_fixture_is_valid_and_multi_library(tmp_path):
    fixture = trial_migration.snapshot(tmp_path)
    assert migrate.validate(fixture, tmp_path) == {
        "files": 2, "documents": 2, "links": 3, "libraries": 2,
        "bytes": sum(p.stat().st_size for p in tmp_path.iterdir()),
    }
    active, archived = fixture["libraries"]
    assert (active["status"], archived["status"]) == ("active", "archived")
    assert [doc["kb_ids"] for doc in fixture["documents"]] == [
        [active["id"], archived["id"]], [active["id"]]
    ]


@pytest.mark.parametrize("case", ["employee", "role", "documents", "libraries", "store"])
def test_synthetic_migration_refuses_unexpected_target_before_writes(tmp_path, case):
    class NonTrial:
        def call(self, method, path):
            assert method == "GET"
            return {
                "/auth/session": dict(
                    principal_id=uid(), can_view_confidential=True,
                    employee_id="unrelated" if case == "employee" else trial_migration.EMPLOYEE,
                    role="ADMIN" if case == "role" else "SUPER_ADMIN",
                ),
                "/v5/documents?limit=1": {"total": int(case == "documents")},
                "/knowledge": {"total": int(case == "libraries")},
                trial_migration.STORE: {"revision": int(case == "store")},
            }[path]

    with pytest.raises(migrate.Blocked, match="TRIAL_ACCOUNT_REQUIRED|EXISTING_"):
        trial_migration.run_import(NonTrial(), tmp_path)


def test_deployment_boundary_and_static_ui():
    cfg = yaml.safe_load((RELEASE / "compose.yaml").read_text(encoding="utf-8"))
    services = cfg["services"]
    assert cfg["name"] == "cdp-v5-rehearsal"
    assert cfg["networks"]["db"]["internal"] is True
    assert all(not value for value in cfg["volumes"].values())
    for name in ("api", "worker", "postgres", "frontend"):
        assert services[name]["restart"] == "unless-stopped"
        if name != "frontend":
            assert "ports" not in services[name]
    assert services["postgres"]["networks"] == {"db": {"aliases": ["cdp-v5-prod-postgres-1"]}}
    assert services["postgres"]["environment"]["POSTGRES_DB"] == "cdp_v5_prod"
    assert services["maintenance"]["profiles"] == ["maintenance"]
    for name in ("api", "worker", "maintenance"):
        env = services[name]["environment"]
        assert env["CDP_DEPLOYMENT_TARGET"] == "production"
        assert env["CDP_SETUP_DATABASE_TARGETS"] == "cdp-v5-prod-postgres-1:5432"
        assert env["CDP_PROVIDER_ALIDNS"] == "1"
        assert env["CDP_CONFIDENTIAL_TARGETS"] == "${CONFIDENTIAL_TARGETS:-}"
        assert not any("PASSWORD" in key or "PROVIDER_ENDPOINT" in key for key in env)
    assert all("worker_secret" not in v for v in services["api"]["volumes"])
    assert "worker_secret:/run/secrets:ro" in services["worker"]["volumes"]
    assert services["frontend"]["volumes"] == ["ui_tls:/ui:ro"]
    assert services["frontend"]["ports"] == ["127.0.0.1:${EDGE_PORT:-38181}:8443"]
    dockerfile = (RELEASE / "Dockerfile.ui").read_text(encoding="utf-8")
    assert "npm run build" in dockerfile and "run dev" not in dockerfile
    assert "USER 1000:1000" in dockerfile
    proxy = (RELEASE / "nginx.conf.template").read_text(encoding="utf-8")
    assert "proxy_ssl_verify on" in proxy and "proxy_ssl_name api" in proxy
    assert "proxy_set_header Origin" not in proxy
    assert "proxy_set_header Host $http_host" in proxy
    assert "no-store" in proxy and "access_log off" in proxy and "ready$" in proxy
