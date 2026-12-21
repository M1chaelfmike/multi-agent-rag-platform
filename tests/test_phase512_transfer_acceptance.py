"""No trial network, credentials or paid API traffic. Script protocol simulators only."""
import io
import json
import os
from types import SimpleNamespace
from uuid import uuid4

import pytest

from deployment.release import acceptance as a


def test_pdf_is_single_page_with_figure_and_valid_offsets():
    sample = a.sample_pdf()
    assert sample.startswith(b"%PDF-") and sample.endswith(b"%%EOF\n")
    assert sample.count(b"/Subtype /Image ") == 1 and sample.count(b"/Type /Page ") == 1
    xref = int(sample.split(b"startxref\n")[1].splitlines()[0])
    assert sample[xref:].startswith(b"xref\n")
    for n, line in enumerate(sample[xref:].splitlines()[3:9], 1):
        assert sample[int(line[:10]):].startswith(f"{n} 0 obj".encode())


def test_preflight_refuses_other_project_and_volume(monkeypatch):
    monkeypatch.setattr(a, "docker", lambda *args: b"different postgres healthy")
    with pytest.raises(a.Failure, match="TRIAL_NOT_HEALTHY"):
        a.preflight()
    results = iter([b"cdp512-trial-infra postgres healthy", b"other_pgdata"])
    monkeypatch.setattr(a, "docker", lambda *args: next(results))
    with pytest.raises(a.Failure, match="SHARED_VOLUME"):
        a.preflight()


def test_preflight_only_accepts_the_disposable_pair(monkeypatch):
    def docker(*args):
        if args[0] == "inspect":
            name = args[-1]
            project, service, index = name.rsplit("-", 2)
            assert project == ("cdp512-trial-infra" if service == "postgres" else "cdp512-trial")
            assert index == "1"
            if ".Mounts" in args[2]:
                return f"{project}_volume".encode()
            return f"{project} {service} healthy".encode()
        if args[0] == "port":
            assert args[1] == "cdp512-trial-frontend-1"
            return b"127.0.0.1:38181"
        assert args[0] == "exec"
        if args[1] == "cdp512-trial-worker-1":
            return b""
        assert args[1] == "cdp512-trial-frontend-1"
        return a.ssl.DER_cert_to_PEM_cert(b"mock").encode()

    monkeypatch.setattr(a, "docker", docker)
    assert a.preflight() == b"mock"


def test_rotation_and_resume_without_password_output(monkeypatch, capsys):
    initial = {role: {"employee_id": role, "password": uuid4().hex} for role in a.ROLES}
    secrets = {role: row["password"] for role, row in initial.items()}
    rotations = []

    class Session:
        def __init__(self, cert):
            self.role = None
            self.valid = False

        def request(self, path, body=None, expect=None, **kwargs):
            if path == "/auth/login":
                self.role = body["employee_id"]
                assert secrets[self.role] == body["password"]
                self.valid = True
            elif path == "/users/me/password":
                assert self.valid and self.role not in rotations
                assert body["current_password"] == secrets[self.role]
                assert body["new_password"] == body["new_password_confirm"]
                rotations.append(self.role)
                secrets[self.role] = body["new_password"]
                self.valid = False
            elif path == "/auth/session":
                if not self.valid:
                    assert expect == (401,)
                    return
                return {"role": self.role, "employee_id": self.role, "principal_id": self.role,
                        "password_change_required": self.role not in rotations}
            else:
                pytest.fail("unexpected path")

    journal = SimpleNamespace(data={"accounts": {}}, save=lambda: None)
    monkeypatch.setattr(a.sys, "stdin", SimpleNamespace(buffer=io.BytesIO(json.dumps(initial).encode()),
                                                        isatty=lambda: False))
    monkeypatch.setattr(a, "Client", Session)
    for _ in range(2):
        assert len(a.authenticate(b"mock", journal)) == 3
    assert tuple(rotations) == a.ROLES
    output = capsys.readouterr()
    for role in a.ROLES:
        assert initial[role]["password"] not in output.out + output.err
        assert secrets[role] not in output.out + output.err


def test_no_unconfirmed_replay(tmp_path, monkeypatch):
    monkeypatch.setattr(a, "protect", lambda value, decrypt=False: value)
    monkeypatch.setattr(a, "__file__", str(tmp_path.parent / "source" / "deployment" / "release" / "acceptance.py"))
    path = tmp_path / "state"
    journal = a.Journal(path, b"cert", "sample")
    assert journal.once("completed", lambda: 1) == 1
    assert a.Journal(path, b"cert", "sample").once("completed", lambda: pytest.fail("duplicate")) == 1
    with pytest.raises(a.Failure, match="TRIAL_CHANGED"):
        a.Journal(path, b"changed", "sample")
    with pytest.raises(TimeoutError):
        journal.once("paid_search", lambda: (_ for _ in ()).throw(TimeoutError()))
    with pytest.raises(a.Failure, match="OUTCOME_UNKNOWN"):
        a.Journal(path, b"cert", "sample")


def test_require_actual_search_evidence():
    request = []
    def search(path, body):
        request.append(body)
        return {"actual_mode": "lexical", "degraded_reason": "MILVUS_UNAVAILABLE", "items": [{}]}
    with pytest.raises(a.Failure, match="SEARCH_INCOMPLETE"):
        a.search(search, "/doc", {"document_id": "doc"}, "hybrid", {"build_id": "build"},
                 {"embedding_id": "embedding"})
    assert len(request) == 1 and request[0]["rerank"] is True


@pytest.mark.skipif(os.name != "nt", reason="uses Windows current-user DPAPI")
def test_journal_user_sealing():
    key = os.urandom(48)
    encoded = a.protect(key)
    assert key not in encoded and a.protect(encoded, decrypt=True) == key


def test_workflow_denial_then_same_run_retry_and_checkpointed_search():
    pdf = a.sample_pdf()
    document = {"document_id": "doc", "source_version_id": "src"}
    source = "/v5/documents/doc/source-versions/src/content?kb_id=library"
    image = "/v5/documents/doc/markdown-versions/enhanced/images/" + a.sha(b"image") + ".png"
    attempts = [{"attempt_id": "first", "stage": "MARKDOWN", "state": "failed", "attempt_number": 1}]
    actions = []
    blocked = []
    reference = {"canonical_selectable": True}
    journal = a.Journal.__new__(a.Journal)
    journal.data = {"completed": {}}
    journal.save = lambda: None

    def outsider(path, **kwargs):
        if path.startswith(("/v5/", "/knowledge/")):
            assert kwargs["expect"] == (403, 404)
            assert path in (source, image + "?kb_id=library", "/knowledge/library")
            blocked.append(path)
        else:
            assert kwargs["expect"] == (403,)

    def request(path, body=None, **kwargs):
        confidential = "public" not in actions
        if path == "/models/registry/defaults":
            return {"chat": reference, "vlm_caption": reference,
                    "knowledge_base": {"embedding": reference, "reranker": reference}}
        if path.startswith("/settings/") or path == "/model-calls":
            return {}
        if path == a.CALLS:
            count = len(actions) if "retry" in actions else 0
            return {"summary": {"requests": count, "successes": count},
                    "usage": [{"successes": 1, "purpose": p}
                              for p in ("vlm_caption", "embedding_build", "query_embedding")]}
        if path.endswith("/upload-options"):
            return {"knowledge_bases": []}
        if path == "/knowledge":
            assert body["visibility"] == "private"
            actions.append("create")
            return {"kb_id": "library"}
        if path == "/knowledge/library":
            return {"state": "active", "visibility": "private", "confidential": False}
        if path == "/v5/documents":
            assert pdf in body and b'true' in body
            actions.append("upload")
            return dict(document, kb_ids=["library"], confidential=True, auto_started=False, run_id=None)
        if path == "/v5/documents/doc":
            return {"current_source": {"sha256": a.sha(pdf), "source_version_id": "src"},
                    "knowledge_bases": [{"kb_id": "library"}], "confidential": confidential}
        if path == source:
            return pdf
        if path == "/v5/tasks/chains/doc/src":
            return {"maximum_open_stage": "PUBLISHED", "chain": {"can_start": True}, "runs": []}
        if path == "/chunking/strategies":
            return [{"available": True, "strategy_id": "cdp_native", "strategy_rev": "1+s7.9f1.2"}]
        if path == "/v5/tasks/runs/start":
            assert body["target_stage"] == "PUBLISHED" and body["analyze_images"]
            assert body["chunkers"] == [{
                "strategy_id": "cdp_native", "strategy_revision": "1+s7.9f1.2",
                "params": {"min_tokens": 16, "target_tokens": 72, "max_tokens": 128, "overlap_tokens": 0},
            }]
            actions.append("start")
            return {"action": "start", "run": {"target_stage": "PUBLISHED", "run_id": "same"}}
        if path == "/v5/tasks/runs/same":
            state = "failed" if confidential else "succeeded"
            return dict(document, run={"run_id": "same", "state": state, "current_stage": "MARKDOWN",
                                       "last_error": a.DENIAL if confidential else None,
                                       "stages": [{"stage": s, "state": state} for s in a.STAGES]})
        if path.endswith("/attempts"):
            return attempts
        if path.endswith("/confidentiality"):
            assert kwargs["method"] == "PATCH" and body == {"kb_id": "library", "confidential": False, "confirm": True}
            actions.append("public")
            return {"confidential": False}
        if path == "/v5/tasks/runs/same/retry":
            assert not confidential
            actions.append("retry")
            attempts.append({"attempt_id": "second", "stage": "MARKDOWN", "attempt_number": 2, "state": "succeeded"})
            return {"run": {"run_id": "same"}}
        if path.endswith("/events"):
            return [{"event_type": "run.retried"}]
        if path.endswith("/markdown-versions?source_version_id=src"):
            return [{"enhanced": False, "structure": {"version": "mineru-layout-v1"}, "markdown_id": "base"},
                    {"enhanced": True, "markdown_id": "enhanced"}]
        if "/base/content" in path:
            return b"Solar energy"
        if path.endswith("/enhanced/content"):
            return ("Solar energy ![](" + image + ")").encode()
        if path == image + "?kb_id=library":
            return b"image"
        if path.endswith("/retrieval/options"):
            return {"modes": a.MODES, "current_source_version_id": "src",
                    "builds": [{"strategy_id": s, "build_id": s, "is_effective": True, "verification_state": "verified",
                                "chunk_count": 1} for s in a.CHUNKERS]}
        if path.endswith("/embeddings"):
            return {"items": [{"searchable": True, "is_default_profile": True, "build_id": path.split("/")[-2],
                               "dimension": 8, "index_dimension": 8, "embedding_state": "verified",
                               "index_state": "current", "embedding_id": "embed", "index_version_id": "index"}]}
        if "/chunks?" in path:
            return {"total": 1, "items": [{"seq": 0, "markdown_id": "enhanced", "chunk_id": "chunk",
                                          "build_id": next(s for s in a.CHUNKERS if s in path)}]}
        if "/chunks/chunk?" in path:
            return {"status": "verified", "content_verified": True, "projection_version": "retrieval/6",
                    "retrieval_text": "solar", "retrieval_text_hash": a.sha(b"solar")}
        if path.endswith("/retrieval/search"):
            assert body["build_id"] == "cdp_native"
            mode = body["mode"]
            actions.append(mode)
            return {"items": [{"document_id": "doc", "build_id": body["build_id"], "embedding_id": "embed",
                               "index_version_id": "index", "lexical_projection_id": "projection",
                               "lexical_rank": 1, "dense_rank": 1, "rrf_rank": 1}], "actual_mode": mode,
                    "degraded_reason": None, "reranked": body["rerank"]}
        pytest.fail("unexpected API call")

    clients = {role: SimpleNamespace(request=request if role == "SUPER_ADMIN" else outsider) for role in a.ROLES}
    for _ in range(2):
        report = a.workflow(clients, journal, pdf)
        assert report["chunks"] == {"cdp_native": 1}
        assert report["retry_same_run"] and report["stages"] == 6 and report["images"] == 1
    assert blocked.count(source) == 8
    assert actions == ["create", "upload", "start", "public", "retry", "lexical", "dense", "hybrid"]
