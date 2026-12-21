"""Windows host only. Python 3.8+ standard library, Docker Desktop Linux context.

python deployment/release/acceptance.py run --project cdp512-trial --state <external-private-file>
On first run pipe UTF-8 JSON mapping SUPER_ADMIN, ADMIN, USER to objects having
employee_id and password. Repeat with the same DPAPI journal to resume a poll.
After all rotations the input is optional. No business request with an unknown
outcome is resubmitted. Only generated, non-sensitive input can be processed.
Use the offline "plan" action to inspect the synthetic sample size and call budget.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import http.client
from http.cookies import SimpleCookie
import json
import os
from pathlib import Path
import re
import secrets
import ssl
import subprocess
import sys
import time
from urllib.parse import urlencode
import zlib

PROJECT = "cdp512-trial"
ORIGIN = "https://127.0.0.1:38181"
ROLES = ("SUPER_ADMIN", "ADMIN", "USER")
CHUNKERS = ("cdp_native",)
MODES = ("lexical", "dense", "hybrid")
STAGES = ("MARKDOWN", "VLM_CAPTION", "CHUNK", "EMBEDDING", "MILVUS", "PUBLISHED")
CALLS = "/model-calls?size=100&verification=false"
DENIAL = "CONFIDENTIAL_TARGET_DENIED"
STEP = "preflight"


class Failure(Exception):
    """Only fixed diagnostics, never server response content."""


def check(ok, reason):
    if not ok:
        raise Failure(reason)


def phase(name):
    global STEP
    STEP = name
    print(json.dumps({"step": name}), flush=True)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def sample_pdf():
    """One page, selectable text and one real raster figure. No filesystem inputs."""
    image = bytearray(bytes((238, 246, 251)) * (840 * 420))

    def rectangle(x1, y1, x2, y2, rgb):
        span = bytes(rgb) * (x2 - x1 + 1)
        for y in range(y1, y2 + 1):
            offset = 3 * (y * 840 + x1)
            image[offset:offset + len(span)] = span

    for i in range(6):
        y = 365 - 64*i
        rectangle(45, y, 795, y+1, (187, 207, 221))
    for i, value in enumerate((92, 137, 202, 241, 306)):
        x = 81 + i*148
        rectangle(x, 364-value, x+86, 364, (24, 91+19*i, 164))
    rectangle(44, 35, 47, 365, (24, 53, 80))
    rectangle(46, 364, 795, 367, (24, 53, 80))
    lines = [
        (716, 22, "Solar energy in a demonstration garden"),
        (678, 13, "The garden uses solar panels to power a small water pump. Solar energy"),
        (659, 13, "passes through a controller and charges a battery before irrigation."),
        (628, 13, "For this illustration, five stations received progressively more sunlight."),
        (609, 13, "The first station was in partial shade and the fifth faced an open field."),
        (318, 12, "Figure 1. Solar energy from five stations, ranked from low to high."),
        (268, 17, "Solar energy and water storage"),
        (235, 13, "A timer runs the pump during daylight. Stored water reaches the garden"),
        (216, 13, "through a gravity line after sunset. Solar power reduces grid demand."),
        (185, 13, "Solar panels need a clear view of the sky. The controller stops charging"),
        (166, 13, "when the battery is full. A float switch prevents water from overflowing."),
        (123, 11, "Public synthetic example. Values are illustrative and contain no field measurements."),
    ]
    body = "".join(f"BT /F1 {size} Tf 58 {y} Td ({line}) Tj ET\n" for y, size, line in lines)
    body += "q 492 0 0 246 58 348 cm /Chart Do Q\n"

    def stream(data, attrs=b""):
        return b"<< " + attrs + b" /Length %d >>\nstream\n" % len(data) + data + b"\nendstream"

    objects = [b"<< /Type /Catalog /Pages 2 0 R >>",
               b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
               b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources "
               b"<< /Font << /F1 4 0 R >> /XObject << /Chart 5 0 R >> >> /Contents 6 0 R >>",
               b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
               stream(zlib.compress(image), b"/Type /XObject /Subtype /Image /Width 840 /Height 420 "
                      b"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode"),
               stream(body.encode("ascii"))]
    pdf = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for index, obj in enumerate(objects, 1):
        offsets.append(len(pdf))
        pdf.extend(b"%d 0 obj\n" % index + obj + b"\nendobj\n")
    start = len(pdf)
    pdf.extend(b"xref\n0 7\n0000000000 65535 f \n")
    for offset in offsets:
        pdf.extend(b"%010d 00000 n \n" % offset)
    pdf.extend(b"trailer\n<< /Size 7 /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % start)
    return bytes(pdf)


def protect(value, decrypt=False):
    """Windows DPAPI bound to this user and machine. No machine-wide decryption."""
    class Blob(ctypes.Structure):
        _fields_ = [("size", ctypes.c_uint32), ("buffer", ctypes.c_void_p)]

    source = ctypes.create_string_buffer(value)
    inp, out = Blob(len(value), ctypes.addressof(source)), Blob()
    crypt = ctypes.windll.crypt32
    fn = crypt.CryptUnprotectData if decrypt else crypt.CryptProtectData
    check(fn(ctypes.byref(inp), None, None, None, None, 1, ctypes.byref(out)), "DPAPI_FAILED")
    try:
        return ctypes.string_at(out.buffer, out.size)
    finally:
        ctypes.windll.kernel32.LocalFree(ctypes.c_void_p(out.buffer))


class Journal:
    def __init__(self, path, cert, digest):
        path = path.resolve()
        check(Path(__file__).resolve().parents[2] not in path.parents, "JOURNAL_MUST_BE_EXTERNAL")
        self.path = path
        identity = [PROJECT, sha(cert), digest]
        if path.exists():
            self.data = json.loads(protect(path.read_bytes(), True))
            check(self.data["identity"] == identity, "TRIAL_CHANGED")
        else:
            self.data = {"identity": identity, "accounts": {}, "completed": {}}
            with path.open("xb") as stream:
                stream.write(protect(json.dumps(self.data).encode()))
        check(not self.data.get("pending"), "OUTCOME_UNKNOWN_INSPECT_TRIAL_BEFORE_REPLAY")

    def save(self):
        temp = self.path.with_name(self.path.name + "." + secrets.token_hex(8))
        with temp.open("xb") as stream:
            stream.write(protect(json.dumps(self.data).encode()))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, self.path)

    def once(self, name, action):
        done = self.data["completed"]
        if name not in done:
            self.data["pending"] = name
            self.save()
            done[name] = action()
            del self.data["pending"]
            self.save()
        return done[name]


def docker(*args):
    return subprocess.run(["docker", "--context", "desktop-linux", *args], timeout=30,
                          check=True, capture_output=True).stdout


def preflight():
    for service in ("postgres", "api", "worker", "frontend"):
        project = PROJECT + "-infra" if service == "postgres" else PROJECT
        name = project + "-" + service + "-1"
        fields = ('{{index .Config.Labels "com.docker.compose.project"}} '
                  '{{index .Config.Labels "com.docker.compose.service"}} {{.State.Health.Status}}')
        check(docker("inspect", "--format", fields, name).decode().strip() == project + " " + service + " healthy",
              "TRIAL_NOT_HEALTHY")
        volumes = docker("inspect", "--format", "{{range .Mounts}}{{if eq .Type \"volume\"}}{{.Name}} {{end}}{{end}}",
                         name).decode().split()
        check(volumes and all(volume.startswith(project + "_") for volume in volumes), "SHARED_VOLUME")
    check(docker("port", name, "8443/tcp").strip() == b"127.0.0.1:38181", "TRIAL_PORT_INVALID")
    docker("exec", PROJECT + "-worker-1", "python", "-c",
           "import os,sys;sys.exit(bool(os.getenv('CDP_CONFIDENTIAL_TARGETS','').strip()))")
    return ssl.PEM_cert_to_DER_cert(docker("exec", name, "cat", "/ui/ui.crt").decode())


class Client:
    def __init__(self, cert):
        self.cert = cert
        self.cookie = None
        self.context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        self.context.load_verify_locations(cadata=ssl.DER_cert_to_PEM_cert(cert))

    def request(self, path, body=None, *, method=None, expect=(200,), raw=False, mime="application/json"):
        conn = http.client.HTTPSConnection("127.0.0.1", 38181, context=self.context, timeout=150)
        try:
            conn.connect()
            check(conn.sock.getpeercert(binary_form=True) == self.cert, "TRIAL_CERT_CHANGED")
            headers = {"Origin": ORIGIN, "X-CDP-CSRF": "1"}
            if self.cookie:
                headers["Cookie"] = self.cookie
            if body is not None:
                headers["Content-Type"] = mime
                if not isinstance(body, bytes):
                    body = json.dumps(body).encode()
            conn.request(method or ("POST" if body is not None else "GET"), "/api/v1" + path, body, headers)
            response = conn.getresponse()
            content = response.read()
            check(response.status in expect, "HTTP_" + str(response.status))
            if path == "/auth/login" and response.status == 204:
                cookie = SimpleCookie(response.getheader("Set-Cookie"))
                check(len(cookie) == 1, "SESSION_COOKIE_MISSING")
                morsel, = cookie.values()
                check(morsel["secure"] and morsel["httponly"] and morsel["samesite"].lower() == "strict",
                      "COOKIE_POLICY_INVALID")
                self.cookie = morsel.key + "=" + morsel.value
            if raw:
                return content
            return json.loads(content) if content else None
        finally:
            conn.close()


def authenticate(cert, journal):
    records = journal.data["accounts"]
    initial = {}
    if not all(records.get(role, {}).get("rotated") for role in ROLES):
        check(not sys.stdin.isatty(), "PROTECTED_STDIN_REQUIRED")
        initial = json.loads(sys.stdin.buffer.read(16384).decode("utf-8-sig"))
        check(set(initial) == set(ROLES), "THREE_ACCOUNTS_REQUIRED")
    clients, ids = {}, set()
    for role in ROLES:
        phase("login_" + role)
        client = clients[role] = Client(cert)
        account = records.get(role)
        if not account:
            account = records[role] = {"id": initial[role]["employee_id"], "key": secrets.token_urlsafe(30)}
            journal.save()
        signin = lambda password: client.request("/auth/login", {"employee_id": account["id"],
                                                                "password": password}, expect=(204,))
        rotated = account.get("rotated")
        if not rotated and account.get("rotating"):
            try:
                signin(account["key"])
                rotated = True
            except Failure as exc:
                if str(exc) != "HTTP_401":
                    raise
        elif rotated:
            signin(account["key"])
        if not rotated:
            current = initial[role]
            check(current["employee_id"] == account["id"], "ACCOUNT_CHANGED")
            signin(current["password"])
            session = client.request("/auth/session")
            check(session["role"] == role and session.get("password_change_required"), "INITIAL_SESSION_INVALID")
            account["rotating"] = True
            journal.save()
            client.request("/users/me/password", {"current_password": current["password"],
                           "new_password": account["key"], "new_password_confirm": account["key"]}, expect=(204,))
            client.request("/auth/session", expect=(401,), raw=True)
            client.cookie = None
            signin(account["key"])
        session = client.request("/auth/session")
        check(session["role"] == role and session["employee_id"] == account["id"]
              and not session.get("password_change_required"), "SESSION_INVALID")
        ids.add(session["principal_id"])
        account.update(rotated=True, rotating=False)
        journal.save()
    check(len(ids) == 3, "DUPLICATE_PRINCIPAL")
    return clients


def upload(admin, kb_id, pdf):
    boundary = secrets.token_hex(24)
    parts = []
    for name, value in (("kb_ids", kb_id), ("target_stage", "UPLOAD"), ("confidential", "true")):
        parts.append((f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n'
                      f'{value}\r\n').encode())
    parts.extend([(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="solar.pdf"\r\n'
                   'Content-Type: application/pdf\r\n\r\n').encode(), pdf, f"\r\n--{boundary}--\r\n".encode()])
    result = admin("/v5/documents", b"".join(parts), expect=(201,), mime="multipart/form-data; boundary=" + boundary)
    check(result["confidential"] and not result["auto_started"] and not result["run_id"]
          and result["kb_ids"] == [kb_id], "UPLOAD_CONTRACT")
    return {field: result[field] for field in ("document_id", "source_version_id")}


def denied(clients, path):
    for role in ("ADMIN", "USER"):
        clients[role].request(path, expect=(403, 404), raw=True)


def poll(admin, url, document):
    deadline = time.monotonic() + 1200
    previous = None
    while time.monotonic() < deadline:
        detail = admin(url)
        run = detail["run"]
        check(all(detail[k] == v for k, v in document.items()) and url.endswith("/" + run["run_id"]),
              "RUN_PROVENANCE_MISMATCH")
        state = (run["current_stage"], run["state"])
        if previous != state:
            print(json.dumps({"stage": state[0], "state": state[1]}), flush=True)
            previous = state
        if run["state"] in ("succeeded", "failed", "cancelled"):
            return run
        time.sleep(3)
    raise Failure("RUN_POLL_TIMEOUT")


def submit(admin, doc):
    chain = admin("/v5/tasks/chains/" + doc["document_id"] + "/" + doc["source_version_id"])
    check(chain["maximum_open_stage"] == "PUBLISHED" and chain["chain"]["can_start"]
          and not chain["runs"], "INITIAL_CHAIN_INVALID")
    available = {r["strategy_id"]: r for r in admin("/chunking/strategies") if r["available"]}
    check(set(available) == set(CHUNKERS) and available["cdp_native"]["strategy_rev"] == "1+s7.9f1.2",
          "NATIVE_V2_REQUIRED")
    # Keep the single-page sample small enough per chunk to exercise reranking.
    chunkers = [{"strategy_id": "cdp_native", "strategy_revision": available["cdp_native"]["strategy_rev"],
                 "params": {"min_tokens": 16, "target_tokens": 72, "max_tokens": 128, "overlap_tokens": 0}}]
    result = admin("/v5/tasks/runs/start", dict(doc, analyze_images=True, target_stage="PUBLISHED",
                                                chunkers=chunkers), expect=(202,))
    check(result["action"] == "start" and result["run"]["target_stage"] == "PUBLISHED", "RUN_INVALID")
    return result["run"]["run_id"]


def workflow(clients, journal, pdf):
    admin = clients["SUPER_ADMIN"].request
    once = journal.once
    phase("system_and_model_access")
    for path in ("/settings/dynamic-config/status", "/models/registry/defaults", "/model-calls",
                 "/settings/chunking", "/settings/processing-defaults", "/settings/retrieval-defaults"):
        for role in ("ADMIN", "USER"):
            clients[role].request(path, expect=(403,), raw=True)
        result = admin(path)
        if path.endswith("/registry/defaults"):
            slots = (result["chat"], result["vlm_caption"], result["knowledge_base"]["embedding"],
                     result["knowledge_base"]["reranker"])
            check(all(item and item["canonical_selectable"] for item in slots), "DEFAULTS_UNAVAILABLE")
    phase("private_kb_and_upload")
    if "kb" not in journal.data["completed"]:
        check(not admin("/v5/documents/upload-options")["knowledge_bases"]
              and not admin(CALLS)["summary"]["requests"], "TRIAL_NOT_EMPTY")
    kb_id = once("kb", lambda: admin("/knowledge", {"name": "Solar demonstration " + secrets.token_hex(4),
                        "visibility": "private", "confidentiality": False}, expect=(201,))["kb_id"])
    kb = admin("/knowledge/" + kb_id)
    check(kb["state"] == "active" and kb["visibility"] == "private" and not kb["confidential"], "KB_POLICY")
    denied(clients, "/knowledge/" + kb_id)
    doc = once("document", lambda: upload(admin, kb_id, pdf))
    base = "/v5/documents/" + doc["document_id"]
    detail = admin(base)
    check(detail["current_source"]["sha256"] == sha(pdf)
          and detail["current_source"]["source_version_id"] == doc["source_version_id"]
          and [item["kb_id"] for item in detail["knowledge_bases"]] == [kb_id], "SOURCE_CHANGED")
    source = base + "/source-versions/" + doc["source_version_id"] + "/content?kb_id=" + kb_id
    check(admin(source, raw=True) == pdf, "SOURCE_DIGEST")
    denied(clients, source)
    phase("worker_confidentiality")
    if "release_synthetic_sample" not in journal.data["completed"]:
        check(detail["confidential"], "CONFIDENTIALITY_NOT_SET")
    run_id = once("start", lambda: submit(admin, doc))
    url = "/v5/tasks/runs/" + run_id
    if "blocked" not in journal.data["completed"]:
        run = poll(admin, url, doc)
        check(run["state"] == "failed" and DENIAL in (run["last_error"] or ""), "WORKER_EGRESS_NOT_DENIED")
        check(not admin(CALLS)["summary"]["requests"], "UNEXPECTED_PROVIDER_CALL")
        attempts = admin(url + "/attempts")
        check(len(attempts) == 1 and attempts[0]["state"] == "failed" and attempts[0]["stage"] == "MARKDOWN",
              "FAILED_ATTEMPT_MISSING")
        once("blocked", lambda: attempts[0]["attempt_id"])
    phase("retry_same_run")
    # The byte check above limits this change to our exact public sample.
    restored = once("release_synthetic_sample", lambda: admin(base + "/confidentiality",
                    {"kb_id": kb_id, "confidential": False, "confirm": True}, method="PATCH")["confidential"])
    check(restored is False and not admin(base)["confidential"], "SYNTHETIC_CLASSIFICATION_NOT_RESTORED")
    denied(clients, source)
    retried = once("retry", lambda: admin(url + "/retry", {}, expect=(202,))["run"]["run_id"])
    check(retried == run_id, "RUN_ID_CHANGED")
    run = poll(admin, url, doc)
    check(run["state"] == "succeeded", "RETRY_NOT_SUCCESSFUL")
    completed = {s["stage"] for s in run["stages"] if s["state"] in ("succeeded", "reused")}
    check(set(STAGES) <= completed, "STAGE_INCOMPLETE")
    attempts = admin(url + "/attempts")
    check(any(a["attempt_id"] == journal.data["completed"]["blocked"] and a["state"] == "failed"
              for a in attempts) and any(a["stage"] == "MARKDOWN" and a["attempt_number"] == 2
                                         and a["state"] == "succeeded" for a in attempts),
          "RETRY_HISTORY_MISSING")
    check(any(e["event_type"] == "run.retried" for e in admin(url + "/events")), "RETRY_EVENT_MISSING")
    images, markdown = verify_markdown(clients, admin, base, doc, kb_id)
    options = admin(base + "/retrieval/options")
    check(set(MODES) <= set(options["modes"]) and options["current_source_version_id"] == doc["source_version_id"],
          "RETRIEVAL_CONFIGURATION_INVALID")
    phase("published_cdp_native")
    effective = [b for b in options["builds"] if b["is_effective"]]
    check(len(effective) == 1 and effective[0]["strategy_id"] == "cdp_native"
          and effective[0]["verification_state"] == "verified", "NATIVE_V2_BUILD_REQUIRED")
    build = effective[0]
    records = admin(base + "/retrieval/builds/" + build["build_id"] + "/embeddings")["items"]
    active, = [r for r in records if r["searchable"] and r["is_default_profile"]
               and r["build_id"] == build["build_id"] and r["dimension"] == r["index_dimension"]
               and r["index_state"] == "current" and r["embedding_state"] == "verified"]
    chunks = {"cdp_native": verify_chunks(admin, base, build, active, markdown)}
    for mode in MODES:
        phase("search_" + mode)
        once(mode, lambda: search(admin, base, doc, mode, build, active))
    phase("model_call_statistics")
    stats = admin(CALLS)
    purposes = {entry["purpose"] for entry in stats["usage"] if entry["successes"]}
    check({"vlm_caption", "embedding_build", "query_embedding"} <= purposes, "MODEL_STATISTICS_INCOMPLETE")
    return {"roles": 3, "rotated": 3, "confidential_blocked": True, "retry_same_run": True,
            "stages": len(STAGES), "images": images, "chunks": chunks, "search_modes": MODES,
            "requests": stats["summary"]["requests"], "successful_requests": stats["summary"]["successes"]}


def verify_markdown(clients, admin, base, doc, kb_id):
    phase("markdown_structure_and_image_access")
    versions = base + "/markdown-versions"
    rows = admin(versions + "?source_version_id=" + doc["source_version_id"])
    normalized, = [row for row in rows if not row["enhanced"]
                   and (row.get("structure") or {}).get("version") == "mineru-layout-v1"]
    enhanced, = [row for row in rows if row["enhanced"]]
    path = versions + "/" + normalized["markdown_id"] + "/content"
    check(admin(path, raw=True) and admin(path + "?raw=true", raw=True), "MISSING_STRUCTURE")
    prefix = versions + "/" + enhanced["markdown_id"]
    text = admin(prefix + "/content", raw=True).decode()
    names = set(re.findall(r"/images/([0-9a-f]{64}\.(?:png|jpe?g|webp))\)", text))
    check(names and "solar" in text.lower(), "CAPTIONED_MARKDOWN_MISSING")
    for name in names:
        image = prefix + "/images/" + name + "?kb_id=" + kb_id
        check(sha(admin(image, raw=True)) == name.split(".")[0], "IMAGE_HASH")
        denied(clients, image)
    return len(names), enhanced["markdown_id"]


def verify_chunks(admin, base, build, active, markdown):
    path = base + "/chunks"
    page = admin(path + "?" + urlencode({"chunker_id": build["strategy_id"], "build_id": build["build_id"],
                                         "page_size": 100}))
    check(0 < page["total"] == build["chunk_count"] == len(page["items"]), "CHUNK_COUNT")
    for seq, row in enumerate(page["items"]):
        check(row["seq"] == seq and row["markdown_id"] == markdown and row["build_id"] == build["build_id"],
              "CHUNK_PROVENANCE")
        detail = admin(path + "/" + row["chunk_id"] + "?" + urlencode({
            "build_id": build["build_id"], "embedding_id": active["embedding_id"]}))
        projected = detail["retrieval_text"]
        check(detail["status"] == "verified" and detail["content_verified"] and projected
              and detail["projection_version"] == "retrieval/6"
              and sha(projected.encode()) == detail["retrieval_text_hash"]
              and not re.search(r"/api/v1/assets/|/images/[0-9a-f]{32}", projected), "RETRIEVAL_TEXT_INVALID")
    return len(page["items"])


def search(admin, base, doc, mode, build, active):
    result = admin(base + "/retrieval/search", {
        "query": "solar energy", "mode": mode, "build_id": build["build_id"],
        "embedding_id": active["embedding_id"], "top_k": 3, "top_n": 3, "rerank": mode == "hybrid",
    })
    rows = result["items"]
    check(rows and result["actual_mode"] == mode and not result["degraded_reason"], "SEARCH_INCOMPLETE")
    check(all(row["document_id"] == doc["document_id"] and row["build_id"] == build["build_id"]
              and row["embedding_id"] == active["embedding_id"]
              and row["index_version_id"] == active["index_version_id"] for row in rows), "SEARCH_PROVENANCE")
    if mode != "dense":
        check(any(row["lexical_projection_id"] and row["lexical_rank"] for row in rows), "LEXICAL_MISSING")
    if mode != "lexical":
        check(any(row["dense_rank"] for row in rows), "MILVUS_RESULT_MISSING")
    if mode == "hybrid":
        check(result["reranked"] and any(row["rrf_rank"] for row in rows), "RERANK_OR_FUSION_MISSING")
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("plan")
    command = modes.add_parser("run")
    command.add_argument("--state", type=Path, required=True)
    command.add_argument("--project", choices=[PROJECT], required=True)
    args = parser.parse_args()
    pdf = sample_pdf()
    if args.mode == "plan":
        print(json.dumps({"pdf_bytes": len(pdf), "input_pages": 1, "figures": 1,
                          "chunkers": CHUNKERS, "search_modes": MODES, "query_embeddings": 2,
                          "reranked_searches": 1, "automatic_replay": False}))
        return 0
    clients = {}
    try:
        check(os.name == "nt", "WINDOWS_DPAPI_REQUIRED")
        cert = preflight()
        journal = Journal(args.state, cert, sha(pdf))
        clients = authenticate(cert, journal)
        summary = workflow(clients, journal, pdf)
        print(json.dumps({"acceptance": "passed", **summary}), flush=True)
        return 0
    except Exception as exc:
        code = str(exc) if isinstance(exc, Failure) else type(exc).__name__
        print(json.dumps({"acceptance": "failed", "step": STEP, "code": code}), file=sys.stderr)
        return 1
    finally:
        for client in clients.values():
            try:
                client.request("/auth/logout", {}, expect=(204, 401), raw=True)
            except Exception:
                print("Session logout unconfirmed", file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
