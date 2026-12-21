"""Validate V4 originals offline, then optionally import to a fresh V5 rehearsal.

No database connection, model execution, overwrite, retry or credential persistence.
Only the pinned loopback rehearsal URL is supported. V4 has no owner mapping.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from getpass import getpass, GetPassWarning
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import ssl
import sys
from uuid import UUID
import warnings

ORIGIN = "https://127.0.0.1:38181"


class Blocked(Exception):
    pass


def require(ok, code):
    if not ok:
        raise Blocked(code)


def identifier(value):
    require(isinstance(value, str) and str(UUID(value)) == value, "INVALID_UUID")
    return value


def original(root, doc):
    digest = doc["sha256"]
    require(isinstance(digest, str) and re.fullmatch("[a-f0-9]{64}", digest), "INVALID_DIGEST")
    path = root / digest
    require(path.resolve().parent == root.resolve() and not path.is_symlink()
            and path.is_file() and 0 < doc["size_bytes"] <= 64 * 1024 * 1024
            and path.stat().st_size == doc["size_bytes"], "INVALID_ORIGINAL")
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == digest, "DIGEST_MISMATCH")
    require(raw.startswith(b"%PDF-") and b"%%EOF" in raw[-2048:], "INVALID_PDF")
    return raw


def validate(snapshot, root):
    require(snapshot["schema"] == "20261212_0017", "UNREVIEWED_V4_SCHEMA")
    libraries, doc_ids, files, digests, names = set(), set(), set(), set(), set()
    for kb in snapshot["libraries"]:
        key = identifier(kb["id"])
        name = kb["name"]
        require(key not in libraries and kb["status"] in ("active", "archived"), "INVALID_KB")
        require(name == name.strip() and 0 < len(name) <= 255 and name.casefold() not in names
                and not re.search(r"[\x00-\x1f\x7f]", name)
                and len(kb["description"] or "") <= 5000, "REVIEW_KB_NAME_OR_DESCRIPTION")
        names.add(name.casefold())
        libraries.add(key)
    links = size = 0
    for doc in snapshot["documents"]:
        key, source = identifier(doc["id"]), identifier(doc["source_file_id"])
        require(key not in doc_ids and source not in files and doc["sha256"] not in digests,
                "DUPLICATE_DOCUMENT_OR_FILE")
        require(doc["storage_status"] == "available" and doc["mime_type"] == "application/pdf"
                and doc["bucket"] and doc["object_key"], "REVIEW_SOURCE_STORAGE")
        filename = doc["filename"]
        require(filename and filename == filename.strip() and len(filename) <= 512
                and Path(filename).suffix.lower() == ".pdf"
                and not re.search(r'[\\/"\x00-\x1f\x7f]', filename), "REVIEW_FILENAME")
        targets = doc["kb_ids"]
        require(set(targets) <= libraries and len(set(targets)) == len(targets), "INVALID_LINKS")
        require(targets, "UNLINKED_DOCUMENT_NEEDS_EXPLICIT_OWNERSHIP_PLAN")
        original(root, doc)
        doc_ids.add(key)
        files.add(source)
        digests.add(doc["sha256"])
        links += len(targets)
        size += doc["size_bytes"]
    counts = dict(libraries=len(libraries), files=len(files), documents=len(doc_ids),
                  links=links, bytes=size)
    require(all(snapshot["counts"][k] == v for k, v in counts.items()), "INCOMPLETE_SNAPSHOT")
    return counts


def changes(previous, current):
    """Counts only. Writes, deletion and reconciliation require separate approval."""
    result = {}
    for table in ("libraries", "documents"):
        old = {item["id"]: item for item in previous[table]}
        new = {item["id"]: item for item in current[table]}
        result[table] = dict(
            added=len(new.keys() - old.keys()),
            removed=len(old.keys() - new.keys()),
            changed=sum(old[key] != new[key] for key in old.keys() & new.keys()),
        )
    result["history_count_delta"] = {
        key: current["counts"][key] - previous["counts"][key]
        for key in ("runs", "artifacts")
    }
    return result


class Rehearsal:
    def __init__(self, client):
        self.client = client

    def call(self, method, path, status=200, binary=False, **kwargs):
        result = self.client.request(method, ORIGIN + "/api/v1" + path, **kwargs)
        require(result.status_code == status, f"API_STATUS_{result.status_code}")
        if status != 204:
            return result.content if binary else result.json()


def apply(api, snapshot, root, owner, record):
    session = api.call("GET", "/auth/session")
    require(session["principal_id"] == owner and session["role"] in ("SUPER_ADMIN", "ADMIN")
            and session["can_view_confidential"] is True, "OWNER_OR_CLEARANCE_MISMATCH")
    existing = api.call("GET", "/knowledge")
    require(existing == [] or isinstance(existing, dict) and existing.get("total") == 0,
            "REQUIRES_FRESH_REHEARSAL")
    if session["role"] == "SUPER_ADMIN":
        require(api.call("GET", "/v5/documents?limit=1")["total"] == 0, "EXISTING_DOCUMENTS")
    ids = {}
    for kb in snapshot["libraries"]:
        record("creating_library", old=kb["id"])
        item = api.call("POST", "/knowledge", 201, json={
            "name": kb["name"], "description": kb["description"],
            "visibility": "private", "confidentiality": True,
        })
        new = identifier(item["kb_id"])
        record("library", old=kb["id"], new=new, owner=owner)
        require(new not in ids.values() and item["owner_id"] == owner
                and item["visibility"] == "private" and item["confidential"] is True
                and item["state"] == "active" and item["name"] == kb["name"], "KB_MISMATCH")
        ids[kb["id"]] = new
    imported = set()
    links = defaultdict(set)
    for doc in snapshot["documents"]:
        targets = [ids[key] for key in doc["kb_ids"]]
        content = original(root, doc)
        record("uploading", old=doc["id"])
        item = api.call("POST", "/v5/documents", 201,
                        data={"kb_ids": targets, "confidential": "true",
                              "target_stage": "UPLOAD", "analyze_images": "false"},
                        files={"file": (doc["filename"], content, doc["mime_type"])})
        key, source = identifier(item["document_id"]), identifier(item["source_version_id"])
        record("document", old=doc["id"], new=key, source=source,
               old_file=doc["source_file_id"], libraries=targets)
        require(key not in imported and item["confidential"] is True
                and item["target_stage"] == "UPLOAD" and item["auto_started"] is False
                and item["run_id"] is None and sorted(item["kb_ids"]) == sorted(targets),
                "UNEXPECTED_UPLOAD")
        imported.add(key)
        path = "/v5/documents/" + key
        context = "?kb_id=" + targets[0]
        detail = api.call("GET", path + context)
        current = detail["current_source"]
        # The document detail API withholds the full KB list from non-SA users.
        visible = targets if session["role"] == "SUPER_ADMIN" else []
        require(detail["confidential"] is True and current["source_version_id"] == source
                and current["sha256"] == doc["sha256"] and current["revision"] == 1
                and current["filename"] == doc["filename"]
                and sorted(k["kb_id"] for k in detail["knowledge_bases"]) == sorted(visible),
                "DOCUMENT_MISMATCH")
        restored = api.call("GET", path + "/source-versions/" + source + "/content" + context,
                            binary=True)
        require(restored == content, "RESTORED_FILE_MISMATCH")
        for target in targets:
            links[target].add(key)
        record("verified", old=doc["id"], new=key, sha256=doc["sha256"])
    for kb in snapshot["libraries"]:
        target = ids[kb["id"]]
        expected = links[target]
        actual = []
        for start in range(0, max(1, len(expected)), 100):
            page = api.call("GET", f"/v5/kb/{target}/documents?limit=100&offset={start}")
            require(page["total"] == len(expected), "LINK_COUNT_MISMATCH")
            actual.extend(row["document_id"] for row in page["items"])
        require(sorted(actual) == sorted(expected), "LINK_ID_MISMATCH")
        path = "/knowledge/" + target
        item = api.call("GET", path)
        if kb["status"] == "archived":
            item = api.call("PATCH", path, json={"rev": item["rev"], "state": "archived"})
        require(item["state"] == kb["status"] and item["owner_id"] == owner
                and item["visibility"] == "private" and item["confidential"] is True,
                "FINAL_KB_STATE_MISMATCH")
    record("complete", libraries=len(ids), documents=len(imported))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("snapshot", type=Path)
    cli.add_argument("originals", type=Path)
    cli.add_argument("--rehearse", action="store_true")
    cli.add_argument("--snapshot-sha256")
    cli.add_argument("--owner")
    cli.add_argument("--ca", type=Path)
    cli.add_argument("--ledger", type=Path)
    cli.add_argument("--compare", type=Path, help="Earlier snapshot, offline only")
    args = cli.parse_args()
    raw = args.snapshot.read_bytes()
    snapshot = json.loads(raw)
    counts = validate(snapshot, args.originals)
    digest = sha256(raw).hexdigest()
    print(json.dumps(dict(counts, snapshot_sha256=digest)))
    if args.compare:
        require(not args.rehearse, "COMPARE_IS_OFFLINE_ONLY")
        previous = json.loads(args.compare.read_bytes())
        require(previous["schema"] == snapshot["schema"], "SCHEMA_MISMATCH")
        print(json.dumps(changes(previous, snapshot)))
        return
    if not args.rehearse:
        return
    require(args.snapshot_sha256 == digest and args.ca and args.ledger, "VERIFY_SNAPSHOT_CA_LEDGER")
    require(sys.stdin.isatty(), "INTERACTIVE_LOGIN_REQUIRED")
    warnings.simplefilter("error", GetPassWarning)
    owner = identifier(args.owner)
    import httpx
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.load_verify_locations(cafile=str(args.ca))
    os.umask(0o077)
    with args.ledger.open("x", encoding="utf-8") as log, httpx.Client(
        trust_env=False, verify=context, follow_redirects=False, timeout=120,
        headers={"Origin": ORIGIN, "X-CDP-CSRF": "1"},
    ) as client:
        def record(event, **fields):
            log.write(json.dumps(dict(event=event, **fields)) + "\n")
            log.flush()
            os.fsync(log.fileno())

        record("start", snapshot_sha256=digest, owner=owner)
        api = Rehearsal(client)
        api.call("POST", "/auth/login", 204, json={
            "employee_id": input("Employee ID: "), "password": getpass("Password: "),
        })
        try:
            apply(api, snapshot, args.originals, owner, record)
        finally:
            api.call("POST", "/auth/logout", 204)


if __name__ == "__main__":
    try:
        main()
    except Blocked as exc:
        raise SystemExit(str(exc)) from None
    except Exception as exc:
        raise SystemExit("Migration stopped: " + type(exc).__name__) from None
