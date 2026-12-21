"""Synthetic-only acceptance for a new, internal Docker release project.

Run in disposable app-image clients without published ports or a Docker socket.
The storage client uses only the new project's infra network and fresh MinIO.
The interactive client shares the new frontend's network namespace, and only
connects to its loopback HTTPS listener. Mount the trial UI public certificate
and disposable secrets individually, read-only, at the paths below. Create the
test account first via the official interactive init-super-admin command.
No snapshots, real accounts, external URLs, model jobs or token files accepted.
"""
from __future__ import annotations

import argparse
from getpass import GetPassWarning, getpass
from hashlib import sha256
import json
from pathlib import Path
import ssl
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4
import warnings

if __package__:
    from . import migrate
else:
    import migrate


BUCKETS = {key + "_bucket": "cdp-trial-" + key for key in ("originals", "assets", "artifacts")}
ENDPOINT = "objects:9000"
ACCOUNT = "synthetic-uploader"
LIMITED = Path("/trial/limited")
ROOT = Path("/trial/root")
CERT = Path("/trial/ui.crt")
EMPLOYEE = "migration-fixture"
STORE = "/settings/infrastructure-runtime/minio"


def prepare_store():
    from minio import Minio
    from minio.credentials import StaticProvider
    from minio.minioadmin import MinioAdmin

    admin_secret = ROOT.read_text().strip()
    admin = Minio(ENDPOINT, "synthetic-admin", admin_secret, secure=False)
    migrate.require(not admin.list_buckets(), "FRESH_MINIO_REQUIRED")
    for bucket in (*BUCKETS.values(), "cdp-trial-denied"):
        admin.make_bucket(bucket)
    iam = MinioAdmin(endpoint=ENDPOINT, credentials=StaticProvider("synthetic-admin", admin_secret),
                     secure=False)
    resources = ["arn:aws:s3:::" + name for name in BUCKETS.values()]
    iam.user_add(ACCOUNT, LIMITED.read_text().strip())
    iam.policy_add("synthetic-uploads", policy={"Version": "2012-10-17", "Statement": [
        {"Effect": "Allow", "Action": ["s3:ListBucket", "s3:GetBucketLocation"],
         "Resource": resources},
        {"Effect": "Allow", "Action": ["s3:GetObject", "s3:PutObject", "s3:DeleteObject"],
         "Resource": [resource + "/*" for resource in resources]},
    ]})
    iam.attach_policy(policies=["synthetic-uploads"], user=ACCOUNT)


def verify_store():
    from minio import Minio
    from minio.error import S3Error

    objects = Minio(ENDPOINT, ACCOUNT, LIMITED.read_text().strip(), secure=False)
    for bucket in BUCKETS.values():
        migrate.require(objects.bucket_exists(bucket), "MISSING_TRIAL_BUCKET")
    try:
        list(objects.list_objects("cdp-trial-denied"))
    except S3Error as exc:
        migrate.require(exc.code == "AccessDenied", "UNEXPECTED_DENIAL")
    else:
        raise migrate.Blocked("CROSS_BUCKET_ACCESS")
    counts = {key: len(list(objects.list_objects(bucket, recursive=True)))
              for key, bucket in BUCKETS.items()}
    print(json.dumps(dict(cross_bucket="AccessDenied", **counts)), flush=True)
    return counts


def snapshot(root):
    import pymupdf

    libraries = [dict(id=str(uuid4()), name=f"Fixture {state}", description=None, status=state)
                 for state in ("active", "archived")]
    documents = []
    for n, targets in enumerate((libraries, libraries[:1]), 1):
        with pymupdf.open() as pdf:
            pdf.new_page().insert_text((50, 75), f"Synthetic migration fixture {n} {uuid4()}")
            data = pdf.tobytes()
        digest = sha256(data).hexdigest()
        with (root / digest).open("xb") as stream:
            stream.write(data)
        documents.append(dict(id=str(uuid4()), source_file_id=str(uuid4()), sha256=digest,
                              filename=f"合成-{n}.pdf", size_bytes=len(data), mime_type="application/pdf",
                              storage_status="available", bucket="fixture", object_key=digest,
                              kb_ids=[k["id"] for k in targets]))
    counts = dict(libraries=2, files=2, documents=2, links=3,
                  bytes=sum(d["size_bytes"] for d in documents), runs=0, artifacts=0)
    return dict(schema="20261212_0017", libraries=libraries, documents=documents, counts=counts)


def configure(api):
    current = api.call("GET", STORE)
    migrate.require(current["revision"] == 0, "EXISTING_STORE_CONFIG")
    draft = dict(expected_revision=0, settings=dict(enabled=True, endpoint="http://" + ENDPOINT, **BUCKETS),
                 credentials={key: dict(action="REPLACE", value=value)
                              for key, value in (("access_key", ACCOUNT), ("secret_key", LIMITED.read_text().strip()))})
    proof = api.call("POST", STORE + "/test", json=draft)
    migrate.require(not proof.get("missing"), "BUCKETS_NOT_READY")
    saved = api.call("PUT", STORE, json=dict(**draft, proof=proof["proof"]))
    migrate.require(saved["revision"] == 1, "CONFIG_WRITE_MISMATCH")
    api.call("POST", STORE + "/test-current")
    print("PASS scoped MinIO revision 1, live probe", flush=True)


def run_import(api, root):
    identity = api.call("GET", "/auth/session")
    migrate.require(identity["employee_id"] == EMPLOYEE and identity["role"] == "SUPER_ADMIN"
                    and identity["can_view_confidential"] is True, "TRIAL_ACCOUNT_REQUIRED")
    owner = migrate.identifier(identity["principal_id"])
    migrate.require(api.call("GET", "/v5/documents?limit=1")["total"] == 0, "EXISTING_DOCUMENTS")
    libraries = api.call("GET", "/knowledge")
    migrate.require(libraries == [] or isinstance(libraries, dict) and libraries.get("total") == 0,
                    "EXISTING_LIBRARIES")
    fixture = snapshot(root)
    counts = migrate.validate(fixture, root)
    print(json.dumps(counts), flush=True)
    configure(api)
    events = []

    def record(event, **fields):
        events.append(dict(event=event, **fields))
        print(event, flush=True)

    migrate.apply(api, fixture, root, owner, record)
    migrate.require(events[-1]["event"] == "complete" and
                    {r["sha256"] for r in events if r["event"] == "verified"}
                    == {doc["sha256"] for doc in fixture["documents"]}, "INCOMPLETE_IMPORT")
    migrate.require(api.call("GET", "/v5/documents?limit=1")["total"] == 2, "UNEXPECTED_TOTAL")
    try:
        migrate.apply(api, fixture, root, owner, record)
    except migrate.Blocked as exc:
        migrate.require(str(exc) == "REQUIRES_FRESH_REHEARSAL", "UNEXPECTED_REPLAY_FAILURE")
    else:
        raise migrate.Blocked("REPLAY_ACCEPTED")
    print("PASS two confidential PDFs, three links, one archive, source bytes, replay refused", flush=True)


def interactive():
    import httpx

    migrate.require(sys.stdin.isatty() and not ROOT.exists(), "ISOLATED_TERMINAL_REQUIRED")
    warnings.simplefilter("error", GetPassWarning)

    class InternalTLS(httpx.HTTPTransport):
        def handle_request(self, request):
            # Map only the public trial port to its unpublished TLS listener.
            # Retain the public Host, Origin, path, and normal cookie checks.
            migrate.require(str(request.url).startswith(migrate.ORIGIN + "/api/v1/")
                            and request.headers["host"] == "127.0.0.1:38181", "TRIAL_ORIGIN_ONLY")
            request.url = request.url.copy_with(port=8443)
            return super().handle_request(request)

    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    tls.load_verify_locations(cafile=str(CERT))
    with TemporaryDirectory() as temp, httpx.Client(
        transport=InternalTLS(verify=tls, trust_env=False), trust_env=False, follow_redirects=False,
        timeout=60, headers={"Origin": migrate.ORIGIN, "X-CDP-CSRF": "1"},
    ) as client:
        api = migrate.Rehearsal(client)
        api.call("POST", "/auth/login", 204, json=dict(employee_id=EMPLOYEE, password=getpass("Trial password: ")))
        try:
            run_import(api, Path(temp))
        finally:
            api.call("POST", "/auth/logout", 204)
        migrate.require(client.get(migrate.ORIGIN + "/api/v1/auth/session").status_code == 401, "LOGOUT_FAILED")
        print("PASS logged out", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare-store", "verify-store", "import"])
    args = parser.parse_args()
    if args.action == "import":
        interactive()
    else:
        if args.action == "prepare-store":
            prepare_store()
        counts = verify_store()
        expected = 2 if args.action == "verify-store" else 0
        migrate.require(counts == dict(originals_bucket=expected, assets_bucket=0, artifacts_bucket=0),
                        "UNEXPECTED_OBJECT_COUNTS")


if __name__ == "__main__":
    try:
        main()
    except migrate.Blocked as exc:
        raise SystemExit(str(exc)) from None
    except Exception as exc:
        raise SystemExit("TRIAL_FAILED_" + type(exc).__name__) from None
