"""Manage only explicit CDP storage spaces, using private POSIX JSON files.

Run in a maintenance container with Python 3.11 and the release dependencies.
See storage.md. No command reads production credentials from the environment.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import re
from secrets import token_hex
import stat
import sys
from urllib.parse import urlsplit

from . import storage_objects as objects
from . import storage_vector as vectors
from .storage_vector import Blocked, require


def private(path):
    require(path.is_absolute() and path == path.resolve(), "ABSOLUTE_NO_LINKS_ONLY")
    metadata = path.stat()
    require(metadata.st_uid == os.geteuid() and not metadata.st_mode & 0o077, "CHECK_PRIVATE_MODE")
    return metadata


def read(path):
    meta = private(path)
    require(stat.S_ISREG(meta.st_mode) and meta.st_nlink == 1 and meta.st_size <= 16384, "PRIVATE_FILE_REQUIRED")
    return json.loads(path.read_bytes())


def write(path, record):
    private(path.parent)
    require(not path.is_symlink(), "PRIVATE_DIRECTORY_REQUIRED")
    with path.open("x", encoding="utf-8") as stream:
        json.dump(record, stream)
        stream.flush()
        os.fsync(stream.fileno())


def endpoint(value):
    url = urlsplit(value)
    require(url.scheme in ("http", "https") and url.hostname and url.port
            and not (url.username or url.password or url.query or url.fragment)
            and url.path in ("", "/") and "@" not in value and not any(c.isspace() for c in value),
            "ENDPOINT_ORIGIN_REQUIRED")
    return value


def generate(env, admin):
    s3 = dict(**objects.buckets(env), endpoint=endpoint(admin["minio"]["endpoint"]),
              access_key="cdp_" + env + "_" + token_hex(8), secret_key=token_hex(20))
    if env == "backend":
        return s3
    db = "cdp_" + env
    vector = dict(endpoint=endpoint(admin["milvus"]["endpoint"]), database=db,
                  token=db + "_" + token_hex(8) + ":" + token_hex(20))
    return dict(minio=s3, milvus=vector)


def check(config, env, admin):
    s3 = config if env == "backend" else config["minio"]
    names = objects.buckets(env)
    require(all(s3[k] == v for k, v in names.items())
            and set(s3) == {"endpoint", "access_key", "secret_key", *names}
            and s3["endpoint"] == endpoint(admin["minio"]["endpoint"])
            and re.fullmatch("cdp_" + env + "_[0-9a-f]{16}", s3["access_key"])
            and re.fullmatch("[0-9a-f]{40}", s3["secret_key"]), "CHECK_BUCKET_TARGET")
    if env != "backend":
        vector = config["milvus"]
        db = "cdp_" + env
        require(set(config) == {"minio", "milvus"} and set(vector) == {"endpoint", "database", "token"}
                and vector["database"] == db and vector["endpoint"] == endpoint(admin["milvus"]["endpoint"])
                and re.fullmatch(db + "_[0-9a-f]{16}:[0-9a-f]{40}", vector["token"]), "CHECK_VECTOR_TARGET")
    return config


def validate_options(args):
    if args.action in {"create-backend", "verify-backend"}:
        require(not (args.env or args.harden_fresh or args.peer or args.confirm), "BACKEND_ONLY")
        return "backend"
    require(args.env in {"prod", "dev"}, "SPACE_REQUIRED")
    require(not args.harden_fresh or (args.action == "create" and args.env == "prod"), "FRESH_PROD_ONLY")
    if args.action == "destroy-dev":
        require(args.env == "dev" and args.confirm == "destroy-empty-cdp-dev" and not args.peer, "DEV_ONLY")
    else:
        require(not args.confirm, "INVALID_CONFIRMATION")
    return args.env


def proceed(args):
    env = validate_options(args)
    admin = read(args.admin)
    endpoint(admin["minio"]["endpoint"])
    s3, iam = objects.client(admin["minio"]), objects.management(admin["minio"])
    creating = args.action in {"create", "create-backend"}
    if creating:
        private(args.storage.parent)
        require(not args.storage.exists() and not args.storage.is_symlink(), "OUTPUT_EXISTS_USE_VERIFY")
    config = check(generate(env, admin) if creating else read(args.storage), env, admin)
    if env == "backend":
        if creating:
            objects.vacant(s3, iam, env, config)
            write(args.storage, config)
            objects.provision(s3, iam, env, config)
        objects.audit(iam, env, config)
        require(objects.client(config).bucket_exists(objects.BACKEND), "BACKEND_NOT_ACCESSIBLE")
        print("PASS backend bucket IAM and access. No backend objects modified.")
        return

    store, vector = config["minio"], config["milvus"]
    peer = None
    if args.peer:
        peer_env = "prod" if env == "dev" else "dev"
        peer = check(read(args.peer), peer_env, admin)
        objects.audit(iam, peer_env, peer["minio"])

    with vectors.connect(admin["milvus"]) as root:
        if creating:
            objects.vacant(s3, iam, env, store)
            vectors.vacant(root, vector)
        vectors.check_instance(root, admin["milvus"], args.harden_fresh)
        if peer:
            vectors.audit(root, peer["milvus"])
        if creating:
            write(args.storage, config)
            objects.provision(s3, iam, env, store)
            vectors.provision(root, vector)
        objects.audit(iam, env, store)
        vectors.audit(root, vector)
        if peer:
            objects.deny_peer_listing(store, peer_env)
            print("PASS reverse bucket listing denied and both database grant sets exact.")
        before = objects.inventory(s3, env)
        print(json.dumps(before), flush=True)
        require(all(item["versioning"] == "unset" for item in before.values()), "CHECK_VERSIONED_BUCKET")
        with vectors.connect(admin["milvus"], vector["database"]) as database:
            count = len(database.list_collections())
            aliases = len(database.list_aliases()["aliases"])
        print(json.dumps(dict(collections=count, aliases=aliases)), flush=True)
        if creating or args.action == "destroy-dev" or args.empty:
            require(objects.empty(before) and count == aliases == 0, "SPACE_NOT_EMPTY")
        if args.action == "destroy-dev":
            with vectors.connect(vector, vector["database"]) as scoped:
                require(not scoped.list_collections(), "NONEMPTY_DEV_MILVUS")
            limited = objects.client(store)
            require(all(limited.bucket_exists(name) for name in objects.buckets(env).values()),
                    "DEV_BUCKET_IDENTITY_MISMATCH")
            vectors.destroy_empty_dev(root, vector)
            objects.destroy_empty_dev(s3, iam, store)
            objects.vacant(s3, iam, env, store)
            vectors.vacant(root, vector)
            print("PASS empty development storage removed.")
            return

        objects.verify(store, env, peer and peer["minio"])
        vectors.verify(admin["milvus"], vector, peer and peer["milvus"])
        require(objects.inventory(s3, env) == before, "BUCKET_INVENTORY_CHANGED")
        print("PASS scoped S3 and Milvus 3.0.3, anonymous rejected, temporary probes removed.")
        if peer:
            print("PASS peer read/write denied on all target buckets and target database.")


def main():
    logging.disable(logging.CRITICAL)
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("create", "verify", "destroy-dev", "create-backend", "verify-backend"))
    cli.add_argument("--env", choices=("prod", "dev"))
    cli.add_argument("--admin", type=Path, required=True)
    cli.add_argument("--storage", type=Path, required=True)
    cli.add_argument("--peer", type=Path)
    cli.add_argument("--harden-fresh", action="store_true")
    cli.add_argument("--empty", action="store_true")
    cli.add_argument("--confirm")
    try:
        proceed(cli.parse_args())
    except Blocked as exc:
        sys.exit(str(exc))
    except Exception as exc:
        sys.exit("STORAGE_CHECK_FAILED_" + type(exc).__name__)


if __name__ == "__main__":
    main()
