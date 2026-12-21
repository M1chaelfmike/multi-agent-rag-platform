"""S3 resource administration, never using the server's data directory."""
from __future__ import annotations

from io import BytesIO
import json
from secrets import token_hex
from urllib.parse import urlsplit

from minio import Minio
from minio.credentials import StaticProvider
from minio.error import S3Error
from minio.minioadmin import MinioAdmin

from .storage_vector import Blocked, require

BACKEND = "cdp-milvus-backend"
SLOTS = ("originals", "assets", "artifacts")


def buckets(env):
    if env == "backend":
        return {"bucket": BACKEND}
    require(env in {"prod", "dev"}, "UNKNOWN_SPACE")
    return {slot + "_bucket": f"cdp-{env}-{slot}" for slot in SLOTS}


def client(config):
    url = urlsplit(config["endpoint"])
    return Minio(url.netloc, config["access_key"], config["secret_key"],
                 secure=url.scheme == "https", region="us-east-1")


def management(config):
    url = urlsplit(config["endpoint"])
    provider = StaticProvider(config["access_key"], config["secret_key"])
    return MinioAdmin(endpoint=url.netloc, credentials=provider, secure=url.scheme == "https")


def policy(env):
    targets = ["arn:aws:s3:::" + name for name in buckets(env).values()]
    return {"Version": "2012-10-17", "Statement": [
        {"Effect": "Allow", "Action": ["s3:ListBucket", "s3:GetBucketLocation"],
         "Resource": targets},
        {"Effect": "Allow", "Action": ["s3:GetObject", "s3:PutObject", "s3:DeleteObject",
                                      "s3:AbortMultipartUpload", "s3:ListMultipartUploadParts"],
         "Resource": [name + "/*" for name in targets]},
    ]}


def vacant(admin, iam, env, config):
    account = config["access_key"]
    require(account not in json.loads(iam.user_list())
            and account not in json.loads(iam.policy_list()), "EXISTING_IAM")
    require(not any(admin.bucket_exists(n) for n in buckets(env).values()), "EXISTING_BUCKET")


def provision(admin, iam, env, config):
    vacant(admin, iam, env, config)
    for name in buckets(env).values():
        admin.make_bucket(name)
    account = config["access_key"]
    iam.policy_add(account, policy=policy(env))
    iam.user_add(account, config["secret_key"])
    iam.attach_policy(policies=[account], user=account)


def normalized(value):
    if isinstance(value, dict):
        return tuple(sorted((k, normalized(v)) for k, v in value.items()))
    if isinstance(value, list):
        return tuple(sorted(normalized(v) for v in value))
    return value


def audit(iam, env, config):
    account = config["access_key"]
    user = json.loads(iam.user_info(account))
    require(user.get("policyName") == account and user["status"] == "enabled"
            and not user.get("memberOf"), "MINIO_IDENTITY_MISMATCH")
    actual = json.loads(iam.policy_list())[account]
    require(normalized(actual) == normalized(policy(env)), "MINIO_POLICY_MISMATCH")


def inventory(admin, env):
    result = {}
    for bucket in buckets(env).values():
        versioning = admin.get_bucket_versioning(bucket)
        lifecycle = admin.get_bucket_lifecycle(bucket)
        versions = markers = multipart = 0
        for item in admin.list_objects(bucket, recursive=True, include_version=True):
            if item.is_delete_marker:
                markers += 1
            else:
                versions += 1
        key = upload = None
        while True:
            page = admin._list_multipart_uploads(bucket, key_marker=key, upload_id_marker=upload)
            multipart += len(page.uploads)
            if not page.is_truncated:
                break
            key, upload = page.next_key_marker, page.next_upload_id_marker
        result[bucket] = dict(versioning=versioning.status or "unset", lifecycle=bool(lifecycle),
                              versions=versions, markers=markers, multipart=multipart)
    return result


def empty(status):
    return all(not any(row[k] for k in ("versions", "markers", "multipart"))
               for row in status.values())


def deny_peer_listing(config, peer_env):
    scoped = client(config)
    for bucket in buckets(peer_env).values():
        try:
            next(iter(scoped.list_objects(bucket)), None)
        except S3Error as exc:
            require(exc.code == "AccessDenied", "UNCONFIRMED_LIST_DENIAL")
        else:
            raise Blocked("CROSS_BUCKET_LIST")


def verify(config, env, peer=None):
    require(env != "backend", "BACKEND_USE_DEDICATED_HEALTH_CHECK")
    objects = client(config)
    other = client(peer) if peer else None
    for bucket in buckets(env).values():
        key = "cdp-permission-test/" + token_hex(24)
        value = token_hex(32).encode()
        require(not list(objects.list_objects(bucket, prefix=key)), "PROBE_COLLISION")
        objects.put_object(bucket, key, BytesIO(value), len(value))
        try:
            require(objects.stat_object(bucket, key).size == len(value), "MINIO_SIZE_MISMATCH")
            response = objects.get_object(bucket, key)
            try:
                require(response.read() == value, "MINIO_PROBE_MISMATCH")
            finally:
                response.close()
                response.release_conn()
            if other:
                for op in (lambda: other.stat_object(bucket, key),
                           lambda: other.put_object(bucket, key, BytesIO(value), len(value))):
                    try:
                        op()
                    except S3Error as exc:
                        require(exc.code == "AccessDenied", "UNCONFIRMED_BUCKET_DENIAL")
                    else:
                        raise Blocked("CROSS_BUCKET_ACCESS")
        finally:
            objects.remove_object(bucket, key)
        require(not list(objects.list_objects(bucket, prefix=key)), "MINIO_PROBE_REMAINS")


def destroy_empty_dev(admin, iam, config):
    require(empty(inventory(admin, "dev")), "NONEMPTY_DEV_BUCKET")
    audit(iam, "dev", config)
    account = config["access_key"]
    iam.detach_policy(policies=[account], user=account)
    iam.user_remove(account)
    iam.policy_remove(account)
    for name in buckets("dev").values():
        admin.remove_bucket(name)
