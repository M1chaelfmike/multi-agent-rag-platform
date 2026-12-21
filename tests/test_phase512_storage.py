"""Offline safeguards. Full IAM/RBAC acceptance uses storage_trial.yaml."""
from argparse import Namespace
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
from uuid import uuid4

import pytest
from pydantic import SecretStr

from app.schemas.dynamic_configuration import ConfigurationError
from app.services.dense_contract import InvalidDense
from app.services.dense_milvus import MilvusDense
from app.services.document_deletion import _MILVUS_KEY
from app.services.infrastructure_clients import milvus_client
from app.services.milvus_filter import DenseScope
from deployment.release import storage as cli, storage_objects as s3, storage_vector as vector


ADMIN = {"minio": {"endpoint": "http://objects:9000"}, "milvus": {"endpoint": "http://vector:19530"}}


@pytest.mark.parametrize("env", ["prod", "dev"])
def test_production_and_development_names_are_exact_and_require_auth(env):
    database = "cdp_" + env
    service = MilvusDense("", database, client=object())
    suffix = "a" * 64
    scope = DenseScope(database=database, collection="d1_" + suffix, scope=suffix, kb_id=uuid4(),
                       doc_id=uuid4(), markdown_id=uuid4(), build_id=uuid4(), embedding_id=uuid4(),
                       attempt_id=uuid4(), generation=1, dimension=2, metric="cosine", chunk_count=1,
                       compute_fp=suffix, manifest_sha=suffix, space_fp=suffix)
    assert service.database == scope.database
    assert _MILVUS_KEY.fullmatch(f"cdp-dense/1/{database}/g1/{scope.collection}")
    for name in ("default", database + "_copy", "other", database.upper()):
        with pytest.raises(InvalidDense):
            MilvusDense("", name, client=object())
        with pytest.raises(InvalidDense):
            replace(scope, database=name)
        assert not _MILVUS_KEY.fullmatch(f"cdp-dense/1/{name}/g1/{scope.collection}")
    for credentials in ({}, {"token": SecretStr("  ")}):
        with pytest.raises(ConfigurationError, match="TOKEN_REQUIRED"):
            milvus_client(None, SimpleNamespace(database=database), credentials)


@pytest.mark.parametrize("env", ["prod", "dev", "backend"])
def test_policy_only_allows_designated_resources(env):
    policy = s3.policy(env)
    allowed = set(s3.buckets(env).values())
    assert len(allowed) == (1 if env == "backend" else 3)
    for entry in policy["Statement"]:
        assert entry["Effect"] == "Allow"
        assert {value.partition(":::")[2].split("/")[0] for value in entry["Resource"]} == allowed
        assert not {"s3:*", "s3:ListAllMyBuckets", "s3:DeleteBucket", "s3:PutBucketPolicy"} & set(entry["Action"])
    assert not set(vector.PRIVILEGES) & {"All", "CreateDatabase", "ManageOwnership", "DropDatabase"}
    assert set(s3.buckets("dev").values()).isdisjoint(s3.buckets("prod").values())


@pytest.mark.parametrize("field", ["database", "token", "endpoint", "assets_bucket", "access_key"])
def test_swapping_production_fields_blocks_dev_retirement(field):
    dev, prod = (cli.generate(env, ADMIN) for env in ("dev", "prod"))
    assert cli.check(dev, "dev", ADMIN) == dev
    key = "milvus" if field in dev["milvus"] else "minio"
    modified = deepcopy(dev)
    modified[key][field] = prod[key][field] if field != "endpoint" else "http://another:19530"
    with pytest.raises(cli.Blocked):
        cli.check(modified, "dev", ADMIN)
    with pytest.raises(cli.Blocked, match="DEV_ONLY"):
        cli.validate_options(Namespace(action="destroy-dev", env="prod", confirm="destroy-empty-cdp-dev",
                                       harden_fresh=False, peer=None))


def test_private_output_never_overwrites_or_accepts_shared_secret(tmp_path):
    path = tmp_path / "generated"
    tmp_path.chmod(0o700)
    original = cli.generate("dev", ADMIN)
    cli.write(path, original)
    path.chmod(0o600)
    with pytest.raises(FileExistsError):
        cli.write(path, cli.generate("prod", ADMIN))
    assert cli.read(path) == original
    path.chmod(0o644)
    with pytest.raises(cli.Blocked, match="PRIVATE_MODE"):
        cli.read(path)


@pytest.mark.parametrize("kind", ["versions", "markers", "multipart"])
def test_refuse_nonempty_space_including_version_history(kind):
    counts = dict(versions=0, markers=0, multipart=0)
    assert s3.empty({"owned": counts})
    counts[kind] += 1
    assert not s3.empty({"owned": counts})


def test_privileges_must_match_both_namespace_and_exact_role():
    cfg = cli.generate("dev", ADMIN)["milvus"]
    user, _, role = vector.account(cfg)
    grants = [dict(privilege=p, db_name=cfg["database"], object_name="*") for p in vector.PRIVILEGES]
    admin = SimpleNamespace(list_databases=lambda: [cfg["database"]],
                            describe_user=lambda name: dict(roles=(role,)) if name == user else {},
                            describe_role=lambda name, db_name: dict(privileges=grants))
    vector.audit(admin, cfg)
    grants[0]["db_name"] = "*"
    with pytest.raises(cli.Blocked, match="GRANT_MISMATCH"):
        vector.audit(admin, cfg)
