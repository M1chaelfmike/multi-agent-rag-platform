"""Build-only transformation of the reviewed 0045 release image, without network I/O."""
from hashlib import sha256
from pathlib import Path
import re

# Canonical LF files in the clean release image. Refuse new role references or
# any changed input until a maintainer audits and updates the pinned manifest.
SOURCES = {
    "alembic/versions/20261213_0018_identity.py": "31449b82a2c55497f61cad9eb8c1359355ca1e6f7577dce91ab2151e10833e2d",
    "alembic/versions/20261213_0019_assets.py": "24e72a2a4af85e382cadc8a3372cd755c6bdbc4055fce2ca849a23fce3b55faa",
    "alembic/versions/20261213_0020_knowledge.py": "96565a89b1be7f5161e50c43dfc6fdf9c5a74886f9ea0693eab2bde475e59aa4",
    "alembic/versions/20261213_0021_document_policy.py": "30b4aab50b24a118cae17ee49daec7f319f4e1960c39d9441ae56e5ebd1d9f42",
    "alembic/versions/20261214_0022_processing.py": "6de0dfd0fe46438f6d3b3d9a430388229c1b7060b897868319ac83f76a3c8c99",
    "alembic/versions/20261214_0023_versions.py": "873c5caa43c31bd576064a210125027c8015e854f94584695b25debcfd79dc9d",
    "alembic/versions/20261214_0024_chunk_foundation.py": "d3b284980bdc7f2569ca602306bebeccfe7d31dcd12fc3434ee25f4c13edb164",
    "alembic/versions/20261215_0025_index_version_management.py": "ecad150413c272d7a510e572c39a809c12ae47cf1cbc2f1c4186ee1f1df6ec3d",
    "alembic/versions/20261215_0026_user_admin_management.py": "40cca8a25f6ef3f0335244a53f7629f4a83207cccf08af69dc7ff5d4f9cfddbe",
    "alembic/versions/20261215_0027_knowledge_base_completion.py": "97bded82aaf2621f5c84ae2142f75bc4321edee57fb9348ef3b96d2c19755793",
    "alembic/versions/20261215_0028_document_management.py": "a424f2691cdbbf328285cf0cb50e002fe32cd5cb60b01365136daf2307ffe182",
    "alembic/versions/20261215_0029_confidential_view_permission.py": "daa8856f4d640f3c1008591bc921216e223b9e22f0e5a0b7722d14ec7b1b2ac4",
    "alembic/versions/20261215_0030_document_deletion_completion.py": "c8f50ef54125838251dbfa6f9179e9477ad5219c3aea9c976e86df1c2b51358c",
    "alembic/versions/20261215_0031_document_update_worker.py": "6800bd9006f1afb340fd9043863008550b49623885ced8212b958eccbf41d2b0",
    "alembic/versions/20261216_0034_document_upload_foundation.py": "ec057a2d1c0726367e9b993526a8db403439b87129bfc8132cb54767675ae93c",
    "alembic/versions/20261217_0035_processing_pipeline_task_center.py": "e2cdfff8f8263fcd7ec4ea6251b4e390a3c0c9cd36a624e968a1a21a84dd8455",
    "alembic/versions/20261217_0037_document_link_retrieval.py": "d440d38a8c75421bda8f1575ed4fec2c0b604378302b3f11efbb27062a4f0950",
    "alembic/versions/20261218_0038_worker_runtime.py": "db73c54de4e0b115a6a8cfaa56a0692c4c475652464636930bea6bbec8bf21b0",
    "alembic/versions/20261218_0039_chunk_input_evidence.py": "c6a281223d417a851ea6d4f7efeb1b2b1983bcb4aff3c1cd9108ff7a143bfcad",
    "alembic/versions/20261218_0040_model_calls.py": "70d04d1bf82b5e439658c37d1493d96dfe10fc3c5c4f42592a30a0ff8a1925cb",
    "alembic/versions/20261218_0041_worker_document_scope.py": "eda4e7b6648474a6b8fb9e92e95503c174f785bcdb1659a3a1853e9f21ffc01e",
    "alembic/versions/20261219_0042_lexical.py": "95182db49543eeeebffcfe5061df3e03eda79f01c6671012eef4178e9a171893",
    "alembic/versions/20261219_0043_workflow.py": "2dd5947c057dc95a029e8a08219a9485f590e423e95735ecaf4f7198fef945ca",
    "alembic/versions/20261220_0045_document_ai.py": "6d97b6eb6dfe31943dc403bf4a75659412819dd98e4d2848da5c8a48e12b29ba",
    "app/db/bootstrap_schema.json": "b1d279f2956ce920ae08bbe54f6f1c1f9c02642500cc2f1d48da3f9dc118f511",
    "app/db/bootstrap_store.py": "c294e189dcedcc92b055518fc34abea6c6c9a96c075b20d9985edc620d723721",
    "app/db/bootstrap_v5.py": "ffc4d36669fcb21418bd473e1337618fe53cfeb6e52a4f0b61f57c886cb07427",
    "app/db/worker_acl_0038.py": "ef272cf6c6475c4afcfe065027225a94ed24a5b2881fa96061d0e48bce729391",
    "deploy/guard.py": "2be12046d9a1b12b40d8bde38ccdd365540d12d727e124be91944accd5f5c1d6",
    "deploy/init_v5_worker.sql": "610ca22a0d7dcc525c994aeac880278d6c88cb98059987e18dc59e7389473030",
    "deploy/maintenance.py": "85992c8238784b96ebaff5c47561c2d459de109212039687859f3efd3ae06817"
}
ROLE = re.compile(rb"\bcdp_v5_(app|worker|migrator)\b")
RELEASE_SCHEMA = b"86c984ab14551f41bfd01e7dc0ebc9a23bdc251a7dc5ec30d31ed1d9b1dda58a"
DEV_SCHEMA = b"189d61514293013b171a181299c1f1ac26dcfb4170e05c5485415ad1f0288a1c"
AGENT_SCHEMA = b"15b0db5eac62c8d6e16383e3c22629659b7fa3ed3cfd6e4823a40b649cb8b87b"
AGENT_DEV_SCHEMA = b"d18ce1d16128dbfcb989d911f158de62ef487a6319ffddfebe39f8cd0087adbc"
PREVIOUS_SCHEMA = b"c2915ce3531f60c2271480482e1ea113ef68217ecb0cf9021a1675024191b7f5"
PREVIOUS_DEV_SCHEMA = b"ac628ad85c5a95acf26c41e4d3ff642f41635e4a45ef37cd000ee201bfbcb384"
LEXICAL_SCHEMA = b"95b95e34faf4fc0227181f250a5a26ad1e6530e09f8af9022cdefb292e70b0d7"
# Derived once from the verified PG17 0042 signature with the RLS role names
# substituted. The runtime still validates the full signature and exact ACLs.
LEXICAL_DEV_SCHEMA = b"6f81d33229e389818d0ba29af3cb7913af65a78563603ca558e028b0de0a61a4"


def transform(name, source):
    data = source.replace(b"\r\n", b"\n")
    if sha256(data).hexdigest() != SOURCES.get(name):
        raise ValueError("UNREVIEWED_SOURCE " + name)
    result = ROLE.sub(rb"cdp_dev_\1", data)
    if name == "app/db/bootstrap_schema.json":
        result = (result.replace(RELEASE_SCHEMA, DEV_SCHEMA).replace(PREVIOUS_SCHEMA, PREVIOUS_DEV_SCHEMA)
                  .replace(AGENT_SCHEMA, AGENT_DEV_SCHEMA).replace(LEXICAL_SCHEMA, LEXICAL_DEV_SCHEMA))
    elif name == "app/db/bootstrap_store.py":
        result = result.replace(b'if _DEPLOYMENT not in {"development", "production"}:',
                                b'if _DEPLOYMENT != "development":')
    elif name == "deploy/init_v5_worker.sql":
        result = result.replace(b"NOT IN ('cdp_v5_dev','cdp_v5_prod','cdp_v5_s6_check')",
                                b"<> 'cdp_v5_dev'")
    elif name == "deploy/maintenance.py":
        result = result.replace(b'if V5_PRODUCTION else os.environ["V5_PG_PASSWORD"]', b'')
    if result == data or ROLE.search(result):
        raise ValueError("INCOMPLETE_SUBSTITUTION " + name)
    return result


def prepare(root):
    if (root / ".git").exists() or not (root / "deploy/init_v5_worker.sql").is_file():
        raise ValueError("RELEASE_IMAGE_LAYOUT_REQUIRED")
    files = {name: root / name for name in SOURCES}
    for folder in ("app", "deploy", "alembic", "scripts"):
        for path in (root / folder).rglob("*"):
            if path.suffix not in {".py", ".sql"} or path == root / "deploy/dev_image.py":
                continue
            if path.relative_to(root).as_posix() not in files and ROLE.search(path.read_bytes()):
                raise ValueError("UNKNOWN_ROLE_REFERENCE " + path.name)
    if any(path.resolve() != path or not path.is_file() for path in files.values()):
        raise ValueError("INVALID_RELEASE_LAYOUT")
    return {path: transform(name, path.read_bytes()) for name, path in files.items()}


if __name__ == "__main__":
    if Path(__file__).resolve() != Path("/app/deploy/dev_image.py"):
        raise SystemExit("Only run inside the derived dev image build")
    changes = prepare(Path("/app"))
    for destination, payload in changes.items():
        destination.write_bytes(payload)
        if destination.read_bytes() != payload:
            raise SystemExit("IMAGE_WRITE_FAILED")
    print("Development role substitution verified", len(changes))
