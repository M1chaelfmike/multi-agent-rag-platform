"""Persist provider-minted vectors through the existing immutable Artifact store."""
from hashlib import sha256
from uuid import UUID

from anyio import to_thread
from sqlalchemy import text

from app.repositories import versions
from app.services import embedding_real_contract as contract
from app.services.asset_storage import Unavailable
from app.services.parse_bundle import LIMIT
from app.services.processing import row, write


async def load(db, bundles, actor_id, embedding_id, spec):
    doc = UUID(spec["source"]["doc_id"])
    node = await versions.load(
        db,
        bundles,
        doc,
        actor_id,
        embedding_id,
        "embedding",
        expected=spec,
    )
    detail = await row(
        db,
        """SELECT * FROM v5_embeddings
        WHERE embedding_id=:embedding AND doc_id=:doc AND build_id=:build
          AND model_rev=:revision AND dim=:dimension FOR SHARE""",
        embedding=embedding_id,
        doc=doc,
        build=UUID(spec["source"]["chunk_build_id"]),
        revision=contract.REVISION,
        dimension=spec["options"]["dimension"],
    )
    if (
        not detail
        or node.obj.producer.get("compute") != spec
        or node.obj.producer.get("provider_backed") is not True
        or node.obj.producer.get("reusable") is not False
    ):
        raise Unavailable
    header, payloads = await to_thread.run_sync(
        contract.unpack, spec, node.data, detail.manifest_sha
    )
    await to_thread.run_sync(
        contract.validate_bundle, spec, node.data, detail.manifest_sha
    )
    if sha256(header).digest() != detail.manifest_sha:
        raise Unavailable
    node.proof.check()
    return node, detail.manifest_sha, payloads


async def persist(db, bundles, claim, spec, payloads, *, artifact_id, object_id):
    """Seal the canonical archive, register its Artifact, and create the Embedding row."""
    header = contract.manifest(spec, payloads)
    manifest_sha = sha256(header).digest()
    await to_thread.run_sync(contract.validate, spec, header, payloads, manifest_sha)
    raw = contract.pack(header, payloads)
    if len(raw) > LIMIT or sum(len(part) for part in payloads) > LIMIT:
        raise ValueError("provider artifact exceeds object limit")

    doc = UUID(spec["source"]["doc_id"])
    generation = await db.scalar(text("SELECT nextval('storage_generation')"))
    key = f"{claim.namespace}/{object_id.hex}.{generation}.zip"
    backend = "minio" if bundles.remote_available() else "local"
    obj = await row(
        db,
        """INSERT INTO stored_objects(object_id,generation,backend,object_key,
        object_version,checksum,size,state,attempt_id)
        VALUES(:object,:generation,:backend,:key,:version,:checksum,:size,
               'staged',:attempt) RETURNING *""",
        object=object_id,
        generation=generation,
        backend=backend,
        key=key,
        version=str(generation),
        checksum=sha256(raw).digest(),
        size=len(raw),
        attempt=claim.attempt,
    )
    if backend == "local":
        path = bundles.path(key)
        if path.exists():
            raise Unavailable
    await to_thread.run_sync(
        lambda: bundles.seal(key, raw, backend=backend),
    )
    data, proof = await to_thread.run_sync(versions.read, bundles, obj)
    await to_thread.run_sync(contract.validate_bundle, spec, data, manifest_sha)
    proof.check()
    node = versions.Node(artifact_id, spec, data, obj, proof)
    await versions.register(db, claim, doc, node)
    await write(
        db,
        """INSERT INTO v5_embeddings(embedding_id,doc_id,build_id,model_rev,
        dim,manifest_sha) VALUES(:embedding,:doc,:build,:revision,:dimension,:manifest)""",
        embedding=artifact_id,
        doc=doc,
        build=UUID(spec["source"]["chunk_build_id"]),
        revision=contract.REVISION,
        dimension=spec["options"]["dimension"],
        manifest=manifest_sha,
    )
    return node, manifest_sha, header
