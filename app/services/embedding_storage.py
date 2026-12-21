"""One sealed AV object contains the entire manifest and its ordered shards."""
from hashlib import sha256
from uuid import UUID, uuid4
from zipfile import BadZipFile

from anyio import to_thread
from sqlalchemy import text

from app.repositories import versions
from app.services.asset_storage import Unavailable
from app.services.embedding_contract import REVISION, artifact_fp, canonical
from app.services.embedding_mock import validate_bundle
from app.services.parse_bundle import fingerprints
from app.services.processing import row, write


async def load(db, bundles, actor, spec, aid):
    doc = UUID(spec["source"]["doc_id"])
    node = await versions.load(db, bundles, doc, actor, aid, "embedding", expected=spec)
    detail = await row(db, """SELECT * FROM v5_embeddings WHERE embedding_id=:aid
        AND doc_id=:d AND build_id=:b AND model_rev=:m AND dim=:dim FOR SHARE""",
        aid=aid, d=doc, b=UUID(spec["source"]["chunk_build_id"]), m=REVISION,
        dim=spec["options"]["dimension"])
    if (not detail or canonical(node.spec) != canonical(spec)
            or node.obj.producer.get("compute") != spec
            or node.obj.producer.get("mock_only") is not True):
        raise Unavailable
    producer = await row(db, """SELECT a.publication_digest FROM v5_stages s
        JOIN v5_attempts a ON a.attempt_id=s.winner_id
        JOIN v5_stage_artifacts e ON e.stage_id=s.stage_id
        WHERE s.stage_id=:s AND s.step='embedding_index' AND s.fp=:fp
        AND e.direction='input' AND e.slot='build/root' AND e.artifact_id=:b
        FOR SHARE OF s,a,e""", s=node.obj.producer_id, fp=sha256(canonical(spec)).digest(),
        b=detail.build_id)
    if not producer or producer.publication_digest.hex() != artifact_fp(spec, detail.manifest_sha):
        raise Unavailable
    await to_thread.run_sync(validate_bundle, spec, node.data, detail.manifest_sha)
    node.proof.check()
    return node, detail.manifest_sha


async def compatible(db, bundles, actor, spec, service):
    ids = await db.scalars(text("""SELECT v.artifact_id FROM v5_artifacts v
        JOIN v5_stages s ON s.stage_id=v.producer_id JOIN v5_runs r USING(run_id)
        WHERE v.reuse_scope_type='document' AND v.reuse_scope_key=:d AND r.actor_id=:u
        AND r.service_id=:svc AND r.service_epoch=:epoch AND v.kind='embedding' AND v.slot='root'
        AND v.input_fp=:i AND v.config_fp=:c AND v.model_fp=:m AND v.implementation_rev=:impl
        AND v.schema_rev=:schema AND v.state='verified'
        ORDER BY v.verified_at DESC,v.artifact_id FOR SHARE OF v,s,r"""),
        dict(d=UUID(spec["source"]["doc_id"]), u=actor, svc=service.principal_id,
             epoch=service.auth_epoch, **fingerprints(spec)))
    for aid in ids:
        try:
            return await load(db, bundles, actor, spec, aid)
        except (BadZipFile, ValueError, KeyError, TypeError, Unavailable, OSError):
            continue


async def protect(db, run, node):
    await write(db, """INSERT INTO pins(pin_id,run_id,object_id,generation,purpose)
        VALUES(:p,:r,:o,:g,'input')""", p=uuid4(), r=run, o=node.obj.object_id, g=node.obj.generation)


async def persist(db, bundles, claim, spec, raw, manifest_sha):
    doc = UUID(spec["source"]["doc_id"])
    aid, oid = uuid4(), uuid4()
    generation = await db.scalar(text("SELECT nextval('storage_generation')"))
    key = f"{claim.namespace}/{oid.hex}.{generation}.zip"
    obj = await row(db, """INSERT INTO stored_objects(object_id,generation,backend,object_key,
        object_version,checksum,size,state,attempt_id)
        VALUES(:o,:g,'local',:k,:v,:sha,:size,'staged',:a) RETURNING *""",
        o=oid, g=generation, k=key, v=str(generation), sha=sha256(raw).digest(),
        size=len(raw), a=claim.attempt)
    path = bundles.path(key)
    if path.exists():
        raise Unavailable
    try:
        await to_thread.run_sync(bundles.seal, key, raw)
        data, proof = await to_thread.run_sync(versions.read, bundles, obj)
        await to_thread.run_sync(validate_bundle, spec, data, manifest_sha)
        proof.check()
        node = versions.Node(aid, spec, data, obj, proof)
        await versions.register(db, claim, doc, node)
        await write(db, """INSERT INTO v5_embeddings(embedding_id,doc_id,build_id,model_rev,dim,manifest_sha)
            VALUES(:aid,:d,:b,:m,:dim,:sha)""", aid=aid, d=doc, b=UUID(spec["source"]["chunk_build_id"]),
            m=REVISION, dim=spec["options"]["dimension"], sha=manifest_sha)
        return node
    except BaseException:
        # Only pre-registration failure is unambiguous. Never delete on uncertain commit.
        if path.exists():
            path.chmod(0o600)
            path.unlink()
        raise
