"""Resolve a pinned S7.4 input without invoking the mock generator or validator."""
from dataclasses import dataclass
from types import SimpleNamespace
from uuid import UUID

from anyio import to_thread
from hashlib import sha256
from sqlalchemy import select, text

from app.services import retrieval_text
from app.models.identity import Principal
from app.models.knowledge import KBDocument, KnowledgeBase
from app.repositories import versions
from app.services import embedding_real_contract as provider_contract
from app.services.authorization import ResourcePredicates
from app.services.dense_contract import InvalidDense, Payload
from app.services.dense_verify import unpack
from app.services.embedding_contract import REVISION, Space, artifact_fp, canonical, computation
from app.services.parse_bundle import digest
from app.services.processing import row
from app.services.processing_worker import Lost


@dataclass(frozen=True)
class Request:
    kb: UUID
    doc: UUID
    embedding: UUID
    actor: UUID
    service: UUID
    key: str


@dataclass(frozen=True)
class Source:
    node: versions.Node
    payload: Payload
    snapshot: dict


async def authorize(db, request, *, exclusive=False):
    people = {p.principal_id: p for p in await db.scalars(select(Principal).where(
        Principal.principal_id.in_([request.actor, request.service])
    ).order_by(Principal.principal_id).with_for_update(read=True))}
    actor, service = people.get(request.actor), people.get(request.service)
    if (not actor or not service or actor.status != "active" or service.status != "active"
            or actor.kind != "user" or service.kind != "service" or service.issuer != "internal"
            or service.subject != "mineru-" + request.service.hex):
        raise Lost
    kb = await db.scalar(select(KnowledgeBase).filter_by(kb_id=request.kb).with_for_update(read=True))
    doc = await db.scalar(select(KBDocument).filter_by(kb_document_id=request.doc, kb_id=request.kb)
                          .where(ResourcePredicates(request.actor).document("process", "reuse"))
                          .with_for_update(read=not exclusive))
    if not kb or not doc or doc.target_run_id:
        raise Lost
    return doc, dict(kb_id=str(request.kb), doc_id=str(request.doc), content_id=str(doc.content_id),
                     actor_id=str(request.actor), service_id=str(request.service),
                     actor_epoch=actor.auth_epoch, service_epoch=service.auth_epoch,
                     binding_rev=kb.binding_rev, config_rev=kb.config_rev,
                     space_generation=kb.active_generation, metadata_rev=doc.metadata_rev,
                     kb_epoch=kb.policy_epoch, doc_epoch=doc.policy_epoch)


async def load(db, bundles, request, authority, database):
    node = await versions.load(db, bundles, request.doc, request.actor, request.embedding, "embedding")
    detail = await row(db, """SELECT e.*,b.count AS chunk_count,v.sha AS artifact_sha,a.publication_digest,s.fp
        FROM v5_embeddings e JOIN v5_chunk_builds b USING(doc_id,build_id)
        JOIN v5_artifacts v ON v.artifact_id=b.build_id AND v.doc_id=b.doc_id
        JOIN v5_stages s ON s.stage_id=:stage AND s.doc_id=e.doc_id
        JOIN v5_runs r ON r.run_id=s.run_id
        JOIN v5_attempts a ON a.attempt_id=s.winner_id AND a.stage_id=s.stage_id
        JOIN v5_stage_artifacts i ON i.stage_id=s.stage_id AND i.artifact_id=b.build_id
        WHERE e.embedding_id=:aid AND e.doc_id=:doc AND v.kind='build' AND v.state='verified'
        AND s.step='embedding_index' AND i.direction='input' AND i.slot='build/root'
        AND r.service_id=:service AND r.service_epoch=:epoch AND r.content_id=:content
        FOR SHARE OF e,b,v,s,r,a,i""", stage=node.obj.producer_id, aid=request.embedding,
        doc=request.doc, service=request.service, epoch=authority["service_epoch"],
        content=UUID(authority["content_id"]))
    if (not detail
            or detail.model_rev not in (REVISION, provider_contract.REVISION)
            or detail.publication_digest is None
            or len(bytes(detail.publication_digest)) != 32):
        raise InvalidDense("unavailable embedding artifact")
    chunks = (await db.execute(text("""SELECT build_id,chunk_id,seq,sha,text,metadata AS metadata_json FROM v5_chunks
        WHERE build_id=:build ORDER BY seq FOR SHARE"""), {"build": detail.build_id})).all()
    try:
        options = node.spec["options"]
        if not isinstance(options, dict):
            raise TypeError
        build = SimpleNamespace(build_id=detail.build_id, doc_id=detail.doc_id,
                                count=detail.chunk_count, artifact_sha=detail.artifact_sha)
        producer = node.obj.producer
        if producer.get("mock_only") is True:
            if detail.model_rev != REVISION:
                raise InvalidDense("mock producer model revision mismatch")
            space = Space(
                detail.dim,
                authority["binding_rev"],
                options["shard_size"],
                options["metric"],
            )
            spec = computation(build, chunks, space, retrieval_text.version_of({"compute": node.spec}))
            if (canonical(node.spec) != canonical(spec) or digest(spec) != detail.fp
                    or canonical(producer["compute"]) != canonical(spec)
                    or detail.publication_digest.hex() != artifact_fp(spec, detail.manifest_sha)):
                raise InvalidDense("producer or build mismatch")
            payload = await to_thread.run_sync(unpack, spec, node.data, detail.manifest_sha)
            snapshot = dict(
                kind="cdp-dense/1", authority=authority, database=database,
                embedding_id=str(request.embedding), compute=spec, mock_only=True,
                manifest_sha=detail.manifest_sha.hex(), object_id=str(node.obj.object_id),
                object_generation=node.obj.generation, checksum=node.obj.checksum.hex(),
            )
        elif (producer.get("provider_backed") is True
              and producer.get("reusable") is False):
            if detail.model_rev != provider_contract.REVISION:
                raise InvalidDense("provider producer model revision mismatch")
            space = provider_contract.Space(
                detail.dim,
                authority["binding_rev"],
                options["shard_size"],
                options["metric"],
            )
            spec = provider_contract.computation(build, chunks, space, retrieval_text.version_of({"compute": node.spec}))
            if (canonical(node.spec) != canonical(spec) or digest(spec) != detail.fp
                    or canonical(producer["compute"]) != canonical(spec)
                    or detail.publication_digest.hex()
                    != provider_contract.artifact_fp(spec, detail.manifest_sha)):
                raise InvalidDense("producer or build mismatch")
            await to_thread.run_sync(
                provider_contract.validate_bundle, spec, node.data, detail.manifest_sha,
            )
            header, parts = await to_thread.run_sync(
                provider_contract.unpack, spec, node.data, detail.manifest_sha,
            )
            if sha256(header).digest() != detail.manifest_sha:
                raise InvalidDense("provider manifest mismatch")
            payload = Payload(spec, detail.manifest_sha, parts)
            snapshot = dict(
                kind="cdp-dense/1", authority=authority, database=database,
                embedding_id=str(request.embedding), compute=spec,
                provider_backed=True, reusable=False,
                manifest_sha=detail.manifest_sha.hex(), object_id=str(node.obj.object_id),
                object_generation=node.obj.generation, checksum=node.obj.checksum.hex(),
            )
        else:
            raise InvalidDense("unavailable embedding producer contract")
    except InvalidDense:
        raise
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError) as exc:
        raise InvalidDense("inconsistent embedding identity") from exc
    node.proof.check()
    return Source(node, payload, snapshot)
