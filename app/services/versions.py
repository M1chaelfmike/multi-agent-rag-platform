"""S6 admission and document-authorized historical projections."""
import json
from uuid import UUID, uuid4

from sqlalchemy import text

from app.repositories import assets as sources, versions as repo
from app.repositories.assets import Conflict, Hidden
from app.schemas.knowledge import Revision
from app.schemas.versions import Candidates, History, Manuscript
from app.services.asset_storage import Unavailable
from app.services.knowledge import Knowledge
from app.services.parse_bundle import Bundles, digest
from app.services.processing import row, source_spec, supersede, write
from app.services.version_vision import VisionOptions


class Preview(Revision):
    pass


def required(version, preview=False):
    actions = []
    if version.state == "candidate" or preview:
        actions.append("preview")
    if version.state == "history":
        actions.append("history")
    return actions


async def replay_authority(api, doc, run, vision):
    snap = run.snapshot
    base = await repo.version(api.db, doc.kb_document_id, UUID(snap["input_version"]), api.actor)
    actions = required(base, snap["preview_only"])
    if actions:
        await api.document(doc.kb_id, doc.kb_document_id, *actions)
    await vision.current(api.db, doc, api.actor, run.service_id, snap["vision"], outbound=bool(snap["slots"]))


async def admit(api, kb, doc, plan, key, signature, service, vision, manifest, proof):
    db, actor, did = api.db, api.actor, doc.kb_document_id
    retry = None
    if plan.options.model_fields_set:
        raise Conflict
    if plan.mode == "retry":
        if plan.model_fields_set - {"target", "mode", "parent_id", "force"}:
            raise Conflict
        prior = await row(db, """SELECT snapshot FROM v5_runs WHERE target=2 AND run_id=:r AND doc_id=:d
            AND actor_id=:u AND run_state IN ('failed','cancelled','superseded')""",
            r=plan.parent_id, d=did, u=actor)
        if not prior:
            raise Conflict
        retry = prior.snapshot
    elif plan.parent_id:
        raise Conflict
    vid = UUID(retry["input_version"]) if retry else plan.version_id or doc.display_version_id
    if not vid:
        raise Conflict
    await supersede(db, doc, api.assets.grace)
    base = await repo.version(db, did, vid, actor)
    preview = retry["preview_only"] if retry else plan.preview_only
    actions = required(base, preview)
    if actions:
        await api.document(kb.kb_id, did, *actions)
    if not retry and (plan.mode == "vlm" or plan.image_ids) and not base.markdown_id:
        raise Conflict
    if not retry and not base.markdown_id and await row(db, """SELECT 1 FROM v5_versions v
            JOIN v5_runs r USING(run_id) WHERE v.doc_id=:d AND parse_id=:p AND r.actor_id=:u
            AND markdown_id IS NOT NULL AND v.state<>'retired' LIMIT 1""", d=did, p=base.parse_id, u=actor):
        raise Conflict
    original = await sources.lock_original(db, doc.content_id)
    original.document_source(did)
    graph = await repo.graph(db, Bundles(api.assets.store), base)
    if original.value != manifest or graph.root.spec["source"] != source_spec(original):
        raise Unavailable
    if retry:
        snap = dict(retry, force=retry["force"] or plan.force)
        if (snap["binding_rev"] != kb.binding_rev or snap["metadata_rev"] != doc.metadata_rev
                or snap["parse_id"] != str(base.parse_id)):
            raise Unavailable
    else:
        slots = list(graph.data)
        if plan.image_ids:
            selection = set(plan.image_ids)
            slots = [k for k, v in graph.images.items() if v.id in selection]
            if len(slots) != len(selection):
                raise Hidden
        try:
            config = VisionOptions.model_validate({**kb.settings.get("vision", {}),
                **(doc.overrides or {}).get("vision", {}), **plan.vision.model_dump(exclude_unset=True)})
        except (ValueError, TypeError):
            raise Conflict from None
        frozen, _, _ = await vision.resolve(db, config)
        snap = dict(compute=graph.root.spec, target=2, initial_mask=3 if base.markdown_id else 1,
                    steps=["vlm_markdown"], policy=1, config_rev=kb.config_rev, binding_rev=kb.binding_rev,
                    metadata_rev=doc.metadata_rev, force=plan.force, input_version=str(vid),
                    parent_markdown=str(base.markdown_id) if base.markdown_id else None,
                    parse_id=str(base.parse_id), slots=slots, vision=frozen, preview_only=preview)
    await vision.current(db, doc, actor, service.principal_id, snap["vision"], outbound=bool(snap["slots"]))
    rid, stage = uuid4(), uuid4()
    doc.publish_generation += 1
    await write(db, """INSERT INTO v5_runs(run_id,doc_id,actor_id,content_id,request_key,request_digest,target,
        mode,parent_id,snapshot,publish_generation,run_state,service_id,service_epoch,actor_epoch,delegated_action,
        completed_mask) VALUES(:r,:d,:u,:c,:k,:sig,2,:mode,:parent,cast(:snap AS jsonb),:g,'queued',
        :svc,:se,:ae,'process',1)""", r=rid, d=did, u=actor, c=doc.content_id, k=key, sig=signature, mode=plan.mode,
        parent=plan.parent_id or base.run_id, snap=json.dumps(snap), g=doc.publish_generation,
        svc=service.principal_id, se=service.auth_epoch, ae=api.assets.actor.auth_epoch)
    await write(db, """INSERT INTO v5_stages(stage_id,doc_id,run_id,step,partition,fp,due,priority,state)
        VALUES(:s,:d,:r,'vlm_markdown','root',:fp,clock_timestamp(),0,'queued')""",
        s=stage, d=did, r=rid, fp=digest(snap))
    for obj in [manifest, *(n.obj for n in graph.nodes())]:
        await write(db, """INSERT INTO pins(pin_id,run_id,object_id,generation,purpose)
            VALUES(:p,:r,:o,:g,'input')""", p=uuid4(), r=rid, o=obj.object_id, g=obj.generation)
    for node in graph.nodes():
        await write(db, """INSERT INTO v5_stage_artifacts(doc_id,stage_id,direction,slot,artifact_id)
            VALUES(:d,:s,'input',:slot,:a)""", d=did, s=stage, slot=node.slot, a=node.id)
    doc.target_run_id = rid
    doc.rev += 1
    await api.log("processing.accept", doc_id=did)
    await db.flush()
    proof.check()
    for node in graph.nodes():
        node.proof.check()
    return {"run_id": rid}


class Versions(Knowledge):
    async def candidates(self, kb_id, doc_id):
        async with self.assets.transaction():
            await self.library(kb_id, "view")
            doc = await self.document(kb_id, doc_id, "preview")
            self.assets.checks.require(type(doc), doc_id, self.access.document("preview"), rev=doc.rev)
            ids = await self.db.scalars(text("""SELECT version_id FROM v5_versions WHERE doc_id=:d
                AND state='candidate' ORDER BY publish_generation DESC LIMIT 100"""), {"d": doc_id})
            return Candidates(rev=doc.rev, candidate=doc.candidate_version_id, versions=list(ids))

    async def history(self, kb_id, doc_id):
        async with self.assets.transaction():
            await self.library(kb_id, "view")
            doc = await self.document(kb_id, doc_id, "history")
            self.assets.checks.require(type(doc), doc_id, self.access.document("history"), rev=doc.rev)
            results = await self.db.execute(text("""SELECT version_id,state,milestone FROM v5_versions
                WHERE doc_id=:d AND state IN ('published','history') ORDER BY publish_generation DESC
                LIMIT 100"""), {"d": doc_id})
            return History(rev=doc.rev, display=doc.display_version_id, retrieval=doc.retrieval_version_id,
                        versions=[dict(v) for v in results.mappings()])

    async def read(self, kb_id, doc_id, version_id, selection=None):
        async with self.assets.transaction():
            await self.library(kb_id, "view")
            doc = await self.document(kb_id, doc_id)
            v = await repo.version(self.db, doc_id, version_id)
            actions = required(v)
            if selection:
                actions.extend(["select", "preview"])
            if actions:
                await self.document(kb_id, doc_id, *actions)
            if v.state == "published" and doc.display_version_id != version_id:
                raise Hidden
            graph = await repo.graph(self.db, Bundles(self.assets.store), v)
            if selection:
                if v.state != "candidate" or selection.rev != doc.rev:
                    raise Conflict
                doc.candidate_version_id = version_id
                doc.rev += 1
                await self.log("version.select", doc_id=doc_id)
                await self.db.flush()
            self.assets.checks.require(type(doc), doc_id, self.access.document(*actions), rev=doc.rev)
            return Manuscript(version_id=v.version_id, rev=doc.rev, state=v.state, markdown_id=v.markdown_id,
                        parent_markdown=v.snapshot.get("parent_markdown"),
                        markdown=graph.manuscript.data.decode() if graph.manuscript else graph.source,
                        images=[dict(image_id=graph.images[k].id, caption_id=graph.captions[k].id,
                                     caption=graph.captions[k].data.decode()) for k in graph.order if k in graph.images])
