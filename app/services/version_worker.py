"""Stage two within the S5 claim. No scheduler or durable authority lives here."""
import asyncio
from dataclasses import dataclass
from uuid import UUID, uuid4

import httpx
from sqlalchemy import select
from sqlalchemy.exc import DBAPIError

from app.models.knowledge import KBDocument as Doc
from app.repositories import versions as repo
from app.repositories.assets import Hidden
from app.repositories.knowledge import audit
from app.services import version_vision
from app.services.asset_storage import Unavailable
from app.services.authorization import ResourcePredicates
from app.services.parse_bundle import digest
from app.services.processing import release, row, write
from app.services.processing_worker import Lost
from app.services.versions import required


async def guard(worker, db, claim, proof, graph=None):
    doc, run, attempt = await worker._active(db, claim)
    if run.target != 2:
        raise Lost
    snap = run.snapshot
    try:
        base = await repo.version(db, run.doc_id, UUID(snap["input_version"]), run.actor_id)
    except Hidden:
        raise Unavailable from None
    if (str(base.parse_id) != snap["parse_id"]
            or base.markdown_id != (UUID(snap["parent_markdown"]) if snap["parent_markdown"] else None)):
        raise Unavailable
    await worker._input(db, run)
    if graph is None:
        graph = await repo.graph(db, worker.bundles, base)
    if (graph.root.spec != snap["compute"] or graph.root.id != base.parse_id
            or not set(snap["slots"]) <= graph.data.keys()):
        raise Unavailable
    for node in graph.nodes():
        if node.obj != await repo.live(db, run.doc_id, run.actor_id, node.id,
                                      version_id=base.version_id, run_id=run.run_id):
            raise Unavailable
    model, policy = await worker.vision.current(db, doc, run.actor_id, run.service_id, snap["vision"],
                                                outbound=bool(snap["slots"]))
    actions = required(base, snap["preview_only"])
    if not await db.scalar(select(Doc.kb_document_id).where(Doc.kb_document_id == run.doc_id,
            ResourcePredicates(run.actor_id).document("process", *actions))):
        raise Lost
    proof.check()
    for node in graph.nodes():
        node.proof.check()
    await worker._check(db, run, attempt)
    return doc, run, attempt, graph, model, policy, actions


async def caption(worker, claim, proof, graph, image):
    async with worker.factory.begin() as db:
        _, run, _, _, model, policy, _ = await guard(worker, db, claim, proof, graph)
        if not image.fresh and image.obj != await repo.live(db, run.doc_id, run.actor_id, image.id):
            raise Unavailable
        if (image.spec["slot"] not in run.snapshot["slots"] or graph.data[image.spec["slot"]] != image.data
                or image.spec["parents"] != [graph.root.edge("parse")]):
            raise Unavailable
        wire = worker.vision.request(model, run.snapshot["vision"], image.data)

    async def handoff(sender, request):
        # The destination is already pinned. Serialize only dispatch against revocation,
        # never hold PG locks while waiting for provider inference.
        job = None
        try:
            async with worker.factory.begin() as db:
                _, _, _, _, current, target, _ = await guard(worker, db, claim, proof, graph)
                if current != model or target != policy:
                    raise Unavailable
                image.proof.check()
                job = asyncio.create_task(sender(request))
                await asyncio.sleep(0)
            return await job
        finally:
            if job and not job.done():
                job.cancel()
                await asyncio.gather(job, return_exceptions=True)

    return (await version_vision.send(model, wire, policy, handoff)).encode()


async def sealed(worker, claim, spec, data):
    prepared = await worker._stage(claim, data, 2)
    async with worker.factory.begin() as db:
        _, run, attempt = await worker._active(db, claim)
        await worker._check(db, run, attempt)
        obj = await row(db, "SELECT * FROM stored_objects WHERE object_id=:o", o=prepared.object_id)
    raw, proof = await asyncio.to_thread(repo.read, worker.bundles, obj)
    if raw != data:
        raise Unavailable
    return repo.Node(prepared.artifact_id, spec, raw, obj, proof, True)


@dataclass(frozen=True)
class Draft:
    nodes: list

    @property
    def signature(self):
        return digest([n.edge(n.slot) for n in self.nodes])


async def prepare(worker, claim, snap, proof):
    async with worker.factory.begin() as db:
        _, _, _, graph, _, _, _ = await guard(worker, db, claim, proof)

    async def find(spec):
        async with worker.factory.begin() as db:
            _, run, attempt = await worker._active(db, claim)
            await worker._check(db, run, attempt)
            return await repo.compatible(db, worker.bundles, run.doc_id, run.actor_id, spec)

    images, captions = dict(graph.images), dict(graph.captions)
    for slot in snap["slots"]:
        if slot not in images:
            spec = repo.compute("image", [graph.root.edge("parse")], slot=slot)
            images[slot] = await find(spec) or await sealed(worker, claim, spec, graph.data[slot])
        image = images[slot]
        if image.data != graph.data[slot]:
            raise Unavailable
        spec = repo.compute("caption", [image.edge("image")], slot=slot, vision=snap["vision"])
        hit = None if snap["force"] else await find(spec)
        if hit is None:
            for index in range(min(2, worker.attempts)):
                try:
                    data = await caption(worker, claim, proof, graph, image)
                    break
                except (httpx.TransportError, TimeoutError):
                    if index + 1 == min(2, worker.attempts):
                        raise Unavailable from None
            hit = await sealed(worker, claim, spec, data)
        captions[slot] = hit
    notes = [captions[k] for k in graph.order]
    spec = repo.compute("set", [n.edge("caption") for n in notes] or [graph.root.edge("parse")])
    group = None if snap["force"] else await find(spec)
    data = repo.set_bytes(graph.order, captions)
    if not group:
        group = await sealed(worker, claim, spec, data)
    if group.data != data:
        raise Unavailable
    parents = [graph.root.edge("parse"), group.edge("set")]
    if graph.manuscript:
        parents.append(graph.manuscript.edge("parent"))
    markdown = await sealed(worker, claim, repo.compute("markdown", parents),
                            repo.compose(graph.source, [n.data.decode() for n in notes]))
    return graph, Draft([graph.root, *images.values(), *captions.values(), group, markdown])


def transition(doc, active, version, preview_only):
    """Evaluate only a completed S6 draft. Activation remains outside this transaction."""
    display, retrieval = doc.display_version_id, doc.retrieval_version_id
    if retrieval is not None:
        if (display != retrieval or not active or active.version_id != retrieval
                or active.doc_id != doc.kb_document_id or active.state != "published" or active.milestone != 4
                or not all((active.parse_id, active.markdown_id, active.build_id, active.embedding_id, active.index_id))):
            raise Unavailable
    if retrieval is not None or preview_only:
        return "candidate", display, retrieval, version
    return "published", version, None, doc.candidate_version_id


async def commit(worker, db, claim, proof, graph, draft):
    doc, run, attempt, _, _, _, actions = await guard(worker, db, claim, proof, graph)
    version = uuid4()
    active = await repo.version(db, run.doc_id, doc.retrieval_version_id) if doc.retrieval_version_id else None
    state, display, retrieval, candidate = transition(doc, active, version, run.snapshot["preview_only"])
    if state == "published" and doc.display_version_id:
        await write(db, """UPDATE v5_versions SET state='history' WHERE doc_id=:d
            AND version_id=:id AND state='published'""", d=run.doc_id, id=doc.display_version_id)
    for node in draft.nodes:
        if node.fresh:
            await repo.register(db, claim, run.doc_id, node)
        elif node.obj != await repo.live(db, run.doc_id, run.actor_id, node.id):
            raise Unavailable
        await write(db, """INSERT INTO v5_stage_artifacts(doc_id,stage_id,direction,slot,artifact_id)
            VALUES(:d,:s,:dir,:slot,:a)""", d=run.doc_id, s=claim.stage,
            dir="output" if node.fresh else "reuse", slot=node.slot, a=node.id)
    await write(db, """INSERT INTO v5_versions(version_id,doc_id,run_id,publish_generation,milestone,
        parse_id,markdown_id,state) VALUES(:v,:d,:r,:g,2,:p,:m,:state)""",
        v=version, d=run.doc_id, r=claim.run, g=run.publish_generation, p=graph.root.id,
        m=draft.nodes[-1].id, state=state)
    for node in draft.nodes:
        await write(db, """INSERT INTO pins(pin_id,version_id,object_id,generation,purpose)
            VALUES(:p,:v,:o,:g,'publication')""", p=uuid4(), v=version, o=node.obj.object_id, g=node.obj.generation)
    await write(db, """UPDATE v5_stages SET state='succeeded',current_attempt_id=NULL,winner_id=:a,rev=rev+1
        WHERE stage_id=:s AND current_attempt_id=:a AND fencing_token=:t AND state='running'""",
        s=claim.stage, a=claim.attempt, t=claim.token)
    await write(db, """UPDATE v5_runs SET run_state='succeeded',completed_mask=3,publish_eligible=false,rev=rev+1
        WHERE run_id=:r AND publish_eligible AND run_state='running' AND cancellation_state='none'""", r=claim.run)
    await write(db, """UPDATE kb_documents SET display_version_id=:display,candidate_version_id=:candidate,
        target_run_id=NULL,rev=rev+1 WHERE kb_document_id=:d AND rev=:rev AND target_run_id=:r
        AND publish_generation=:g AND retrieval_version_id IS NOT DISTINCT FROM :active AND state='active'""",
        display=display, candidate=candidate, d=run.doc_id, rev=doc.rev, r=claim.run,
        g=run.publish_generation, active=retrieval)
    await release(db, run, 86400)
    await audit(db, run.service_id, "version.publish", doc_id=run.doc_id)
    await db.flush()
    await worker.vision.current(db, doc, run.actor_id, run.service_id, run.snapshot["vision"],
                                outbound=bool(run.snapshot["slots"]))
    if not await db.scalar(select(Doc.kb_document_id).where(Doc.kb_document_id == run.doc_id,
            ResourcePredicates(run.actor_id).document("process", *actions))):
        raise Lost
    for node in [*graph.nodes(), *draft.nodes]:
        node.proof.check()
    proof.check()
    await worker._finish(db, run, attempt, draft.signature)


async def execute(worker, claim, snap, proof):
    graph, draft = await prepare(worker, claim, snap, proof)
    try:
        async with worker.factory.begin() as db:
            await commit(worker, db, claim, proof, graph, draft)
    except (Lost, OSError, DBAPIError):
        if not await worker.receipt(claim, draft):
            raise
    return True
