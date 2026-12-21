"""Document-scoped admission, cancellation and target transitions."""
import asyncio
import json
import re
from typing import Literal
from uuid import UUID, uuid4

from pydantic import Field, StrictBool, ValidationError
from sqlalchemy import select, text

from app.models.identity import Principal
from app.repositories import assets as sources
from app.repositories.assets import Conflict, Hidden
from app.schemas.knowledge import Input
from app.services.asset_storage import Unavailable
from app.services.knowledge import Knowledge
from app.services.parse_bundle import Binding, Options, computation, digest
from app.services.version_vision import VisionOptions


# An unsupported target must fail as a whole, including manual advance.
STAGES = {1: "parse", 2: "vlm_markdown", 3: "chunk", 4: "embedding_index"}


class Plan(Input):
    target: int = Field(strict=True, ge=1, le=4)
    mode: Literal["initial", "advance", "retry", "vlm"] = "initial"
    version_id: UUID | None = None
    image_ids: list[UUID] | None = Field(default=None, min_length=1, max_length=1024)
    vision: VisionOptions = Field(default_factory=VisionOptions)
    preview_only: StrictBool = False
    parent_id: UUID | None = None
    force: StrictBool = False
    options: Options = Field(default_factory=Options)


class Unsupported(Conflict):
    pass


async def row(db, sql, **values):
    return (await db.execute(text(sql), values)).one_or_none()


async def write(db, sql, **values):
    result = await db.execute(text(sql), values)
    if result.rowcount != 1:
        raise Conflict


def source_spec(original):
    return dict(content=str(original.content.content_id), object=str(original.obj.object_id),
                generation=original.obj.generation, sha=original.obj.checksum.hex(), size=original.obj.size)


async def release(db, run, grace):
    original = await sources.lock_original(db, run.content_id)
    if run.target == 2:
        await db.execute(text("""UPDATE pins SET released_at=clock_timestamp() WHERE run_id=:r
            AND purpose='input' AND released_at IS NULL AND object_id<>:o"""),
            {"r": run.run_id, "o": original.obj.object_id})
    pins = [p for p in original.pins if p.run_id == run.run_id and p.purpose == "input"]
    if len(pins) != 1:
        raise Unavailable
    pins[0].released_at = now = await sources.now(db)
    # S2 lock_original uses populate_existing. A subsequent same-transaction
    # acquisition must see this release even with autoflush disabled.
    await db.flush()
    await original.mark_if_last(db, now, grace)


async def stop(db, doc, run, state, grace=86400):
    """Caller owns KB, Doc and Run. No external operation has a handle on the original."""
    stage = await row(db, "SELECT * FROM v5_stages WHERE run_id=:r FOR UPDATE", r=run.run_id)
    if stage.current_attempt_id:
        await write(db, """UPDATE v5_attempts SET state='cancelled' WHERE attempt_id=:a AND state='running'""",
                    a=stage.current_attempt_id)
    await write(db, """UPDATE v5_stages SET state=:s,current_attempt_id=NULL,rev=rev+1 WHERE stage_id=:k""",
                s="failed" if state == "failed" else "cancelled", k=stage.stage_id)
    pending = state == "requested"
    await write(db, """UPDATE v5_runs SET run_state=:state,publish_eligible=false,cancellation_state=:cancel,
                      rev=rev+1 WHERE run_id=:r AND run_state IN ('running','queued')""",
                state="running" if pending else state, r=run.run_id,
                cancel=state if state in ("requested", "cancelled") else "none")
    if doc.target_run_id == run.run_id:
        doc.target_run_id = None
        doc.rev += 1
    if not pending:
        await release(db, run, grace)


async def supersede(db, doc, grace):
    if doc.target_run_id:
        run = await row(db, "SELECT * FROM v5_runs WHERE run_id=:r FOR UPDATE", r=doc.target_run_id)
        await stop(db, doc, run, "superseded", grace)


class Processing(Knowledge):
    async def _scope(self, kb_id, doc_id, action):
        kb = await self.library(kb_id, "view")
        return kb, await self.document(kb_id, doc_id, action)

    async def _existing(self, doc, key, signature, vision):
        run = await row(self.db, """SELECT run_id,request_digest,target,snapshot,service_id,service_epoch,
                        actor_epoch FROM v5_runs
                        WHERE doc_id=:d AND actor_id=:u AND request_key=:k""",
                        d=doc.kb_document_id, u=self.actor, k=key)
        if run and run.request_digest != signature:
            raise Conflict
        if run:
            if run.target == 2:
                if (not vision or self.assets.actor.auth_epoch != run.actor_epoch
                        or not await self.db.scalar(select(Principal.principal_id).filter_by(
                            principal_id=run.service_id, kind="service", status="active", issuer="internal",
                            subject="mineru-" + run.service_id.hex, auth_epoch=run.service_epoch))):
                    raise Unavailable
                from app.services.versions import replay_authority
                await replay_authority(self, doc, run, vision)
            return {"run_id": run.run_id}

    async def accept(self, kb_id, doc_id, plan, key, binding, vision=None):
        if not re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", key):
            raise Conflict
        extra = {"version_id", "image_ids", "vision", "preview_only"}
        if plan.target == 1 and (extra & plan.model_fields_set or plan.mode == "vlm"):
            raise Conflict
        body = plan.model_dump(mode="json", exclude=extra if plan.target == 1 else set())
        if plan.image_ids:
            body["image_ids"] = sorted(set(body["image_ids"]))
        signature = digest([1, str(kb_id), str(doc_id), body])
        async with self.assets.transaction():
            _, doc = await self._scope(kb_id, doc_id, "process")
            replay = await self._existing(doc, key, signature, vision)
            if replay:
                return replay
            if plan.target > 2 or plan.target == 2 and not vision:
                raise Unsupported
            if not isinstance(binding, Binding):
                raise Unavailable
            original = await sources.lock_original(self.db, doc.content_id)
            original.document_source(doc_id)
            manifest = original.value
        proof = await asyncio.to_thread(self.assets.store.verify, manifest)
        async with self.assets.transaction(binding.service):
            kb, doc = await self._scope(kb_id, doc_id, "process")
            replay = await self._existing(doc, key, signature, vision)
            if replay:
                return replay
            service = await self.db.scalar(select(Principal).filter_by(
                principal_id=binding.service, issuer="internal", kind="service", status="active",
                subject="mineru-" + binding.service.hex))
            if not service:
                raise Unavailable
            if plan.target == 2:
                from app.services.versions import admit
                return await admit(self, kb, doc, plan, key, signature, service, vision, manifest, proof)
            if plan.mode == "retry":
                previous = await row(self.db, """SELECT snapshot FROM v5_runs WHERE target=1 AND run_id=:r AND doc_id=:d
                    AND actor_id=:u AND run_state IN ('failed','cancelled','superseded')""",
                                     r=plan.parent_id, d=doc_id, u=self.actor)
                if not previous or plan.options.model_fields_set:
                    raise Conflict
            elif plan.parent_id or (plan.mode == "advance" and (doc.display_version_id or doc.target_run_id)):
                raise Conflict
            await supersede(self.db, doc, self.assets.grace)
            original = await sources.lock_original(self.db, doc.content_id)
            original.document_source(doc_id)
            if original.value != manifest:
                raise Unavailable
            try:
                settings = (previous.snapshot["compute"]["options"] if plan.mode == "retry" else
                            {**kb.settings, **(doc.overrides or {}), **plan.options.model_dump(exclude_unset=True)})
                settings.pop("vision", None)
                options = Options.model_validate(settings)
            except (ValidationError, TypeError):
                raise Conflict from None
            spec = computation(source_spec(original), options, binding)
            snapshot = dict(compute=spec, target=1, initial_mask=0, steps=["parse"], policy=1,
                            config_rev=kb.config_rev, parent=None, force=plan.force,
                            metadata_rev=doc.metadata_rev, binding_rev=kb.binding_rev)
            if plan.mode == "retry":
                snapshot = dict(previous.snapshot, force=previous.snapshot["force"] or plan.force)
                if any(snapshot["compute"][k] != spec[k] for k in spec if k != "options"):
                    raise Unavailable
            rid = uuid4()
            doc.publish_generation += 1
            await write(self.db, """INSERT INTO v5_runs(run_id,doc_id,actor_id,content_id,request_key,
                request_digest,target,mode,parent_id,snapshot,publish_generation,run_state,service_id,
                service_epoch,actor_epoch,delegated_action)
                VALUES(:r,:d,:u,:c,:k,:sig,1,:mode,:parent,cast(:snap AS jsonb),:g,'queued',:svc,:se,:ae,'process')""",
                r=rid, d=doc_id, u=self.actor, c=doc.content_id, k=key, sig=signature, mode=plan.mode,
                parent=plan.parent_id, snap=json.dumps(snapshot), g=doc.publish_generation, svc=binding.service,
                se=service.auth_epoch, ae=self.assets.actor.auth_epoch)
            await write(self.db, """INSERT INTO v5_stages(stage_id,doc_id,run_id,step,partition,fp,due,priority,state)
                VALUES(:s,:d,:r,'parse','root',:fp,clock_timestamp(),0,'queued')""",
                s=uuid4(), d=doc_id, r=rid, fp=digest(spec))
            await write(self.db, """INSERT INTO pins(pin_id,run_id,object_id,generation,purpose)
                 VALUES(:p,:r,:o,:g,'input')""", p=uuid4(), r=rid, o=manifest.object_id, g=manifest.generation)
            doc.target_run_id = rid
            doc.rev += 1
            await self.log("processing.accept", doc_id=doc_id)
            await self.db.flush()
            proof.check()
            return {"run_id": rid}

    async def inspect_run(self, kb_id, doc_id, run_id, cancel=False):
        async with self.assets.transaction():
            _, doc = await self._scope(kb_id, doc_id, "control" if cancel else "process")
            run = await row(self.db, """SELECT * FROM v5_runs WHERE run_id=:r AND doc_id=:d
                            AND actor_id=:u FOR UPDATE""", r=run_id, d=doc_id, u=self.actor)
            if not run:
                raise Hidden
            state, cancellation = run.run_state, run.cancellation_state
            if cancel and state in ("queued", "running") and cancellation == "none":
                cancellation = "requested" if state == "running" else "cancelled"
                await stop(self.db, doc, run, cancellation, self.assets.grace)
                await self.log("processing.cancel", doc_id=doc_id)
                if cancellation == "cancelled":
                    state = cancellation
            return dict(run_id=run_id, state=state, cancellation=cancellation,
                        completed_mask=run.completed_mask, target=run.target)
