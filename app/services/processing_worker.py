"""Bounded TX3–6 executor. No legacy queue or user session enters the worker."""
import asyncio
from dataclasses import dataclass
from hashlib import sha256
import json
import random
from uuid import UUID, uuid4

import httpx
from sqlalchemy import func, select, text
from sqlalchemy.exc import DBAPIError

from app.db import bootstrap_postgres, bootstrap_v5
from app.models.identity import Principal
from app.models.knowledge import KBDocument as Doc, KnowledgeBase as KB
from app.repositories import assets as sources
from app.repositories.knowledge import audit
from app.services.asset_storage import Unavailable, stamp
from app.services.authorization import ResourcePredicates
from app.services.parse_bundle import (Bundles, Options, computation, digest, fingerprints, manifest)
from app.services.processing import release, row, source_spec, stop, write


class Lost(Exception):
    """No authority to act on this claim."""


@dataclass(frozen=True)
class Claim:
    run: UUID
    stage: UUID
    attempt: UUID
    token: int
    namespace: str


@dataclass(frozen=True)
class Prepared:
    object_id: UUID
    artifact_id: UUID
    reuse: bool
    checksum: bytes

    @property
    def signature(self):
        return digest([1, self.object_id.hex, self.artifact_id.hex, self.reuse, self.checksum.hex()])


async def permitted(db, run):
    predicate = ResourcePredicates(run.actor_id).document("process")
    return await db.scalar(select(Doc.kb_document_id).where(Doc.kb_document_id == run.doc_id, predicate))


class Worker:
    def __init__(self, factory, originals, pipeline, *, lease=45, attempts=4, timeout=300,
                 vision=None, document_updates=None, p3_enabled=True):
        self.vision = vision
        self.document_updates = document_updates
        if not isinstance(p3_enabled, bool):
            raise ValueError
        if p3_enabled and pipeline is None:
            raise ValueError
        if not (0 < lease <= 600 and 1 <= attempts <= 10 and 0 < timeout <= 1800):
            raise ValueError
        self.factory, self.originals, self.pipeline = factory, originals, pipeline
        self.p3_enabled = p3_enabled
        self.instance = uuid4()
        if p3_enabled:
            self.binding = pipeline.binding
            self.bundles = Bundles(originals)
        else:
            self.binding = None
            self.bundles = None
        self.lease, self.attempts, self.timeout = lease, attempts, timeout

    async def _lock(self, db, rid, *, skip=False):
        await db.execute(text("SET LOCAL lock_timeout='3s'"))
        await db.execute(text("SET LOCAL statement_timeout='10s'"))
        root = await row(db, """SELECT actor_id,doc_id,kb_id FROM v5_runs r JOIN kb_documents d
            ON d.kb_document_id=r.doc_id WHERE run_id=:r AND service_id=:s""",
            r=rid, s=self.binding.service)
        if not root:
            raise Lost
        people = {p.principal_id: p for p in await db.scalars(select(Principal).where(
            Principal.principal_id.in_([root.actor_id, self.binding.service])
        ).order_by(Principal.principal_id).with_for_update(read=True, skip_locked=skip))}
        if len(people) != 2:
            raise Lost
        kb = await db.scalar(select(KB).filter_by(kb_id=root.kb_id).with_for_update(read=True, skip_locked=skip))
        if not kb:
            raise Lost
        doc = await db.scalar(select(Doc).filter_by(kb_document_id=root.doc_id).with_for_update(skip_locked=skip))
        if not doc:
            raise Lost
        run = await row(db, "SELECT * FROM v5_runs WHERE run_id=:r FOR UPDATE" +
                        (" SKIP LOCKED" if skip else ""), r=rid)
        if not run:
            raise Lost
        stage = await row(db, "SELECT * FROM v5_stages WHERE run_id=:r FOR UPDATE", r=rid)
        attempt = await row(db, "SELECT * FROM v5_attempts WHERE attempt_id=:a FOR UPDATE",
                            a=stage.current_attempt_id) if stage.current_attempt_id else None
        actor, service = people[run.actor_id], people[run.service_id]
        valid = (actor.kind == "user" and actor.status == service.status == "active"
                 and actor.auth_epoch == run.actor_epoch and service.auth_epoch == run.service_epoch
                 and service.kind == "service" and service.issuer == "internal"
                 and service.subject == "mineru-" + service.principal_id.hex
                 and run.delegated_action == "process" and run.completed_mask == run.target - 1
                 and run.publish_eligible and run.cancellation_state == "none"
                 and doc.target_run_id == rid and doc.publish_generation == run.publish_generation
                 and doc.metadata_rev == run.snapshot["metadata_rev"] and kb.binding_rev == run.snapshot["binding_rev"]
                 and run.snapshot["steps"] == [stage.step] and run.snapshot["target"] == run.target
                 and run.snapshot["policy"] == 1)
        if run.target == 1:
            valid = (valid and not doc.retrieval_version_id and stage.step == "parse"
                     and stage.fp == digest(run.snapshot["compute"])
                     and run.snapshot["compute"]["model"] == self.binding.specification())
        else:
            valid = (valid and run.target == 2 and stage.step == "vlm_markdown"
                     and stage.fp == digest(run.snapshot) and self.vision is not None)
        return doc, run, stage, attempt, valid

    async def _input(self, db, run):
        original = await sources.lock_original(db, run.content_id)
        original.document_source(run.doc_id)
        spec = run.snapshot["compute"]
        if (not any(p.run_id == run.run_id and p.purpose == "input" and p.expires_at is None
                    for p in original.pins)
                or spec["source"] != source_spec(original)
                or run.target == 1 and spec != computation(
                    source_spec(original), Options.model_validate(spec["options"]), self.binding)):
            raise Unavailable
        return original.value

    async def claim(self):
        async with self.factory() as db:
            conn = await db.connection()
            name = await db.scalar(text("SELECT current_database()"))
            if name not in (bootstrap_v5.V5_DB, bootstrap_v5.VALIDATION_DB):
                raise Unavailable
            status = await bootstrap_postgres.inspect_connection(
                conn, validation=name == bootstrap_v5.VALIDATION_DB)
            if status.state != "DATABASE_READY":
                raise Unavailable
            ids = list(await db.scalars(text("""SELECT r.run_id FROM v5_stages s JOIN v5_runs r USING(run_id)
                LEFT JOIN v5_attempts a ON a.attempt_id=s.current_attempt_id
                WHERE r.service_id=:svc AND r.target IN (1,2) AND s.step IN ('parse','vlm_markdown')
                 AND (r.target=1 OR :vision OR r.cancellation_state='requested')
                 AND r.run_state IN ('queued','running') AND
                 (r.cancellation_state='requested' OR
                  (s.state IN ('queued','retry_wait') AND s.due<=clock_timestamp()) OR
                  (s.state='running' AND a.lease_expires_at<=clock_timestamp()))
                ORDER BY s.due,s.priority DESC,r.created_at,r.run_id LIMIT 64"""),
                {"svc": self.binding.service, "vision": self.vision is not None}))
        for rid in ids:
            try:
                async with self.factory.begin() as db:
                    claim = await self._take(db, rid)
                if claim:
                    return claim
            except Lost:
                continue

    async def _take(self, db, rid):
        doc, run, stage, old, valid = await self._lock(db, rid, skip=True)
        if run.run_state not in ("queued", "running"):
            raise Lost
        if run.cancellation_state == "requested":
            await stop(db, doc, run, "cancelled")
            await audit(db, run.service_id, "processing.isolated", doc_id=run.doc_id)
            return
        if stage.state not in ("queued", "retry_wait", "running"):
            raise Lost
        if await row(db, """SELECT 1 FROM v5_dependencies d JOIN v5_stages s
                ON s.stage_id=d.prerequisite_id WHERE d.stage_id=:s AND s.state<>'succeeded' LIMIT 1""",
                s=stage.stage_id):
            raise Lost
        await self._input(db, run)
        now = await sources.now(db)
        if stage.due > now or (old and (old.state != "running" or old.lease_expires_at > now)):
            raise Lost
        if old:
            await write(db, "UPDATE v5_attempts SET state='lost' WHERE attempt_id=:a", a=old.attempt_id)
            await write(db, """UPDATE v5_stages SET current_attempt_id=NULL,state='queued'
                            WHERE stage_id=:s""", s=stage.stage_id)
        if not valid or stage.attempt_count >= self.attempts or not await permitted(db, run):
            await stop(db, doc, run, "failed")
            await audit(db, run.service_id, "processing.refused", "deny", doc_id=run.doc_id)
            return
        attempt, token = uuid4(), stage.fencing_token + 1
        ns = f"{rid.hex}/{stage.stage_id.hex}/{attempt.hex}/{token}"
        await write(db, """INSERT INTO v5_attempts(attempt_id,run_id,stage_id,worker_id,instance_id,
             fencing_token,namespace,heartbeat,lease_expires_at,state)
             VALUES(:a,:r,:s,:w,:inst,:t,:ns,:now,cast(:now AS timestamptz)+:ttl*interval '1 second','running')""",
             a=attempt, r=rid, s=stage.stage_id, w=run.service_id, inst=self.instance, t=token,
             ns=ns, now=now, ttl=float(self.lease))
        await write(db, """UPDATE v5_stages SET state='running',current_attempt_id=:a,fencing_token=:t,
             attempt_count=:t,rev=rev+1 WHERE stage_id=:s""", a=attempt, t=token, s=stage.stage_id)
        await write(db, "UPDATE v5_runs SET run_state='running',rev=rev+1 WHERE run_id=:r", r=rid)
        await audit(db, run.service_id, "processing.claim", doc_id=run.doc_id)
        if not await permitted(db, run) or not await db.scalar(text(
                "SELECT lease_expires_at>clock_timestamp() FROM v5_attempts WHERE attempt_id=:a"), {"a": attempt}):
            raise Lost
        return Claim(rid, stage.stage_id, attempt, token, ns)

    async def _active(self, db, claim):
        doc, run, stage, a, valid = await self._lock(db, claim.run)
        if not (valid and run.run_state == stage.state == "running" and a and a.state == "running"
                and a.attempt_id == claim.attempt and stage.stage_id == claim.stage
                and stage.fencing_token == a.fencing_token == claim.token and a.worker_id == run.service_id
                and a.instance_id == self.instance and a.namespace == claim.namespace):
            raise Lost
        return doc, run, a

    async def _check(self, db, run, a):
        if not await permitted(db, run) or a.lease_expires_at <= await sources.now(db):
            raise Lost

    async def heartbeat(self, claim, progress=0):
        async with self.factory.begin() as db:
            _, run, a = await self._active(db, claim)
            source = await self._input(db, run)
            await self._check(db, run, a)
            ok = await row(db, """WITH tick AS MATERIALIZED (SELECT clock_timestamp() AS t)
                UPDATE v5_attempts SET heartbeat=t,lease_expires_at=t+:ttl*interval '1 second',
                progress=greatest(progress,:p) FROM tick WHERE attempt_id=:a AND lease_expires_at>t
                RETURNING attempt_id""", a=a.attempt_id, ttl=float(self.lease), p=progress)
            if not ok:
                raise Lost
            return source, run.snapshot

    async def fail(self, claim, transient):
        async with self.factory.begin() as db:
            doc, run, a = await self._active(db, claim)
            await self._input(db, run)
            await self._check(db, run, a)
            retry = transient and claim.token < self.attempts
            delay = random.uniform(0.5, 1.0) * 2**claim.token
            await write(db, """UPDATE v5_stages SET current_attempt_id=NULL,state=:state,
                due=clock_timestamp()+:delay*interval '1 second',rev=rev+1 WHERE stage_id=:s""",
                state="retry_wait" if retry else "failed", delay=delay, s=claim.stage)
            if not retry:
                await stop(db, doc, run, "failed")
            await audit(db, run.service_id, "processing.retry" if retry else "processing.failed", doc_id=run.doc_id)
            await db.flush()
            await self._finish(db, run, a, None, "transient" if transient else "invalid")

    async def _finish(self, db, run, a, signature, error=None):
        await self._check(db, run, a)
        result = await row(db, """UPDATE v5_attempts SET state=:state,error_code=:err,publication_digest=:sig,
            progress=CASE WHEN :ok THEN 100 ELSE progress END
            WHERE attempt_id=:a AND state='running' AND lease_expires_at>clock_timestamp() RETURNING attempt_id""",
            state="failed" if error else "succeeded", err=error, sig=signature, ok=not error, a=a.attempt_id)
        if not result:
            raise Lost
        await self._check(db, run, a)

    async def _candidates(self, db, run):
        spec = run.snapshot["compute"]
        return (await db.execute(text("""SELECT v.*,o.object_key,o.object_version,o.checksum,
             a.namespace,a.attempt_id FROM v5_artifacts v JOIN v5_stages s ON s.stage_id=v.producer_id
             JOIN v5_runs r ON r.run_id=s.run_id JOIN v5_attempts a ON a.attempt_id=s.winner_id
             JOIN stored_objects o USING(object_id,generation)
             JOIN v5_stage_artifacts e ON e.stage_id=s.stage_id AND e.artifact_id=v.artifact_id
             WHERE v.reuse_scope_type='document' AND v.reuse_scope_key=:d AND r.actor_id=:u
             AND e.direction='output' AND e.slot='root' AND v.kind='parse' AND v.slot='root'
             AND v.input_fp=:i AND v.config_fp=:c AND v.model_fp=:m AND v.implementation_rev=:impl
             AND v.schema_rev=:schema AND v.state='verified' AND o.state='live' AND o.backend='local'
             AND o.checksum=v.sha AND o.size=v.size AND o.attempt_id=a.attempt_id
             AND r.run_state='succeeded' AND s.state='succeeded' AND a.state='succeeded'
             AND r.snapshot->'compute'=v.snapshot->'compute'
             AND EXISTS (SELECT FROM pins p WHERE p.artifact_id=v.artifact_id AND p.object_id=v.object_id
                         AND p.generation=v.generation AND p.purpose='output' AND p.released_at IS NULL)
             AND NOT EXISTS (SELECT FROM cleanups x WHERE x.object_id=o.object_id
                             AND x.phase IN ('grace','deleting','retry'))
             ORDER BY v.verified_at DESC,v.artifact_id"""),
             dict(d=run.doc_id, u=run.actor_id, **fingerprints(spec)))).all()

    @staticmethod
    def _key(ns, oid, generation):
        return f"{ns}/{oid.hex}.{generation}.zip"

    async def reuse(self, claim):
        async with self.factory.begin() as db:
            _, run, a = await self._active(db, claim)
            await self._input(db, run)
            await self._check(db, run, a)
            if run.snapshot["force"]:
                return
            candidates = await self._candidates(db, run)
        for obj in candidates:
            if (obj.snapshot["compute"] != run.snapshot["compute"]
                    or obj.object_key != self._key(obj.namespace, obj.object_id, obj.generation)
                    or obj.object_version != str(obj.generation)):
                continue
            try:
                proof, _ = await asyncio.to_thread(self.bundles.verify, obj)
            except (OSError, ValueError, Unavailable):
                continue
            if proof == obj.snapshot["manifest"]:
                return Prepared(obj.object_id, obj.artifact_id, True, obj.checksum)

    async def prepare(self, claim, raw):
        await asyncio.to_thread(manifest, raw)
        return await self._stage(claim, raw, 1)

    async def _stage(self, claim, raw, target):
        checksum, oid = sha256(raw).digest(), uuid4()
        async with self.factory.begin() as db:
            _, run, a = await self._active(db, claim)
            await self._input(db, run)
            if run.target != target:
                raise Lost
            generation = await db.scalar(text("SELECT nextval('storage_generation')"))
            key = self._key(a.namespace, oid, generation)
            await write(db, """INSERT INTO stored_objects(object_id,generation,backend,object_key,object_version,
                checksum,size,state,attempt_id) VALUES(:o,:g,'local',:k,:v,:sha,:n,'staged',:a)""",
                o=oid, g=generation, k=key, v=str(generation), sha=checksum, n=len(raw), a=a.attempt_id)
            await self._check(db, run, a)
        # Even a partial write now has a durable owner. Never unlink on ambiguous COMMIT.
        await asyncio.to_thread(self.bundles.seal, key, raw)
        return Prepared(oid, uuid4(), False, checksum)

    async def receipt(self, claim, prepared):
        async with self.factory() as db:
            winner = await row(db, """SELECT publication_digest FROM v5_attempts a JOIN v5_stages s
                ON s.winner_id=a.attempt_id WHERE a.attempt_id=:a AND a.run_id=:r AND a.stage_id=:s
                AND a.worker_id=:w AND instance_id=:inst AND a.fencing_token=:t AND a.namespace=:ns
                AND a.state='succeeded'""", a=claim.attempt, r=claim.run, s=claim.stage,
                w=self.binding.service, inst=self.instance, t=claim.token, ns=claim.namespace)
            if winner and winner.publication_digest != prepared.signature:
                raise Lost
            return bool(winner)

    async def publish(self, claim, prepared):
        if await self.receipt(claim, prepared):
            return True
        try:
            # Lock and authorize before looking up any sealed object. Do not
            # hold these locks while streaming either file for verification.
            async with self.factory.begin() as db:
                _, run, a = await self._active(db, claim)
                source = await self._input(db, run)
                await self._check(db, run, a)
                if prepared.reuse and (run.snapshot["force"] or not any(
                        v.artifact_id == prepared.artifact_id and v.object_id == prepared.object_id
                        for v in await self._candidates(db, run))):
                    raise Lost
                obj = await row(db, "SELECT * FROM stored_objects WHERE object_id=:o", o=prepared.object_id)
                if (not obj or obj.checksum != prepared.checksum
                        or not prepared.reuse and obj.attempt_id != a.attempt_id):
                    raise Lost
            proof = await asyncio.to_thread(self.originals.verify, source)
            evidence, identity = await asyncio.to_thread(self.bundles.verify, obj)
            async with self.factory.begin() as db:
                await self._publish(db, claim, prepared, obj, evidence, identity, proof)
        except (Lost, DBAPIError, OSError):
            if not await self.receipt(claim, prepared):
                raise
        return True

    async def _publish(self, db, claim, prepared, obj, evidence, identity, proof):
        doc, run, a = await self._active(db, claim)
        spec = run.snapshot["compute"]
        if run.target != 1:
            raise Lost
        if doc.display_version_id:
            await write(db, """UPDATE v5_versions SET state='history' WHERE version_id=:v
                        AND doc_id=:d AND state='published'""", v=doc.display_version_id, d=run.doc_id)
        await self._input(db, run)
        current = await row(db, "SELECT * FROM stored_objects WHERE object_id=:o FOR UPDATE", o=obj.object_id)
        if current != obj or obj.object_version != str(obj.generation):
            raise Lost
        await self._check(db, run, a)
        av, version = prepared.artifact_id, uuid4()
        if prepared.reuse:
            if run.snapshot["force"] or not any(
                    c.artifact_id == av and c.object_id == obj.object_id and
                    c.snapshot == dict(compute=spec, manifest=evidence) and
                    obj.object_key == self._key(c.namespace, obj.object_id, obj.generation)
                    for c in await self._candidates(db, run)):
                raise Lost
        else:
            if (obj.attempt_id != a.attempt_id or obj.state != "staged" or obj.backend != "local"
                    or obj.object_key != self._key(a.namespace, obj.object_id, obj.generation)):
                raise Lost
            await write(db, "UPDATE stored_objects SET state='live',rev=rev+1 WHERE object_id=:o", o=obj.object_id)
            await write(db, """INSERT INTO v5_artifacts(artifact_id,doc_id,producer_id,kind,slot,reuse_scope_type,
                reuse_scope_key,input_fp,config_fp,model_fp,implementation_rev,schema_rev,snapshot,sha,size,
                object_id,generation,state,verified_at)
                VALUES(:av,:d,:s,'parse','root','document',:d,:i,:c,:m,:impl,:schema,cast(:snap AS jsonb),
                :sha,:size,:o,:g,'verified',clock_timestamp())""",
                av=av, d=run.doc_id, s=claim.stage, snap=json.dumps(dict(compute=spec, manifest=evidence)),
                sha=obj.checksum, size=obj.size, o=obj.object_id, g=obj.generation, **fingerprints(spec))
            await write(db, """INSERT INTO pins(pin_id,artifact_id,object_id,generation,purpose)
                VALUES(:p,:av,:o,:g,'output')""", p=uuid4(), av=av, o=obj.object_id, g=obj.generation)
        await write(db, """INSERT INTO v5_stage_artifacts(doc_id,stage_id,direction,slot,artifact_id)
            VALUES(:d,:s,:direction,'root',:av)""", d=run.doc_id, s=claim.stage, av=av,
            direction="reuse" if prepared.reuse else "output")
        await write(db, """INSERT INTO v5_versions(version_id,doc_id,run_id,publish_generation,milestone,parse_id,state)
            VALUES(:v,:d,:r,:g,1,:av,'published')""",
            v=version, d=run.doc_id, r=claim.run, g=run.publish_generation, av=av)
        await write(db, """INSERT INTO pins(pin_id,version_id,object_id,generation,purpose)
            VALUES(:p,:v,:o,:g,'publication')""", p=uuid4(), v=version, o=obj.object_id, g=obj.generation)
        await write(db, """UPDATE v5_stages SET state='succeeded',current_attempt_id=NULL,winner_id=:a,rev=rev+1
            WHERE stage_id=:s AND current_attempt_id=:a AND fencing_token=:t AND state='running'""",
            s=claim.stage, a=claim.attempt, t=claim.token)
        await write(db, """UPDATE v5_runs SET run_state='succeeded',completed_mask=1,publish_eligible=false,rev=rev+1
            WHERE run_id=:r AND publish_eligible AND run_state='running' AND cancellation_state='none'""", r=claim.run)
        await write(db, """UPDATE kb_documents SET display_version_id=:v,target_run_id=NULL,rev=rev+1
            WHERE kb_document_id=:d AND rev=:rev AND target_run_id=:r AND publish_generation=:g
            AND retrieval_version_id IS NULL AND state='active'""", v=version, d=run.doc_id, rev=doc.rev,
            r=claim.run, g=run.publish_generation)
        await release(db, run, 86400)
        await audit(db, run.service_id, "processing.publish", doc_id=run.doc_id)
        await db.flush()
        proof.check()
        if stamp(self.bundles.path(obj.object_key)) != identity:
            raise Unavailable
        await self._finish(db, run, a, prepared.signature)

    async def _execute(self, claim):
        source, snapshot = await self.heartbeat(claim, 5)
        proof = await asyncio.to_thread(self.originals.verify, source)
        if snapshot["target"] == 2:
            from app.services.version_worker import execute
            return await execute(self, claim, snapshot, proof)
        data = await asyncio.to_thread(proof.path.read_bytes)
        proof.check()
        if len(data) != source.size or sha256(data).digest() != source.checksum or not data.startswith(b"%PDF-"):
            raise Unavailable
        prepared = await self.reuse(claim)
        if not prepared:
            raw = await self.pipeline.parse(data, snapshot["compute"]["options"], lambda: self.heartbeat(claim, 20))
            prepared = await self.prepare(claim, raw)
        await self.heartbeat(claim, 90)
        return await self.publish(claim, prepared)

    async def run_once(self):
        if self.document_updates is not None:
            handled = await self.document_updates.run_once()
            if handled is not None:
                return handled
        if not self.p3_enabled:
            return False
        claim = await self.claim()
        if not claim:
            return False
        async def pulse():
            while True:
                await asyncio.sleep(self.lease / 3)
                await self.heartbeat(claim)

        work = asyncio.create_task(self._execute(claim))
        renewal = asyncio.create_task(pulse())
        try:
            done, _ = await asyncio.wait([work, renewal], timeout=self.timeout,
                                         return_when=asyncio.FIRST_COMPLETED)
            if work in done:
                return work.result()
            if renewal in done:
                renewal.result()
            raise TimeoutError
        except Lost:
            return False
        except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError,
                Unavailable, httpx.HTTPError) as error:
            try:
                transient = (isinstance(error, (OSError, httpx.TransportError)) or
                             isinstance(error, httpx.HTTPStatusError) and error.response.status_code >= 500)
                await self.fail(claim, transient)
            except Lost:
                pass
            return False
        finally:
            for task in (work, renewal):
                task.cancel()
            await asyncio.gather(work, renewal, return_exceptions=True)
