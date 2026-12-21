"""Internal V5 dense staging. Success here means verified only (mask stays 7)."""
import json
from uuid import uuid4

from anyio import to_thread
from pymilvus.exceptions import MilvusException
from sqlalchemy import text

from app.repositories import versions
from app.services import dense_source as inputs
from app.services.dense_contract import InvalidDense, SealBlocked, Target, Verified
from app.services.dense_receipt import verification_digest
from app.services.dense_verify import verify
from app.services.embedding_storage import protect
from app.services.parse_bundle import digest
from app.services.processing import row, write
from app.services.processing_worker import Claim, Lost


def _read(adapter, target):
    cid = adapter.inspect(target)
    report = verify(target, adapter.rows(target))
    if not report.ok or report.expected != target.payload.count or cid != adapter.inspect(target):
        raise InvalidDense("unverified or replaced collection")
    receipt = verification_digest(target, report, cid)
    return Verified(target, report, cid, receipt)


async def construct(adapter, target, guard, *, replay=False):
    """A live attempt can re-upsert its exact input. Receipt replays are read only."""
    if not replay:
        await guard(target)
        await to_thread.run_sync(adapter.ensure, target)
        # Also bound the serialized size for large Float32 dimensions.
        batch = min(adapter.batch_size, (8 << 20) // (4 * target.payload.dimension + 1024))
        for start in range(0, target.payload.count, batch):
            await guard(target)
            await to_thread.run_sync(adapter.upsert, target, start, min(start + batch, target.payload.count))
        for operation in (adapter.flush, adapter.index):
            await guard(target)
            await to_thread.run_sync(operation, target)
    await guard(target)
    result = await to_thread.run_sync(_read, adapter, target)
    await guard(target)
    return result


async def seal(adapter, verified):
    """Second physical read is necessary but cannot prove writer exclusion."""
    fresh = await to_thread.run_sync(_read, adapter, verified.target)
    if fresh.receipt != verified.receipt or fresh.collection_id != verified.collection_id:
        raise InvalidDense("changed since verification")
    raise SealBlocked("Milvus writer revocation unproven, Publisher ACL blocked")


def _claim(run, stage, attempt, token):
    return Claim(run, stage, attempt, token, f"{run.hex}/{stage.hex}/{attempt.hex}/{token}")


async def _start(db, req, doc, source):
    run, stage = uuid4(), uuid4()
    authority = source.snapshot["authority"]
    generation = await db.scalar(text("""SELECT greatest(:current,max(publish_generation))+1
        FROM v5_runs WHERE doc_id=:doc"""), dict(current=doc.publish_generation, doc=req.doc))
    fp = digest(source.snapshot)
    await write(db, """INSERT INTO v5_runs(run_id,doc_id,actor_id,content_id,request_key,
        request_digest,target,mode,snapshot,publish_generation,run_state,publish_eligible,
        service_id,service_epoch,actor_epoch,delegated_action,completed_mask)
        VALUES(:r,:doc,:actor,:content,:key,:fp,4,'advance',CAST(:snap AS jsonb),:g,
        'running',false,:svc,:se,:ae,'process',7)""",
        r=run, doc=req.doc, actor=req.actor, content=doc.content_id, key=req.key, fp=fp,
        snap=json.dumps(source.snapshot), g=generation, svc=req.service,
        se=authority["service_epoch"], ae=authority["actor_epoch"])
    # Reserve a generation as in S7.4. No target, version or pointer is installed.
    doc.publish_generation = generation
    doc.rev += 1
    await write(db, """INSERT INTO v5_stages(stage_id,doc_id,run_id,step,partition,state,fp,due,priority)
        VALUES(:s,:d,:r,'embedding_index','root','waiting',:fp,clock_timestamp(),0)""",
        s=stage, d=req.doc, r=run, fp=fp)
    await write(db, """INSERT INTO v5_stage_artifacts(doc_id,stage_id,direction,slot,artifact_id)
        VALUES(:d,:s,'input','embedding/root',:e)""", d=req.doc, s=stage, e=req.embedding)
    await protect(db, run, source.node)
    return run, stage, generation


async def _existing(db, req, source):
    run = await row(db, """SELECT * FROM v5_runs WHERE doc_id=:d AND actor_id=:u
        AND request_key=:key FOR UPDATE""", d=req.doc, u=req.actor, key=req.key)
    if not run:
        return
    stage = await row(db, """SELECT s.* FROM v5_stages s JOIN v5_stage_artifacts e USING(stage_id)
        WHERE s.run_id=:r AND s.step='embedding_index' AND s.partition='root'
        AND e.direction='input' AND e.slot='embedding/root' AND e.artifact_id=:e
        FOR UPDATE OF s,e""", r=run.run_id, e=req.embedding)
    auth = source.snapshot["authority"]
    if (not stage or run.request_digest != digest(source.snapshot) or run.snapshot != source.snapshot
            or stage.fp != run.request_digest or run.target != 4 or run.completed_mask != 7
            or run.service_id != req.service or run.service_epoch != auth["service_epoch"]
            or run.actor_epoch != auth["actor_epoch"] or run.publish_eligible
            or run.cancellation_state != "none" or run.delegated_action != "process"):
        raise InvalidDense("request identity conflict")
    if run.run_state == "running":
        await versions.live(db, req.doc, req.actor, req.embedding, run_id=run.run_id)
    return run, stage


async def _end(db, claim, state, *, receipt=None, retry=False):
    success = receipt is not None
    await write(db, """UPDATE v5_stages SET current_attempt_id=NULL,state=:state,winner_id=:winner,
        rev=rev+1 WHERE stage_id=:s AND run_id=:r AND current_attempt_id=:a AND fencing_token=:token""",
        state="retry_wait" if retry else state, winner=claim.attempt if success else None,
        s=claim.stage, r=claim.run, a=claim.attempt, token=claim.token)
    if not retry:
        await write(db, """UPDATE v5_runs SET run_state=:state,rev=rev+1 WHERE run_id=:r
            AND run_state='running' AND NOT publish_eligible""", state=state, r=claim.run)
        await write(db, """UPDATE pins SET released_at=clock_timestamp() WHERE run_id=:r
            AND purpose='input' AND released_at IS NULL""", r=claim.run)


async def _allocate(db, req, doc, source, instance, limit):
    existing = await _existing(db, req, source)
    if not existing:
        run, stage, generation = await _start(db, req, doc, source)
        token = 1
    else:
        r, s = existing
        run, stage, generation = r.run_id, s.stage_id, r.publish_generation
        token = s.fencing_token + 1
        if r.run_state == s.state == "succeeded":
            claim = _claim(run, stage, s.winner_id, s.fencing_token)
            attempt = await row(db, """SELECT publication_digest FROM v5_attempts WHERE attempt_id=:a
                AND state='succeeded' AND fencing_token=:t AND namespace=:ns AND worker_id=:svc""",
                a=claim.attempt, t=claim.token, ns=claim.namespace, svc=req.service)
            if not attempt:
                raise Lost
            return claim, generation, attempt.publication_digest
        if r.run_state != "running" or s.state not in ("running", "retry_wait"):
            raise Lost
        if s.current_attempt_id:
            old = _claim(run, stage, s.current_attempt_id, s.fencing_token)
            expired = await row(db, """UPDATE v5_attempts SET state='lost',error_code='lease'
                WHERE attempt_id=:a AND state='running' AND lease_expires_at<=clock_timestamp()
                AND namespace=:ns RETURNING attempt_id""", a=old.attempt, ns=old.namespace)
            if not expired:
                raise Lost
            if token > limit:
                await _end(db, old, "failed")
                return None
        elif token > limit:
            raise Lost
    claim = _claim(run, stage, uuid4(), token)
    await write(db, """INSERT INTO v5_attempts(attempt_id,run_id,stage_id,worker_id,instance_id,
        fencing_token,namespace,heartbeat,lease_expires_at,state)
        VALUES(:a,:r,:s,:w,:i,:t,:ns,statement_timestamp(),statement_timestamp()+interval '2 minutes',
        'running')""", a=claim.attempt, r=run, s=stage, w=req.service, i=instance, t=token, ns=claim.namespace)
    await write(db, """UPDATE v5_stages SET state='running',current_attempt_id=:a,fencing_token=:t,
        attempt_count=:t,rev=rev+1 WHERE stage_id=:s AND fencing_token=:previous""",
        a=claim.attempt, t=token, s=stage, previous=token - 1)
    return claim, generation, None


class DenseBuild:
    def __init__(self, factory, bundles, adapter):
        self.factory = factory
        self.bundles = bundles
        self.adapter = adapter

    async def _check(self, db, req, source, target, instance, *, replay=None):
        _, authority = await inputs.authorize(db, req)
        if authority != source.snapshot["authority"] or self.adapter.database != target.database:
            raise Lost
        current = await _existing(db, req, source)
        if not current:
            raise Lost
        run, stage = current
        claim = target.claim
        if (run.run_id != claim.run or stage.stage_id != claim.stage
                or run.publish_generation != target.generation or stage.fencing_token != claim.token):
            raise Lost
        source.node.proof.check()
        if replay is not None:
            if (run.run_state != "succeeded" or stage.state != "succeeded" or stage.winner_id != claim.attempt
                    or not await row(db, """SELECT 1 FROM v5_attempts WHERE attempt_id=:a
                        AND state='succeeded' AND namespace=:ns AND publication_digest=:fp""",
                        a=claim.attempt, ns=claim.namespace, fp=replay)):
                raise Lost
            return
        if (run.run_state != "running" or stage.state != "running" or stage.current_attempt_id != claim.attempt
                or not await row(db, """WITH tick AS MATERIALIZED (SELECT clock_timestamp() AS t)
                    UPDATE v5_attempts SET heartbeat=t,lease_expires_at=t+interval '2 minutes'
                    FROM tick WHERE attempt_id=:a AND state='running' AND worker_id=:w AND instance_id=:i
                    AND namespace=:ns AND fencing_token=:f AND lease_expires_at>t RETURNING attempt_id""",
                    a=claim.attempt, w=req.service, i=instance, ns=claim.namespace, f=claim.token)):
            raise Lost

    async def _finish(self, req, source, target, instance, *, receipt=None, retry=False):
        claim = target.claim
        async with self.factory.begin() as db:
            await self._check(db, req, source, target, instance)
            if receipt is not None:
                # Rebind the physical receipt to the current AV, chunk rows and producer.
                final = await inputs.load(db, self.bundles, req, source.snapshot["authority"], target.database)
                if digest(final.snapshot) != digest(source.snapshot):
                    raise InvalidDense("source changed during staging")
            state = "succeeded" if receipt is not None else "failed"
            ok = await row(db, """UPDATE v5_attempts SET state=:state,publication_digest=:fp,
                progress=:progress,error_code=:code WHERE attempt_id=:a AND instance_id=:i
                AND state='running' AND lease_expires_at>clock_timestamp() RETURNING attempt_id""",
                state=state, fp=receipt, progress=100 if receipt else 0, a=claim.attempt, i=instance,
                code=None if receipt else ("temporary" if retry else "dense_failed"))
            if not ok:
                raise Lost
            await _end(db, claim, state, receipt=receipt, retry=retry)

    async def execute(self, *, kb_id, doc_id, embedding_id, actor_id, service_id, request_key, attempts=2):
        if (type(attempts) is not int or not 1 <= attempts <= 3
                or not isinstance(request_key, str) or not 1 <= len(request_key) <= 128):
            raise InvalidDense("invalid execution options")
        req = inputs.Request(kb_id, doc_id, embedding_id, actor_id, service_id, request_key)
        instance = uuid4()
        for _ in range(attempts):
            async with self.factory.begin() as db:
                doc, authority = await inputs.authorize(db, req, exclusive=True)
                source = await inputs.load(db, self.bundles, req, authority, self.adapter.database)
                allocation = await _allocate(db, req, doc, source, instance, attempts)
            if not allocation:
                raise Lost
            claim, generation, prior = allocation
            target = Target(self.adapter.database, kb_id, embedding_id, generation, claim, source.payload)

            async def guard(current):
                async with self.factory.begin() as db:
                    await self._check(db, req, source, current, instance, replay=prior)

            if prior is not None:
                result = await construct(self.adapter, target, guard, replay=True)
                if prior != result.receipt:
                    raise InvalidDense("receipt no longer matches physical index")
                return result
            try:
                result = await construct(self.adapter, target, guard)
            except Lost:
                raise
            except Exception as exc:
                retry = isinstance(exc, (TimeoutError, ConnectionError, MilvusException)) and claim.token < attempts
                await self._finish(req, source, target, instance, retry=retry)
                if retry:
                    continue
                raise
            # An uncertain commit must never turn a possible winner into a failure.
            # Re-enter with the same key. A winner is reread, a lost lease gets a new scope.
            await self._finish(req, source, target, instance, receipt=result.receipt)
            return result
        raise Lost
