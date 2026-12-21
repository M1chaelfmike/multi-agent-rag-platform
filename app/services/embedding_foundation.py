"""Internal synchronous mock run. No queue, publication or retrieval activation."""
from hashlib import sha256
import json
from uuid import uuid4
from zipfile import BadZipFile

from anyio import to_thread
from sqlalchemy import select, text

from app.services import retrieval_text
from app.models.identity import Principal
from app.repositories.assets import Conflict, Hidden
from app.services import embedding_mock as mock, embedding_storage as storage
from app.services.asset_storage import Unavailable
from app.services.chunk_build_validation import BuildValidator
from app.services.chunk_builds import ChunkAccess, MarkdownVersionAdapter
from app.services.embedding_contract import Space, artifact_fp, computation, manifest
from app.services.parse_bundle import Bundles, LIMIT, digest
from app.services.processing import row, write
from app.services.processing_worker import Claim


def render(spec):
    if spec["source"]["total_chunk_count"] * spec["options"]["dimension"] * 4 > LIMIT:
        raise ValueError("mock payload exceeds object limit")
    parts = list(mock.generate(spec))
    header = manifest(spec, parts)
    sha = sha256(header).digest()
    mock.validate(spec, header, parts, sha)
    raw = mock.pack(header, parts)
    if len(raw) > LIMIT:
        raise ValueError("mock bundle exceeds object limit")
    return raw, sha


class MockEmbeddings(ChunkAccess):
    async def execute(self, *, kb_id, doc_id, build_id, service_id, request_key, space,
                      config_rev, force=False, attempts=2, projection=retrieval_text.VERSION):
        if (type(attempts) is not int or not 1 <= attempts <= 3 or type(force) is not bool
                or type(space) is not Space):
            raise ValueError("invalid execution options")
        async with self.assets.transaction(service_id):
            doc, scope = await self.scope(kb_id, doc_id, "process", "reuse")
            kb = await self.library(kb_id, "view")
            if (doc.target_run_id or kb.binding_rev != space.binding_rev or kb.config_rev != config_rev
                    or type(config_rev) is not int):
                raise Conflict
            # Same internal processing delegation as the build. Local only, even for public docs.
            service = await self.db.scalar(select(Principal).filter_by(
                principal_id=service_id, kind="service", status="active", issuer="internal",
                subject="mineru-" + service_id.hex))
            build = await self.repository.get(scope, build_id)
            if not service or not build or build.actor_id != self.actor:
                raise Hidden
            bundles = Bundles(self.assets.store)
            source = await MarkdownVersionAdapter(self.assets, kb_id).load_authorized(
                scope, build.markdown_id, bundles)
            parent = await BuildValidator(self.repository, bundles).validate_snapshot(build, source)
            chunks = []
            while True:
                page, more = await self.repository.page(doc_id, build_id, after=len(chunks) - 1)
                chunks.extend(page)
                if not more:
                    break
            spec = computation(build, chunks, space, projection)
            signature = digest([spec, force, str(service_id), service.auth_epoch])
            receipt = await row(self.db, """SELECT r.request_digest,r.run_state,e.artifact_id
                FROM v5_runs r LEFT JOIN v5_stages s USING(run_id)
                LEFT JOIN v5_stage_artifacts e ON e.stage_id=s.stage_id AND e.slot='embedding/root'
                    AND e.direction IN ('output','reuse')
                WHERE r.doc_id=:d AND r.actor_id=:u AND r.request_key=:k""",
                d=doc_id, u=self.actor, k=request_key)
            if receipt:
                if signature != receipt.request_digest:
                    raise Conflict
                if receipt.run_state != "succeeded" or not receipt.artifact_id:
                    raise Unavailable
                await storage.load(self.db, bundles, self.actor, spec, receipt.artifact_id)
                return receipt.artifact_id
            hit = None if force else await storage.compatible(self.db, bundles, self.actor, spec, service)
            run, stage = await self._start(doc, service, request_key, signature, spec, force)
            await self.repository.link(doc_id, stage, "input", "build/root", build_id)
            await storage.protect(self.db, run, parent)
            result = await self._attempts(run, stage, service_id, doc_id, bundles, spec, hit, attempts)
            parent.proof.check()
        # Commit failure evidence before signalling exhaustion to the caller.
        if result is None:
            raise Unavailable
        return result

    async def _start(self, doc, service, key, signature, spec, force):
        run, stage = uuid4(), uuid4()
        did = doc.kb_document_id
        generation = await self.db.scalar(text("""SELECT greatest(:g,max(publish_generation))+1
            FROM v5_runs WHERE doc_id=:d"""), dict(g=doc.publish_generation, d=did))
        # Mask 7 stays at Build. This internal run never completes an index.
        await write(self.db, """INSERT INTO v5_runs(run_id,doc_id,actor_id,content_id,request_key,
            request_digest,target,mode,snapshot,publish_generation,run_state,publish_eligible,
            service_id,service_epoch,actor_epoch,delegated_action,completed_mask)
            VALUES(:r,:d,:u,:c,:k,:sig,4,:mode,CAST(:snap AS jsonb),:g,'running',false,
            :svc,:se,:ae,'process',7)""", r=run, d=did, u=self.actor, c=doc.content_id,
            k=key, sig=signature, mode="rebuild" if force else "advance", g=generation,
            snap=json.dumps(dict(compute=spec, mock_only=True)), svc=service.principal_id,
            se=service.auth_epoch, ae=self.assets.actor.auth_epoch)
        doc.publish_generation = generation
        doc.rev += 1
        await write(self.db, """INSERT INTO v5_stages(stage_id,doc_id,run_id,step,partition,state,fp,due,priority)
            VALUES(:s,:d,:r,'embedding_index','root','waiting',:fp,clock_timestamp(),0)""",
            s=stage, d=did, r=run, fp=digest(spec))
        return run, stage

    async def _attempts(self, run, stage, service, doc, bundles, spec, hit, limit):
        db = self.db
        for token in range(1, limit + 1):
            aid = uuid4()
            claim = Claim(run, stage, aid, token, f"{run.hex}/{stage.hex}/{aid.hex}/{token}")
            await write(db, """INSERT INTO v5_attempts(attempt_id,run_id,stage_id,worker_id,instance_id,
                fencing_token,namespace,heartbeat,lease_expires_at,state,progress)
                VALUES(:a,:r,:s,:w,:i,:t,:ns,statement_timestamp(),statement_timestamp()+interval '1 minute',
                'running',0)""", a=aid, r=run, s=stage, w=service, i=uuid4(), t=token, ns=claim.namespace)
            await write(db, """UPDATE v5_stages SET state='running',current_attempt_id=:a,
                fencing_token=:t,attempt_count=:t WHERE stage_id=:s""", a=aid, t=token, s=stage)
            try:
                async with db.begin_nested():
                    if hit:
                        node, sha = hit
                        await storage.protect(db, run, node)
                    else:
                        raw, sha = await to_thread.run_sync(render, spec)
                        node = await storage.persist(db, bundles, claim, spec, raw, sha)
                    node.proof.check()
            except (BadZipFile, ValueError, Unavailable, OSError) as exc:
                transient = isinstance(exc, (TimeoutError, ConnectionError))
                retry = transient and token < limit
                code = "storage" if isinstance(exc, (OSError, Unavailable)) else "invalid_output"
                await write(db, """UPDATE v5_attempts SET state='failed',error_code=:code
                    WHERE attempt_id=:a""", code="temporary" if transient else code, a=aid)
                await write(db, """UPDATE v5_stages SET state=:state,current_attempt_id=NULL
                    WHERE stage_id=:s""", state="retry_wait" if retry else "failed", s=stage)
                if retry:
                    continue
                await write(db, "UPDATE v5_runs SET run_state='failed' WHERE run_id=:r", r=run)
                return None
            await self.repository.link(doc, stage, "reuse" if hit else "output", "embedding/root", node.id)
            await write(db, """UPDATE v5_attempts SET state='succeeded',progress=100,publication_digest=:fp
                WHERE attempt_id=:a AND lease_expires_at>clock_timestamp()""",
                a=aid, fp=bytes.fromhex(artifact_fp(spec, sha)))
            await write(db, """UPDATE v5_stages SET state='succeeded',current_attempt_id=NULL,winner_id=:a
                WHERE stage_id=:s AND current_attempt_id=:a AND fencing_token=:t""", a=aid, s=stage, t=token)
            await write(db, "UPDATE v5_runs SET run_state='succeeded' WHERE run_id=:r", r=run)
            return node.id
