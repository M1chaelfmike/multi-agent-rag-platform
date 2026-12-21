"""Execute S7.7 provider-backed embeddings from a verified checkpoint batch.

This service never performs a provider HTTP request. The caller supplies an
already verified ``EmbeddingBatch`` (normally loaded from the S7.7
checkpoint), and the batch input SHA256 must match the exact persisted Chunks.
"""
from __future__ import annotations

import json
import re
from uuid import UUID, uuid4
from zipfile import BadZipFile

from sqlalchemy import select, text

from app.services import retrieval_text
from app.models.identity import Principal
from app.repositories.assets import Conflict, Hidden
from app.services import embedding_provider_storage as storage
from app.services import embedding_real_contract as contract
from app.services.asset_storage import Unavailable
from app.services.chunk_build_validation import BuildValidator
from app.services.chunk_builds import ChunkAccess, MarkdownVersionAdapter
from app.services.embedding_storage import protect
from app.services.parse_bundle import Bundles, digest
from app.services.processing import row, write
from app.services.processing_worker import Claim
from app.services.siliconflow_embedding import EmbeddingBatch, input_sha256


_SHA256 = re.compile(r"[0-9a-f]{64}")


class ProviderEmbeddings(ChunkAccess):
    """Persist provider vectors only when their verified input matches this build."""

    async def execute(
        self,
        *,
        kb_id: UUID,
        doc_id: UUID,
        build_id: UUID,
        service_id: UUID,
        request_key: str,
        space: contract.Space,
        config_rev: int,
        batch: EmbeddingBatch,
        checkpoint_sha256: str,
        projection: str = retrieval_text.VERSION,
    ) -> UUID:
        if (not isinstance(space, contract.Space)
                or not isinstance(batch, EmbeddingBatch)
                or not isinstance(checkpoint_sha256, str)
                or not _SHA256.fullmatch(checkpoint_sha256)
                or not isinstance(request_key, str)
                or not 1 <= len(request_key) <= 256):
            raise ValueError("invalid provider embedding execution options")

        async with self.assets.transaction(service_id):
            doc, scope = await self.scope(kb_id, doc_id, "process", "reuse")
            kb = await self.library(kb_id, "view")
            if (doc.target_run_id or kb.binding_rev != space.binding_rev
                    or kb.config_rev != config_rev or type(config_rev) is not int):
                raise Conflict
            service = await self.db.scalar(select(Principal).filter_by(
                principal_id=service_id,
                kind="service",
                status="active",
                issuer="internal",
                subject="mineru-" + service_id.hex,
            ))
            build = await self.repository.get(scope, build_id)
            if not service or not build or build.actor_id != self.actor:
                raise Hidden
            bundles = Bundles(self.assets.store)
            source = await MarkdownVersionAdapter(
                self.assets, kb_id,
            ).load_authorized(scope, build.markdown_id, bundles)
            parent = await BuildValidator(
                self.repository, bundles,
            ).validate_snapshot(build, source)
            chunks = []
            while True:
                page, more = await self.repository.page(
                    doc_id, build_id, after=len(chunks) - 1,
                )
                chunks.extend(page)
                if not more:
                    break

            spec = contract.computation(build, chunks, space, projection)
            texts = retrieval_text.inputs(chunks, projection)
            if (batch.provider != contract.PROVIDER
                    or batch.requested_model != contract.MODEL
                    or batch.returned_model != contract.MODEL
                    or batch.revision != contract.REVISION
                    or batch.revision_status != contract.REVISION_STATUS
                    or batch.revision_verified is not False
                    or batch.reusable is not False
                    or batch.dimension != space.dimension
                    or type(batch.http_requests) is not int
                    or batch.http_requests < 1
                    or len(batch.vectors) != len(chunks)
                    or batch.input_sha256 != input_sha256(texts)):
                raise ValueError(
                    "verified provider batch does not match the exact Chunk inputs"
                )
            parts = contract.payload_parts(batch.vectors)
            contract.manifest(spec, parts)
            signature = digest([
                spec,
                str(service_id),
                service.auth_epoch,
                batch.input_sha256,
                checkpoint_sha256,
            ])
            receipt = await row(self.db, """SELECT r.request_digest,r.run_state,
                    r.target,e.artifact_id
                FROM v5_runs r LEFT JOIN v5_stages s USING(run_id)
                LEFT JOIN v5_stage_artifacts e ON e.stage_id=s.stage_id
                    AND e.slot='embedding/root'
                    AND e.direction IN ('output','reuse')
                WHERE r.doc_id=:d AND r.actor_id=:u AND r.request_key=:k""",
                d=doc_id, u=self.actor, k=request_key)
            if receipt:
                if signature != receipt.request_digest or receipt.target != 4:
                    raise Conflict
                if receipt.run_state != "succeeded" or not receipt.artifact_id:
                    raise Unavailable
                await storage.load(
                    self.db, bundles, self.actor, receipt.artifact_id, spec,
                )
                return receipt.artifact_id

            run, stage = await self._start(
                doc=doc,
                service=service,
                request_key=request_key,
                signature=signature,
                spec=spec,
                checkpoint_sha256=checkpoint_sha256,
            )
            await self.repository.link(
                doc_id, stage, "input", "build/root", build_id,
            )
            await protect(self.db, run, parent)
            result = await self._attempt(
                run=run,
                stage=stage,
                service=service,
                doc_id=doc_id,
                bundles=bundles,
                spec=spec,
                parts=parts,
            )
            parent.proof.check()

        if result is None:
            raise Unavailable
        return result

    async def _start(self, *, doc, service, request_key, signature, spec,
                     checkpoint_sha256):
        run, stage = uuid4(), uuid4()
        did = doc.kb_document_id
        generation = await self.db.scalar(text("""SELECT greatest(:g,max(publish_generation))+1
            FROM v5_runs WHERE doc_id=:d"""), dict(g=doc.publish_generation, d=did))
        snapshot = dict(
            compute=spec,
            provider_backed=True,
            reusable=False,
            checkpoint_sha256=checkpoint_sha256,
        )
        await write(self.db, """INSERT INTO v5_runs(run_id,doc_id,actor_id,content_id,
            request_key,request_digest,target,mode,snapshot,publish_generation,
            run_state,publish_eligible,service_id,service_epoch,actor_epoch,
            delegated_action,completed_mask)
            VALUES(:r,:d,:u,:c,:k,:sig,4,'advance',CAST(:snap AS jsonb),:g,
            'running',false,:svc,:se,:ae,'process',7)""",
            r=run, d=did, u=self.actor, c=doc.content_id, k=request_key,
            sig=signature, snap=json.dumps(snapshot), g=generation,
            svc=service.principal_id, se=service.auth_epoch,
            ae=self.assets.actor.auth_epoch)
        doc.publish_generation = generation
        doc.rev += 1
        await write(self.db, """INSERT INTO v5_stages(stage_id,doc_id,run_id,step,
            partition,state,fp,due,priority)
            VALUES(:s,:d,:r,'embedding_index','root','waiting',:fp,
            clock_timestamp(),0)""",
            s=stage, d=did, r=run, fp=digest(spec))
        return run, stage

    async def _attempt(self, *, run, stage, service, doc_id, bundles, spec, parts):
        attempt = uuid4()
        claim = Claim(
            run, stage, attempt, 1,
            f"{run.hex}/{stage.hex}/{attempt.hex}/1",
        )
        await write(self.db, """INSERT INTO v5_attempts(attempt_id,run_id,
            stage_id,worker_id,instance_id,fencing_token,namespace,heartbeat,
            lease_expires_at,state,progress)
            VALUES(:a,:r,:s,:w,:i,1,:ns,statement_timestamp(),
            statement_timestamp()+interval '1 minute','running',0)""",
            a=attempt, r=run, s=stage, w=service.principal_id,
            i=uuid4(), ns=claim.namespace)
        await write(self.db, """UPDATE v5_stages SET state='running',
            current_attempt_id=:a,fencing_token=1,attempt_count=1
            WHERE stage_id=:s""", a=attempt, s=stage)
        try:
            node, manifest_sha, _ = await storage.persist(
                self.db,
                bundles,
                claim,
                spec,
                parts,
                artifact_id=uuid4(),
                object_id=uuid4(),
            )
            await self.repository.link(
                doc_id, stage, "output", "embedding/root", node.id,
            )
            await write(self.db, """UPDATE v5_attempts SET state='succeeded',
                progress=100,publication_digest=:fp
                WHERE attempt_id=:a AND state='running'""",
                a=attempt,
                fp=bytes.fromhex(contract.artifact_fp(spec, manifest_sha)))
            await write(self.db, """UPDATE v5_stages SET state='succeeded',
                current_attempt_id=NULL,winner_id=:a
                WHERE stage_id=:s AND current_attempt_id=:a AND fencing_token=1""",
                a=attempt, s=stage)
            await write(self.db, """UPDATE v5_runs SET run_state='succeeded'
                WHERE run_id=:r AND run_state='running'""", r=run)
            return node.id
        except (BadZipFile, ValueError, Unavailable, OSError):
            await write(self.db, """UPDATE v5_attempts SET state='failed',
                error_code='invalid_output' WHERE attempt_id=:a""", a=attempt)
            await write(self.db, """UPDATE v5_stages SET state='failed',
                current_attempt_id=NULL WHERE stage_id=:s""", s=stage)
            await write(self.db, """UPDATE v5_runs SET run_state='failed'
                WHERE run_id=:r""", r=run)
            return None
