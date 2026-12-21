"""Authorize Markdown and orchestrate atomic, internal chunk builds."""

from contextlib import aclosing
from hashlib import sha256
import json
import re
from uuid import uuid4

from anyio import to_thread
from sqlalchemy import select, text

from app.models.identity import Principal
from app.repositories import versions
from app.repositories.assets import Conflict, Hidden
from app.repositories.chunk_builds import ChunkBuildRepository, SourceScope
from app.schemas.chunk_builds import BuildView, ChunkPage, ChunkView
from app.services.asset_storage import Unavailable
from app.services.chunk_build_validation import BuildIdentity, BuildValidator, complete, output_manifest
from app.services.chunking.contracts import (
    EVIDENCE_REVS, METADATA_SCHEMA_REV, StrategyConfigError, StrategyUnavailableError, TokenizerUnavailableError,
)
from app.services.chunking.build_identity import build_request_signature
from app.services.chunking.markdown_input import MarkdownInput
from app.services.chunking.configuration import REGISTRY, candidates, execution_params, fixed, load, normalize
from app.services.chunking.contracts import COMPACT_REV
from app.services.knowledge import Knowledge
from app.services.parse_bundle import Bundles, digest
from app.services.processing import write
from app.services.processing_worker import Claim


_STRATEGY_NAMES = {strategy.strategy_id: strategy.display_name for strategy in REGISTRY.list_strategies()}


class ChunkAccess(Knowledge):
    def __init__(self, assets):
        super().__init__(assets)
        self.repository = ChunkBuildRepository(self.db)

    async def scope(self, kb_id, doc_id, *actions):
        await self.library(kb_id, "view")
        doc = await self.document(kb_id, doc_id, *actions)
        model = type(doc)
        history, preview = (await self.db.execute(select(
            self.access.document("history"), self.access.document("preview")
        ).where(model.kb_document_id == doc_id))).one()
        for allowed, action in ((history, "history"), (preview, "preview")):
            if allowed:
                self.assets.checks.require(model, doc_id, self.access.document(action))
        return doc, SourceScope(doc_id, doc.display_version_id, history, preview)


class MarkdownVersionAdapter(ChunkAccess):
    def __init__(self, assets, kb_id):
        super().__init__(assets)
        self.kb_id = kb_id

    async def load_markdown(self, *, doc_id, markdown_id):
        async with self.assets.transaction():
            _, scope = await self.scope(self.kb_id, doc_id)
            return await self.load_authorized(scope, markdown_id, Bundles(self.assets.store))

    async def load_authorized(self, scope, markdown_id, bundles):
        selection = await self.repository.version_for_markdown(scope, markdown_id)
        if not selection:
            raise Hidden
        version = await versions.version(self.db, scope.doc, selection.version_id)
        if (version.markdown_id != markdown_id or version.state == "published" and version.version_id != scope.display
                or version.state == "history" and not scope.history or version.state == "candidate" and not scope.preview):
            raise Hidden
        try:
            node = await versions.load(self.db, bundles, scope.doc, version.actor_id, markdown_id,
                                       "markdown", version_id=version.version_id)
            return MarkdownInput(scope.doc, markdown_id, node.data.decode("utf8"), node.obj.sha,
                                 node.spec.get("implementation"), (node.spec.get("options") or {}).get("caption_manifest"))
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise Unavailable from exc


def build_view(build):
    spec = build.snapshot.get("compute") if isinstance(build.snapshot, dict) else None
    spec = spec if isinstance(spec, dict) else {}
    model, params = spec.get("model"), spec.get("options")
    sid = model.get("strategy_id") if isinstance(model, dict) else None
    sid = sid if isinstance(sid, str) else None
    status = (build.artifact_state if build.artifact_state != "verified" else
              build.stage_state if build.run_state == "succeeded" else build.run_state)
    label = _STRATEGY_NAMES.get(sid, sid or build.strategy_rev)
    if sid == "cdp_native" and spec.get("implementation") == COMPACT_REV:
        label = "CDP Native V2"
    return BuildView(
        build_id=build.build_id, doc_id=build.doc_id, markdown_id=build.markdown_id,
        strategy_id=sid, display_name=label,
        strategy_rev=build.strategy_rev, params_hash=build.params_hash.hex(),
        params=params if isinstance(params, dict) else None,
        created_at=build.created_at, chunk_count=build.count, status=status,
        validation="passed_at_build" if complete(build) and spec.get("validation_rev") == 1 else "not_recorded",
    )


class ChunkBuildReader(ChunkAccess):
    async def read(self, kb_id, doc_id, build_id=None, *, after=None, page_size=100, offset=0):
        async with self.assets.transaction():
            doc, scope = await self.scope(kb_id, doc_id)
            self.assets.checks.require(type(doc), doc_id, self.access.document(), rev=doc.rev)
            if build_id is None:
                return [build_view(build) for build in await self.repository.list(scope, limit=page_size, offset=offset)]
            build = await self.repository.get(scope, build_id)
            if build is None:
                raise Hidden
            if after is None:
                return build_view(build)
            if not complete(build):
                raise Hidden
            rows, more = await self.repository.page(doc_id, build_id, after=after, page_size=page_size)
            items = [ChunkView(chunk_id=chunk.chunk_id, seq=chunk.seq, sha=chunk.sha.hex(), text=chunk.text,
                               span=chunk.span, metadata_rev=chunk.metadata_rev, metadata=chunk.metadata_json)
                     for chunk in rows]
            return ChunkPage(build_id=build_id, total=build.count, items=items,
                             next_cursor=f"{build_id.hex}:{items[-1].seq}" if more else None)


class ChunkBuildService(ChunkAccess):
    """Internal entry point. Its session and service principal come from the caller's authority."""

    async def build(self, *, kb_id, doc_id, markdown_id, strategy_id, request_key, service_id,
                    params=None, force=False, accepted_snapshot=None):
        if not isinstance(request_key, str) or not re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", request_key):
            raise Conflict
        async with self.assets.transaction(service_id):
            doc, scope = await self.scope(kb_id, doc_id, "process")
            service = await self.db.scalar(select(Principal).filter_by(
                principal_id=service_id, kind="service", status="active"))
            if not service or service_id == self.actor:
                raise Unavailable
            bundles = Bundles(self.assets.store)
            source = await MarkdownVersionAdapter(self.assets, kb_id).load_authorized(scope, markdown_id, bundles)
            if accepted_snapshot is None:
                _, settings = await load(self.db)
                selected = next((i for i in candidates(settings) if i.strategy_id == strategy_id), None)
                if selected is None:
                    raise StrategyUnavailableError("CHUNK_STRATEGY_DISABLED")
                revision = selected.implementation_rev
            else:
                revision = accepted_snapshot.get("implementation_rev")
            if strategy_id != "cdp_native" or revision != COMPACT_REV:
                raise StrategyConfigError("CHUNK_SNAPSHOT_MISMATCH")
            from app.services.chunking.captions import CAPTION_REV
            if (source.enhancement == CAPTION_REV and revision not in EVIDENCE_REVS
                    or revision in EVIDENCE_REVS and source.enhancement in ("vlm-caption-v3", "vlm-caption-v4")):
                raise StrategyConfigError("CHUNK_CAPTION_VERSION_MISMATCH")
            strategy = REGISTRY.get(strategy_id, revision)
            if not strategy.available:
                if strategy_id == "token_window":
                    raise TokenizerUnavailableError(strategy.unavailable_reason)
                raise StrategyUnavailableError(strategy.unavailable_reason)
            info = REGISTRY.info(strategy_id, revision)
            if accepted_snapshot is None:
                overrides = dict(params or {})
                for key, value in fixed(info).items():
                    if overrides.pop(key, value) != value:
                        raise StrategyConfigError("CHUNK_IDENTITY_INVALID")
                normalized = normalize(info, {**settings.strategies[strategy_id].params, **overrides})
            else:
                normalized = execution_params(info, accepted_snapshot)
            identity = BuildIdentity(
                source, strategy_id, strategy.strategy_rev, normalized, strategy.implementation_rev
            )
            signature = build_request_signature(
                doc_id, markdown_id, strategy_id, strategy.strategy_rev, normalized, force
            )
            validator = BuildValidator(self.repository, bundles)

            receipt = await self.repository.receipt(doc_id, self.actor, request_key)
            if receipt:
                if receipt.request_digest != signature or receipt.target != 3:
                    raise Conflict
                if receipt.run_state != "succeeded" or receipt.artifact_id is None:
                    raise Unavailable
                build = await self.repository.get(scope, receipt.artifact_id)
                await validator.validate(build, identity)
                return build_view(build)

            # The document's active target FK also includes publish_generation.
            if doc.target_run_id is not None:
                raise Conflict
            if not force:
                build = await self._compatible(scope, identity, validator)
                if build:
                    claim = await self._record(doc, service, request_key, signature, identity, force)
                    await self.repository.link(doc_id, claim.stage, "reuse", "build/root", build.build_id)
                    return build_view(build)

            if strategy.implementation_rev in EVIDENCE_REVS:
                from app.services.structure_bundle import quality_build
                chunks = await quality_build(self.db, bundles, source, strategy, normalized)
            else:
                chunks = await to_thread.run_sync(strategy.chunk, source.markdown, normalized)
            if strategy.implementation_rev == "s7.58k.2":
                from app.services.chunking.linked import validate_attachments
                validate_attachments(source.markdown, chunks)
            if strategy.implementation_rev in ("s7.58k.1", "s7.58k.2"):
                from app.services.structure_bundle import annotate_build
                chunks = await annotate_build(self.db, bundles, source, chunks)
            manifest = await to_thread.run_sync(output_manifest, identity, chunks)
            claim = await self._record(doc, service, request_key, signature, identity, force)
            return await self._persist(claim, scope, identity, chunks, manifest, validator)

    async def _compatible(self, scope, identity, validator):
        candidates = self.repository.candidates(scope, identity.source.markdown_id,
                                               identity.strategy_rev, identity.params_hash)
        async with aclosing(candidates):
            async for build in candidates:
                try:
                    await validator.validate(build, identity)
                    return build
                except (Unavailable, ValueError, KeyError, TypeError, AttributeError, OSError):
                    continue

    async def _record(self, doc, service, key, signature, identity, force):
        db, did = self.db, doc.kb_document_id
        run, stage, attempt = uuid4(), uuid4(), uuid4()
        namespace = f"{run.hex}/{stage.hex}/{attempt.hex}/1"
        doc.publish_generation = await db.scalar(text("""SELECT greatest(:current, max(publish_generation)) + 1
            FROM v5_runs WHERE doc_id=:doc"""), {"current": doc.publish_generation, "doc": did})
        doc.rev += 1
        await write(db, """INSERT INTO v5_runs(run_id,doc_id,actor_id,content_id,request_key,request_digest,
            target,mode,snapshot,publish_generation,run_state,publish_eligible,service_id,service_epoch,
            actor_epoch,delegated_action,completed_mask)
            VALUES(:run,:doc,:actor,:content,:key,:sig,3,:mode,CAST(:snap AS jsonb),:generation,
            'succeeded',false,:service,:service_epoch,:actor_epoch,'process',7)""",
            run=run, doc=did, actor=self.actor, content=doc.content_id, key=key, sig=signature,
            mode="rebuild" if force else "advance", snap=json.dumps(dict(compute=identity.spec, force=force)),
            generation=doc.publish_generation, service=service.principal_id, service_epoch=service.auth_epoch,
            actor_epoch=self.assets.actor.auth_epoch)
        await write(db, """INSERT INTO v5_stages(stage_id,doc_id,run_id,step,partition,state,fp,due,priority)
            VALUES(:stage,:doc,:run,'chunk','root','waiting',:fp,clock_timestamp(),0)""",
            stage=stage, doc=did, run=run, fp=digest(identity.spec))
        await write(db, """INSERT INTO v5_attempts(attempt_id,run_id,stage_id,worker_id,instance_id,
            fencing_token,namespace,heartbeat,lease_expires_at,state,progress,publication_digest)
            VALUES(:attempt,:run,:stage,:service,:instance,1,:namespace,statement_timestamp(),
                   statement_timestamp()+interval '1 minute','succeeded',100,:sig)""",
            attempt=attempt, run=run, stage=stage, service=service.principal_id, instance=uuid4(),
            namespace=namespace, sig=signature)
        await write(db, """UPDATE v5_stages SET state='succeeded',winner_id=:attempt,
            attempt_count=1,fencing_token=1 WHERE stage_id=:stage""", attempt=attempt, stage=stage)
        await self.repository.link(did, stage, "input", "markdown/root", identity.source.markdown_id)
        return Claim(run, stage, attempt, 1, namespace)

    async def _persist(self, claim, scope, identity, chunks, manifest, validator):
        db, bundles = self.db, validator.bundles
        build_id, oid = uuid4(), uuid4()
        generation = await db.scalar(text("SELECT nextval('storage_generation')"))
        key = f"{claim.namespace}/{oid.hex}.{generation}.zip"
        await write(db, """INSERT INTO stored_objects(object_id,generation,backend,object_key,object_version,
            checksum,size,state,attempt_id) VALUES(:oid,:generation,'local',:key,:version,:sha,:size,'staged',:attempt)""",
            oid=oid, generation=generation, key=key, version=str(generation), sha=sha256(manifest).digest(),
            size=len(manifest), attempt=claim.attempt)
        obj = (await db.execute(text("SELECT * FROM stored_objects WHERE object_id=:oid"), {"oid": oid})).one()
        path = bundles.path(key)
        try:
            await to_thread.run_sync(bundles.seal, key, manifest)
            _, proof = await to_thread.run_sync(versions.read, bundles, obj)
            await versions.register(db, claim, scope.doc, versions.Node(build_id, identity.spec, manifest, obj, proof))
            await self.repository.link(scope.doc, claim.stage, "output", "build/root", build_id)
            await self.repository.persist(build_id, identity.source, identity.strategy_rev,
                                          identity.params_hash, chunks, METADATA_SCHEMA_REV)
            build = await self.repository.get(scope, build_id)
            await validator.validate(build, identity)
            return build_view(build)
        except BaseException:
            # A failure here happens before commit. Leave the file alone after an ambiguous commit.
            if path.exists():
                path.chmod(0o600)
                path.unlink()
            raise
