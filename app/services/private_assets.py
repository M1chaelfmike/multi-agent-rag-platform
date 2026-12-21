"""Authorized asset operations. No legacy upload, processing or global hash lookup API."""
from contextlib import asynccontextmanager
from datetime import timedelta
from hashlib import sha256
import json
import logging
from uuid import UUID, uuid4

from anyio import to_thread
from sqlalchemy import insert, select, text
from sqlalchemy.exc import DBAPIError

from app.models.assets import Asset, Content, Occurrence, Pin, UploadBatch
from app.models.knowledge import KBDocument, KnowledgeBase
from app.repositories import assets as repo
from app.repositories.identity import IdentityRepository
from app.models.identity import Principal
from app.services.authorization import Checks, Decision, Policy, Forbidden
from app.schemas.private_assets import AssetView, Receipt
from app.services.asset_storage import InvalidUpload, Unavailable
from app.services.authentication import PrincipalContext, resolve_context
from app.services.user_display import resolve_account_display, resolve_account_displays

logger = logging.getLogger(__name__)


def file_type_for(domain):
    return "pdf" if domain == repo.DOMAIN else domain


def domain_for_file_type(file_type):
    normalized = file_type.strip().lower()
    return repo.DOMAIN if normalized == "pdf" else normalized


class Unauthorized(Exception):
    pass


class Assets:
    def __init__(self, db, actor: PrincipalContext, token, store, grace=86400):
        if not isinstance(actor, PrincipalContext) or not isinstance(token, str):
            raise Unauthorized
        self.policy = Policy(actor)
        self.checks = self._current = None
        self.db, self.actor, self.token = db, actor, token
        self.owner, self.store, self.grace = actor.principal_id, store, grace

    async def authenticate(self, *, share=False):
        if self.owner != self.actor.principal_id or self.policy.actor != self.owner:
            raise Unauthorized
        if await resolve_context(self.db, self.token, share=share) != self.actor:
            raise Unauthorized

    @asynccontextmanager
    async def transaction(self, grantee=None, *, share_identity=False):
        async with self.db.begin():
            await self.timeouts()
            if grantee is not None:
                await self.db.execute(select(Principal.principal_id).where(
                    Principal.principal_id.in_([self.owner, grantee])
                ).order_by(Principal.principal_id).with_for_update())
            await self.authenticate(share=share_identity)
            self.checks = self._current = Checks()
            try:
                yield
                await self.db.flush()
                await self.authenticate(share=share_identity)
                await self.checks.verify(self.db)
            finally:
                self._current = None

    def active(self):
        if self._current is None or not self.db.in_transaction():
            raise Unauthorized

    async def _require_kb_context(self, kb_id, asset_id):
        predicate = self.policy.library("view")
        if not await self.db.scalar(
            select(KnowledgeBase.kb_id).where(
                KnowledgeBase.kb_id == kb_id, predicate
            )
        ):
            raise repo.Hidden
        self.checks.require(KnowledgeBase, kb_id, predicate)
        doc_id = await self.db.scalar(
            select(KBDocument.kb_document_id)
            .join(Occurrence, Occurrence.doc_id == KBDocument.kb_document_id)
            .where(
                Occurrence.asset_id == asset_id,
                Occurrence.state == "registered",
                KBDocument.kb_id == kb_id,
                KBDocument.state == "active",
                self.policy.document(),
            )
            .order_by(KBDocument.kb_document_id)
            .limit(1)
        )
        if doc_id is None:
            raise repo.Hidden
        self.checks.require(
            KBDocument, doc_id,
            self.policy.document() & (KBDocument.kb_id == kb_id),
        )

    async def handoff(self, send):
        """Only the short ASGI handoff is protected. Serialization and padding happen outside."""
        async with self.db.begin():
            await self.timeouts()
            await self.authenticate(share=True)
            await self.checks.lock(self.db)
            await self.authenticate(share=True)
            await self.checks.verify(self.db)
            await send()

    async def require(self, asset, action):
        self.active()
        predicate = self.policy.asset(action)
        if not await self.db.scalar(select(Asset.asset_id).where(Asset.asset_id == asset.asset_id, predicate)):
            if action != "view" and await self.db.scalar(select(Asset.asset_id).where(
                    Asset.asset_id == asset.asset_id, self.policy.asset("view"))):
                raise Forbidden
            raise repo.Hidden
        self.checks.require(Asset, asset.asset_id, predicate)

    async def authorize(self, kind, target, action, *, epoch=None, rev=None):
        """A point-in-time decision, never a ticket. Call under transaction() for protected work."""
        from app.models.knowledge import KBDocument as Doc, KnowledgeBase as KB
        from app.repositories.knowledge import locked, audit
        self.active()
        await self.authenticate()

        def decision(allowed, reason, epochs=()):
            return Decision(self.actor, kind, target, action, allowed, reason, epochs)
        if kind not in ("asset", "kb", "doc") or not isinstance(target, UUID) or not isinstance(action, str):
            await audit(self.db, self.owner, "resource.invalid", outcome="deny")
            return decision(False, "invalid_context")
        try:
            epochs = ()
            if kind == "doc":
                parent = await self.db.scalar(select(Doc.kb_id).where(Doc.kb_document_id == target))
                if not parent:
                    raise repo.Hidden
                kb = await locked(self.db, KB, KB.kb_id == parent, self.policy.library("view"))
                epochs = (kb.policy_epoch,)
                self.checks.require(KB, parent, self.policy.library("view"))
                model, key, predicate = Doc, Doc.kb_document_id, self.policy.document(action) & (Doc.kb_id == parent)
            elif kind == "kb":
                model, key, predicate = KB, KB.kb_id, self.policy.library(action)
            else:
                model, key, predicate = Asset, Asset.asset_id, self.policy.asset(action)
            row = await locked(self.db, model, key == target, predicate)
            epochs += (row.policy_epoch,)
            if (epoch is not None and epochs != epoch) or (rev is not None and row.rev != rev):
                raise repo.Hidden
            self.checks.require(model, target, predicate, rev=row.rev)
            await audit(self.db, self.owner, kind + "." + action, **{kind + "_id": target})
            return decision(True, "current_policy", epochs)
        except repo.Hidden:
            await audit(self.db, self.owner, "resource.denied", outcome="deny")
            return decision(False, "inactive_or_not_permitted")

    async def timeouts(self):
        await self.db.execute(text("SET LOCAL lock_timeout='3s'"))
        await self.db.execute(text("SET LOCAL statement_timeout='10s'"))

    async def deny(self, action):
        async with self.transaction():
            await repo.audit(self.db, self.owner, action, outcome="deny")

    async def upload(self, stream, options, key):
        async with self.store.stage(stream) as staged:
            payload = json.dumps(["upload", repo.SCOPE, options.model_dump(mode="json"),
                                  staged.checksum.hex(), staged.size], separators=(",", ":"), sort_keys=True)
            digest = sha256(payload.encode()).digest()
            for attempt in range(3):
                try:
                    async with self.transaction():
                        candidate = await repo.lookup(self.db, staged.checksum)
                    proof = None
                    if candidate:
                        proof = await to_thread.run_sync(self.store.verify, candidate[1], staged)
                    return await self._accept(staged, candidate, proof, key, digest, options)
                except repo.RetryRegistration:
                    if attempt == 2:
                        raise Unavailable from None
                except DBAPIError as error:
                    if getattr(error.orig, "sqlstate", None) not in ("40001", "40P01") or attempt == 2:
                        raise

    async def _accept(self, staged, candidate, proof, key, digest, options):
        db = self.db
        publishing = None
        try:
            async with self.transaction():
                batch, replay = await repo.claim(db, self.owner, key, digest)
                asset = None
                if candidate:
                    content_id, value = candidate
                    asset = await repo.owned(db, self.owner, content_id=content_id)
                    if replay and (not asset or asset.asset_id != replay):
                        raise repo.Hidden
                    original = await repo.lock_original(db, content_id)
                    if original.value != value:
                        raise repo.RetryRegistration
                    proof.check()
                    if asset:
                        original.source(asset)
                        if await original.expire(db, asset, self.grace):
                            if replay:
                                return None  # Commit TX2 before refusing an expired receipt.
                            asset = None
                elif replay:
                    raise repo.RetryRegistration
                else:
                    original = await repo.register(db, staged)
                if asset is None:
                    if options.expires_at and options.expires_at <= await repo.now(db):
                        raise InvalidUpload
                    asset = Asset(asset_id=uuid4(), owner_id=self.owner, content_id=original.content.content_id,
                                  name=options.name, ephemeral=options.expires_at is not None,
                                  expires_at=options.expires_at, state="active")
                    db.add(asset)
                    await db.flush()
                    original.protect(db, asset)
                if not replay:
                    receipt = sha256(digest + batch.bytes + asset.asset_id.bytes).digest()
                    await db.execute(insert(Occurrence).values(
                        occurrence_id=uuid4(), batch_id=batch, ordinal=0, asset_id=asset.asset_id,
                        receipt_digest=receipt, state="registered"))
                await self.require(asset, "use")
                await repo.audit(db, self.owner, "asset.upload", asset.asset_id)
                await db.flush()
                if not candidate:
                    publishing = original.value
                    self.store.publish(staged, publishing)
                else:
                    proof.check()
                if asset.ephemeral and asset.expires_at <= await repo.now(db):
                    raise repo.Hidden
                return Receipt(batch_id=batch, asset_id=asset.asset_id)
        except BaseException:
            if publishing:
                logger.error("Reconcile asset publication batch=%s", batch)
            raise

    async def locked(self, asset_id):
        """Admission only. KB rights never imply source use."""
        return await self._resolve(asset_id, "use")

    async def _resolve(self, asset_id, action):
        """Inside transaction(): recheck scope, source protection, generation and DB deadline.

        None means commit expiration first. Never throw a denial inside TX2 for this result.
        """
        self.active()
        await self.authenticate()
        # Owners also resolve overdue rows to finish TX2. Shared grants never admit temporary assets.
        asset = await self.db.scalar(select(Asset).where(
            Asset.asset_id == asset_id, Asset.state == "active",
            (Asset.owner_id == self.owner) | self.policy.asset("view")
        ).with_for_update().execution_options(populate_existing=True))
        if not asset:
            raise repo.Hidden
        original = await repo.lock_original(self.db, asset.content_id)
        original.source(asset)
        if await original.expire(self.db, asset, self.grace):
            return None
        await self.require(asset, action)
        return asset, original

    async def promote_locked(self, asset):
        """Caller owns transaction and source locks. No independent commit."""
        await self.authenticate()
        await self.require(asset, "modify")
        if asset.ephemeral:
            if asset.owner_id != self.owner or asset.state != "active":
                raise repo.Hidden
            if asset.expires_at <= await repo.now(self.db):
                return False
            asset.ephemeral, asset.expires_at = False, None
            asset.rev += 1
            asset.policy_epoch += 1
        return True

    async def inspect(self, asset_id, *, promote=False, kb_id=None):
        async with self.transaction():
            pair = await self._resolve(asset_id, "modify" if promote else "view")
            if not pair:
                return None
            if kb_id is not None:
                await self._require_kb_context(kb_id, asset_id)
            value = pair[1].value
        proof = await to_thread.run_sync(self.store.verify, value)
        async with self.transaction():
            pair = await self._resolve(asset_id, "modify" if promote else "view")
            if not pair:
                return None
            asset, original = pair
            if original.value != value:
                raise Unavailable
            if kb_id is not None:
                await self._require_kb_context(kb_id, asset_id)
            proof.check()
            if promote and not await self.promote_locked(asset):
                await original.expire(self.db, asset, self.grace)
                return None
            await repo.audit(self.db, self.owner, "asset.promote" if promote else "asset.read", asset_id)
            display = await resolve_account_display(self.db, asset.owner_id)
            return AssetView(
                asset_id=asset.asset_id,
                name=asset.name,
                file_type=file_type_for(original.content.domain),
                size_bytes=original.content.size,
                ephemeral=asset.ephemeral,
                expires_at=asset.expires_at,
                rev=asset.rev,
                owner_display=display,
            )

    async def listing(
        self, history=False, batch_id=None, *, offset=0, limit=100, counted=False,
        q=None, kb_id=None,
    ):
        async with self.transaction():
            if history:
                order = (UploadBatch.received_at.desc(), UploadBatch.batch_id)
                stmt = (select(UploadBatch.batch_id, Asset.asset_id)
                        .join(Occurrence, Occurrence.batch_id == UploadBatch.batch_id)
                        .join(Asset, Asset.asset_id == Occurrence.asset_id)
                        .where(self.policy.asset("history"), UploadBatch.actor_id == self.owner,
                               UploadBatch.operation == "upload", UploadBatch.scope_key == repo.SCOPE,
                               UploadBatch.state == "sealed", Occurrence.state == "registered")
                        .order_by(*order))
                if batch_id:
                    stmt = stmt.where(UploadBatch.batch_id == batch_id)
                rows, total = await self.checks.page(self.db, stmt, offset, limit, order, counted=counted)
                items = [Receipt(batch_id=b, asset_id=a) for b, a in rows]
            else:
                if kb_id is not None:
                    predicate = self.policy.library("add")
                    if not await self.db.scalar(
                        select(KnowledgeBase.kb_id).where(
                            KnowledgeBase.kb_id == kb_id, predicate
                        )
                    ):
                        if await self.db.scalar(
                            select(KnowledgeBase.kb_id).where(
                                KnowledgeBase.kb_id == kb_id,
                                self.policy.library("view"),
                            )
                        ):
                            raise Forbidden
                        raise repo.Hidden
                    self.checks.require(KnowledgeBase, kb_id, predicate)
                stmt = select(
                    Asset.asset_id,
                    Asset.name,
                    Content.domain,
                    Content.size,
                    Asset.ephemeral,
                    Asset.expires_at,
                    Asset.rev,
                    Asset.owner_id,
                ).join(
                    Content, Content.content_id == Asset.content_id
                ).where(self.policy.asset("view"))
                if q:
                    stmt = stmt.where(Asset.name.icontains(q.strip(), autoescape=True))
                if kb_id is not None:
                    linked = select(KBDocument.kb_document_id).where(
                        KBDocument.kb_id == kb_id,
                        KBDocument.content_id == Asset.content_id,
                        KBDocument.state == "active",
                        self.policy.document(),
                    ).correlate(Asset).exists()
                    stmt = stmt.where(~linked)
                stmt = stmt.order_by(Asset.asset_id)
                rows, total = await self.checks.page(self.db, stmt, offset, limit, (Asset.asset_id,), counted=counted)
                displays = await resolve_account_displays(self.db, (r[-1] for r in rows))
                items = [
                    AssetView(
                        asset_id=r[0],
                        name=r[1],
                        file_type=file_type_for(r[2]),
                        size_bytes=r[3],
                        ephemeral=r[4],
                        expires_at=r[5],
                        rev=r[6],
                        owner_display=displays[r[7]],
                    )
                    for r in rows
                ]
            self.checks.roots[Asset].update(i.asset_id for i in items)
            await repo.audit(self.db, self.owner, "asset.history" if history else "asset.list")
            if batch_id:
                return items[0] if items else None
            return dict(items=items, total=total) if counted else items

    async def reader(self, asset_id):
        async with self.transaction():
            pair = await self._resolve(asset_id, "download")
            if not pair:
                return None
            asset, original = pair
            clock = await repo.now(self.db)
            for pin in original.pins:
                if pin.reader_id == self.owner and pin.purpose == "stream":
                    if pin.expires_at > clock:
                        raise Unavailable
                    pin.released_at = clock
                    await self.db.flush()
            value, lease = original.value, uuid4()
            self.db.add(Pin(pin_id=lease, object_id=value.object_id, generation=value.generation,
                            reader_id=self.owner, purpose="stream", expires_at=clock + timedelta(minutes=5)))
            await repo.audit(self.db, self.owner, "asset.download", asset_id)
            self._lease = lease, value, asset.policy_epoch, asset.content_id
            return self._lease

    async def segment(self, asset_id, ticket, send):
        if getattr(self, "_lease", None) != ticket:
            raise Unauthorized
        lease, value, epoch, _ = ticket
        async with self.transaction():
            pair = await self._resolve(asset_id, "download")
            if not pair:
                return False
            asset, original = pair
            clock = await repo.now(self.db)
            if (asset.policy_epoch != epoch or original.value != value or not any(
                    pin.pin_id == lease and pin.reader_id == self.owner and pin.expires_at > clock
                    for pin in original.pins)):
                return False
            await self.authenticate()
            await self.checks.verify(self.db)
            await send()
            return True

    async def release(self, ticket):
        # Release exactly our reader lease even if the session was revoked mid-stream.
        lease, value, _, content_id = ticket
        if getattr(self, "_lease", None) != ticket:
            raise Unauthorized
        async with self.db.begin():
            await self.timeouts()
            await IdentityRepository(self.db).lock(Principal.principal_id == self.owner)
            original = await repo.lock_original(self.db, content_id)
            if original.value != value:
                raise Unavailable
            for pin in original.pins:
                if pin.pin_id == lease and pin.reader_id == self.owner and pin.purpose == "stream":
                    pin.released_at = await repo.now(self.db)
                    await original.mark_if_last(self.db, pin.released_at, self.grace)
                    break
