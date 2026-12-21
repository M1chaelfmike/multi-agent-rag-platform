"""TX1/TX2/TX8. Caller holds principal, then request and asset before object locks."""
from dataclasses import dataclass
from datetime import timedelta
from uuid import uuid4

from sqlalchemy import func, insert, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert

from app.models.assets import Asset, Cleanup, Content, DeletionRecord, Occurrence, Pin, StoredObject, UploadBatch
from app.models.identity import IdentityAuditEvent
from app.models.knowledge import KBDocument
from app.services.asset_storage import Manifest, Unavailable

DOMAIN = "private-originals-v1"
SCOPE = "private"
REUSABLE = ("verified", "marked")


class RetryRegistration(Exception):
    """A concurrent registration won. Roll back the whole attempt and verify that winner."""


class Hidden(Exception):
    pass


class Conflict(Exception):
    pass


async def now(db):
    return await db.scalar(select(func.clock_timestamp()))


async def audit(db, actor, action, asset=None, outcome="allow"):
    await db.execute(insert(IdentityAuditEvent).values(
        event_id=uuid4(), actor_id=actor, asset_id=asset, action=action, outcome=outcome))


async def claim_receipt(db, actor, operation, scope_key, key, digest):
    # The receipt is sealed only at commit together with its occurrence and protection.
    scope = dict(actor_id=actor, operation=operation, scope_key=scope_key, request_key=key)
    batch = await db.scalar(pg_insert(UploadBatch).values(
        **scope, batch_id=uuid4(), payload_digest=digest, state="sealed"
    ).on_conflict_do_nothing(index_elements=list(scope)).returning(UploadBatch.batch_id))
    if batch:
        return batch, None
    previous = await db.scalar(select(UploadBatch).filter_by(**scope))
    if not previous or previous.payload_digest != digest or previous.state != "sealed":
        raise Conflict
    occurrence = await db.scalar(select(Occurrence).filter_by(
        batch_id=previous.batch_id, ordinal=0, state="registered"))
    if not occurrence or not occurrence.asset_id:
        raise Hidden
    return previous.batch_id, occurrence


async def claim(db, actor, key, digest):
    batch, occurrence = await claim_receipt(db, actor, "upload", SCOPE, key, digest)
    return batch, occurrence.asset_id if occurrence else None


async def owned(db, owner, **criteria):
    row = await db.scalar(select(Asset).filter_by(owner_id=owner, state="active", **criteria)
                          .with_for_update().execution_options(populate_existing=True))
    return row


def manifest(content, obj):
    if (not obj or content.domain != DOMAIN or content.state not in REUSABLE
            or obj.state != {"verified": "live", "marked": "marked"}[content.state]
            or (content.object_id, content.generation, content.sha256, content.size)
            != (obj.object_id, obj.generation, obj.checksum, obj.size)):
        raise Unavailable
    value = Manifest(obj.object_id, obj.generation, obj.checksum, obj.size)
    if (obj.backend, obj.object_key, obj.object_version) != ("local", value.key, str(value.generation)):
        raise Unavailable
    return value


async def lookup(db, digest):
    pair = (await db.execute(select(Content, StoredObject).join_from(Content, StoredObject)
                             .where(Content.domain == DOMAIN, Content.sha256 == digest,
                                    Content.state.in_(REUSABLE)).execution_options(populate_existing=True))).one_or_none()
    return (pair.Content.content_id, manifest(*pair)) if pair else None


async def register(db, incoming):
    generation = await db.scalar(text("SELECT nextval('storage_generation')"))
    value = Manifest(uuid4(), generation, incoming.checksum, incoming.size)
    obj = StoredObject(object_id=value.object_id, generation=generation, backend="local",
                       object_key=value.key, object_version=str(generation),
                       checksum=value.checksum, size=value.size, state="live", rev=0)
    db.add(obj)
    await db.flush()
    statement = pg_insert(Content).values(
        content_id=uuid4(), domain=DOMAIN, sha256=value.checksum, size=value.size,
        object_id=obj.object_id, generation=generation, state="verified"
    ).on_conflict_do_nothing(index_elements=["domain", "sha256"],
                             index_where=text("state IN ('verified','marked')")).returning(Content)
    content = await db.scalar(statement)
    if not content:
        raise RetryRegistration
    return Original(content, obj, [], None)


@dataclass
class Original:
    content: Content
    obj: StoredObject
    pins: list
    cleanup: Cleanup | None

    @property
    def value(self):
        return manifest(self.content, self.obj)

    def source(self, asset):
        if self.obj.state != "live":
            raise Unavailable
        matches = [p for p in self.pins if p.asset_id == asset.asset_id and p.purpose == "source"
                   and p.released_at is None and p.expires_at is None]
        if len(matches) != 1:
            raise Unavailable
        return matches[0]

    def transition(self, content_state, object_state):
        self.content.state, self.obj.state = content_state, object_state
        self.content.rev += 1
        self.obj.rev += 1

    def protect(self, db, asset=None, *, doc_id=None):
        if (asset is None) == (doc_id is None):
            raise ValueError("Expected one source holder")
        if self.cleanup:
            self.cleanup.phase = "cancelled"
            self.cleanup.rev += 1
            self.transition("verified", "live")
            self.cleanup = None
        pin = Pin(pin_id=uuid4(), asset_id=asset.asset_id if asset else None, doc_id=doc_id, object_id=self.obj.object_id,
                  generation=self.obj.generation, purpose="source")
        db.add(pin)
        self.pins.append(pin)

    def document_source(self, doc_id):
        matches = [p for p in self.pins if p.doc_id == doc_id and p.purpose == "source"
                   and p.released_at is None and p.expires_at is None]
        if self.obj.state != "live" or len(matches) != 1:
            raise Unavailable
        return matches[0]

    async def mark_if_last(self, db, clock, grace):
        if any(p.released_at is None and (p.expires_at is None or p.expires_at > clock) for p in self.pins):
            return
        await db.flush()
        if await db.scalar(select(Asset.asset_id).filter_by(content_id=self.content.content_id, state="active").limit(1)):
            raise Unavailable  # Missing source protection. Never infer safety from pin count alone.
        if await db.scalar(select(KBDocument.kb_document_id).where(
                KBDocument.content_id == self.content.content_id, KBDocument.state != "retired").limit(1)):
            raise Unavailable
        self.transition("marked", "marked")
        self.cleanup = Cleanup(cleanup_id=uuid4(), object_id=self.obj.object_id,
                               generation=self.obj.generation, phase="grace", marked_at=clock,
                               not_before=clock + timedelta(seconds=grace), rev=0)
        db.add(self.cleanup)
        await db.flush()

    async def expire(self, db, asset, grace):
        clock = await now(db)
        if not asset.ephemeral or asset.expires_at > clock:
            return False
        self.source(asset).released_at = clock
        asset.state = "expired"
        asset.policy_epoch += 1
        asset.rev += 1
        await db.execute(insert(DeletionRecord).values(
            deletion_id=uuid4(), actor_id=asset.owner_id, asset_id=asset.asset_id,
            permanent=False, state="revoked"))
        await audit(db, asset.owner_id, "asset.expire", asset.asset_id, "revoke")
        await self.mark_if_last(db, clock, grace)
        return True


async def lock_original(db, content_id):
    async def lock(cls, **keys):
        return await db.scalar(select(cls).filter_by(**keys).with_for_update()
                               .execution_options(populate_existing=True))

    content = await lock(Content, content_id=content_id)
    if not content:
        raise Unavailable
    keys = dict(object_id=content.object_id, generation=content.generation)
    obj = await lock(StoredObject, **keys)
    manifest(content, obj)
    pins = list(await db.scalars(select(Pin).filter_by(**keys, released_at=None).order_by(Pin.pin_id)
                                .with_for_update().execution_options(populate_existing=True)))
    cleanup = await db.scalar(select(Cleanup).filter_by(**keys).where(
        Cleanup.phase.in_(("grace", "deleting", "retry"))).with_for_update().execution_options(populate_existing=True))
    if (cleanup and cleanup.phase != "grace") or (cleanup is not None) != (obj.state == "marked"):
        raise Unavailable
    if cleanup:
        clock = await now(db)
        if any(p.expires_at is None or p.expires_at > clock for p in pins):
            raise Unavailable
    return Original(content, obj, pins, cleanup)
