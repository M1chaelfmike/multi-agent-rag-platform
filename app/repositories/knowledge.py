"""Resource SQL. Resource predicates are supplied by the policy at the service boundary."""
from uuid import uuid4

from sqlalchemy import func, insert, or_, select

from app.models.identity import IdentityAuditEvent, Principal, UserAccount
from app.models.knowledge import Grant, KBDocument, KnowledgeBase
from app.repositories.assets import Hidden


async def audit(db, actor, action, outcome="allow", **target):
    await db.execute(insert(IdentityAuditEvent).values(
        event_id=uuid4(), actor_id=actor, action=action, outcome=outcome, **target))


async def locked(db, model, *where):
    result = await db.scalar(select(model).where(*where).with_for_update().execution_options(populate_existing=True))
    # A grant may have been revoked by the holder while SELECT FOR UPDATE
    # waited. Re-evaluate the policy in a new READ COMMITTED snapshot.
    if result is None or not await db.scalar(select(select(model).where(*where).exists())):
        raise Hidden
    return result


async def candidate(db, kb_id, content_id, predicate, selected):
    stmt = select(KBDocument).filter_by(kb_id=kb_id, content_id=content_id).where(predicate)
    if selected is not None:
        stmt = stmt.where(KBDocument.kb_document_id == selected)
    doc = await db.scalar(stmt.order_by(KBDocument.kb_document_id).limit(1).with_for_update()
                          .execution_options(populate_existing=True))
    if selected is not None and not doc:
        raise Hidden
    return doc


async def grants(db, kind, key, grantee=None):
    column = {"kb_id": Grant.kb_id, "doc_id": Grant.doc_id, "asset_id": Grant.asset_id}[kind]
    stmt = select(Grant).where(column == key, Grant.revoked_at.is_(None))
    if grantee is not None:
        stmt = stmt.filter_by(grantee_id=grantee).with_for_update()
    return list(await db.scalars(stmt.order_by(Grant.grant_id).execution_options(populate_existing=True)))


async def memberships(db, kb_id):
    rows = await db.execute(
        select(
            Grant.grantee_id,
            Grant.action,
            Principal.subject,
            UserAccount.name,
            UserAccount.status,
            UserAccount.role,
        )
        .select_from(Grant)
        .join(Principal, Principal.principal_id == Grant.grantee_id)
        .join(UserAccount, UserAccount.user_id == Grant.grantee_id)
        .where(
            Grant.kb_id == kb_id,
            Grant.action.in_(("view", "add")),
            Grant.effect == "allow",
            Grant.revoked_at.is_(None),
            or_(Grant.expiry.is_(None), Grant.expiry > func.clock_timestamp()),
            Principal.issuer == "local",
            Principal.kind == "user",
        )
        .order_by(
            func.coalesce(UserAccount.name, Principal.subject),
            Principal.subject,
            Grant.grantee_id,
            Grant.action,
        )
    )
    return rows.all()


async def active_user(db, who):
    return await db.scalar(
        select(Principal.principal_id)
        .select_from(Principal)
        .join(UserAccount, UserAccount.user_id == Principal.principal_id)
        .where(
            Principal.principal_id == who,
            Principal.issuer == "local",
            Principal.kind == "user",
            Principal.status == "active",
            UserAccount.status == "ACTIVE",
        )
    )


async def allow(db, actor, who, actions, **target):
    for action in sorted(actions):
        key = uuid4()
        await db.execute(insert(Grant).values(grant_id=key, grantee_id=who, action=action, effect="allow", **target))
        await audit(db, actor, "knowledge.grant", grant_id=key)
