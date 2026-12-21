"""TX7 operations. Callers own the transaction. Lock principal before session writes."""
from datetime import datetime, timedelta, timezone
from uuid import uuid4

from sqlalchemy import delete, func, insert, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert

from app.models.identity import (
    IdentityAuditEvent,
    IdentitySession,
    LocalCredential,
    Principal,
    UserAccount,
)


BROWSER_SESSION_EXPIRY = datetime(9999, 12, 31, tzinfo=timezone.utc)
# First byte of the existing 49-byte verifier. The high bit means that the
# scrypt-v1 verifier must be replaced by its owner before business access.
SCRYPT_V1 = 1
INITIAL_SCRYPT_V1 = 0x80 | SCRYPT_V1


class IdentityRepository:
    def __init__(self, db):
        self.db = db

    async def provision(self, issuer, subject, kind):
        statement = pg_insert(Principal).values(
            principal_id=uuid4(), issuer=issuer, subject=subject, kind=kind, status="active"
        ).on_conflict_do_nothing(index_elements=["issuer", "subject"]).returning(Principal.principal_id)
        return await self.db.scalar(statement)

    async def provision_user(self, issuer, subject, name, role):
        user_id = await self.provision(issuer, subject, "user")
        if user_id is None:
            return None
        await self.db.execute(insert(UserAccount).values(
            user_id=user_id, name=name, role=role, status="ACTIVE"
        ))
        return user_id

    async def lock(self, *conditions, share=False):
        return await self.db.scalar(select(Principal).where(*conditions).with_for_update(read=share)
                                    .execution_options(populate_existing=True))

    async def lock_principals(self, user_ids):
        ids = tuple(sorted(set(user_ids)))
        if not ids:
            return {}
        rows = await self.db.scalars(
            select(Principal).where(Principal.principal_id.in_(ids))
            .order_by(Principal.principal_id).with_for_update()
            .execution_options(populate_existing=True)
        )
        return {row.principal_id: row for row in rows}

    async def lock_accounts(self, user_ids):
        ids = tuple(sorted(set(user_ids)))
        if not ids:
            return {}
        rows = await self.db.scalars(
            select(UserAccount).where(UserAccount.user_id.in_(ids))
            .order_by(UserAccount.user_id).with_for_update()
            .execution_options(populate_existing=True)
        )
        return {row.user_id: row for row in rows}

    async def account(self, user_id, *, lock=False, share=False):
        stmt = select(UserAccount).where(UserAccount.user_id == user_id)
        if lock:
            stmt = stmt.with_for_update()
        elif share:
            stmt = stmt.with_for_update(read=True)
        return await self.db.scalar(stmt.execution_options(populate_existing=True))

    async def verifier(self, user_id):
        return await self.db.scalar(select(LocalCredential.password_hash).where(LocalCredential.user_id == user_id))

    async def set_verifier(self, user_id, verifier, *, self_change=False):
        stmt = pg_insert(LocalCredential).values(user_id=user_id, password_hash=verifier)
        replacement = stmt.excluded.password_hash
        if not self_change:
            # Administrative resets revoke old sessions, but cannot complete a
            # mandatory first-login password change on somebody else's behalf.
            from sqlalchemy import case
            replacement = case(
                (func.get_byte(LocalCredential.password_hash, 0) == INITIAL_SCRYPT_V1,
                 func.set_byte(replacement, 0, INITIAL_SCRYPT_V1)),
                else_=replacement,
            )
        await self.db.execute(stmt.on_conflict_do_update(
            index_elements=["user_id"], set_={"password_hash": replacement}))

    async def rotate(self, principal):
        principal.auth_epoch += 1
        await self.db.flush()
        await self.db.execute(update(IdentitySession).where(
            IdentitySession.user_id == principal.principal_id,
            IdentitySession.revoked_at.is_(None)
        ).values(revoked_at=func.clock_timestamp()))

    async def issue(self, principal, digest, seconds):
        # The schema requires a finite timestamp even for browser sessions.
        expiry = (BROWSER_SESSION_EXPIRY if seconds is None
                  else func.clock_timestamp() + timedelta(seconds=seconds))
        await self.db.execute(insert(IdentitySession).values(
            session_id=uuid4(), user_id=principal.principal_id, token_digest=digest,
            epoch=principal.auth_epoch, expiry=expiry))

    async def mark_login(self, user_id):
        await self.db.execute(update(UserAccount).where(UserAccount.user_id == user_id).values(
            last_login_at=func.clock_timestamp()))

    async def resolve(self, digest, *, share=False):
        session = await self.resolve_session(digest, share=share)
        return session[:2] if session and not session[2] else None

    async def resolve_session(self, digest, *, share=False):
        # Resolve the FK first. After waiting on TX7, read validity in a fresh statement.
        owner = await self.db.scalar(select(IdentitySession.user_id).where(IdentitySession.token_digest == digest))
        if owner is None:
            return None
        principal = await self.lock(Principal.principal_id == owner, share=share)
        if (not principal or principal.status != "active" or principal.kind != "user"
                or principal.issuer != "local"):
            return None
        account = await self.account(owner, share=True)
        if not account or account.status != "ACTIVE":
            return None
        marker = select(func.get_byte(LocalCredential.password_hash, 0)).where(
            LocalCredential.user_id == owner).scalar_subquery()
        valid = (await self.db.execute(select(IdentitySession.session_id, marker).where(
            IdentitySession.user_id == owner, IdentitySession.token_digest == digest,
            IdentitySession.epoch == principal.auth_epoch, IdentitySession.revoked_at.is_(None),
            IdentitySession.expiry > func.clock_timestamp()).with_for_update(read=True))).one_or_none()
        return (principal, account, valid[1] == INITIAL_SCRYPT_V1) if valid else None

    async def audit(self, actor_id, action, outcome, target_user_id=None, *, details=None):
        await self.db.execute(insert(IdentityAuditEvent).values(
            event_id=uuid4(), actor_id=actor_id, target_user_id=target_user_id,
            action=action, outcome=outcome, details=details))

    async def prune(self):
        await self.db.execute(delete(IdentitySession).where(
            (IdentitySession.expiry <= func.clock_timestamp())
            | ((IdentitySession.expiry == BROWSER_SESSION_EXPIRY) & IdentitySession.revoked_at.is_not(None))
        ))
