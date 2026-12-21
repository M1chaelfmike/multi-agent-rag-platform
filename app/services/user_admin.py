"""Administrator user lifecycle, password management and targeted audit events."""
from __future__ import annotations

from datetime import datetime, timezone
import re
from uuid import UUID

from pydantic import SecretStr
from sqlalchemy import func, or_, select, text, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.identity import Principal, UserAccount
from app.models.knowledge import Grant, KnowledgeBase
from app.repositories.identity import IdentityRepository
from app.schemas.user_admin import (
    ChangePassword,
    ConfidentialPermissionChange,
    ConfidentialPermissionView,
    CreateUser,
    ResetPassword,
    UpdateStatus,
    UpdateUser,
    UserView,
)
from app.services.authentication import (
    ISSUER,
    PrincipalContext,
    ROLE_ADMIN,
    ROLE_SUPER_ADMIN,
    STATUS_ACTIVE,
    STATUS_DELETED,
    STATUS_DISABLED,
    password_verifier,
    validate_password,
    verify_password,
)

EMPLOYEE_ID = re.compile(r"[A-Za-z0-9_.-]{1,80}")
ADMIN_ROLES = frozenset({ROLE_ADMIN, ROLE_SUPER_ADMIN})


class UserAdminError(Exception):
    def __init__(self, status: int, code: str):
        super().__init__(code)
        self.status = status
        self.code = code


def _now():
    return datetime.now(timezone.utc)


def _view(principal: Principal, account: UserAccount) -> UserView:
    return UserView(
        user_id=principal.principal_id,
        employee_id=principal.subject,
        name=account.name,
        role=account.role,
        status=account.status,
        can_view_confidential=account.can_view_confidential,
        created_at=account.created_at,
        updated_at=account.updated_at,
        last_login_at=account.last_login_at,
    )


async def _read_actor(db: AsyncSession, actor_id: UUID):
    row = (await db.execute(
        select(Principal, UserAccount)
        .join(UserAccount, UserAccount.user_id == Principal.principal_id)
        .where(
            Principal.principal_id == actor_id,
            Principal.issuer == ISSUER,
            Principal.kind == "user",
        )
    )).one_or_none()
    if row is None:
        return None, None
    principal, account = row
    if principal.status != "active" or account.status != STATUS_ACTIVE:
        return principal, None
    return principal, account


async def _lock_pair(db: AsyncSession, actor_id: UUID, target_id: UUID | None = None):
    repo = IdentityRepository(db)
    ids = {actor_id}
    if target_id is not None:
        ids.add(target_id)
    principals = await repo.lock_principals(ids)
    accounts = await repo.lock_accounts(ids)
    return principals, accounts


def _authorized(account: UserAccount | None) -> bool:
    return account is not None and account.status == STATUS_ACTIVE and account.role in ADMIN_ROLES


def _target(
    target_principal: Principal | None,
    target_account: UserAccount | None,
    actor_account: UserAccount,
    *,
    confidential: bool = False,
):
    if (target_principal is None or target_principal.issuer != ISSUER
            or target_principal.kind != "user" or target_account is None):
        return None, UserAdminError(404, "USER_NOT_FOUND")
    if target_account.role == ROLE_SUPER_ADMIN:
        if confidential:
            return None, UserAdminError(403, "SUPER_ADMIN_PERMISSION_IMMUTABLE")
        return None, UserAdminError(404, "USER_NOT_FOUND")
    if actor_account.role == ROLE_SUPER_ADMIN:
        if target_account.role in {ROLE_ADMIN, "USER"}:
            return (target_principal, target_account), None
    elif actor_account.role == ROLE_ADMIN and target_account.role == "USER":
        if not confidential or actor_account.can_view_confidential:
            return (target_principal, target_account), None
        return None, UserAdminError(403, "CONFIDENTIAL_PERMISSION_REQUIRED")
    return None, UserAdminError(403, "FORBIDDEN")


def _audit_permission(repo, actor_id, target_id, previous, current, result="success"):
    return repo.audit(
        actor_id,
        ("user.confidential_view.granted" if current
         else "user.confidential_view.revoked"),
        "allow" if current else "revoke",
        target_id,
        details={
            "actor_user_id": str(actor_id),
            "target_user_id": str(target_id),
            "before": previous,
            "after": current,
            "result": result,
            "permission": "can_view_confidential",
        },
    )


async def _revoke_private_kb_memberships(
    db: AsyncSession,
    target_id: UUID,
    repository: IdentityRepository,
    actor_id: UUID,
):
    now = await db.scalar(select(func.clock_timestamp()))
    effective = (
        select(Grant.grant_id, Grant.kb_id)
        .join(KnowledgeBase, KnowledgeBase.kb_id == Grant.kb_id)
        .where(
            Grant.grantee_id == target_id,
            Grant.kb_id.is_not(None),
            Grant.action.in_(("view", "add")),
            Grant.effect == "allow",
            Grant.revoked_at.is_(None),
            or_(Grant.expiry.is_(None), Grant.expiry > now),
            KnowledgeBase.visibility == "private",
        )
        .with_for_update(of=Grant)
    )
    rows = (await db.execute(effective)).all()
    if not rows:
        return
    grant_ids = [row[0] for row in rows]
    kb_ids = sorted({row[1] for row in rows})
    await db.execute(
        update(Grant)
        .where(Grant.grant_id.in_(grant_ids))
        .values(revoked_at=now, rev=Grant.rev + 1)
    )
    await db.execute(
        update(KnowledgeBase)
        .where(KnowledgeBase.kb_id.in_(kb_ids))
        .values(
            policy_epoch=KnowledgeBase.policy_epoch + 1,
            rev=KnowledgeBase.rev + 1,
            updated_at=now,
        )
    )
    await repository.audit(
        actor_id,
        "user.kb_memberships_revoked",
        "revoke",
        target_id,
        details={
            "target_user_id": str(target_id),
            "private_kb_count": len(kb_ids),
            "membership_grant_count": len(grant_ids),
        },
    )


async def _deny(repo, actor_id, action, target_id=None):
    await repo.audit(actor_id, action, "deny", target_id)


async def list_users(
    db: AsyncSession,
    actor: PrincipalContext,
    *,
    employee_id: str | None = None,
    name: str | None = None,
    role: str | None = None,
    status: str | None = None,
    offset: int = 0,
    limit: int = 20,
) -> dict:
    if not (0 <= offset <= 2**31 - 1 and 1 <= limit <= 100):
        raise UserAdminError(400, "INVALID_REQUEST")
    rejection = None
    result = None
    async with db.begin():
        actor_principal, actor_account = await _read_actor(db, actor.principal_id)
        if actor_principal is None or actor_account is None:
            rejection = UserAdminError(401, "AUTHENTICATION_REQUIRED")
        elif not _authorized(actor_account):
            rejection = UserAdminError(403, "FORBIDDEN")
        else:
            conditions = [Principal.issuer == ISSUER, Principal.kind == "user"]
            if actor_account.role == ROLE_ADMIN:
                conditions.append(UserAccount.role == "USER")
            else:
                conditions.append(UserAccount.role.in_((ROLE_ADMIN, "USER")))
            if employee_id:
                conditions.append(Principal.subject.icontains(employee_id, autoescape=True))
            if name:
                conditions.append(UserAccount.name.icontains(name, autoescape=True))
            if role:
                conditions.append(UserAccount.role == role)
            if status:
                conditions.append(UserAccount.status == status)
            statement = (
                select(Principal, UserAccount)
                .join(UserAccount, UserAccount.user_id == Principal.principal_id)
                .where(*conditions)
            )
            total = await db.scalar(select(func.count()).select_from(statement.order_by(None).subquery()))
            rows = (await db.execute(
                statement.order_by(UserAccount.created_at.desc(), Principal.principal_id)
                .offset(offset).limit(limit)
            )).all()
            result = {
                "items": [_view(principal, account).model_dump(mode="json") for principal, account in rows],
                "total": int(total or 0),
                "offset": offset,
                "limit": limit,
            }
    if rejection:
        raise rejection
    return result


async def get_user(db: AsyncSession, actor: PrincipalContext, user_id: UUID) -> UserView:
    rejection = None
    result = None
    async with db.begin():
        actor_principal, actor_account = await _read_actor(db, actor.principal_id)
        if actor_principal is None or actor_account is None:
            rejection = UserAdminError(401, "AUTHENTICATION_REQUIRED")
        elif not _authorized(actor_account):
            rejection = UserAdminError(403, "FORBIDDEN")
        else:
            row = (await db.execute(
                select(Principal, UserAccount)
                .join(UserAccount, UserAccount.user_id == Principal.principal_id)
                .where(Principal.principal_id == user_id)
            )).one_or_none()
            if row is None:
                rejection = UserAdminError(404, "USER_NOT_FOUND")
            else:
                pair, rejection = _target(row[0], row[1], actor_account)
                if pair:
                    result = _view(*pair)
    if rejection:
        raise rejection
    return result


async def create_user(db: AsyncSession, actor: PrincipalContext, payload: CreateUser) -> UserView:
    validate_password(payload.password)
    verifier = await password_verifier(payload.password)
    rejection = None
    result = None
    async with db.begin():
        repo = IdentityRepository(db)
        principals, accounts = await _lock_pair(db, actor.principal_id)
        actor_principal = principals.get(actor.principal_id)
        actor_account = accounts.get(actor.principal_id)
        if (actor_principal is None or actor_principal.issuer != ISSUER
                or actor_principal.kind != "user" or actor_principal.status != "active"):
            rejection = UserAdminError(401, "AUTHENTICATION_REQUIRED")
        elif not _authorized(actor_account):
            rejection = UserAdminError(403, "FORBIDDEN")
            await _deny(repo, actor_principal.principal_id, "user.create")
        elif actor_account.role == ROLE_ADMIN and payload.role != "USER":
            rejection = UserAdminError(403, "ADMIN_USER_CREATE_FORBIDDEN")
            await _deny(repo, actor_principal.principal_id, "user.create")
        else:
            user_id = await repo.provision_user(
                ISSUER, payload.employee_id, payload.name, payload.role
            )
            if user_id is None:
                rejection = UserAdminError(409, "USER_ALREADY_EXISTS")
                await _deny(repo, actor_principal.principal_id, "user.create")
            else:
                await repo.set_verifier(user_id, verifier)
                principal = (await repo.lock_principals([user_id]))[user_id]
                account = await repo.account(user_id, lock=True)
                await repo.audit(actor_principal.principal_id, "user.create", "allow", user_id)
                result = _view(principal, account)
    if rejection:
        raise rejection
    return result


async def update_user(
    db: AsyncSession,
    actor: PrincipalContext,
    user_id: UUID,
    payload: UpdateUser,
) -> UserView:
    rejection = None
    result = None
    async with db.begin():
        repo = IdentityRepository(db)
        principals, accounts = await _lock_pair(db, actor.principal_id, user_id)
        actor_principal = principals.get(actor.principal_id)
        actor_account = accounts.get(actor.principal_id)
        target_principal = principals.get(user_id)
        target_account = accounts.get(user_id)
        if (actor_principal is None or actor_principal.issuer != ISSUER
                or actor_principal.kind != "user" or actor_principal.status != "active"):
            rejection = UserAdminError(401, "AUTHENTICATION_REQUIRED")
        elif not _authorized(actor_account):
            rejection = UserAdminError(403, "FORBIDDEN")
            await _deny(repo, actor_principal.principal_id, "user.update")
        elif (actor_account.role == ROLE_SUPER_ADMIN
              and actor_principal.principal_id == user_id):
            rejection = UserAdminError(403, "SELF_OPERATION_FORBIDDEN")
        else:
            pair, rejection = _target(target_principal, target_account, actor_account)
            if pair:
                target_principal, target_account = pair
                if target_account.status == STATUS_DELETED:
                    rejection = UserAdminError(409, "INVALID_USER_STATE")
                elif payload.role is not None and actor_account.role != ROLE_SUPER_ADMIN:
                    rejection = UserAdminError(403, "ADMIN_ROLE_CHANGE_FORBIDDEN")
                else:
                    role_changed = False
                    changed = False
                    if rejection is None:
                        if payload.name is not None and payload.name != target_account.name:
                            target_account.name = payload.name
                            changed = True
                        if payload.role is not None and payload.role != target_account.role:
                            previous_role = target_account.role
                            target_account.role = payload.role
                            role_changed = changed = True
                        if changed:
                            target_account.updated_at = _now()
                            await db.flush()
                        if role_changed:
                            await repo.rotate(target_principal)
                            await repo.audit(
                                actor_principal.principal_id,
                                "user.role_change",
                                "allow",
                                user_id,
                                details={"before": previous_role, "after": target_account.role},
                            )
                            await repo.audit(
                                actor_principal.principal_id, "user.sessions_revoked", "revoke", user_id
                            )
                        await repo.audit(actor_principal.principal_id, "user.update", "allow", user_id)
                        await db.refresh(target_account)
                        result = _view(target_principal, target_account)
                if rejection is not None:
                    await _deny(
                        repo,
                        actor_principal.principal_id,
                        "user.update",
                        target_principal.principal_id,
                    )
    if rejection:
        raise rejection
    return result


async def update_status(
    db: AsyncSession,
    actor: PrincipalContext,
    user_id: UUID,
    payload: UpdateStatus,
) -> UserView:
    rejection = None
    result = None
    async with db.begin():
        repo = IdentityRepository(db)
        principals, accounts = await _lock_pair(db, actor.principal_id, user_id)
        actor_principal = principals.get(actor.principal_id)
        actor_account = accounts.get(actor.principal_id)
        target_principal = principals.get(user_id)
        target_account = accounts.get(user_id)
        event = "user.enable" if payload.status == STATUS_ACTIVE else "user.disable"
        if (actor_principal is None or actor_principal.issuer != ISSUER
                or actor_principal.kind != "user" or actor_principal.status != "active"):
            rejection = UserAdminError(401, "AUTHENTICATION_REQUIRED")
        elif not _authorized(actor_account):
            rejection = UserAdminError(403, "FORBIDDEN")
            await _deny(repo, actor_principal.principal_id, event)
        elif (actor_account.role == ROLE_SUPER_ADMIN
              and actor_principal.principal_id == user_id):
            rejection = UserAdminError(403, "SELF_STATUS_FORBIDDEN")
        else:
            pair, rejection = _target(target_principal, target_account, actor_account)
            if pair:
                target_principal, target_account = pair
                desired_principal = "active" if payload.status == STATUS_ACTIVE else "disabled"
                if actor_principal.principal_id == target_principal.principal_id:
                    rejection = UserAdminError(403, "SELF_STATUS_FORBIDDEN")
                elif target_account.status == STATUS_DELETED:
                    rejection = UserAdminError(409, "INVALID_USER_STATE")
                elif (target_account.status != payload.status
                      or target_principal.status != desired_principal):
                    target_account.status = payload.status
                    target_account.updated_at = _now()
                    target_principal.status = desired_principal
                    await repo.rotate(target_principal)
                    await repo.audit(actor_principal.principal_id, event, "allow", user_id)
                    await repo.audit(
                        actor_principal.principal_id, "user.sessions_revoked", "revoke", user_id
                    )
                else:
                    await repo.audit(actor_principal.principal_id, event, "allow", user_id)
                if rejection is None:
                    await db.flush()
                    await db.refresh(target_account)
                    result = _view(target_principal, target_account)
                else:
                    await _deny(repo, actor_principal.principal_id, event, target_principal.principal_id)
    if rejection:
        raise rejection
    return result


async def delete_user(db: AsyncSession, actor: PrincipalContext, user_id: UUID) -> None:
    rejection = None
    async with db.begin():
        repo = IdentityRepository(db)
        principals, accounts = await _lock_pair(db, actor.principal_id, user_id)
        actor_principal = principals.get(actor.principal_id)
        actor_account = accounts.get(actor.principal_id)
        target_principal = principals.get(user_id)
        target_account = accounts.get(user_id)
        if (actor_principal is None or actor_principal.issuer != ISSUER
                or actor_principal.kind != "user" or actor_principal.status != "active"):
            rejection = UserAdminError(401, "AUTHENTICATION_REQUIRED")
        elif not _authorized(actor_account):
            rejection = UserAdminError(403, "FORBIDDEN")
            await _deny(repo, actor_principal.principal_id, "user.delete")
        elif (actor_account.role == ROLE_SUPER_ADMIN
              and actor_principal.principal_id == user_id):
            rejection = UserAdminError(403, "SELF_DELETE_FORBIDDEN")
        else:
            pair, rejection = _target(target_principal, target_account, actor_account)
            if pair:
                target_principal, target_account = pair
                if actor_principal.principal_id == target_principal.principal_id:
                    rejection = UserAdminError(403, "SELF_DELETE_FORBIDDEN")
                elif target_account.status == STATUS_DELETED:
                    rejection = UserAdminError(409, "INVALID_USER_STATE")
                else:
                    previous_permission = target_account.can_view_confidential
                    target_account.status = STATUS_DELETED
                    target_account.can_view_confidential = False
                    target_account.updated_at = _now()
                    target_principal.status = "disabled"
                    await repo.rotate(target_principal)
                    await db.flush()
                    if previous_permission:
                        await _audit_permission(
                            repo,
                            actor_principal.principal_id,
                            user_id,
                            previous_permission,
                            False,
                        )
                    await _revoke_private_kb_memberships(
                        db,
                        user_id,
                        repo,
                        actor_principal.principal_id,
                    )
                    await repo.audit(actor_principal.principal_id, "user.delete", "allow", user_id)
                    await repo.audit(
                        actor_principal.principal_id, "user.sessions_revoked", "revoke", user_id
                    )
                if rejection is not None:
                    await _deny(repo, actor_principal.principal_id, "user.delete", target_principal.principal_id)
    if rejection:
        raise rejection


async def get_confidential_permission(
    db: AsyncSession,
    actor: PrincipalContext,
    user_id: UUID,
) -> ConfidentialPermissionView:
    rejection = None
    result = None
    async with db.begin():
        repo = IdentityRepository(db)
        principals, accounts = await _lock_pair(db, actor.principal_id, user_id)
        actor_principal = principals.get(actor.principal_id)
        actor_account = accounts.get(actor.principal_id)
        target_principal = principals.get(user_id)
        target_account = accounts.get(user_id)
        if (actor_principal is None or actor_principal.issuer != ISSUER
                or actor_principal.kind != "user" or actor_principal.status != "active"):
            rejection = UserAdminError(401, "AUTHENTICATION_REQUIRED")
        elif not _authorized(actor_account):
            rejection = UserAdminError(403, "FORBIDDEN")
        else:
            pair, rejection = _target(
                target_principal, target_account, actor_account, confidential=True
            )
            if pair:
                _, target_account = pair
                result = ConfidentialPermissionView(
                    user_id=user_id,
                    can_view_confidential=(
                        target_account.role == ROLE_SUPER_ADMIN
                        or target_account.can_view_confidential
                    ),
                )
        if rejection is not None:
            await repo.audit(
                actor.principal_id,
                "user.confidential_view.query",
                "deny",
                user_id if target_account is not None else None,
                details={"result": "denied", "code": rejection.code},
            )
    if rejection:
        raise rejection
    return result


async def set_confidential_permission(
    db: AsyncSession,
    actor: PrincipalContext,
    user_id: UUID,
    *,
    granted: bool,
    expected: bool,
) -> ConfidentialPermissionView:
    rejection = None
    result = None
    async with db.begin():
        repo = IdentityRepository(db)
        principals, accounts = await _lock_pair(db, actor.principal_id, user_id)
        actor_principal = principals.get(actor.principal_id)
        actor_account = accounts.get(actor.principal_id)
        target_principal = principals.get(user_id)
        target_account = accounts.get(user_id)
        if (actor_principal is None or actor_principal.issuer != ISSUER
                or actor_principal.kind != "user" or actor_principal.status != "active"):
            rejection = UserAdminError(401, "AUTHENTICATION_REQUIRED")
        elif not _authorized(actor_account):
            rejection = UserAdminError(403, "FORBIDDEN")
        else:
            pair, rejection = _target(
                target_principal, target_account, actor_account, confidential=True
            )
            if pair:
                _, target_account = pair
                if target_account.status == STATUS_DELETED:
                    rejection = UserAdminError(409, "INVALID_USER_STATE")
                elif target_account.can_view_confidential != expected:
                    rejection = UserAdminError(409, "REQUEST_CONFLICT")
                else:
                    previous = target_account.can_view_confidential
                    if previous != granted:
                        target_account.can_view_confidential = granted
                        target_account.updated_at = _now()
                        await db.flush()
                        await _audit_permission(
                            repo,
                            actor_principal.principal_id,
                            user_id,
                            previous,
                            granted,
                        )
                    result = ConfidentialPermissionView(
                        user_id=user_id,
                        can_view_confidential=granted,
                    )
        if rejection is not None:
            await repo.audit(
                actor.principal_id,
                ("user.confidential_view.granted" if granted
                 else "user.confidential_view.revoked"),
                "deny",
                user_id if target_account is not None else None,
                details={
                    "actor_user_id": str(actor.principal_id),
                    "target_user_id": str(user_id),
                    "before": (
                        target_account.can_view_confidential
                        if target_account is not None else None
                    ),
                    "after": granted,
                    "result": "denied",
                    "code": rejection.code,
                },
            )
    if rejection:
        raise rejection
    return result


async def reset_password(
    db: AsyncSession,
    actor: PrincipalContext,
    user_id: UUID,
    payload: ResetPassword,
) -> None:
    validate_password(payload.new_password)
    verifier = await password_verifier(payload.new_password)
    rejection = None
    async with db.begin():
        repo = IdentityRepository(db)
        principals, accounts = await _lock_pair(db, actor.principal_id, user_id)
        actor_principal = principals.get(actor.principal_id)
        actor_account = accounts.get(actor.principal_id)
        target_principal = principals.get(user_id)
        target_account = accounts.get(user_id)
        if (actor_principal is None or actor_principal.issuer != ISSUER
                or actor_principal.kind != "user" or actor_principal.status != "active"):
            rejection = UserAdminError(401, "AUTHENTICATION_REQUIRED")
        elif not _authorized(actor_account):
            rejection = UserAdminError(403, "FORBIDDEN")
            await _deny(repo, actor_principal.principal_id, "user.password_reset")
        elif (actor_account.role == ROLE_SUPER_ADMIN
              and actor_principal.principal_id == user_id):
            rejection = UserAdminError(403, "SELF_PASSWORD_CHANGE_REQUIRED")
        else:
            pair, rejection = _target(target_principal, target_account, actor_account)
            if pair:
                target_principal, target_account = pair
                if actor_principal.principal_id == target_principal.principal_id:
                    rejection = UserAdminError(403, "SELF_PASSWORD_CHANGE_REQUIRED")
                elif target_account.status == STATUS_DELETED:
                    rejection = UserAdminError(409, "INVALID_USER_STATE")
                else:
                    await repo.set_verifier(user_id, verifier)
                    target_account.updated_at = _now()
                    await repo.rotate(target_principal)
                    await repo.audit(
                        actor_principal.principal_id, "user.password_reset", "allow", user_id
                    )
                    await repo.audit(
                        actor_principal.principal_id, "user.sessions_revoked", "revoke", user_id
                    )
                if rejection is not None:
                    await _deny(
                        repo,
                        actor_principal.principal_id,
                        "user.password_reset",
                        target_principal.principal_id,
                    )
    if rejection:
        raise rejection


async def change_own_password(
    db: AsyncSession,
    actor: PrincipalContext,
    payload: ChangePassword,
) -> None:
    validate_password(payload.new_password)
    rejection = None
    async with db.begin():
        repo = IdentityRepository(db)
        principals, accounts = await _lock_pair(db, actor.principal_id)
        principal = principals.get(actor.principal_id)
        account = accounts.get(actor.principal_id)
        if (principal is None or principal.auth_epoch != actor.auth_epoch
                or principal.issuer != ISSUER or principal.kind != "user"
                or principal.status != "active" or account is None or account.status != STATUS_ACTIVE):
            rejection = UserAdminError(401, "AUTHENTICATION_REQUIRED")
        else:
            stored = await repo.verifier(principal.principal_id)
            if not await verify_password(payload.current_password, stored):
                rejection = UserAdminError(400, "CURRENT_PASSWORD_INVALID")
                await _deny(repo, principal.principal_id, "user.password_change", principal.principal_id)
            elif actor.password_change_required and payload.current_password == payload.new_password:
                rejection = UserAdminError(400, "INITIAL_PASSWORD_REUSED")
                await _deny(repo, principal.principal_id, "user.password_change", principal.principal_id)
            else:
                verifier = await password_verifier(payload.new_password)
                await repo.set_verifier(principal.principal_id, verifier, self_change=True)
                account.updated_at = _now()
                await repo.rotate(principal)
                await repo.audit(
                    principal.principal_id, "user.password_change", "allow", principal.principal_id
                )
                await repo.audit(
                    principal.principal_id, "user.sessions_revoked", "revoke", principal.principal_id
                )
    if rejection:
        raise rejection


async def initialize_super_admin(
    db: AsyncSession,
    employee_id: str,
    name: str,
    password: SecretStr,
) -> UUID:
    name = name.strip()
    if (not EMPLOYEE_ID.fullmatch(employee_id) or not name or len(name) > 120
            or any(ord(char) < 32 or ord(char) == 127 for char in name)):
        raise ValueError("Invalid super administrator identity")
    verifier = await password_verifier(password)
    rejection = None
    user_id = None
    async with db.begin():
        # Serialize one-time initialization independently of the partial unique index.
        await db.execute(text("SELECT pg_advisory_xact_lock(1129531982, 1)"))
        repo = IdentityRepository(db)
        await repo.provision("internal", "identity-operator", "service")
        actor = await repo.lock(
            Principal.issuer == "internal",
            Principal.subject == "identity-operator",
            Principal.kind == "service",
            Principal.status == "active",
        )
        if actor is None:
            raise ValueError("Operator disabled")
        existing = await db.scalar(
            select(func.count()).select_from(UserAccount).where(UserAccount.role == ROLE_SUPER_ADMIN)
        )
        if existing:
            rejection = UserAdminError(409, "SUPER_ADMIN_ALREADY_EXISTS")
            await _deny(repo, actor.principal_id, "user.super_admin_initialize")
        else:
            user_id = await repo.provision_user(
                ISSUER, employee_id, name, ROLE_SUPER_ADMIN
            )
            if user_id is None:
                rejection = UserAdminError(409, "USER_ALREADY_EXISTS")
                await _deny(repo, actor.principal_id, "user.super_admin_initialize")
            else:
                await repo.set_verifier(user_id, verifier)
                await repo.audit(
                    actor.principal_id, "user.super_admin_initialize", "allow", user_id
                )
    if rejection:
        raise rejection
    return user_id
