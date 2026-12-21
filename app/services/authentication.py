"""Local identity issuer, password verification and revocable server sessions."""
import asyncio
from dataclasses import dataclass
import hashlib
import re
import secrets
from threading import BoundedSemaphore
from uuid import UUID

from pydantic import SecretStr

from app.models.identity import Principal, UserAccount
from app.repositories.identity import INITIAL_SCRYPT_V1, SCRYPT_V1, IdentityRepository

ISSUER = "local"
SUBJECT = re.compile(r"[A-Za-z0-9_.@-]{1,80}")
TOKEN = re.compile(r"[A-Za-z0-9_-]{43}")

ROLE_USER = "USER"
ROLE_ADMIN = "ADMIN"
ROLE_SUPER_ADMIN = "SUPER_ADMIN"
USER_ROLES = frozenset({ROLE_USER, ROLE_ADMIN, ROLE_SUPER_ADMIN})

STATUS_ACTIVE = "ACTIVE"
STATUS_DISABLED = "DISABLED"
STATUS_DELETED = "DELETED"
USER_STATUSES = frozenset({STATUS_ACTIVE, STATUS_DISABLED, STATUS_DELETED})

# Bound the memory cost even when multiple requests are awaiting worker threads.
_hash_slots = BoundedSemaphore(2)
_dummy = b"\x01" + secrets.token_bytes(48)


@dataclass(frozen=True, slots=True)
class PrincipalContext:
    principal_id: UUID
    auth_epoch: int
    role: str | None = None
    employee_id: str | None = None
    name: str | None = None
    can_view_confidential: bool = False
    password_change_required: bool = False


def _derive(password: SecretStr, salt: bytes):
    with _hash_slots:
        key = hashlib.scrypt(password.get_secret_value().encode(), salt=salt, n=2**17,
                             r=8, p=1, maxmem=160 * 1024**2, dklen=32)
    return bytes([SCRYPT_V1]) + salt + key


def validate_password(password: SecretStr):
    if not isinstance(password, SecretStr):
        raise ValueError("Invalid password")
    raw = password.get_secret_value()
    if not 12 <= len(raw) <= 256 or not raw.strip():
        raise ValueError("Invalid password")


async def password_verifier(password: SecretStr, *, initial=False):
    validate_password(password)
    verifier = await asyncio.to_thread(_derive, password, secrets.token_bytes(16))
    return bytes([INITIAL_SCRYPT_V1]) + verifier[1:] if initial else verifier


async def verify_password(password: SecretStr, verifier: bytes | None):
    candidate = verifier or _dummy
    supplied = await asyncio.to_thread(_derive, password, candidate[1:17])
    if candidate[0] == INITIAL_SCRYPT_V1:
        supplied = bytes([INITIAL_SCRYPT_V1]) + supplied[1:]
    return verifier is not None and secrets.compare_digest(candidate, supplied)


def _digest(token: str):
    return hashlib.sha256(token.encode("ascii")).digest()


def _context(principal: Principal, account: UserAccount, password_change_required=False):
    return PrincipalContext(
        principal.principal_id,
        principal.auth_epoch,
        account.role,
        principal.subject,
        account.name,
        account.role == ROLE_SUPER_ADMIN or account.can_view_confidential,
        password_change_required,
    )


async def _user(repo, subject):
    return await repo.lock(
        Principal.issuer == ISSUER,
        Principal.subject == subject,
        Principal.kind == "user",
    )


async def manage(db, action, subject, password: SecretStr | None = None):
    """Local operator only. The service identity is an audit anchor, never a login."""
    if not SUBJECT.fullmatch(subject) or action not in {"create", "disable", "password"}:
        raise ValueError("Invalid identity operation")
    verifier = None
    if action != "disable":
        if password is None:
            raise ValueError("Invalid password")
        verifier = await password_verifier(password)
    repo = IdentityRepository(db)
    async with db.begin():
        await repo.provision("internal", "identity-operator", "service")
        actor = await repo.lock(
            Principal.issuer == "internal",
            Principal.subject == "identity-operator",
            Principal.kind == "service",
            Principal.status == "active",
        )
        if not actor:
            raise ValueError("Operator disabled")
        if action == "create":
            user_id = await repo.provision_user(ISSUER, subject, subject[:120], ROLE_USER)
            if user_id is None:
                raise ValueError("Identity already exists")
            await repo.set_verifier(user_id, verifier)
            await repo.audit(actor.principal_id, "user.create", "allow", user_id)
            return user_id
        user = await _user(repo, subject)
        account = await repo.account(user.principal_id, lock=True) if user else None
        if (not user or not account or user.status != "active"
                or account.status != STATUS_ACTIVE):
            raise ValueError("Identity unavailable")
        if action == "disable":
            account.status = STATUS_DISABLED
            user.status = "disabled"
            event = "user.disable"
        else:
            await repo.set_verifier(user.principal_id, verifier)
            event = "user.password_reset"
        await repo.rotate(user)
        await repo.audit(actor.principal_id, event, "allow", user.principal_id)
        await repo.audit(actor.principal_id, "user.sessions_revoked", "revoke", user.principal_id)
        return user.principal_id


async def login(db, subject: str, password: SecretStr, ttl: int | None):
    repo = IdentityRepository(db)
    async with db.begin():
        user = await _user(repo, subject)
        account = await repo.account(user.principal_id, lock=True) if user else None
        stored = await repo.verifier(user.principal_id) if user else None
        password_ok = await verify_password(password, stored)
        active = (user is not None and account is not None and user.status == "active"
                  and account.status == STATUS_ACTIVE)
        if not password_ok or not active:
            if user:
                await repo.audit(user.principal_id, "login", "deny", user.principal_id)
            return None
        await repo.rotate(user)
        token = secrets.token_urlsafe(32)
        await repo.issue(user, _digest(token), ttl)
        await repo.mark_login(user.principal_id)
        await repo.audit(user.principal_id, "login", "allow", user.principal_id)
        return SecretStr(token)


async def resolve_context(db, token: str, *, share=False):
    """Caller owns the transaction and retains the TX7 principal lock."""
    if TOKEN.fullmatch(token):
        resolved = await IdentityRepository(db).resolve(_digest(token), share=share)
        if resolved is not None:
            return _context(*resolved)
    return None


async def authenticate(db, token: str, *, logout=False, allow_initial=False):
    if not TOKEN.fullmatch(token):
        return None
    repo = IdentityRepository(db)
    async with db.begin():
        resolved = await repo.resolve_session(_digest(token), share=not logout)
        if resolved is None:
            return None
        user, account, initial = resolved
        if initial and not (allow_initial or logout):
            return None
        context = _context(user, account, initial)
        if logout:
            await repo.rotate(user)
            await repo.audit(user.principal_id, "logout", "revoke", user.principal_id)
            await repo.audit(user.principal_id, "user.sessions_revoked", "revoke", user.principal_id)
        return context
