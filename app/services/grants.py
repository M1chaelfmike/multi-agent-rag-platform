"""Directed TX7 grants. No role, group, transfer or wildcard authority."""
from uuid import uuid4

from sqlalchemy import func, insert, select

from app.models.assets import Asset
from app.models.identity import Principal, UserAccount
from app.models.knowledge import Grant, KBDocument as Doc, KnowledgeBase as KB
from app.repositories import knowledge as repo
from app.repositories.assets import Conflict, Hidden, now as current_time
from app.schemas.knowledge import Member
from app.services.authorization import Forbidden
from app.services.knowledge import Knowledge, revision


class Grants(Knowledge):
    # An allow may never convey a management privilege or a further delegation.
    DIRECT = {"kb_id": {"view", "add"}, "asset_id": {"view", "use", "download"},
              "doc_id": {"view", "reuse", "modify", "delete", "process", "preview", "history",
                         "download", "search", "control", "select"}}

    async def _target(self, kind, key):
        if kind == "kb_id":
            return await self.library(key, "grant")
        if kind == "doc_id":
            parent = await self.db.scalar(select(Doc.kb_id).where(Doc.kb_document_id == key))
            if not parent:
                raise Hidden
            await self.library(parent, "view")
            return await self.document(parent, key, "grant")
        if kind == "asset_id":
            row = await repo.locked(self.db, Asset, Asset.asset_id == key,
                                    Asset.ephemeral.is_(False), self.access.asset("grant"))
            self.assets.checks.require(Asset, key, self.access.asset("grant") & Asset.ephemeral.is_(False))
            return row
        raise Hidden

    async def _apply(self, row, kind, key, grantee, changes, rev):
        self.assets.active()
        if grantee == self.actor:
            raise Forbidden
        revision(row, rev)
        if any(spec is not None for spec in changes.values()) and not await repo.active_user(self.db, grantee):
            raise Hidden
        existing = {g.action: g for g in await repo.grants(self.db, kind, key, grantee)}
        changed = False
        for action, spec in sorted(changes.items()):
            before = existing.get(action)
            if spec is not None:
                effect, expiry = spec
                if effect not in {"allow", "deny"} or (expiry and expiry <= await current_time(self.db)):
                    raise Conflict
                if action not in self.DIRECT[kind]:
                    if not (kind == "kb_id" and action in self.access.DOC - {"grant"} and effect == "deny"):
                        raise Forbidden
                if kind == "doc_id" and effect == "allow":
                    # Grantors cannot amplify their current permissions.
                    await self.document(row.kb_id, key, action)
                    source = await self.db.scalar(select(Grant).filter_by(
                        grantee_id=self.actor, doc_id=key, action=action, revoked_at=None, effect="allow"))
                    if not source or (source.expiry and (not expiry or expiry > source.expiry)):
                        raise Forbidden
                if expiry:
                    self.assets.checks.conditions.append(func.clock_timestamp() < expiry)
                if before and (before.effect, before.expiry) == spec:
                    continue
            if before:
                before.revoked_at = await current_time(self.db)
                before.rev += 1
                await self.log("policy.revoke", grant_id=before.grant_id, outcome="revoke")
                await self.db.flush()
                changed = True
            if spec is not None:
                grant_id = uuid4()
                await self.db.execute(insert(Grant).values(grant_id=grant_id, grantee_id=grantee,
                    **{kind: key}, action=action, effect=effect, expiry=expiry))
                await self.log("policy." + effect, grant_id=grant_id)
                changed = True
        if changed:
            row.rev += 1
            row.policy_epoch += 1
            if isinstance(row, KB):
                row.updated_at = await current_time(self.db)
        await self.log("policy.change" if changed else "policy.unchanged", **{kind: key})
        await self.db.flush()

    async def policy(self, kind, key, grantee=None, request=None):
        # KB membership has stricter lifecycle rules (active account, global
        # confidentiality, ADMIN/SA removal boundaries) than generic grants.
        # The legacy direct policy endpoint must never become a bypass.
        if kind == "kb_id":
            raise Forbidden
        async with self.assets.transaction(grantee):
            row = await self._target(kind, key)
            if request is None:
                await self.log("policy.list", **{kind: key})
                grants = await repo.grants(self.db, kind, key)
                self.assets.checks.require(type(row), key, True, rev=row.rev)
                return dict(rev=row.rev, grants=[dict(grantee_id=g.grantee_id, action=g.action,
                                                       effect=g.effect, expiry=g.expiry) for g in grants])
            if not grantee or request.action in {"grant", "manage"}:
                raise Forbidden
            spec = None if request.effect == "revoke" else (request.effect, request.expiry)
            await self._apply(row, kind, key, grantee, {request.action: spec}, request.rev)
            return dict(rev=row.rev)

    async def membership(self, kb_id, grantee, request, *, undo=False):
        async with self.assets.transaction():
            if request is None:
                kb = await self.library(kb_id, "view")
                if kb.visibility != "private":
                    raise Forbidden
                await self.log("kb.members", kb_id=kb_id)
                grouped = {}
                for (
                    grantee_id,
                    action,
                    employee_id,
                    name,
                    status,
                    role,
                ) in await repo.memberships(self.db, kb_id):
                    item = grouped.setdefault(grantee_id, {
                        "employee_id": employee_id,
                        "name": name or employee_id,
                        "status": status if status in {"ACTIVE", "DISABLED", "DELETED"} else "UNKNOWN",
                        "role": role,
                        "actions": set(),
                    })
                    item["actions"].add(action)

                # SUPER_ADMIN is the system manager of every Private KB. New
                # KBs persist this relationship in resource_grants; this
                # projection also keeps pre-Phase-2 Private KBs consistent.
                super_admins = (await self.db.execute(
                    select(
                        UserAccount.user_id,
                        Principal.subject,
                        UserAccount.name,
                        UserAccount.status,
                    )
                    .join(Principal, Principal.principal_id == UserAccount.user_id)
                    .where(
                        UserAccount.role == "SUPER_ADMIN",
                        Principal.issuer == "local",
                        Principal.kind == "user",
                    )
                )).all()
                for user_id, employee_id, name, status in super_admins:
                    item = grouped.setdefault(user_id, {
                        "employee_id": employee_id,
                        "name": name or employee_id,
                        "status": status if status in {"ACTIVE", "DISABLED", "DELETED"} else "UNKNOWN",
                        "role": "SUPER_ADMIN",
                        "actions": set(),
                    })
                    item["role"] = "SUPER_ADMIN"
                    item["actions"].update(("view", "add"))

                self.assets.checks.require(
                    KB, kb_id, self.access.library("view"), rev=kb.rev,
                )
                return [
                    Member(
                        grantee_id=grantee_id,
                        employee_id=item["employee_id"],
                        name=item["name"],
                        role=item["role"],
                        status=item["status"],
                        actions=[action for action in ("view", "add") if action in item["actions"]],
                        system_managed=item["role"] == "SUPER_ADMIN",
                    )
                    for grantee_id, item in grouped.items()
                    if "view" in item["actions"]
                ]

            # Serialize changes on the KB. Authentication has already locked
            # the operator, so additional principal locks must never wait here.
            kb = await self.library(kb_id, "grant")
            await self._lock_accounts(self.actor, grantee)
            if kb.visibility != "private":
                raise Forbidden
            revision(kb, request.rev)
            actor_role, _ = await self._current_account()
            target = (await self.db.execute(
                select(
                    Principal.status,
                    UserAccount.role,
                    UserAccount.status,
                    UserAccount.can_view_confidential,
                )
                .join(UserAccount, UserAccount.user_id == Principal.principal_id)
                .where(
                    Principal.principal_id == grantee,
                    Principal.issuer == "local",
                    Principal.kind == "user",
                )
            )).one_or_none()
            if target is None:
                raise Conflict
            principal_status, target_role, target_status, can_view_confidential = target
            now = await current_time(self.db)
            existing = [
                g for g in await repo.grants(self.db, "kb_id", kb_id, grantee)
                if g.action in {"view", "add"}
                and g.effect == "allow"
                and (g.expiry is None or g.expiry > now)
            ]
            has_membership = any(g.action == "view" for g in existing)
            adding = undo or bool(getattr(request, "actions", None))

            if adding:
                if (
                    principal_status != "active"
                    or target_status != "ACTIVE"
                    or target_role not in {"USER", "ADMIN"}
                ):
                    raise Conflict
                if kb.confidential and not can_view_confidential:
                    raise Forbidden
                if undo and actor_role == "ADMIN" and target_role != "USER":
                    raise Forbidden
                if has_membership:
                    if undo:
                        return await self.save_library(kb, "kb.membership.undo_noop")
                    raise Conflict
                changes = {"view": ("allow", None), "add": ("allow", None)}
            else:
                if not has_membership:
                    raise Conflict
                if target_role == "SUPER_ADMIN":
                    raise Forbidden
                if actor_role == "ADMIN" and target_role != "USER":
                    raise Forbidden
                changes = {"view": None, "add": None}

            await self._apply(kb, "kb_id", kb_id, grantee, changes, request.rev)
            return await self.save_library(kb, "kb.membership")

    async def batch_membership(self, kb_id, request):
        async with self.assets.transaction():
            kb = await self.library(kb_id, "grant")
            unique_ids = list(dict.fromkeys(request.user_ids))
            await self._lock_accounts(self.actor, *unique_ids)
            revision(kb, request.rev)
            accounts = {
                row.user_id: row
                for row in (await self.db.execute(
                    select(
                        UserAccount.user_id,
                        UserAccount.role,
                        UserAccount.status,
                        UserAccount.can_view_confidential,
                        Principal.status.label("principal_status"),
                    )
                    .join(Principal, Principal.principal_id == UserAccount.user_id)
                    .where(
                        UserAccount.user_id.in_(unique_ids),
                        Principal.issuer == "local",
                        Principal.kind == "user",
                    )
                )).all()
            }
            if len(accounts) != len(unique_ids):
                raise Conflict
            now = await current_time(self.db)
            existing = set((await self.db.scalars(
                select(Grant.grantee_id)
                .where(
                    Grant.kb_id == kb_id,
                    Grant.grantee_id.in_(unique_ids),
                    Grant.action == "view",
                    Grant.effect == "allow",
                    Grant.revoked_at.is_(None),
                    (Grant.expiry.is_(None) | (Grant.expiry > now)),
                )
                .distinct()
            )).all())
            additions = []
            for user_id in unique_ids:
                account = accounts[user_id]
                if (
                    account.principal_status != "active"
                    or account.status != "ACTIVE"
                    or account.role not in {"USER", "ADMIN"}
                ):
                    raise Conflict
                if kb.confidential and not account.can_view_confidential:
                    raise Forbidden
                if user_id not in existing:
                    additions.append(user_id)
            if not additions:
                await self.log("kb.membership.batch_noop", kb_id=kb_id)
                return await self.save_library(kb, "kb.membership.batch")
            for user_id in additions:
                await self._apply(
                    kb,
                    "kb_id",
                    kb_id,
                    user_id,
                    {"view": ("allow", None), "add": ("allow", None)},
                    kb.rev,
                )
            return await self.save_library(kb, "kb.membership.batch")
