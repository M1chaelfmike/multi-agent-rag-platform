"""Unified business boundary. Never resolve user input through legacy documents or physical keys."""
import json
from datetime import datetime, timedelta
from hashlib import sha256
from uuid import UUID, uuid4

from anyio import to_thread
from sqlalchemy import func, insert, or_, select, text, update
from sqlalchemy.exc import DBAPIError, IntegrityError

from app.models.assets import Asset, Content, DeletionRecord, Occurrence, UploadBatch
from app.models.document_management import Document as LogicalDocument
from app.models.document_management import DocumentKBLink
from app.models.identity import Principal, UserAccount
from app.models.knowledge import Grant, KBDocument as Doc, KnowledgeBase as KB
from app.repositories import assets as sources, knowledge as repo
from app.repositories.assets import Conflict, Hidden
from app.schemas.knowledge import (
    Document,
    Library,
    MemberOption,
    MemberOptions,
    OwnerOption,
    OwnerOptions,
    Receipt,
)
from app.services.asset_storage import Unavailable
from app.services.private_assets import Assets, domain_for_file_type, file_type_for
from app.services.authorization import Forbidden
from app.services.user_display import (
    ACCOUNT_DELETED,
    ACCOUNT_NORMAL,
    ACCOUNT_UNKNOWN,
    DELETED_ACCOUNT_LABEL,
    UNKNOWN_ACCOUNT_LABEL,
    resolve_account_display,
    resolve_account_displays,
    resolve_account_presentations,
)

DELETE_UNDO_KEY = "_cdp_delete_undo"
DELETE_UNDO_SECONDS = 5


def revision(row, expected):
    if row.rev != expected:
        raise Conflict


def receipt_digest(digest, batch, asset_id, doc_id, action):
    return sha256(digest + batch.bytes + asset_id.bytes + doc_id.bytes + action).digest()


def description_value(value):
    if value is None:
        return None
    value = value.strip()
    return value or None


class Expired(Exception):
    """Discard the uncommitted attach claim before completing TX2 separately."""


class Knowledge:
    def __init__(self, assets: Assets):
        self.assets, self.db, self.actor = assets, assets.db, assets.owner
        self.access = assets.policy

    async def log(self, action, **target):
        await repo.audit(self.db, self.actor, action, **target)

    async def _current_account(self):
        row = (await self.db.execute(
            select(UserAccount.role, UserAccount.can_view_confidential)
            .join(Principal, Principal.principal_id == UserAccount.user_id)
            .where(
                UserAccount.user_id == self.actor,
                UserAccount.status == "ACTIVE",
                Principal.issuer == "local",
                Principal.kind == "user",
                Principal.status == "active",
            )
        )).one_or_none()
        if row is None:
            raise Hidden
        return row

    async def _active_super_admin_id(self):
        return await self.db.scalar(
            select(UserAccount.user_id)
            .join(Principal, Principal.principal_id == UserAccount.user_id)
            .where(
                UserAccount.role == "SUPER_ADMIN",
                UserAccount.status == "ACTIVE",
                Principal.issuer == "local",
                Principal.kind == "user",
                Principal.status == "active",
            )
        )

    def _document_count_query(self, kb_column):
        return (
            select(func.count(DocumentKBLink.document_id.distinct()))
            .select_from(DocumentKBLink)
            .join(
                LogicalDocument,
                LogicalDocument.document_id == DocumentKBLink.document_id,
            )
            .where(
                DocumentKBLink.kb_id == kb_column,
                DocumentKBLink.state == "active",
                self.access.linked_document(LogicalDocument),
            )
        )

    async def _lock_accounts(self, *user_ids):
        ids = sorted({value for value in user_ids if value is not None})
        if not ids:
            return
        # The KB is already locked. Another writer may hold a member's
        # principal from authentication while waiting for this same KB.
        # A busy account aborts the entire edit with a retriable conflict.
        try:
            await self.db.execute(
                select(Principal.principal_id)
                .where(Principal.principal_id.in_(ids))
                .order_by(Principal.principal_id)
                .with_for_update(nowait=True)
            )
        except DBAPIError as exc:
            if getattr(exc.orig, "sqlstate", None) == "55P03":
                raise Conflict from None
            raise

    async def _active_member_ids(self, kb_id):
        return set((await self.db.scalars(
            select(Grant.grantee_id)
            .where(
                Grant.kb_id == kb_id,
                Grant.action == "view",
                Grant.effect == "allow",
                Grant.revoked_at.is_(None),
                or_(
                    Grant.expiry.is_(None),
                    Grant.expiry > func.clock_timestamp(),
                ),
            )
            .distinct()
        )).all())

    async def _revoke_memberships(self, kb_id, *, grantee_ids=None):
        now = await sources.now(self.db)
        stmt = (
            update(Grant)
            .where(
                Grant.kb_id == kb_id,
                Grant.action.in_(("view", "add")),
                Grant.effect == "allow",
                Grant.revoked_at.is_(None),
                or_(
                    Grant.expiry.is_(None),
                    Grant.expiry > now,
                ),
            )
            .values(revoked_at=now, rev=Grant.rev + 1)
        )
        if grantee_ids is not None:
            ids = sorted(set(grantee_ids))
            if not ids:
                return 0
            stmt = stmt.where(Grant.grantee_id.in_(ids))
        result = await self.db.execute(stmt)
        return result.rowcount

    async def _revoke_unqualified_confidential_members(self, kb_id):
        member_ids = await self._active_member_ids(kb_id)
        await self._lock_accounts(*member_ids)
        if not member_ids:
            return 0
        accounts = (await self.db.execute(
            select(
                UserAccount.user_id,
                UserAccount.role,
                UserAccount.status,
                UserAccount.can_view_confidential,
                Principal.status,
            )
            .join(Principal, Principal.principal_id == UserAccount.user_id)
            .where(UserAccount.user_id.in_(member_ids))
        )).all()
        qualified = {
            user_id
            for user_id, role, account_status, can_view, principal_status in accounts
            if principal_status == "active"
            and account_status == "ACTIVE"
            and (role == "SUPER_ADMIN" or can_view)
        }
        return await self._revoke_memberships(
            kb_id,
            grantee_ids=member_ids - qualified,
        )

    def _linked_asset_query(self, doc_id, correlate=None):
        stmt = (
            select(Occurrence.asset_id)
            .join(UploadBatch, UploadBatch.batch_id == Occurrence.batch_id)
            .join(Asset, Asset.asset_id == Occurrence.asset_id)
            .where(
                Occurrence.doc_id == doc_id,
                Occurrence.asset_id.is_not(None),
                Occurrence.state == "registered",
                self.access.asset("view"),
            )
            .order_by(
                UploadBatch.received_at,
                Occurrence.ordinal,
                Occurrence.occurrence_id,
            )
            .limit(1)
        )
        return stmt.correlate(correlate) if correlate is not None else stmt

    async def library(self, kb_id, action, *, record=True):
        self.assets.active()
        predicate = self.access.library(action)
        try:
            row = await repo.locked(self.db, KB, KB.kb_id == kb_id, predicate)
        except Hidden:
            if action in {"manage", "add", "grant"} and await self.db.scalar(
                    select(KB.kb_id).where(KB.kb_id == kb_id, self.access.library("view"))):
                raise Forbidden from None
            raise
        if record:
            self.assets.checks.require(KB, kb_id, predicate)
        return row

    async def document(self, kb_id, doc_id, *actions):
        self.assets.active()
        predicate = self.access.document(*actions)
        scope = (Doc.kb_id == kb_id, Doc.kb_document_id == doc_id)
        try:
            doc = await repo.locked(self.db, Doc, *scope, predicate)
        except Hidden:
            if actions and await self.db.scalar(select(Doc.kb_document_id).where(*scope, self.access.document())):
                raise Forbidden from None
            raise
        final = self.access.document("delete", retired=True) if actions == ("delete",) else predicate
        self.assets.checks.require(Doc, doc_id, final & (Doc.kb_id == kb_id))
        return doc

    async def retired_document(self, kb_id, doc_id):
        """Read an already retired relationship for an idempotent delete replay."""
        self.assets.active()
        predicate = self.access.document("delete", retired=True)
        doc = await repo.locked(
            self.db, Doc,
            Doc.kb_id == kb_id, Doc.kb_document_id == doc_id, predicate,
        )
        self.assets.checks.require(Doc, doc_id, predicate & (Doc.kb_id == kb_id))
        return doc

    async def _flush_library(self):
        try:
            await self.db.flush()
        except IntegrityError as exc:
            # SQLAlchemy's asyncpg wrapper exposes SQLSTATE, the driver exposes the index.
            driver = exc.orig.__cause__ or exc.orig
            if (getattr(exc.orig, "sqlstate", None) == "23505"
                    and getattr(driver, "constraint_name", None) == "uq_v5_kb_active"):
                raise Conflict from None
            raise

    async def save_library(self, obj, action):
        self.assets.active()
        await self._flush_library()
        self.assets.checks.require(KB, obj.kb_id, self.access.library("manage"))
        await self.log(action, kb_id=obj.kb_id)
        return await self._library_view(obj)

    async def _library_view(self, obj):
        display, status = (await resolve_account_presentations(
            self.db, [obj.owner_id]
        ))[obj.owner_id]
        document_count = await self.db.scalar(
            self._document_count_query(obj.kb_id)
        )
        settings = {
            key: value
            for key, value in (obj.settings or {}).items()
            if key != DELETE_UNDO_KEY
        }
        return Library.model_validate(obj).model_copy(update={
            "name": obj.name or obj.slug,
            "owner_id": obj.owner_id if status == ACCOUNT_NORMAL else None,
            "owner_display": display,
            "document_count": document_count or 0,
            "settings": settings,
        })

    async def create(self, request):
        async with self.assets.transaction():
            role, can_view_confidential = await self._current_account()
            if role == "USER":
                raise Forbidden
            if role == "ADMIN":
                if request.visibility != "private":
                    raise Forbidden
                if request.confidentiality and not can_view_confidential:
                    raise Forbidden
            elif role != "SUPER_ADMIN":
                raise Forbidden
            if DELETE_UNDO_KEY in request.settings:
                raise Forbidden
            name = request.name or request.slug
            kb = KB(
                kb_id=uuid4(),
                owner_id=self.actor,
                name=name,
                slug=name,
                description=description_value(request.description),
                visibility=request.visibility,
                confidential=request.confidentiality,
                state="active",
                settings=dict(request.settings),
            )
            self.db.add(kb)
            await self._flush_library()
            if kb.visibility == "private":
                members = {self.actor}
                super_admin_id = await self._active_super_admin_id()
                if super_admin_id is not None:
                    members.add(super_admin_id)
                for member_id in sorted(members):
                    await repo.allow(
                        self.db,
                        self.actor,
                        member_id,
                        {"view", "add"},
                        kb_id=kb.kb_id,
                    )
            return await self.save_library(kb, "kb.create")

    async def read(self, kb_id=None, **page):
        async with self.assets.transaction(share_identity=True):
            predicate = self.access.library_read()
            if kb_id is None:
                role, can_view_confidential = await self._current_account()
                page = dict(page)
                if role == "USER":
                    if page.get("state") not in {None, "active"}:
                        raise Forbidden
                    page["state"] = "active"
                if role != "SUPER_ADMIN" and not can_view_confidential:
                    if page.get("confidential") is True:
                        raise Forbidden
                    page["confidential"] = False
                await self.log("kb.list")
                return await self._libraries(predicate, **page)
            kb = await repo.locked(self.db, KB, KB.kb_id == kb_id, predicate)
            self.assets.checks.require(KB, kb_id, predicate, rev=kb.rev)
            await self.log("kb.read", kb_id=kb_id)
            return await self._library_view(kb)

    async def owner_options(self, q=None):
        async with self.assets.transaction():
            predicate = self.access.library_read()
            await self.log("kb.owner_options")
            owners = select(KB.owner_id).where(predicate).distinct().subquery()
            term = (q or "").strip()
            stmt = (
                select(
                    Principal.principal_id,
                    Principal.subject,
                    UserAccount.name,
                )
                .select_from(
                    owners.join(Principal, Principal.principal_id == owners.c.owner_id)
                )
                .join(UserAccount, UserAccount.user_id == Principal.principal_id)
                .where(
                    Principal.issuer == "local",
                    Principal.kind == "user",
                    UserAccount.status != "DELETED",
                )
            )
            if term:
                stmt = stmt.where(or_(
                    UserAccount.name.icontains(term, autoescape=True),
                    Principal.subject.icontains(term, autoescape=True),
                ))
            order = (UserAccount.name, Principal.subject, Principal.principal_id)
            rows, _ = await self.assets.checks.page(
                self.db, stmt.order_by(*order), 0, 100, order, counted=False
            )
            items = [
                OwnerOption(
                    label=name,
                    employee_id=employee_id,
                    owner_id=owner_id,
                    owner_status=ACCOUNT_NORMAL,
                )
                for owner_id, employee_id, name in rows
            ]

            # Aggregate entries are resolved independently from the normal-user
            # result cap. They never expose an underlying deleted/unknown id.
            deleted = select(owners.c.owner_id).select_from(
                owners.join(Principal, Principal.principal_id == owners.c.owner_id)
                .join(UserAccount, UserAccount.user_id == Principal.principal_id)
            ).where(UserAccount.status == "DELETED")
            if term and term.casefold() not in DELETED_ACCOUNT_LABEL.casefold():
                deleted = deleted.where(or_(
                    UserAccount.name.icontains(term, autoescape=True),
                    Principal.subject.icontains(term, autoescape=True),
                ))
            has_deleted = await self.db.scalar(deleted.limit(1)) is not None

            unknown = select(owners.c.owner_id).select_from(
                owners.outerjoin(Principal, Principal.principal_id == owners.c.owner_id)
                .outerjoin(UserAccount, UserAccount.user_id == owners.c.owner_id)
            ).where(UserAccount.user_id.is_(None))
            if term and term.casefold() not in UNKNOWN_ACCOUNT_LABEL.casefold():
                unknown = unknown.where(
                    (Principal.issuer == "local")
                    & (Principal.kind == "user")
                    & Principal.subject.icontains(term, autoescape=True)
                )
            has_unknown = await self.db.scalar(unknown.limit(1)) is not None

            if has_deleted:
                items.append(OwnerOption(
                    label=DELETED_ACCOUNT_LABEL, owner_status=ACCOUNT_DELETED
                ))
            if has_unknown:
                items.append(OwnerOption(
                    label=UNKNOWN_ACCOUNT_LABEL, owner_status=ACCOUNT_UNKNOWN
                ))
            return OwnerOptions(items=items)

    async def member_options(self, kb_id, q=None):
        async with self.assets.transaction():
            kb = await self.library(kb_id, "grant")
            await self.log("kb.member_options", kb_id=kb_id)
            active_memberships = select(Grant.grantee_id).where(
                Grant.kb_id == kb_id,
                Grant.action.in_(("view", "add")),
                Grant.revoked_at.is_(None),
                or_(Grant.expiry.is_(None), Grant.expiry > func.clock_timestamp()),
            )
            stmt = (
                select(
                    Principal.principal_id,
                    Principal.subject,
                    UserAccount.name,
                    UserAccount.role,
                )
                .select_from(Principal)
                .join(UserAccount, UserAccount.user_id == Principal.principal_id)
                .where(
                    Principal.issuer == "local",
                    Principal.kind == "user",
                    Principal.status == "active",
                    UserAccount.status == "ACTIVE",
                    UserAccount.role.in_(("USER", "ADMIN")),
                    Principal.principal_id != self.actor,
                    ~Principal.principal_id.in_(active_memberships),
                )
            )
            if kb.confidential:
                stmt = stmt.where(UserAccount.can_view_confidential.is_(True))
            term = (q or "").strip()
            if term:
                stmt = stmt.where(or_(
                    UserAccount.name.icontains(term, autoescape=True),
                    Principal.subject.icontains(term, autoescape=True),
                ))
            order = (UserAccount.name, Principal.subject, Principal.principal_id)
            rows, _ = await self.assets.checks.page(
                self.db, stmt.order_by(*order), 0, 50, order, counted=False,
            )
            return MemberOptions(items=[
                MemberOption(
                    user_id=user_id,
                    employee_id=employee_id,
                    name=name,
                    role=role,
                )
                for user_id, employee_id, name, role in rows
            ])

    async def _libraries(
        self, predicate, *, offset=0, limit=100, counted=False, q=None,
        owner_id=None, owner_status=None, state=None, visibility=None, confidential=None,
    ):
        name = func.coalesce(func.nullif(KB.name, ""), KB.slug)
        stmt = select(
            KB.kb_id, KB.owner_id, name, KB.slug, KB.description, KB.visibility,
            KB.confidential, KB.state, KB.settings, KB.config_rev, KB.rev,
            KB.created_at, KB.updated_at,
            self._document_count_query(KB.kb_id).correlate(KB).scalar_subquery(),
        ).where(predicate, ~KB.settings.has_key("internal_kind"))
        term = (q or "").strip()
        if term:
            stmt = stmt.where(or_(
                KB.name.icontains(term, autoescape=True),
                KB.slug.icontains(term, autoescape=True),
                func.coalesce(KB.description, "").icontains(term, autoescape=True),
            ))
        if owner_id is not None:
            stmt = stmt.where(KB.owner_id == owner_id)
        if owner_status == ACCOUNT_DELETED:
            stmt = stmt.where(
                select(UserAccount.user_id).where(
                    UserAccount.user_id == KB.owner_id,
                    UserAccount.status == "DELETED",
                ).correlate(KB).exists()
            )
        elif owner_status == ACCOUNT_UNKNOWN:
            stmt = stmt.where(
                ~select(UserAccount.user_id).where(
                    UserAccount.user_id == KB.owner_id
                ).correlate(KB).exists()
            )
        if state is not None:
            stmt = stmt.where(KB.state == state)
        if visibility is not None:
            stmt = stmt.where(KB.visibility == visibility)
        if confidential is not None:
            stmt = stmt.where(KB.confidential == confidential)
        order = (KB.updated_at.desc(), KB.kb_id)
        stmt = stmt.order_by(*order)
        rows, total = await self.assets.checks.page(
            self.db, stmt, offset, limit, order, counted=counted
        )
        self.assets.checks.roots[KB].update(r[0] for r in rows)
        presentations = await resolve_account_presentations(self.db, (r[1] for r in rows))
        items = []
        for r in rows:
            label, status = presentations[r[1]]
            items.append(Library(
                kb_id=r[0],
                owner_id=r[1] if status == ACCOUNT_NORMAL else None,
                name=r[2],
                slug=r[3],
                description=r[4],
                visibility=r[5],
                confidential=r[6],
                state=r[7],
                settings=r[8],
                config_rev=r[9],
                rev=r[10],
                created_at=r[11],
                updated_at=r[12],
                owner_display=label,
                document_count=r[13] or 0,
            ))
        return dict(items=items, total=total) if counted else items

    async def edit(self, kb_id, request):
        async with self.assets.transaction():
            kb = await self.library(kb_id, "manage")
            await self._lock_accounts(self.actor)
            revision(kb, request.rev)
            role, can_view_confidential = await self._current_account()
            fields = request.model_fields_set - {"rev"}
            visibility_changed = (
                request.visibility is not None
                and request.visibility != kb.visibility
            )
            confidentiality_changed = (
                request.confidentiality is not None
                and request.confidentiality != kb.confidential
            )
            if role != "SUPER_ADMIN":
                if visibility_changed:
                    raise Forbidden
                if confidentiality_changed and not can_view_confidential:
                    raise Forbidden
            if request.state is not None:
                if request.state == kb.state or fields != {"state"}:
                    raise Conflict
                kb.state = request.state
                kb.policy_epoch += 1
                action = "kb.archive" if kb.state == "archived" else "kb.activate"
            else:
                if kb.state != "active" or not fields:
                    raise Conflict
                previous_confidential = kb.confidential
                if request.name is not None:
                    kb.name = request.name
                    kb.slug = request.name
                if "description" in request.model_fields_set:
                    kb.description = description_value(request.description)
                if request.visibility is not None:
                    kb.visibility = request.visibility
                if request.confidentiality is not None:
                    kb.confidential = request.confidentiality
                if request.settings is not None:
                    if DELETE_UNDO_KEY in request.settings:
                        raise Forbidden
                    kb.settings = dict(request.settings)
                    kb.config_rev += 1
                policy_changed = visibility_changed or confidentiality_changed
                if visibility_changed:
                    if request.visibility == "private":
                        super_admin_id = await self._active_super_admin_id()
                        if super_admin_id is not None:
                            existing = set((await self.db.scalars(
                                select(Grant.action).where(
                                    Grant.grantee_id == super_admin_id,
                                    Grant.kb_id == kb.kb_id,
                                    Grant.action.in_(("view", "add")),
                                    Grant.effect == "allow",
                                    Grant.revoked_at.is_(None),
                                )
                            )).all())
                            for action in ("view", "add"):
                                if action not in existing:
                                    await repo.allow(
                                        self.db,
                                        self.actor,
                                        super_admin_id,
                                        {action},
                                        kb_id=kb.kb_id,
                                    )
                    else:
                        revoked = await self._revoke_memberships(kb.kb_id)
                        if revoked:
                            await self.log(
                                "kb.membership_revoked_for_public",
                                kb_id=kb.kb_id,
                                outcome="revoke",
                            )
                if (
                    confidentiality_changed
                    and kb.visibility == "private"
                    and not previous_confidential
                    and kb.confidential
                ):
                    revoked = await self._revoke_unqualified_confidential_members(
                        kb.kb_id
                    )
                    if revoked:
                        await self.log(
                            "kb.membership_revoked_for_confidential",
                            kb_id=kb.kb_id,
                            outcome="revoke",
                        )
                if policy_changed:
                    kb.policy_epoch += 1
                action = "kb.edit"
            kb.updated_at = await sources.now(self.db)
            kb.rev += 1
            return await self.save_library(kb, action)

    async def delete(self, kb_id, request=None):
        async with self.assets.transaction():
            kb = await self.library(kb_id, "manage", record=False)
            if request is not None:
                revision(kb, request.rev)
            if kb.state not in {"active", "archived"}:
                raise Conflict
            previous_state = kb.state
            active_document_ids = list((await self.db.scalars(
                select(DocumentKBLink.document_id)
                .where(
                    DocumentKBLink.kb_id == kb_id,
                    DocumentKBLink.state == "active",
                )
                .order_by(DocumentKBLink.document_id)
            )).all())
            now = await sources.now(self.db)
            expires_at = now + timedelta(seconds=DELETE_UNDO_SECONDS)
            deletion_id = uuid4()
            settings = dict(kb.settings or {})
            settings[DELETE_UNDO_KEY] = {
                "deletion_id": str(deletion_id),
                "expires_at": expires_at.isoformat(),
                "previous_state": previous_state,
                "active_document_ids": [str(value) for value in active_document_ids],
            }
            kb.settings = settings
            kb.state = "gone"
            kb.policy_epoch += 1
            kb.rev += 1
            kb.updated_at = now
            await self.db.flush()
            await self.db.execute(text("""
                UPDATE v5_document_kb_links
                   SET state='removing'
                 WHERE kb_id=:kb AND state='active'
            """), {"kb": kb_id})
            await self.db.execute(insert(DeletionRecord).values(
                deletion_id=deletion_id, actor_id=self.actor, kb_id=kb_id,
                permanent=False, requested_at=now, state="revoked",
            ))
            self.assets.checks.require(
                KB, kb_id, self.access.library_deleted(), rev=kb.rev
            )
            await self.log("kb.delete", kb_id=kb_id, outcome="revoke")
            view = await self._library_view(kb)
            return view.model_copy(update={
                "deletion_id": deletion_id,
                "undo_expires_at": expires_at,
            })

    async def undo_delete(self, kb_id, deletion_id):
        async with self.assets.transaction():
            kb = await repo.locked(
                self.db,
                KB,
                KB.kb_id == kb_id,
                self.access.library_deleted(),
            )
            snapshot = (kb.settings or {}).get(DELETE_UNDO_KEY)
            if (
                not isinstance(snapshot, dict)
                or snapshot.get("deletion_id") != str(deletion_id)
            ):
                raise Conflict
            try:
                expires_at = datetime.fromisoformat(str(snapshot["expires_at"]))
                document_ids = [
                    UUID(str(value))
                    for value in snapshot.get("active_document_ids", [])
                ]
            except (KeyError, TypeError, ValueError):
                raise Conflict from None
            if expires_at.tzinfo is None:
                raise Conflict
            now = await sources.now(self.db)
            if now > expires_at:
                raise Conflict
            previous_state = snapshot.get("previous_state")
            if previous_state not in {"active", "archived"}:
                raise Conflict
            if document_ids:
                await self.db.execute(
                    update(DocumentKBLink)
                    .where(
                        DocumentKBLink.kb_id == kb_id,
                        DocumentKBLink.document_id.in_(document_ids),
                        DocumentKBLink.state == "removing",
                    )
                    .values(state="active")
                )
            restored_settings = dict(kb.settings or {})
            restored_settings.pop(DELETE_UNDO_KEY, None)
            kb.settings = restored_settings
            kb.state = previous_state
            kb.policy_epoch += 1
            kb.rev += 1
            kb.updated_at = now
            await self.db.flush()
            self.assets.checks.require(
                KB, kb_id, self.access.library("manage"), rev=kb.rev
            )
            await self.log("kb.delete.undo", kb_id=kb_id)
            return await self._library_view(kb)

    async def members(self, kb_id, grantee=None, request=None):
        from app.services.grants import Grants
        return await Grants(self.assets).membership(kb_id, grantee, request)

    async def list_docs(
        self, kb_id, doc_id=None, *, offset=0, limit=100, counted=False,
        q=None, file_type=None,
    ):
        async with self.assets.transaction():
            await self.library(kb_id, "view")
            if doc_id is None:
                await self.log("doc.list", kb_id=kb_id)
                return await self._documents(
                    kb_id, offset=offset, limit=limit, counted=counted,
                    q=q, file_type=file_type,
                )
            doc = await self.document(kb_id, doc_id)
            self.assets.checks.require(Doc, doc_id, self.access.document(), rev=doc.rev)
            await self.log("doc.read", doc_id=doc_id)
            return await self._document_view(doc)

    async def _documents(
        self, kb_id, *, offset=0, limit=100, counted=False, q=None, file_type=None,
    ):
        stmt = select(
            Doc.kb_document_id, Doc.kb_id, Doc.name, Content.domain, Content.size,
            Doc.confidential, Doc.overrides, Doc.state, Doc.rev, Doc.creator_id,
            self._linked_asset_query(Doc.kb_document_id, Doc).scalar_subquery(),
        ).join(
            Content, Content.content_id == Doc.content_id
        ).where(
            Doc.kb_id == kb_id, self.access.document()
        )
        term = (q or "").strip()
        if term:
            stmt = stmt.where(Doc.name.icontains(term, autoescape=True))
        if file_type:
            stmt = stmt.where(Content.domain == domain_for_file_type(file_type))
        stmt = stmt.order_by(Doc.kb_document_id)
        rows, total = await self.assets.checks.page(
            self.db, stmt, offset, limit, (Doc.kb_document_id,), counted=counted
        )
        self.assets.checks.roots[Doc].update(r[0] for r in rows)
        displays = await resolve_account_displays(self.db, (r[9] for r in rows))
        items = [
            Document(
                kb_document_id=r[0],
                kb_id=r[1],
                asset_id=r[10],
                name=r[2],
                file_type=file_type_for(r[3]),
                size_bytes=r[4],
                confidential=r[5],
                overrides=r[6],
                state=r[7],
                rev=r[8],
                creator_display=displays[r[9]],
            )
            for r in rows
        ]
        return dict(items=items, total=total) if counted else items

    async def _document_view(self, doc):
        asset_id = await self.db.scalar(self._linked_asset_query(doc.kb_document_id))
        if asset_id is not None:
            self.assets.checks.conditions.append(
                select(Asset.asset_id).where(
                    Asset.asset_id == asset_id, self.access.asset("view")
                ).exists()
            )
        domain, size = (await self.db.execute(
            select(Content.domain, Content.size).where(
                Content.content_id == doc.content_id
            )
        )).one()
        display = await resolve_account_display(self.db, doc.creator_id)
        return Document(
            kb_document_id=doc.kb_document_id,
            kb_id=doc.kb_id,
            asset_id=asset_id,
            name=doc.name,
            file_type=file_type_for(domain),
            size_bytes=size,
            confidential=doc.confidential,
            overrides=doc.overrides,
            state=doc.state,
            rev=doc.rev,
            creator_display=display,
        )

    async def change_doc(self, kb_id, doc_id, request, *, remove=False):
        async with self.assets.transaction():
            await self.library(kb_id, "view")
            if remove:
                try:
                    doc = await self.document(kb_id, doc_id, "delete")
                except Hidden:
                    doc = await self.retired_document(kb_id, doc_id)
                    revision(doc, request.rev)
                    return await self._document_view(doc)
            else:
                doc = await self.document(kb_id, doc_id, "modify")
            revision(doc, request.rev)
            if remove:
                from app.services.processing import supersede
                await supersede(self.db, doc, self.assets.grace)
                if doc.retrieval_version_id or doc.candidate_version_id:
                    raise Conflict
                if doc.display_version_id:
                    await self.db.execute(text("UPDATE v5_versions SET state='history' WHERE version_id=:v"),
                                          {"v": doc.display_version_id})
                    doc.display_version_id = None
                original = await sources.lock_original(self.db, doc.content_id)
                clock = await sources.now(self.db)
                original.document_source(doc_id).released_at = clock
                doc.state = "retired"
                doc.policy_epoch += 1
                await self.db.execute(insert(DeletionRecord).values(
                    deletion_id=uuid4(), actor_id=self.actor, doc_id=doc_id, permanent=False, state="revoked"))
                await original.mark_if_last(self.db, clock, self.assets.grace)
                await self.log("doc.retire", doc_id=doc_id, outcome="revoke")
            else:
                if request.confidential is not None and request.confidential != doc.confidential:
                    await self.document(kb_id, doc_id, "grant")
                    doc.confidential = request.confidential
                    doc.policy_epoch += 1
                    await self.log("doc.confidential" if doc.confidential else "doc.declassify", doc_id=doc_id)
                if request.name is None and request.confidential is None and "overrides" not in request.model_fields_set:
                    raise Conflict
                if request.name is not None:
                    doc.name = request.name
                if "overrides" in request.model_fields_set:
                    doc.overrides = request.overrides
                await self.log("doc.edit", doc_id=doc_id)
            doc.rev += 1
            return await self._document_view(doc)

    async def admit(self, kb_id, request, key):
        # A fresh attempt always authenticates and verifies the original again.
        for attempt in range(3):
            try:
                return await self._attempt(kb_id, request, key)
            except DBAPIError as exc:
                if attempt == 2 or getattr(exc.orig, "sqlstate", None) not in {"40001", "40P01"}:
                    raise
            except Expired:
                async with self.assets.transaction():
                    await self.assets.locked(request.asset_id)
                raise Hidden from None

    async def _attempt(self, kb_id, request, key):
        async with self.assets.transaction():
            await self.library(kb_id, "add")
            pair = await self.assets.locked(request.asset_id)
            if not pair:
                return None
            asset, original = pair
            if asset.ephemeral and not request.promote:
                raise Hidden
            value, content_id = original.value, asset.content_id
        proof = await to_thread.run_sync(self.assets.store.verify, value)
        payload = ["attach", str(kb_id), request.model_dump(mode="json"), value.checksum.hex(), value.size]
        digest = sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).digest()
        async with self.assets.transaction():
            try:
                batch, previous = await sources.claim_receipt(self.db, self.actor, "attach", str(kb_id), key, digest)
            except Conflict:
                await self.library(kb_id, "add")
                raise
            await self.library(kb_id, "add")
            if previous:
                if not previous.doc_id or previous.asset_id != request.asset_id:
                    raise Hidden
                create_sig = receipt_digest(digest, batch, request.asset_id, previous.doc_id, b":create")
                reuse_sig = receipt_digest(digest, batch, request.asset_id, previous.doc_id, b":reuse")
                if previous.receipt_digest == create_sig:
                    required = self.access.document()
                elif previous.receipt_digest == reuse_sig:
                    required = self.access.document("reuse")
                else:
                    raise Hidden
                doc = await repo.candidate(self.db, kb_id, content_id, required, previous.doc_id)
            else:
                doc = await repo.candidate(self.db, kb_id, content_id, self.access.document("reuse"), request.selected_id)
                # Creating a new identity needs add and view of the created doc, not reuse.
                required = self.access.document("reuse") if doc else self.access.document()
            pair = await self.assets.locked(request.asset_id)
            if not pair:
                raise Expired
            asset, original = pair
            if asset.content_id != content_id or original.value != value:
                raise Unavailable
            proof.check()
            if asset.ephemeral:
                if not request.promote or previous:
                    raise Hidden
                if not await self.assets.promote_locked(asset):
                    raise Expired
                await self.log("asset.promote", asset_id=asset.asset_id)
            created = doc is None
            if doc:
                original.document_source(doc.kb_document_id)
            else:
                doc = Doc(kb_document_id=uuid4(), kb_id=kb_id, creator_id=self.actor, content_id=content_id,
                          state="active", name=request.name, confidential=request.confidential,
                          overrides=request.overrides, metadata_json={})
                self.db.add(doc)
                await self.db.flush()
                await repo.allow(self.db, self.actor, self.actor, {"view", "reuse", "modify", "delete", "grant"},
                                 doc_id=doc.kb_document_id)
                original.protect(self.db, doc_id=doc.kb_document_id)
            doc_id = doc.kb_document_id
            if not previous:
                signature = receipt_digest(digest, batch, asset.asset_id, doc_id, b":create" if created else b":reuse")
                await self.db.execute(insert(Occurrence).values(
                    occurrence_id=uuid4(), batch_id=batch, ordinal=0, asset_id=asset.asset_id,
                    doc_id=doc_id, receipt_digest=signature, state="registered"))
            await self.log("doc.attach", doc_id=doc_id)
            await self.db.flush()
            self.assets.checks.require(Doc, doc_id, (Doc.kb_id == kb_id) & required)
            proof.check()
            return Receipt(batch_id=batch, kb_document_id=doc_id)
