"""TX7. Use verified session or locked Run delegation. Never accept an ACL from a caller."""
from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import and_, false, func, or_, select

from app.models.assets import Asset, Occurrence
from app.models.identity import Principal, UserAccount
from app.models.knowledge import Grant, KBDocument as Doc, KnowledgeBase as KB
from app.repositories.assets import Hidden
from app.services.authentication import PrincipalContext


class Forbidden(Exception):
    """The addressed resource is already visible, but this operation is not permitted."""


@dataclass(frozen=True)
class Decision:
    principal: PrincipalContext
    kind: str
    target: UUID
    action: str
    allowed: bool
    reason: str
    epochs: tuple = ()


class ResourcePredicates:
    """All three projections use these predicates, including candidate and count queries."""
    DOC = frozenset({"view", "reuse", "modify", "delete", "process", "control", "select",
                     "preview", "history", "download", "search", "grant"})
    ASSET = frozenset({"view", "use", "modify", "history", "download", "grant"})
    PUBLIC_DOC_READ = frozenset({"view", "preview", "history", "download", "search"})
    PUBLIC_ASSET_READ = frozenset({"view", "download"})

    def __init__(self, actor):
        self.context = actor if isinstance(actor, PrincipalContext) else None
        self.actor = actor.principal_id if self.context is not None else actor

    def _account(self, *roles, confidential=False):
        """Resolve a current local account; roles change without rewriting KB grants."""
        stmt = (
            select(UserAccount.user_id)
            .join(Principal, Principal.principal_id == UserAccount.user_id)
            .where(
                UserAccount.user_id == self.actor,
                UserAccount.status == "ACTIVE",
                Principal.issuer == "local",
                Principal.kind == "user",
                Principal.status == "active",
            )
        )
        if roles:
            stmt = stmt.where(UserAccount.role.in_(roles))
        if confidential:
            stmt = stmt.where(UserAccount.can_view_confidential.is_(True))
        return stmt.correlate_except(UserAccount, Principal).exists()

    def is_super_admin(self):
        return self._account("SUPER_ADMIN")

    def _super_admin(self):
        """Compatibility alias used by the existing transaction-check callers."""
        return self.is_super_admin()

    def _is_admin(self):
        return self._account("ADMIN")

    def _valid_user(self):
        return self._account("ADMIN", "USER")

    def _has(self, column, resource, actions, effect="allow"):
        return select(Grant.grant_id).where(
            Grant.grantee_id == self.actor,
            column == resource,
            Grant.action.in_(actions),
            Grant.effect == effect,
            Grant.revoked_at.is_(None),
            Grant.expiry.is_(None) | (Grant.expiry > func.clock_timestamp()),
        ).correlate_except(Grant).exists()

    def _can_view_confidential(self):
        return self._account("ADMIN", "USER", confidential=True)

    def can_read_confidential(self):
        return or_(self.is_super_admin(), self._can_view_confidential())

    def _private_membership(self):
        return self._has(Grant.kb_id, KB.kb_id, ["view"])

    def _kb_deny(self, *actions):
        return self._has(Grant.kb_id, KB.kb_id, list(actions), "deny")

    def _private_kb_manager(self, *, states=("active",)):
        return and_(
            KB.state.in_(states),
            KB.visibility == "private",
            self._is_admin(),
            self._private_membership(),
            or_(KB.confidential.is_(False), self.can_read_confidential()),
            ~self._kb_deny("view", "add"),
        )

    def _document_manager(self):
        """ADMIN manages documents in Public KBs and in Private KBs they joined."""
        return and_(
            KB.state == "active",
            self._is_admin(),
            or_(KB.confidential.is_(False), self.can_read_confidential()),
            ~self._kb_deny("view", "add"),
            or_(
                KB.visibility == "public",
                and_(KB.visibility == "private", self._private_membership()),
            ),
        )

    def asset(self, action):
        if action not in self.ASSET:
            return false()
        required = {"view", action}
        allowed = Asset.owner_id == self.actor
        if action in {"view", "use", "download"}:
            allowed = allowed | and_(Asset.ephemeral.is_(False), *(
                self._has(Grant.asset_id, Asset.asset_id, [a]) for a in sorted(required)))
        if action == "grant":
            allowed = allowed & Asset.ephemeral.is_(False)
        ordinary = allowed
        if action in self.PUBLIC_ASSET_READ:
            public_document = (
                select(Doc.kb_document_id)
                .join(Occurrence, Occurrence.doc_id == Doc.kb_document_id)
                .join(KB, KB.kb_id == Doc.kb_id)
                .where(
                    Occurrence.asset_id == Asset.asset_id,
                    Occurrence.state == "registered",
                    Doc.state == "active",
                    self.library("view"),
                    ~self._has(Grant.kb_id, KB.kb_id, required, "deny"),
                    ~self._has(Grant.doc_id, Doc.kb_document_id, required, "deny"),
                    or_(Doc.confidential.is_(False), self.can_read_confidential()),
                )
                .correlate(Asset)
                .exists()
            )
            ordinary = or_(ordinary, public_document)
        ordinary = and_(ordinary, ~self._has(Grant.asset_id, Asset.asset_id, sorted(required), "deny"))
        return and_(
            Asset.state == "active",
            Asset.ephemeral.is_(False) | (Asset.expires_at > func.clock_timestamp()),
            or_(self._super_admin(), ordinary),
        )

    def library(self, action):
        if action not in {"view", "add", "manage", "grant"}:
            return false()
        if action == "view":
            ordinary = and_(
                self._valid_user(),
                ~self._kb_deny("view"),
                or_(KB.confidential.is_(False), self.can_read_confidential()),
                or_(
                    KB.visibility == "public",
                    and_(KB.visibility == "private", self._private_membership()),
                ),
            )
            return and_(KB.state == "active", or_(self.is_super_admin(), ordinary))
        if action == "add":
            return and_(KB.state == "active", or_(self.is_super_admin(), self._document_manager()))
        if action == "manage":
            return or_(
                and_(KB.state.in_(("active", "archived")), self.is_super_admin()),
                self._private_kb_manager(states=("active", "archived")),
            )
        # Public KBs never expose a member-management surface, even to a
        # SUPER_ADMIN; global management is represented by action="manage".
        return and_(
            KB.visibility == "private",
            or_(
                and_(KB.state == "active", self.is_super_admin()),
                self._private_kb_manager(states=("active",)),
            ),
        )

    def library_search(self):
        return and_(self.library("view"), or_(self.is_super_admin(), ~self._kb_deny("search")))

    def library_read(self):
        return or_(self.library("view"), self.library("manage"))

    def library_deleted(self):
        """Proof for the already-authorized writer that logically retired this KB."""
        return and_(
            KB.state == "gone",
            or_(
                self.is_super_admin(),
                and_(
                    KB.visibility == "private",
                    self._is_admin(),
                    self._private_membership(),
                    or_(KB.confidential.is_(False), self.can_read_confidential()),
                    ~self._kb_deny("view", "add"),
                ),
            ),
        )

    def linked_document(self, document, *, search=False):
        """Visibility of a live logical document through an authorized KB link."""
        actions = ("view", "search") if search else ("view",)
        return and_(
            document.state == "active",
            or_(self.is_super_admin(), and_(
                or_(~document.confidential, self.can_read_confidential()),
                ~self._has(Grant.doc_id, document.processing_doc_id, actions, "deny"),
            )),
        )

    def document(self, *actions, retired=False):
        required = {"view", *actions}
        if not required <= self.DOC:
            return false()
        kb_action = "view" if required <= self.PUBLIC_DOC_READ else "add"
        parent = select(KB.kb_id).where(
            KB.kb_id == Doc.kb_id,
            self.library(kb_action),
        ).correlate_except(KB).exists()
        return and_(
            Doc.state == ("retired" if retired else "active"),
            parent,
            or_(
                self.is_super_admin(),
                and_(
                    ~self._has(Grant.kb_id, Doc.kb_id, sorted(required), "deny"),
                    ~self._has(Grant.doc_id, Doc.kb_document_id, sorted(required), "deny"),
                    or_(~Doc.confidential, self.can_read_confidential()),
                ),
            ),
        )


class Policy(ResourcePredicates):
    def __init__(self, context):
        if not isinstance(context, PrincipalContext):
            raise Hidden
        super().__init__(context.principal_id)


class Checks:
    """Transaction-local SQL proofs, never transferable capabilities.

    Re-run after the last lock wait and at JSON handoff. Writers lock grantee(s)
    before policy roots, so even the absence of an ACL row is serialized.
    """
    def __init__(self):
        self.roots = {KB: set(), Doc: set(), Asset: set()}
        self.conditions = []
        self.pages = []

    def require(self, model, key, predicate, *, rev=None):
        column = model.__mapper__.primary_key[0]
        self.roots[model].add(key)
        stmt = select(column).where(column == key, predicate)
        if rev is not None:
            stmt = stmt.where(model.rev == rev)
        self.conditions.append(stmt.exists())

    async def lock(self, db):
        for model, keys in self.roots.items():
            if keys:
                column = model.__mapper__.primary_key[0]
                await db.execute(select(column).where(column.in_(keys)).order_by(column).with_for_update(read=True))

    async def verify(self, db):
        for statement, expected in self.pages:
            if (await db.execute(statement)).all() != expected:
                raise Hidden
        if self.conditions and not await db.scalar(select(and_(*self.conditions))):
            raise Hidden

    async def page(self, db, stmt, offset, limit, order, *, counted):
        # A single statement produces the authorized total even for an empty final page.
        if not (isinstance(offset, int) and 0 <= offset <= 2**31-1 and isinstance(limit, int) and 1 <= limit <= 100):
            raise Hidden
        rows = stmt.offset(offset).limit(limit)
        if counted:
            # One materialized authorized set for both streams, even at the deadline.
            numbered = stmt.add_columns(func.row_number().over(order_by=order).label("_position")).cte()
            total = select(func.count()).select_from(numbered).subquery()
            page = select(numbered).order_by(numbered.c._position).offset(offset).limit(limit).subquery()
            rows = select(*list(page.c)[:-1], *total.c).select_from(
                total.outerjoin(page, onclause=and_(True))).order_by(page.c._position)
        values = (await db.execute(rows)).all()
        self.pages.append((rows, values))
        if counted:
            return [row[:-1] for row in values if row[0] is not None], values[0][-1]
        return values, None
