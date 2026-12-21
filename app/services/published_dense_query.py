"""Server-resolved reads restricted to a Publication Scope's current snapshot."""
from __future__ import annotations

from dataclasses import dataclass
from dataclasses import replace
from uuid import UUID

from anyio import to_thread

from app.repositories.assets import Hidden
from app.repositories import index_versions as repo
from app.services.dense_query import (
    AuthorizedDenseQuery,
    DenseQueryRow,
    DenseSearchHit,
)
from app.services.index_version_contract import (
    InvalidIndexVersion,
    IndexVersionError,
)
from app.services.milvus_filter import (
    DenseFilter,
    build_filter_plan,
    validate_scope_row,
)


@dataclass(frozen=True)
class PublishedDenseQueryResult:
    index_version_id: UUID
    generation: int
    rows: tuple[DenseQueryRow, ...]


@dataclass(frozen=True)
class PublishedDenseSearchResult:
    index_version_id: UUID
    generation: int
    hits: tuple[DenseSearchHit, ...]


class PublicationChanged(IndexVersionError):
    """The Current Pointer changed while a read was crossing PostgreSQL/Milvus."""


class PublishedDenseQuery:
    """Resolve only current bindings, then reuse AuthorizedDenseQuery.

    The caller supplies a Publication Scope ID, never a Milvus collection or
    physical scope. The latter is inserted by this service after resolving the
    immutable current snapshot. Every physical read still receives the complete
    target identity in a server-issued DenseFilterPlan and repeats ACL checks.
    """

    def __init__(self, authorized: AuthorizedDenseQuery):
        if not isinstance(authorized, AuthorizedDenseQuery):
            raise ValueError("an AuthorizedDenseQuery adapter is required")
        self.authorized = authorized
        self.assets = authorized.assets
        self.db = authorized.db

    async def _resolve(self, scope_id: UUID):
        async with self.assets.transaction():
            self.assets.active()
            scope = await repo.get_scope(self.db, scope_id)
            if scope is None:
                raise InvalidIndexVersion("publication scope is unavailable")
            pointer = await repo.read_current(self.db, scope.scope_id)
            if pointer is None:
                raise InvalidIndexVersion("publication scope has no Current IndexVersion")
            version = await repo.get_version(self.db, pointer.index_version_id)
            if (version is None or version.state != "current"
                    or version.scope_id != scope.scope_id
                    or version.generation != pointer.generation):
                raise InvalidIndexVersion("Current Pointer and IndexVersion disagree")
            resources = await repo.resolve_query_resources(self.db, version)
            if any(
                (resource.binding_kb_id or resource.scope.kb_id) != scope.kb_id
                for resource in resources
            ):
                raise InvalidIndexVersion("current snapshot crossed its publication scope")
            return version, pointer, resources

    @staticmethod
    def _selection(selection: DenseFilter) -> DenseFilter:
        if type(selection) is not DenseFilter:
            raise InvalidIndexVersion("a typed DenseFilter is required")
        if selection.scope is not None:
            raise InvalidIndexVersion("clients cannot choose a physical Dense scope")
        return selection

    @staticmethod
    def _same_view(left, right) -> bool:
        return (
            left[0].index_version_id == right[0].index_version_id
            and left[1] == right[1]
        )

    @staticmethod
    def _matches(selection: DenseFilter, scope) -> bool:
        binding_kb = getattr(scope, "binding_kb_id", None) or scope.scope.kb_id
        if selection.kb_id is not None and selection.kb_id != binding_kb:
            return False
        for name in ("doc_id", "markdown_id", "build_id", "embedding_id", "generation"):
            requested = getattr(selection, name)
            if requested is not None and requested != getattr(scope.scope, name):
                return False
        return selection.scope is None or selection.scope == scope.scope.scope

    async def _plans(self, selection: DenseFilter, resources):
        """Apply the existing KB/Document ACL, then issue full target plans."""
        async with self.assets.transaction():
            self.assets.active()
            authorized = set(await self.authorized._authorized_pairs(selection))
            plans = []
            for resource in resources:
                if (resource.scope.doc_id, resource.binding_kb_id or resource.scope.kb_id) not in authorized:
                    continue
                if not self._matches(selection, resource):
                    continue
                plan_selection = selection
                # The physical target keeps the anchor KB forever. A client-owned
                # KB selector is checked against the immutable binding and is not
                # copied into the physical metadata predicate.
                if (selection.kb_id is not None
                        and selection.kb_id != resource.scope.kb_id):
                    plan_selection = replace(selection, kb_id=None)
                plan = build_filter_plan(resource.scope, plan_selection)
                plans.append((
                    plan,
                    (resource.scope.doc_id, resource.binding_kb_id or resource.scope.kb_id),
                ))
            return tuple(plans)

    async def _recheck_authorized(self, selection: DenseFilter, plans) -> None:
        async with self.assets.transaction():
            authorized = set(await self.authorized._authorized_pairs(selection))
            if any(pair not in authorized for _, pair in plans):
                raise Hidden

    def _rows(self, plan):
        return tuple(
            DenseQueryRow(plan.target, validate_scope_row(plan.target, row))
            for row in self.authorized.adapter.filtered_rows(plan)
        )

    def _hits(self, plan, vector, top_k):
        hits = []
        for raw in self.authorized.adapter.filtered_search(plan, vector, top_k):
            metadata = validate_scope_row(plan.target, raw["metadata"])
            hits.append(DenseSearchHit(
                plan.target, raw["pk"], raw["distance"], metadata,
            ))
        return tuple(hits)

    async def query(self, scope_id: UUID, selection: DenseFilter) -> PublishedDenseQueryResult:
        selection = self._selection(selection)
        for _ in range(3):
            version, pointer, resources = await self._resolve(scope_id)
            plans = await self._plans(selection, resources)
            rows = []
            for plan, _binding in plans:
                rows.extend(await to_thread.run_sync(self._rows, plan))
            await self._recheck_authorized(selection, plans)
            after = await self._resolve(scope_id)
            if self._same_view((version, pointer), after):
                return PublishedDenseQueryResult(
                    version.index_version_id, version.generation, tuple(rows),
                )
        raise PublicationChanged("Current IndexVersion changed during query resolution")

    @staticmethod
    def _rank_key(metric: str):
        if metric == "l2":
            return lambda hit: (hit.distance, hit.metadata["scope"], hit.pk)
        return lambda hit: (-hit.distance, hit.metadata["scope"], hit.pk)

    async def search(self, scope_id: UUID, selection: DenseFilter, vector, *,
                     top_k: int = 20) -> PublishedDenseSearchResult:
        selection = self._selection(selection)
        if type(top_k) is not int or not 1 <= top_k <= 1024:
            raise InvalidIndexVersion("top_k must be in [1,1024]")
        for _ in range(3):
            version, pointer, resources = await self._resolve(scope_id)
            plans = await self._plans(selection, resources)
            hits = []
            for plan, _binding in plans:
                hits.extend(await to_thread.run_sync(
                    self._hits, plan, vector, top_k,
                ))
            await self._recheck_authorized(selection, plans)
            after = await self._resolve(scope_id)
            if self._same_view((version, pointer), after):
                ordered = sorted(
                    hits, key=self._rank_key(version.vector_space.metric),
                )
                return PublishedDenseSearchResult(
                    version.index_version_id, version.generation, tuple(ordered[:top_k]),
                )
        raise PublicationChanged("Current IndexVersion changed during search resolution")
