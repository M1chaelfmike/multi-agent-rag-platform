"""Transactional creation, validation, switching and rollback of IndexVersion."""
from __future__ import annotations

from uuid import UUID

from app.repositories import index_versions as repo
from app.services.embedding_contract import fingerprint
from app.services.index_version_contract import (
    IndexVersionConflict,
    InvalidIndexVersion,
    StaleCurrentVersion,
    VectorSpaceIdentity,
)


class IndexVersionService:
    """Manage one Current Pointer per KB + complete-vector-space scope.

    Generation allocation commits independently of version creation. A failed
    creation or rollback may therefore leave an unused generation, but it can
    never rewind the scope cursor or reuse a committed generation.
    """

    def __init__(self, factory):
        if factory is None or not hasattr(factory, "begin"):
            raise ValueError("an async SQLAlchemy session factory is required")
        self.factory = factory

    @staticmethod
    def request_digest(kb_id: UUID, vector: VectorSpaceIdentity) -> bytes:
        return bytes.fromhex(fingerprint([
            "cdp-index-version/1",
            str(kb_id),
            vector.identity,
            vector.model,
            vector.options,
        ]))

    async def create(self, *, kb_id: UUID, vector_space: VectorSpaceIdentity,
                     request_key: str) -> repo.IndexVersionRecord:
        if (not isinstance(request_key, str) or not 1 <= len(request_key) <= 256):
            raise InvalidIndexVersion("request_key must be a non-empty bounded string")
        digest = self.request_digest(kb_id, vector_space)

        # Ensure the stable scope and detect a replay before consuming a value.
        async with self.factory.begin() as db:
            scope = await repo.ensure_scope(db, kb_id, vector_space)
            existing = await repo.version_by_request(db, scope.scope_id, request_key)
            if existing is not None:
                if existing.request_digest != digest:
                    raise IndexVersionConflict("request_key was used for another version request")
                return existing

        # The cursor update commits on its own. PostgreSQL serializes the row
        # update, and rollback of a later version transaction cannot undo it.
        async with self.factory.begin() as db:
            generation = await repo.allocate_generation(db, scope.scope_id)

        async with self.factory.begin() as db:
            locked_scope = await repo.get_scope(db, scope.scope_id, lock=True)
            if locked_scope is None:
                raise InvalidIndexVersion("publication scope disappeared")
            created = await repo.insert_version(
                db, locked_scope, generation, request_key, digest,
            )
            if created is not None:
                return created
            raced = await repo.version_by_request(db, scope.scope_id, request_key)
            if raced is None:
                raise IndexVersionConflict("IndexVersion creation raced")
            if raced.request_digest != digest:
                raise IndexVersionConflict("request_key was used for another version request")
            return raced

    async def bind(self, version_id: UUID,
                   stored_object_ids: tuple[UUID, ...] | list[UUID]) -> tuple[repo.IndexVersionResource, ...]:
        requested = tuple(sorted(set(stored_object_ids)))
        if not requested or any(not isinstance(item, UUID) for item in requested):
            raise InvalidIndexVersion("at least one Dense StoredObject is required")
        async with self.factory.begin() as db:
            version = await repo.get_version(db, version_id, lock=True)
            if version is None:
                raise InvalidIndexVersion("IndexVersion is unavailable")
            if version.state != "building":
                saved = await repo.resources_for_version(db, version_id)
                if {item.stored_object_id for item in saved} != set(requested):
                    raise IndexVersionConflict("validated IndexVersion resources are immutable")
                return saved
            for object_id in requested:
                await repo.bind_resource(db, version, object_id)
            return await repo.resources_for_version(db, version_id)

    async def validate(self, version_id: UUID) -> repo.IndexVersionRecord:
        async with self.factory.begin() as db:
            version = await repo.get_version(db, version_id, lock=True)
            if version is None:
                raise InvalidIndexVersion("IndexVersion is unavailable")
            if version.state in ("ready", "current", "historical"):
                return version
            if version.state != "building":
                raise IndexVersionConflict("only a building IndexVersion can be validated")
            await repo.revalidate_resources(db, version)
            return await repo.mark_ready(db, version)

    @staticmethod
    def _check_expected(current: repo.CurrentIndex | None,
                        expected_current_version_id: UUID | None,
                        expected_generation: int | None) -> None:
        actual_version = current.index_version_id if current is not None else None
        actual_generation = current.generation if current is not None else None
        if (actual_version != expected_current_version_id
                or actual_generation != expected_generation):
            raise StaleCurrentVersion("expected Current IndexVersion or generation is stale")

    async def switch(self, version_id: UUID, *,
                     expected_current_version_id: UUID | None,
                     expected_generation: int | None) -> repo.CurrentIndex:
        """Atomically publish one Ready version under optimistic concurrency."""
        async with self.factory.begin() as db:
            target = await repo.get_version(db, version_id, lock=True)
            if target is None:
                raise InvalidIndexVersion("IndexVersion is unavailable")
            scope = await repo.get_scope(db, target.scope_id, lock=True)
            if scope is None:
                raise InvalidIndexVersion("publication scope is unavailable")
            current = await repo.lock_current(db, target.scope_id)

            # Repeating a successful switch is idempotent even after the caller's
            # original expected pointer has been superseded by that same target.
            if current is not None and current.index_version_id == target.index_version_id:
                return current

            self._check_expected(
                current, expected_current_version_id, expected_generation,
            )
            if target.state != "ready":
                raise IndexVersionConflict("only a validated Ready version may be switched")
            await repo.revalidate_resources(db, target)
            return await repo.move_states_and_pointer(
                db, current=current, target=target,
            )

    async def rollback(self, version_id: UUID, *,
                       expected_current_version_id: UUID | None,
                       expected_generation: int | None) -> repo.CurrentIndex:
        """Restore a retained historical version without touching the cursor."""
        async with self.factory.begin() as db:
            target = await repo.get_version(db, version_id, lock=True)
            if target is None:
                raise InvalidIndexVersion("IndexVersion is unavailable")
            await repo.get_scope(db, target.scope_id, lock=True)
            current = await repo.lock_current(db, target.scope_id)
            if current is not None and current.index_version_id == target.index_version_id:
                return current
            self._check_expected(
                current, expected_current_version_id, expected_generation,
            )
            if target.state != "historical":
                raise IndexVersionConflict("rollback requires a retained historical version")
            await repo.revalidate_resources(db, target)
            return await repo.move_states_and_pointer(
                db, current=current, target=target,
            )
