"""Publish one shared Dense resource into every affected KB's S7.6 snapshot."""

from __future__ import annotations

from hashlib import sha256
from uuid import UUID

from sqlalchemy import text

from app.repositories import index_versions as repo
from app.services.index_version_contract import StaleCurrentVersion
from app.services.index_versions import IndexVersionService
from app.services.document_lineage import effective_builds


class DocumentPublicationError(RuntimeError):
    def __init__(self, failures: dict[UUID, str]):
        self.failures = failures
        super().__init__("document publication failed for one or more KBs")


class DocumentPublicationService:
    """Create immutable KB snapshots while retaining one physical Dense object.

    Each KB receives its own IndexVersion and Current Pointer. Resource bindings
    in those snapshots reference the same StoredObject and immutable physical
    Milvus scope. A stale concurrent publication causes a bounded recomposition
    from the then-current snapshot.
    """

    def __init__(self, factory, index_versions: IndexVersionService | None = None):
        self.factory = factory
        self.index_versions = index_versions or IndexVersionService(factory)

    @staticmethod
    def _request_key(document_id: UUID, snapshot_id: UUID, retry: int) -> str:
        seed = f"s78-publish:{document_id}:{snapshot_id}:{retry}".encode()
        return "s78:" + sha256(seed).hexdigest()

    async def _affected_kbs(self, document_id: UUID) -> tuple[UUID, ...]:
        async with self.factory.begin() as db:
            rows = (await db.execute(text("""
                SELECT kb_id FROM v5_document_kb_links
                 WHERE document_id=:document AND state='active'
                UNION
                SELECT d.kb_id
                  FROM v5_documents v
                  JOIN kb_documents d ON d.kb_document_id=v.processing_doc_id
                 WHERE v.document_id=:document AND v.state='active'
                ORDER BY kb_id
            """), {"document": document_id})).scalars().all()
            return tuple(rows)

    async def _current_resources(self, scope_id: UUID) -> tuple[UUID | None, int | None, list[UUID]]:
        async with self.factory.begin() as db:
            pointer = await repo.read_current(db, scope_id)
            if pointer is None:
                return None, None, []
            resources = await repo.resources_for_version(db, pointer.index_version_id)
            return pointer.index_version_id, pointer.generation, [
                item.stored_object_id for item in resources
            ]

    async def publish(self, *, document_id: UUID, stored_object_id: UUID,
                      build_id: UUID, embedding_id: UUID) -> dict[UUID, UUID | None]:
        return await self.publish_many(
            document_id=document_id,
            resources=[(stored_object_id, build_id, embedding_id)],
        )

    async def publish_many(
        self, *, document_id: UUID,
        resources: list[tuple[UUID, UUID, UUID]],
    ) -> dict[UUID, UUID | None]:
        if not resources:
            return {}
        groups = {}
        processing_doc = None
        for stored_object_id, build_id, embedding_id in resources:
            async with self.factory.begin() as db:
                physical = await repo.load_dense_resource(
                    db, stored_object_id, expected_kb=None, lock=False,
                )
                doc = (await db.execute(text("""
                    SELECT document_id,processing_doc_id,current_source_version_id FROM v5_documents
                     WHERE document_id=:document AND state='active'
                """), {"document": document_id})).mappings().one_or_none()
                if (doc is None or doc["processing_doc_id"] != physical.doc_id
                        or physical.build_id != build_id
                        or physical.embedding_id != embedding_id):
                    raise DocumentPublicationError({
                        document_id: "Dense resource does not match the selected document build",
                    })
                # Validate only the incoming document. Other documents are retained
                # verbatim during a maintenance-window rebuild of the shared scope.
                heads = await effective_builds(
                    db, document_id=document_id, processing_doc_id=physical.doc_id,
                    source_version_id=doc["current_source_version_id"],
                )
                if len(heads) != 1 or heads[0].build_id != build_id:
                    raise DocumentPublicationError({document_id: "obsolete document build"})
                processing_doc = physical.doc_id
                group = groups.setdefault(physical.vector_space.identity, {
                    "vector": physical.vector_space, "ids": [],
                })
                if group["vector"] != physical.vector_space:
                    raise DocumentPublicationError({
                        document_id: "vector space identity collision",
                    })
                group["ids"].append(stored_object_id)

        affected = await self._affected_kbs(document_id)
        last_error = None
        for retry in range(3):
            prepared = []
            try:
                for group in groups.values():
                    vector, stored_ids = group["vector"], group["ids"]
                    snapshot_key = sha256("\0".join([
                        vector.identity,
                        *sorted(str(item) for item in stored_ids),
                    ]).encode()).hexdigest()
                    group_key = snapshot_key[:24]
                    for kb_id in affected:
                        created = await self.index_versions.create(
                            kb_id=kb_id, vector_space=vector,
                            request_key=self._request_key(
                                document_id,
                                UUID(group_key + "0" * 8),
                                retry,
                            ),
                        )
                        current_id, current_generation, _ = (
                            await self._current_resources(created.scope_id)
                        )
                        current_resources = []
                        if current_id is not None:
                            async with self.factory.begin() as db:
                                current_resources = await repo.resources_for_version(
                                    db, current_id,
                                )
                        retained = [
                            item.stored_object_id for item in current_resources
                            if item.doc_id != processing_doc
                        ]
                        object_ids = tuple(dict.fromkeys([
                            *retained, *stored_ids,
                        ]))
                        await self.index_versions.bind(
                            created.index_version_id, object_ids,
                        )
                        await self.index_versions.validate(created.index_version_id)
                        prepared.append({
                            "kb_id": kb_id,
                            "scope_id": created.scope_id,
                            "target_id": created.index_version_id,
                            "expected_id": current_id,
                            "expected_generation": current_generation,
                        })
                await self._switch_all_atomically(prepared)
                return {
                    item["kb_id"]: item["target_id"] for item in prepared
                }
            except (StaleCurrentVersion, repo.IndexVersionConflict) as exc:
                last_error = exc
                continue
        raise DocumentPublicationError({
            kb: f"atomic publication did not converge: {last_error}"
            for kb in affected
        })

    async def _switch_all_atomically(self, prepared: list[dict]) -> None:
        """Commit every Current Pointer in exactly one PostgreSQL transaction."""
        ordered = sorted(prepared, key=lambda item: str(item["scope_id"]))
        async with self.factory.begin() as db:
            locked = []
            for item in ordered:
                target = await repo.get_version(
                    db, item["target_id"], lock=True,
                )
                if target is None:
                    raise repo.IndexVersionConflict(
                        "prepared IndexVersion disappeared",
                    )
                scope = await repo.get_scope(db, target.scope_id, lock=True)
                current = await repo.lock_current(db, target.scope_id)
                current_id = current.index_version_id if current else None
                current_generation = current.generation if current else None
                if (current_id != item["expected_id"]
                        or current_generation != item["expected_generation"]):
                    raise StaleCurrentVersion(
                        "Current IndexVersion changed before atomic publication",
                    )
                if current is not None and current.index_version_id == target.index_version_id:
                    continue
                if target.state != "ready":
                    raise repo.IndexVersionConflict(
                        "only a prepared Ready version may enter atomic publication",
                    )
                await repo.revalidate_resources(db, target)
                locked.append((current, target, scope))
            for current, target, _ in locked:
                await repo.move_states_and_pointer(
                    db, current=current, target=target,
                )
