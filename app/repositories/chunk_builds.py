"""Document-scoped persistence for the 0024 Build and Chunk tables."""

from dataclasses import dataclass
from uuid import UUID, uuid4

from sqlalchemy import func, insert, select, text

from app.models.versions import Chunk, ChunkBuild
from app.services.processing import row, write


MAX_PAGE_SIZE = 100
WRITE_BATCH_SIZE = 256

_VISIBLE = """v.doc_id=:doc AND v.markdown_id IS NOT NULL AND sr.run_state='succeeded'
    AND ((v.state='published' AND v.version_id=CAST(:display AS uuid))
         OR (v.state='history' AND :history) OR (v.state='candidate' AND :preview))"""

_BUILD_SELECT = """SELECT b.*, a.snapshot, a.state AS artifact_state, a.sha AS artifact_sha,
    a.input_fp, a.config_fp, a.model_fp, a.implementation_rev, a.schema_rev,
    s.state AS stage_state, s.step, r.run_state, r.actor_id, r.created_at
    FROM v5_chunk_builds b JOIN v5_artifacts a ON (a.doc_id,a.artifact_id)=(b.doc_id,b.build_id)
    JOIN v5_stages s ON s.stage_id=a.producer_id JOIN v5_runs r ON r.run_id=s.run_id
    WHERE b.doc_id=:doc AND a.kind='build' AND EXISTS (
        SELECT FROM v5_versions v JOIN v5_runs sr USING(run_id)
        WHERE v.markdown_id=b.markdown_id AND """ + _VISIBLE + ")"


@dataclass(frozen=True)
class SourceScope:
    doc: UUID
    display: UUID | None
    history: bool
    preview: bool

    def parameters(self):
        return dict(doc=self.doc, display=self.display, history=self.history, preview=self.preview)


class ChunkBuildRepository:
    def __init__(self, db):
        self.db = db

    async def version_for_markdown(self, scope, markdown_id):
        return await row(self.db, """SELECT v.version_id FROM v5_versions v
            JOIN v5_runs sr USING(run_id) JOIN v5_markdown_versions m
                ON (m.doc_id,m.artifact_id)=(v.doc_id,v.markdown_id)
            WHERE v.markdown_id=:markdown AND """ + _VISIBLE + """
            ORDER BY CASE v.state WHEN 'published' THEN 0 WHEN 'history' THEN 1 ELSE 2 END,
                v.publish_generation DESC, v.version_id LIMIT 1""",
            markdown=markdown_id, **scope.parameters())

    async def list(self, scope, *, limit=100, offset=0):
        return (await self.db.execute(text(_BUILD_SELECT + """
            ORDER BY r.created_at DESC,b.build_id DESC LIMIT :limit OFFSET :offset"""),
            dict(**scope.parameters(), limit=limit, offset=offset))).all()

    async def get(self, scope, build_id):
        return await row(self.db, _BUILD_SELECT + " AND b.build_id=:build",
                         build=build_id, **scope.parameters())

    async def candidates(self, scope, markdown_id, strategy_rev, params_hash):
        statement = text(_BUILD_SELECT + """
            AND b.markdown_id=:markdown AND b.strategy_rev=:rev AND b.params_hash=:params
            AND a.state='verified' AND s.state='succeeded' AND r.run_state='succeeded'
            ORDER BY r.created_at DESC,b.build_id DESC""")
        # Each candidate is validated using separate statements on the same transaction.
        result = await self.db.stream(statement, dict(**scope.parameters(), markdown=markdown_id,
                                                     rev=strategy_rev, params=params_hash))
        try:
            async for candidate in result.yield_per(MAX_PAGE_SIZE):
                yield candidate
        finally:
            await result.close()

    async def count(self, doc_id, build_id):
        return await self.db.scalar(select(func.count()).select_from(Chunk).join(
            ChunkBuild, ChunkBuild.build_id == Chunk.build_id
        ).where(ChunkBuild.doc_id == doc_id, ChunkBuild.build_id == build_id))

    async def page(self, doc_id, build_id, *, after=-1, page_size=MAX_PAGE_SIZE):
        if not 1 <= page_size <= MAX_PAGE_SIZE or not -1 <= after <= 2**63 - 1:
            raise ValueError("Invalid chunk pagination")
        statement = select(Chunk).join(ChunkBuild, ChunkBuild.build_id == Chunk.build_id).where(
            ChunkBuild.doc_id == doc_id, ChunkBuild.build_id == build_id, Chunk.seq > after
        ).order_by(Chunk.seq).limit(page_size + 1)
        rows = (await self.db.scalars(statement.execution_options(populate_existing=True))).all()
        return rows[:page_size], len(rows) > page_size

    async def persist(self, build_id, source, strategy_rev, params_hash, chunks, metadata_rev):
        await self.db.execute(insert(ChunkBuild).values(
            build_id=build_id, doc_id=source.doc_id, markdown_id=source.markdown_id,
            strategy_rev=strategy_rev, params_hash=params_hash, count=len(chunks)))
        for start in range(0, len(chunks), WRITE_BATCH_SIZE):
            await self.db.execute(insert(Chunk), [dict(
                chunk_id=uuid4(), build_id=build_id, seq=chunk.seq, sha=chunk.sha, text=chunk.text,
                span=chunk.span, metadata_rev=metadata_rev, metadata_json=chunk.metadata,
            ) for chunk in chunks[start:start + WRITE_BATCH_SIZE]])

    async def receipt(self, doc_id, actor, key):
        return await row(self.db, """SELECT r.request_digest, r.run_state, r.target, e.artifact_id
            FROM v5_runs r LEFT JOIN v5_stages s ON s.run_id=r.run_id AND s.step='chunk'
            LEFT JOIN v5_stage_artifacts e ON e.stage_id=s.stage_id AND e.slot='build/root'
                AND e.direction IN ('output','reuse') AND s.state='succeeded'
            WHERE r.doc_id=:doc AND r.actor_id=:actor AND r.request_key=:key""",
            doc=doc_id, actor=actor, key=key)

    async def link(self, doc, stage, direction, slot, artifact):
        await write(self.db, """INSERT INTO v5_stage_artifacts(doc_id,stage_id,direction,slot,artifact_id)
            VALUES(:doc,:stage,:direction,:slot,:artifact)""",
            doc=doc, stage=stage, direction=direction, slot=slot, artifact=artifact)
