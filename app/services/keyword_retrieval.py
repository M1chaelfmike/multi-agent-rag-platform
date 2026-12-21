"""BM25 over the current KB's ready ChunkBuilds with PostgreSQL lexical data."""
from sqlalchemy import bindparam, text

from app.services.p5_vector_search import load_chunk_texts

_BM25 = """
    WITH q AS (
        SELECT DISTINCT term FROM unnest(cdp_lexemes(:query)) AS term
        ORDER BY term LIMIT 128
    ), corpus AS NOT MATERIALIZED (
        SELECT chunk_id,terms,cardinality(terms) AS length
        FROM chunk_keyword_data WHERE chunk_build_id IN :builds
    ), dimensions AS (
        SELECT count(*) AS count, avg(length) AS avg_length FROM corpus
    ), frequencies AS (
        SELECT chunk_id, length, term, count(*) AS tf
        FROM corpus CROSS JOIN LATERAL unnest(terms) AS term
        WHERE terms && ARRAY(SELECT term FROM q) AND term IN (SELECT term FROM q)
        GROUP BY chunk_id, length, term
    ), term_df AS (
        SELECT term, count(*) AS df FROM frequencies GROUP BY term
    ), ranked AS (
        SELECT f.chunk_id, sum(
            ln(1.0 + (d.count - t.df + 0.5) / (t.df + 0.5)) *
            (f.tf * 2.2) / (f.tf + 1.2 * (0.25 + 0.75 * f.length / nullif(d.avg_length,0)))
        ) AS bm25
        FROM frequencies f JOIN term_df t USING(term) CROSS JOIN dimensions d
        GROUP BY f.chunk_id
        ORDER BY bm25 DESC, f.chunk_id LIMIT :top_k
    )
    SELECT c.id,c.chunk_build_id,c.chunk_index,c.content_sha256,ranked.bm25
    FROM ranked JOIN document_chunks c ON c.id=ranked.chunk_id
    ORDER BY ranked.bm25 DESC,c.id
"""


async def keyword_search(db, kb_id, scope, query: str, top_k: int) -> list[dict]:
    indexes = scope["indexes"]
    if not indexes:
        return []
    scopes = {row["chunk_build_id"]: row["index_id"] for row in indexes}
    async with db.engine.connect() as conn:
        ready = (await conn.execute(text("SELECT to_regclass('public.chunk_keyword_data') IS NOT NULL"))).scalar_one()
        if not ready:
            raise ValueError("KEYWORD_MIGRATION_REQUIRED")
        await conn.execute(text("SET LOCAL jit = off"))
        rows = (await conn.execute(text(_BM25).bindparams(bindparam("builds", expanding=True)),
                                   {"query": query, "builds": list(scopes), "top_k": top_k})).mappings().all()
    hits = [{"chunk_id": str(row["id"]), "index_id": str(scopes[row["chunk_build_id"]]),
             "chunk_index": row["chunk_index"], "content_sha256": row["content_sha256"],
             "vector_id": None, "score": float(row["bm25"])} for row in rows]
    matches = await load_chunk_texts(db, kb_id, hits, indexes=indexes)
    for match in matches:
        match["keyword_rank"] = match["rank"]
        match["keyword_score"] = match.pop("score")
        match.pop("vector_id")
    return matches


def reciprocal_rank_fusion(dense: list[dict], keyword: list[dict], k: int, limit: int = 50) -> list[dict]:
    by_id = {match["chunk_id"]: dict(match) for match in dense}
    for match in keyword:
        entry = by_id.setdefault(match["chunk_id"], dict(match))
        entry["keyword_rank"], entry["keyword_score"] = match["keyword_rank"], match["keyword_score"]
    for row in by_id.values():
        row["fusion_score"] = sum(1 / (k + row[key]) for key in ("vector_rank", "keyword_rank") if row.get(key))
    ranked = sorted(by_id.values(), key=lambda row: (-row["fusion_score"], row["chunk_id"]))[:limit]
    for rank, row in enumerate(ranked, 1):
        row["fusion_rank"] = rank
    return ranked
