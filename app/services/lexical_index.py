"""Versioned BM25 data. The caller supplies verified, ACL-scoped builds only."""
from hashlib import sha256
from uuid import uuid4

from sqlalchemy import text

from app.services import retrieval_text
from app.services.chunking.contracts import QUALITY_STRATEGY_REV, SECTION_STRATEGY_REV, TABLE_STRATEGY_REV, FIGURE_STRATEGY_REV, BUDGET_STRATEGY_REV, REPAIR_STRATEGY_REV, COMPACT_STRATEGY_REV

ANALYZER = "cdp_lexemes/1"
PROJECTION = retrieval_text.VERSION


class LexicalUnavailable(RuntimeError):
    pass


async def publish(db, doc_id, build_id, *, enabled=True, projection=PROJECTION):
    """Worker transaction. Serialize writers per build, readers see the last commit."""
    if not db.in_transaction():
        raise RuntimeError("lexical publication requires a transaction")
    keys = dict(doc=doc_id, build=build_id, analyzer=ANALYZER, projection=projection)
    await db.execute(text("SELECT pg_advisory_xact_lock(hashtextextended(:key,42))"),
                     dict(key=str(build_id)))
    existing = (await db.execute(text("""
        SELECT projection_id, digest, chunk_count FROM v5_lexical_projections
        WHERE doc_id=:doc AND build_id=:build AND analyzer=:analyzer AND projection=:projection
    """), keys)).one_or_none()
    if not enabled:
        if not existing:
            raise LexicalUnavailable("LEXICAL_NOT_FOUND")
        await db.execute(text("UPDATE v5_lexical_projections SET published=false WHERE projection_id=:id"),
                         dict(id=existing.projection_id))
        return existing.projection_id
    count = await db.scalar(text("""
        SELECT b.count FROM v5_chunk_builds b
        JOIN v5_artifacts a ON a.artifact_id=b.build_id AND a.doc_id=b.doc_id
        JOIN stored_objects o ON (o.object_id,o.generation)=(a.object_id,a.generation)
        WHERE b.doc_id=:doc AND b.build_id=:build AND a.state='verified' AND o.state='live'
    """), keys)
    if not count:
        raise LexicalUnavailable("LEXICAL_SOURCE_UNAVAILABLE")
    pid = existing.projection_id if existing else uuid4()
    digest = sha256()
    # Include the explicit ordered identity. No embedding model or raw query is stored.
    pages = []
    for start in range(0, count, 256):
        rows = (await db.execute(text("""
            SELECT chunk_id,seq,text,sha,metadata FROM v5_chunks
            WHERE build_id=:build AND seq>=:start ORDER BY seq LIMIT 256
        """), dict(build=build_id, start=start))).mappings().all()
        if len(rows) != min(256, count-start):
            raise LexicalUnavailable("LEXICAL_INCOMPLETE")
        page = []
        for offset, row in enumerate(rows, start):
            if row["seq"] != offset:
                raise LexicalUnavailable("LEXICAL_SEQUENCE_MISMATCH")
            value, version, _ = retrieval_text.resolve(row, None)
            if version != projection:
                raise LexicalUnavailable("LEXICAL_IDENTITY_MISMATCH")
            fingerprint = sha256(value.encode()).digest()
            digest.update(row["chunk_id"].bytes + bytes(row["sha"]) + fingerprint)
            page.append(dict(id=pid, build=build_id, seq=offset, sha=row["sha"],
                             fingerprint=fingerprint, value=value))
        pages.append(page)
    if existing:
        if existing.digest != digest.digest() or existing.chunk_count != count:
            raise LexicalUnavailable("LEXICAL_IDENTITY_MISMATCH")
    else:
        await db.execute(text("""
            INSERT INTO v5_lexical_projections
            (projection_id, doc_id, build_id, analyzer, projection, digest, chunk_count)
            VALUES (:id,:doc,:build,:analyzer,:projection,:digest,:count)
        """), dict(**keys, id=pid, digest=digest.digest(), count=count))
    for page in pages:
        if not existing:
            await db.execute(text("""
                INSERT INTO v5_lexical_terms(projection_id,build_id,seq,input_sha,body_sha,terms)
                VALUES (:id,:build,:seq,:fingerprint,:sha,public.cdp_lexemes(:value))
            """), page)
        else:
            matched = await db.scalar(text("""
                SELECT count(*) FROM v5_lexical_terms t JOIN
                  unnest(CAST(:inputs AS text[]), CAST(:hashes AS bytea[])) WITH ORDINALITY AS i(value,h,n)
                  ON t.seq=i.n-1+:start
                JOIN v5_chunks c ON (c.build_id,c.seq)=(t.build_id,t.seq)
                WHERE t.projection_id=:id AND t.input_sha=i.h AND t.body_sha=c.sha
                  AND t.terms=public.cdp_lexemes(i.value)
            """), dict(id=pid, start=page[0]["seq"], inputs=[r["value"] for r in page],
                       hashes=[r["fingerprint"] for r in page]))
            if matched != len(page):
                raise LexicalUnavailable("LEXICAL_ROW_MISMATCH")
    ready = await db.scalar(text("""
        UPDATE v5_lexical_projections p SET published=true
        WHERE p.projection_id=:id AND p.chunk_count=(
            SELECT count(*) FROM v5_lexical_terms WHERE projection_id=p.projection_id)
        RETURNING projection_id
    """), dict(id=pid))
    if ready != pid:
        raise LexicalUnavailable("LEXICAL_INCOMPLETE")
    return pid


BM25 = """
WITH q AS (
    SELECT DISTINCT term FROM unnest(public.cdp_lexemes(:query)) term ORDER BY term LIMIT 128
), corpus AS NOT MATERIALIZED (
    SELECT t.* FROM v5_lexical_terms t
    JOIN v5_lexical_projections p USING (projection_id,build_id)
    WHERE p.published AND p.projection_id=ANY(CAST(:ids AS uuid[]))
      AND (p.projection NOT IN (:section, :tables, :figures, :budget) OR NOT EXISTS (
          SELECT 1 FROM v5_chunks nav
          WHERE (nav.build_id,nav.seq)=(t.build_id,t.seq)
            AND nav.metadata->>'retrieval_purpose'='navigation'
      ))
), dimensions AS (
    SELECT count(*) AS n, avg(length) AS avg_length FROM corpus
), frequencies AS (
    SELECT projection_id, build_id, seq, length, term, count(*) AS tf
    FROM corpus CROSS JOIN LATERAL unnest(terms) term
    WHERE terms && ARRAY(SELECT term FROM q) AND term IN (SELECT term FROM q)
    GROUP BY projection_id, build_id, seq, length, term
), scores AS (
    SELECT *, count(*) OVER (PARTITION BY term) AS df FROM frequencies
), scored AS (
    SELECT projection_id,build_id,seq,sum(
        ln(1+(n-df+0.5)/(df+0.5))*tf*2.2 /
        (tf+1.2*(0.25+0.75*length/nullif(avg_length,0)))) AS bm25
    FROM scores CROSS JOIN dimensions
    GROUP BY projection_id,build_id,seq
), ranked AS (
    {ranking}
)
SELECT c.chunk_id,c.build_id,c.seq,c.sha,c.text,c.metadata,t.input_sha,r.bm25,r.projection_id,r.original_rank
FROM ranked r JOIN v5_lexical_terms t USING (projection_id,build_id,seq)
JOIN v5_chunks c USING (build_id,seq) WHERE t.body_sha=c.sha
ORDER BY r.bm25 DESC,c.build_id,c.seq
"""


async def published_projections(db, scope, *, require_content=False):
    """Check the existing publication contract without executing a text search."""
    if not scope:
        return []
    return (await db.execute(text("""
        SELECT p.projection_id,p.build_id,p.doc_id FROM v5_lexical_projections p
        JOIN v5_chunk_builds b USING (doc_id,build_id)
        WHERE p.build_id=ANY(CAST(:builds AS uuid[])) AND p.analyzer=:analyzer
          AND p.projection=CASE WHEN b.strategy_rev=:quality_rev THEN :quality
                                WHEN b.strategy_rev=:section_rev THEN :section
                                WHEN b.strategy_rev=:table_rev THEN :tables
                                WHEN b.strategy_rev=:figure_rev THEN :figures
                                WHEN b.strategy_rev IN (:budget_rev,:repair_rev,:compact_rev) THEN :budget ELSE :projection END
          AND p.published AND p.chunk_count=b.count
          AND (NOT :require_content OR EXISTS (
            SELECT FROM v5_chunks c WHERE c.build_id=p.build_id
              AND c.metadata->>'retrieval_purpose' IS DISTINCT FROM 'navigation'
          ))
          AND b.count=(SELECT count(*) FROM v5_lexical_terms WHERE projection_id=p.projection_id)
    """), dict(builds=list(scope), require_content=require_content, analyzer=ANALYZER, projection=PROJECTION,
             budget_rev=BUDGET_STRATEGY_REV, repair_rev=REPAIR_STRATEGY_REV,
             compact_rev=COMPACT_STRATEGY_REV, budget=retrieval_text.BUDGET,
             figure_rev=FIGURE_STRATEGY_REV, figures=retrieval_text.FIGURE,
             table_rev=TABLE_STRATEGY_REV, tables=retrieval_text.TABLE,
             section_rev=SECTION_STRATEGY_REV, section=retrieval_text.SECTION,
             quality_rev=QUALITY_STRATEGY_REV, quality=retrieval_text.QUALITY))).all()


async def search(db, scope, query, limit, *, comparison=False):
    """scope maps distinct authorized build IDs to processing document IDs."""
    if not scope:
        return []
    rows = await published_projections(db, scope)
    if {r.build_id: r.doc_id for r in rows} != scope:
        raise LexicalUnavailable("LEXICAL_NOT_PUBLISHED")
    ids = [r.projection_id for r in rows]
    # Preserve corpus-wide BM25 statistics and global ranks for comparisons.
    ranking = """SELECT *, row_number() OVER (ORDER BY bm25 DESC, build_id, seq) AS original_rank
        FROM scored ORDER BY (row_number() OVER (PARTITION BY build_id ORDER BY bm25 DESC, seq) = 1) DESC,
        bm25 DESC, build_id, seq LIMIT :limit""" if comparison else """
        SELECT *, NULL::bigint AS original_rank FROM scored ORDER BY bm25 DESC,build_id,seq LIMIT :limit"""
    result = (await db.execute(text(BM25.format(ranking=ranking)), dict(ids=ids, query=query, limit=limit,
                                                section=retrieval_text.SECTION, tables=retrieval_text.TABLE,
                                                figures=retrieval_text.FIGURE, budget=retrieval_text.BUDGET))).mappings().all()
    for row in result:
        value, _, _ = retrieval_text.resolve(row, None)
        if sha256(value.encode()).digest() != row["input_sha"]:
            raise LexicalUnavailable("LEXICAL_IDENTITY_MISMATCH")
    return result
