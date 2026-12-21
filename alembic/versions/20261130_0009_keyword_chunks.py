"""Keep a PostgreSQL lexical projection separate from Milvus Dense collections."""
from alembic import op

revision = "20261130_0009"
down_revision = "20261130_0008"
branch_labels = None
depends_on = None


def upgrade():
    op.execute(r"""
        CREATE FUNCTION cdp_lexemes(content text) RETURNS text[]
        LANGUAGE sql IMMUTABLE STRICT PARALLEL SAFE AS $$
            WITH spans AS (
                SELECT words[1] AS term, position
                FROM regexp_matches(lower(normalize(content, NFKC) COLLATE "C"),
                    '[一-鿿]+|[a-z0-9]+(?:[.-][a-z0-9]+)*', 'g')
                    WITH ORDINALITY AS s(words, position)
            ), pieces AS (
                SELECT term, position, 0 AS part FROM spans WHERE term !~ '[一-鿿]' OR length(term)=1
                UNION ALL
                SELECT substr(term, part, 2), position, part
                FROM spans CROSS JOIN LATERAL generate_series(1,length(term)-1) AS part
                WHERE term ~ '[一-鿿]'
            )
            SELECT coalesce(array_agg(term ORDER BY position,part), ARRAY[]::text[]) FROM pieces
        $$
    """)
    op.execute("""
        CREATE TABLE chunk_keyword_data (
            chunk_id uuid PRIMARY KEY REFERENCES document_chunks(id) ON DELETE CASCADE,
            chunk_build_id uuid NOT NULL REFERENCES chunk_builds(id) ON DELETE CASCADE,
            terms text[] NOT NULL
        )
    """)
    op.create_index("ix_chunk_keyword_build", "chunk_keyword_data", ["chunk_build_id"])
    op.execute("""
        CREATE FUNCTION cdp_update_chunk_keywords() RETURNS trigger LANGUAGE plpgsql AS $$
        BEGIN
            INSERT INTO chunk_keyword_data(chunk_id,chunk_build_id,terms)
            VALUES (NEW.id,NEW.chunk_build_id,cdp_lexemes(NEW.chunk_text))
            ON CONFLICT (chunk_id) DO UPDATE
                SET chunk_build_id=EXCLUDED.chunk_build_id,terms=EXCLUDED.terms;
            RETURN NEW;
        END
        $$
    """)
    op.execute("""
        CREATE TRIGGER trg_chunk_keywords AFTER INSERT OR UPDATE OF chunk_text,chunk_build_id
            ON document_chunks FOR EACH ROW EXECUTE FUNCTION cdp_update_chunk_keywords()
    """)
    op.execute("""
        INSERT INTO chunk_keyword_data(chunk_id,chunk_build_id,terms)
        SELECT id,chunk_build_id,cdp_lexemes(chunk_text) FROM document_chunks
        ON CONFLICT (chunk_id) DO NOTHING
    """)
    op.create_index("ix_chunk_keyword_terms", "chunk_keyword_data", ["terms"], postgresql_using="gin")


def downgrade():
    raise RuntimeError("Derived keyword data should be kept for rollback compatibility")
