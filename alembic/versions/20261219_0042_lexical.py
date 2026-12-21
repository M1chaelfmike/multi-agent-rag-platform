"""Immutable per-build retrieval projections, published independently of Dense writes."""
from alembic import op

revision = "20261219_0042"
down_revision = "20261218_0041"
branch_labels = depends_on = None


def upgrade():
    ddl = """
CREATE TABLE v5_lexical_projections (
 projection_id uuid PRIMARY KEY,
 doc_id uuid NOT NULL, build_id uuid NOT NULL,
 analyzer text NOT NULL CHECK(analyzer<>''),
 projection text NOT NULL CHECK(projection<>''),
 digest bytea NOT NULL CHECK(octet_length(digest)=32),
 chunk_count bigint NOT NULL CHECK(chunk_count>0),
 published boolean NOT NULL DEFAULT false,
 created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
 FOREIGN KEY(doc_id,build_id) REFERENCES v5_chunk_builds(doc_id,build_id) ON DELETE CASCADE,
 UNIQUE(build_id,analyzer,projection),
 UNIQUE(projection_id,build_id)
);
CREATE TABLE v5_lexical_terms (
 projection_id uuid NOT NULL, build_id uuid NOT NULL, seq bigint NOT NULL,
 input_sha bytea NOT NULL CHECK(octet_length(input_sha)=32),
 body_sha bytea NOT NULL CHECK(octet_length(body_sha)=32),
 terms text[] NOT NULL CHECK(array_position(terms,NULL) IS NULL),
 length integer GENERATED ALWAYS AS (cardinality(terms)) STORED,
 PRIMARY KEY(projection_id,seq),
 FOREIGN KEY(projection_id,build_id) REFERENCES v5_lexical_projections(projection_id,build_id) ON DELETE CASCADE,
 FOREIGN KEY(build_id,seq) REFERENCES v5_chunks(build_id,seq) ON DELETE CASCADE
);
CREATE INDEX ix_v5_lexical_build ON v5_lexical_terms(build_id,seq);
CREATE INDEX ix_v5_lexical_gin ON v5_lexical_terms USING gin(terms);
GRANT SELECT ON v5_lexical_projections,v5_lexical_terms TO cdp_v5_app;
GRANT SELECT,INSERT ON v5_lexical_projections,v5_lexical_terms TO cdp_v5_worker;
GRANT UPDATE(published) ON v5_lexical_projections TO cdp_v5_worker;
GRANT EXECUTE ON FUNCTION public.cdp_lexemes(text) TO cdp_v5_worker;
"""
    for statement in ddl.split(";"):
        if statement.strip():
            op.execute(statement.strip())


def downgrade():
    raise RuntimeError("Retain lexical history. Unpublish with the worker or restore a verified backup.")
