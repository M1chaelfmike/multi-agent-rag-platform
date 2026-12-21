"""Phase 3 upload-only document foundation.

Document business rows are intentionally not migrated from the retired document
design. The NOT NULL columns have no defaults, so migration refuses non-empty
legacy document tables instead of inventing a classification.
"""
from alembic import op


revision = "20261216_0034"
down_revision = "20261215_0033"
branch_labels = None
depends_on = None

DDL = (
    "ALTER TABLE v5_documents ADD COLUMN confidential boolean NOT NULL",
    """ALTER TABLE v5_document_source_versions
       ADD COLUMN target_stage text NOT NULL,
       ADD CONSTRAINT v5_document_source_target_stage_check CHECK(
         target_stage IN ('UPLOAD','MARKDOWN','CHUNK','EMBEDDING','MILVUS','PUBLISHED')
       )""",
    "GRANT UPDATE(confidential) ON v5_documents TO cdp_v5_app",
)


def upgrade():
    for statement in DDL:
        op.execute(statement)


def downgrade():
    raise RuntimeError("Phase 3 upload foundation is forward-only")
