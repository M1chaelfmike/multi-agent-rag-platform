"""Knowledge-base presentation attributes, timestamps and filter support."""
from alembic import op

revision = "20261215_0027"
down_revision = "20261215_0026"
branch_labels = None
depends_on = None


DDL = (
    "ALTER TABLE v5_knowledge_bases ADD COLUMN name text NOT NULL DEFAULT ''",
    "UPDATE v5_knowledge_bases SET name=slug WHERE btrim(name)=''",
    "ALTER TABLE v5_knowledge_bases ADD COLUMN description text",
    "ALTER TABLE v5_knowledge_bases ADD COLUMN visibility text NOT NULL DEFAULT 'private'",
    "ALTER TABLE v5_knowledge_bases ADD COLUMN confidential boolean NOT NULL DEFAULT true",
    "ALTER TABLE v5_knowledge_bases ADD COLUMN created_at timestamptz NOT NULL DEFAULT clock_timestamp()",
    "ALTER TABLE v5_knowledge_bases ADD COLUMN updated_at timestamptz NOT NULL DEFAULT clock_timestamp()",
    """ALTER TABLE v5_knowledge_bases ADD CONSTRAINT ck_v5_knowledge_bases_name
       CHECK (name='' OR char_length(btrim(name)) BETWEEN 1 AND 255)""",
    """ALTER TABLE v5_knowledge_bases ADD CONSTRAINT ck_v5_knowledge_bases_description
       CHECK (description IS NULL OR char_length(description)<=5000)""",
    """ALTER TABLE v5_knowledge_bases ADD CONSTRAINT ck_v5_knowledge_bases_visibility
       CHECK (visibility IN ('private','public'))""",
    """ALTER TABLE v5_knowledge_bases ADD CONSTRAINT ck_v5_knowledge_bases_created_at
       CHECK (isfinite(created_at))""",
    """ALTER TABLE v5_knowledge_bases ADD CONSTRAINT ck_v5_knowledge_bases_updated_at
       CHECK (isfinite(updated_at))""",
    "GRANT SELECT,INSERT,UPDATE (name,description,visibility,confidential,updated_at) "
    "ON v5_knowledge_bases TO cdp_v5_app",
)


def upgrade():
    for statement in DDL:
        op.execute(statement)


def downgrade():
    op.execute(
        "REVOKE UPDATE (name,description,visibility,confidential,updated_at) "
        "ON v5_knowledge_bases FROM cdp_v5_app"
    )
    for column in ("updated_at", "created_at", "confidential", "visibility", "description", "name"):
        op.execute(f"ALTER TABLE v5_knowledge_bases DROP COLUMN {column}")
