"""Add global system default model bindings and append-only audit events."""
from alembic import op

revision = "20261210_0015"
down_revision = "20261210_0014"
branch_labels = None
depends_on = None


def upgrade():
    op.execute("""
        ALTER TABLE model_registry
        ADD CONSTRAINT uq_model_registry_typed_ref UNIQUE (id, provider_id, capability)
    """)
    op.execute("""
        CREATE TABLE system_default_models (
            singleton boolean PRIMARY KEY DEFAULT true CHECK (singleton),
            chat_model_id uuid,
            chat_provider_id varchar(64),
            chat_capability varchar(20) NOT NULL DEFAULT 'chat' CHECK (chat_capability = 'chat'),
            chat_explicit boolean NOT NULL DEFAULT false,
            vlm_caption_model_id uuid,
            vlm_caption_provider_id varchar(64),
            vlm_caption_capability varchar(20) NOT NULL DEFAULT 'vlm_caption' CHECK (vlm_caption_capability = 'vlm_caption'),
            vlm_caption_explicit boolean NOT NULL DEFAULT false,
            kb_provider_id varchar(64) CHECK (kb_provider_id IS NULL OR kb_provider_id IN ('local', 'cloud')),
            kb_embedding_model_id uuid,
            kb_embedding_capability varchar(20) NOT NULL DEFAULT 'embedding' CHECK (kb_embedding_capability = 'embedding'),
            kb_reranker_model_id uuid,
            kb_reranker_capability varchar(20) NOT NULL DEFAULT 'reranker' CHECK (kb_reranker_capability = 'reranker'),
            kb_explicit boolean NOT NULL DEFAULT false,
            row_version integer NOT NULL DEFAULT 1 CHECK (row_version > 0),
            updated_by varchar(100),
            updated_at timestamptz NOT NULL DEFAULT now(),
            CHECK ((chat_model_id IS NULL) = (chat_provider_id IS NULL)),
            CHECK ((vlm_caption_model_id IS NULL) = (vlm_caption_provider_id IS NULL)),
            CHECK ((kb_provider_id IS NULL) = (kb_embedding_model_id IS NULL)),
            CHECK ((kb_embedding_model_id IS NULL) = (kb_reranker_model_id IS NULL)),
            FOREIGN KEY (chat_model_id, chat_provider_id, chat_capability)
                REFERENCES model_registry (id, provider_id, capability) ON DELETE RESTRICT,
            FOREIGN KEY (vlm_caption_model_id, vlm_caption_provider_id, vlm_caption_capability)
                REFERENCES model_registry (id, provider_id, capability) ON DELETE RESTRICT,
            FOREIGN KEY (kb_embedding_model_id, kb_provider_id, kb_embedding_capability)
                REFERENCES model_registry (id, provider_id, capability) ON DELETE RESTRICT,
            FOREIGN KEY (kb_reranker_model_id, kb_provider_id, kb_reranker_capability)
                REFERENCES model_registry (id, provider_id, capability) ON DELETE RESTRICT
        )
    """)
    op.execute("""
        CREATE TABLE system_default_model_events (
            id uuid PRIMARY KEY,
            slot varchar(32) NOT NULL CHECK (slot IN ('chat', 'vlm_caption', 'knowledge_base', 'migration')),
            actor varchar(100) NOT NULL,
            row_version integer NOT NULL CHECK (row_version > 0),
            previous_binding jsonb NOT NULL DEFAULT '{}'::jsonb,
            next_binding jsonb NOT NULL DEFAULT '{}'::jsonb,
            created_at timestamptz NOT NULL DEFAULT now()
        )
    """)
    op.execute("""
        CREATE INDEX ix_system_default_model_events_history
        ON system_default_model_events (created_at DESC, id)
    """)
    # Safe, non-ambiguous inheritance only:
    # - Inherit a slot ONLY when there is a single unambiguous enabled+visible default across all providers.
    # - If 0 or >= 2 providers define defaults, leave NULL so an administrator explicitly selects the global default.
    op.execute("""
        WITH chat_candidates AS (
            SELECT id, provider_id FROM model_registry
            WHERE capability = 'chat' AND is_default AND enabled AND visible
        ),
        chat_pick AS (
            SELECT id, provider_id FROM chat_candidates
            WHERE (SELECT count(*) FROM chat_candidates) = 1
        ),
        vlm_candidates AS (
            SELECT id, provider_id FROM model_registry
            WHERE capability = 'vlm_caption' AND is_default AND enabled AND visible
        ),
        vlm_pick AS (
            SELECT id, provider_id FROM vlm_candidates
            WHERE (SELECT count(*) FROM vlm_candidates) = 1
        ),
        kb_candidates AS (
            SELECT e.provider_id, e.id AS embedding_id, r.id AS reranker_id
            FROM model_registry e
            JOIN model_registry r
              ON r.provider_id = e.provider_id
             AND r.capability = 'reranker'
             AND r.is_default AND r.enabled AND r.visible
            WHERE e.capability = 'embedding'
              AND e.provider_id IN ('local', 'cloud')
              AND e.is_default AND e.enabled AND e.visible
        ),
        kb_pick AS (
            SELECT provider_id, embedding_id, reranker_id FROM kb_candidates
            WHERE (SELECT count(*) FROM kb_candidates) = 1
        ),
        inserted AS (
            INSERT INTO system_default_models (
                singleton,
                chat_model_id, chat_provider_id, chat_explicit,
                vlm_caption_model_id, vlm_caption_provider_id, vlm_caption_explicit,
                kb_provider_id, kb_embedding_model_id, kb_reranker_model_id, kb_explicit,
                updated_by
            )
            SELECT
                true,
                (SELECT id FROM chat_pick),
                (SELECT provider_id FROM chat_pick),
                false,
                (SELECT id FROM vlm_pick),
                (SELECT provider_id FROM vlm_pick),
                false,
                (SELECT provider_id FROM kb_pick),
                (SELECT embedding_id FROM kb_pick),
                (SELECT reranker_id FROM kb_pick),
                false,
                'migration:20261210_0015'
            RETURNING
                row_version,
                chat_model_id, chat_provider_id,
                vlm_caption_model_id, vlm_caption_provider_id,
                kb_provider_id, kb_embedding_model_id, kb_reranker_model_id
        )
        INSERT INTO system_default_model_events (id, slot, actor, row_version, previous_binding, next_binding)
        SELECT
            md5('cdp:20261210_0015:system_default_models:init')::uuid,
            'migration',
            'migration:20261210_0015',
            row_version,
            '{}'::jsonb,
            jsonb_build_object(
                'chat_model_id', chat_model_id,
                'chat_provider_id', chat_provider_id,
                'vlm_caption_model_id', vlm_caption_model_id,
                'vlm_caption_provider_id', vlm_caption_provider_id,
                'kb_provider_id', kb_provider_id,
                'kb_embedding_model_id', kb_embedding_model_id,
                'kb_reranker_model_id', kb_reranker_model_id
            )
        FROM inserted
    """)


def downgrade():
    raise RuntimeError("Global default model bindings and audit history must be preserved; restore a verified 0014 backup.")
