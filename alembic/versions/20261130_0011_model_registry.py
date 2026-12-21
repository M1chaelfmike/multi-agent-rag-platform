"""Add the dynamic model directory and import identities without rewriting history."""
from alembic import op


revision = "20261130_0011"
down_revision = "20261130_0010"
branch_labels = None
depends_on = None


def upgrade():
    op.execute("""
        CREATE TABLE model_registry (
            id uuid PRIMARY KEY,
            provider_id varchar(64) NOT NULL,
            api_model_name varchar(200) NOT NULL CHECK (api_model_name = btrim(api_model_name) AND api_model_name <> ''),
            display_name varchar(200) NOT NULL CHECK (btrim(display_name) <> ''),
            capability varchar(20) NOT NULL CHECK (capability IN ('vlm_caption','embedding','reranker')),
            origin varchar(12) NOT NULL CHECK (origin IN ('seed','historical','user')),
            enabled boolean NOT NULL DEFAULT false,
            visible boolean NOT NULL DEFAULT true,
            is_default boolean NOT NULL DEFAULT false,
            verification_status varchar(16) NOT NULL DEFAULT 'pending',
            verified_at timestamptz,
            verified_policy char(64),
            verification_error varchar(100),
            semantic_conflict boolean NOT NULL DEFAULT false,
            attempt_id uuid,
            attempt_deadline timestamptz,
            model_metadata jsonb NOT NULL DEFAULT '{}'::jsonb CHECK (jsonb_typeof(model_metadata) = 'object'),
            legacy_dimensions integer[] NOT NULL DEFAULT '{}',
            row_version integer NOT NULL DEFAULT 1 CHECK (row_version > 0),
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now(),
            CONSTRAINT uq_model_registry_identity UNIQUE (provider_id, api_model_name, capability),
            CONSTRAINT ck_model_registry_state CHECK (
                verification_status IN ('pending','verifying','verified','failed','legacy','uncertain','unavailable')
                AND ((verification_status = 'verifying') = (attempt_id IS NOT NULL))
                AND ((attempt_id IS NULL) = (attempt_deadline IS NULL))
                AND (verified_policy IS NULL OR verified_at IS NOT NULL)
                AND (verification_status <> 'verified' OR verified_policy IS NOT NULL)
                AND (NOT enabled OR (verified_policy IS NOT NULL AND verification_status NOT IN ('pending','legacy','failed')))
                AND (NOT is_default OR (enabled AND visible))
            )
        )
    """)
    op.execute("""
        CREATE UNIQUE INDEX uq_model_registry_default ON model_registry (provider_id, capability) WHERE is_default
    """)
    op.execute("""
        CREATE TABLE model_registry_events (
            id uuid PRIMARY KEY,
            model_id uuid NOT NULL REFERENCES model_registry(id) ON DELETE RESTRICT,
            event_type varchar(32) NOT NULL,
            actor varchar(100) NOT NULL,
            request_id uuid NOT NULL,
            details jsonb NOT NULL DEFAULT '{}'::jsonb,
            created_at timestamptz NOT NULL DEFAULT now()
        )
    """)
    op.execute("CREATE INDEX ix_model_registry_events_history ON model_registry_events (model_id, created_at DESC, id)")
    op.execute("""
        CREATE UNIQUE INDEX uq_model_registry_verify_start ON model_registry_events (model_id, request_id)
        WHERE event_type = 'verify_started'
    """)
    op.execute("""
        CREATE UNIQUE INDEX uq_model_registry_verify_end ON model_registry_events (model_id, request_id)
        WHERE event_type IN ('verify_succeeded','verify_failed','verify_interrupted','verify_unavailable')
    """)
    config = op.get_context().config
    if config is None or not config.attributes.get("initialize_empty_bootstrap"):
        import_identities()


def import_identities():
    # SQL-only so offline SQL generation and online migration use the same rules.
    op.execute("""
        WITH candidates(provider, model, capability) AS (VALUES
            ('local','qwen3.5-4b','vlm_caption'),
            ('local','qwen3-embedding-0.6b','embedding'),
            ('local','qwen3-reranker-0.6b','reranker'),
            ('cloud','Qwen/Qwen3.8-27B','vlm_caption'),
            ('cloud','Qwen/Qwen3-Embedding-0.6B','embedding'),
            ('cloud','Qwen/Qwen3-Reranker-0.6B','reranker')
        ), snapshots(config) AS (
            SELECT config FROM processing_run_model_configs UNION ALL
            SELECT config FROM knowledge_base_embedding_configs UNION ALL
            SELECT config FROM vector_index_model_configs UNION ALL
            SELECT config FROM vector_index_jobs UNION ALL
            SELECT config FROM knowledge_base_embedding_rebuilds
        ), history AS (
            SELECT config->>'provider' AS provider, config->>'model' AS model,
                   config->>'purpose' AS capability,
                   CASE WHEN config->>'dimension' ~ '^[0-9]{1,5}$'
                        THEN (config->>'dimension')::integer END AS dimension
            FROM snapshots
            UNION ALL
            SELECT 'local','qwen3-embedding-0.6b','embedding',1024
            FROM knowledge_base_vector_indexes
            WHERE embedding_model='qwen3-embedding-0.6b' AND embedding_dim=1024
              AND collection_name='cdp_vectors_d1024_a638ff9528eec51e'
        ), identities AS (
            SELECT provider, model, capability, false AS seed, dimension FROM history
            WHERE length(provider) BETWEEN 1 AND 64 AND length(model) BETWEEN 1 AND 200
              AND model = btrim(model) AND capability IN ('vlm_caption','embedding','reranker')
            UNION ALL
            SELECT provider, model, capability, true, NULL FROM candidates
        ), grouped AS (
            SELECT provider, model, capability, bool_or(seed) AS seed,
                   bool_or(NOT seed) AS historical,
                   coalesce(array_agg(DISTINCT dimension ORDER BY dimension)
                       FILTER (WHERE capability='embedding' AND dimension BETWEEN 1 AND 65536), '{}') AS dims
            FROM identities GROUP BY provider, model, capability
        ), inserted AS (
            INSERT INTO model_registry
                (id, provider_id, api_model_name, display_name, capability, origin, visible,
                 verification_status, legacy_dimensions)
            SELECT md5(jsonb_build_array('cdp:s3:model',provider,model,capability)::text)::uuid,
                   provider, model, model, capability, CASE WHEN seed THEN 'seed' ELSE 'historical' END,
                   seed, CASE WHEN seed THEN 'pending' ELSE 'legacy' END, dims
            FROM grouped
            ON CONFLICT (provider_id, api_model_name, capability) DO NOTHING
            RETURNING id, provider_id, api_model_name, capability, origin
        ), events AS (
            SELECT id, 'seed_imported' AS kind FROM inserted WHERE origin='seed'
            UNION ALL
            SELECT r.id, 'history_mapped' FROM grouped g JOIN model_registry r
                ON (r.provider_id,r.api_model_name,r.capability)=(g.provider,g.model,g.capability)
            WHERE g.historical
            UNION ALL
            SELECT r.id, 'history_mapped' FROM grouped g JOIN inserted r
                ON (r.provider_id,r.api_model_name,r.capability)=(g.provider,g.model,g.capability)
            WHERE g.historical
        )
        INSERT INTO model_registry_events(id, model_id, event_type, actor, request_id)
        SELECT md5(id::text || ':' || kind)::uuid, id, kind, 'migration:20261130_0011',
               md5(id::text || ':' || kind)::uuid FROM events
        ON CONFLICT (id) DO NOTHING
    """)


def downgrade():
    raise RuntimeError("Model identities and registry audit history must be preserved")
