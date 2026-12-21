"""Add logical model identities and versioned node profiles."""
from alembic import op

revision = "20261210_0013"
down_revision = "20261130_0012"
branch_labels = None
depends_on = None


def upgrade():
    op.execute("""
        CREATE TABLE model_identities (
            id uuid PRIMARY KEY,
            provider_id varchar(64) NOT NULL,
            api_model_name varchar(200) NOT NULL,
            display_name varchar(200) NOT NULL,
            enabled boolean NOT NULL DEFAULT false,
            visible boolean NOT NULL DEFAULT true,
            row_version integer NOT NULL DEFAULT 1 CHECK (row_version > 0),
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now(),
            UNIQUE (id, provider_id, api_model_name)
        )
    """)
    op.execute("""
        INSERT INTO model_identities (id,provider_id,api_model_name,display_name,enabled,visible,created_at,updated_at)
        SELECT id,provider_id,api_model_name,display_name,enabled,visible,created_at,updated_at
        FROM model_registry
    """)
    op.execute("ALTER TABLE model_registry ADD COLUMN identity_id uuid")
    op.execute("UPDATE model_registry SET identity_id=id")
    op.execute("""
        ALTER TABLE model_registry ALTER COLUMN identity_id SET NOT NULL,
        ADD CONSTRAINT fk_registry_model_identity FOREIGN KEY (identity_id,provider_id,api_model_name)
            REFERENCES model_identities(id,provider_id,api_model_name),
        ADD CONSTRAINT uq_registry_identity_capability UNIQUE (identity_id,capability),
        ADD CONSTRAINT uq_registry_profile_reference UNIQUE (id,identity_id),
        DROP CONSTRAINT model_registry_capability_check,
        ADD CONSTRAINT model_registry_capability_check CHECK (capability IN ('chat','vlm_caption','embedding','reranker'))
    """)
    op.execute("""
        CREATE FUNCTION initialize_model_identity() RETURNS trigger LANGUAGE plpgsql AS $$
        BEGIN
            IF NEW.identity_id IS NULL THEN
                INSERT INTO model_identities (id,provider_id,api_model_name,display_name,enabled,visible)
                VALUES (NEW.id,NEW.provider_id,NEW.api_model_name,NEW.display_name,NEW.enabled,NEW.visible);
                NEW.identity_id := NEW.id;
            END IF;
            RETURN NEW;
        END;
        $$;
    """)
    op.execute("""
        CREATE TRIGGER initialize_model_identity BEFORE INSERT ON model_registry
        FOR EACH ROW EXECUTE FUNCTION initialize_model_identity()
    """)
    op.execute("""
        CREATE TABLE agent_node_model_profiles (
            id uuid PRIMARY KEY,
            graph_key varchar(100) NOT NULL,
            node_key varchar(100) NOT NULL,
            profile_name varchar(200) NOT NULL,
            model_id uuid,
            identity_id uuid,
            capability varchar(20) NOT NULL CHECK (capability IN ('chat','vlm_caption')),
            default_provider_id varchar(64),
            required_features jsonb NOT NULL CHECK (jsonb_typeof(required_features)='array'),
            generation_options jsonb NOT NULL CHECK (jsonb_typeof(generation_options)='object'),
            lifecycle varchar(12) NOT NULL CHECK (lifecycle IN ('draft','active','disabled')),
            row_version integer NOT NULL DEFAULT 1 CHECK (row_version > 0),
            config_version integer NOT NULL DEFAULT 1 CHECK (config_version > 0),
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now(),
            UNIQUE (graph_key,node_key),
            FOREIGN KEY (model_id,identity_id)
                REFERENCES model_registry(id,identity_id) ON DELETE RESTRICT,
            CHECK ((model_id IS NULL) = (identity_id IS NULL)),
            CHECK (model_id IS NULL OR default_provider_id IS NULL),
            CHECK (lifecycle <> 'active' OR model_id IS NOT NULL OR default_provider_id IS NOT NULL)
        )
    """)
    op.execute("CREATE INDEX ix_agent_profiles_model ON agent_node_model_profiles(model_id)")
    op.execute("""
        CREATE TABLE worker_config_status (
            singleton boolean PRIMARY KEY DEFAULT true CHECK (singleton),
            shared_digest char(64) NOT NULL,
            last_seen timestamptz NOT NULL DEFAULT clock_timestamp()
        )
    """)
    op.execute("""
        CREATE TABLE agent_node_model_profile_events (
            id uuid PRIMARY KEY,
            profile_id uuid NOT NULL REFERENCES agent_node_model_profiles(id) ON DELETE RESTRICT,
            actor varchar(100) NOT NULL,
            row_version integer NOT NULL,
            config_version integer NOT NULL,
            lifecycle varchar(12) NOT NULL,
            created_at timestamptz NOT NULL DEFAULT now()
        )
    """)
    config = op.get_context().config
    if config is not None and config.attributes.get("initialize_empty_bootstrap"):
        return
    op.execute("""
        WITH seeds(api_name, label, version, capabilities) AS (VALUES
            ('deepseek-flash','DeepSeek Flash','DeepSeek-V4.1-Flash-1017',ARRAY['chat','vlm_caption']),
            ('deepseek-v4-pro','DeepSeek V4 Pro','DeepSeek-V4-Pro-0813',ARRAY['chat'])
        ), identities AS (
            INSERT INTO model_identities (id,provider_id,api_model_name,display_name)
            SELECT md5('cdp:deepseek:'||api_name)::uuid,'deepseek',api_name,label FROM seeds
            RETURNING id,api_model_name,display_name
        ), capabilities AS (
            INSERT INTO model_registry (id,identity_id,provider_id,api_model_name,display_name,capability,origin,model_metadata)
            SELECT md5('cdp:deepseek:'||s.api_name||':'||capability)::uuid,i.id,'deepseek',s.api_name,i.display_name,
                capability,'seed', jsonb_build_object('model_revision',s.version,'context_tokens',1000000,
                'max_output_tokens',384000,'input_modalities',
                CASE WHEN capability='chat' THEN '["text"]'::jsonb ELSE '["text","image"]'::jsonb END,
                'reasoning_efforts','["low","high","max"]'::jsonb,
                'generation_parameters','["temperature","max_tokens","timeout_seconds","thinking",
                                          "reasoning_effort","response_format","streaming"]'::jsonb,
                'features','{"tool_calling":"declared","json_object":"declared","json_schema":"unsupported",
                             "reasoning":"declared","streaming":"declared"}'::jsonb)
            FROM seeds s JOIN identities i ON i.api_model_name=s.api_name
            CROSS JOIN LATERAL unnest(s.capabilities) AS c(capability)
            RETURNING id
        )
        INSERT INTO model_registry_events(id,model_id,actor,event_type,request_id,details)
        SELECT md5('seed:'||id::text)::uuid,id,'system:migration','registered',
            md5('seed-request:'||id::text)::uuid,'{"source":"deepseek_official"}'::jsonb
        FROM capabilities
    """)


def downgrade():
    raise RuntimeError("0013 is additive and forward-only. Restore a verified 0012 backup for schema rollback.")
