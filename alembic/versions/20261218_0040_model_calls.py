"""Persist one safe metadata row per actual provider attempt."""
from alembic import op

revision = "20261218_0040"
down_revision = "20261218_0039"
branch_labels = depends_on = None


def upgrade():
    op.execute("ALTER TABLE system_default_models ADD COLUMN kb_reranker_provider_id varchar(64), "
               "ADD COLUMN kb_reranker_explicit boolean NOT NULL DEFAULT false")
    op.execute("""UPDATE system_default_models SET kb_reranker_provider_id=kb_provider_id,
                  kb_reranker_explicit=kb_explicit""")
    op.execute("""
        ALTER TABLE system_default_models
          DROP CONSTRAINT system_default_models_check3,
          DROP CONSTRAINT system_default_models_kb_reranker_model_id_kb_provider_id__fkey,
          ADD CONSTRAINT independent_reranker CHECK (
            (kb_reranker_provider_id IS NULL) = (kb_reranker_model_id IS NULL)
            AND (kb_reranker_provider_id IS NULL OR kb_reranker_provider_id IN ('local','cloud'))),
          ADD FOREIGN KEY (kb_reranker_model_id,kb_reranker_provider_id,kb_reranker_capability)
            REFERENCES model_registry(id,provider_id,capability) ON DELETE RESTRICT
    """)
    op.execute("""
        CREATE TABLE public.model_calls (
            attempt_id varchar(256) PRIMARY KEY,
            called_at timestamptz NOT NULL,
            logical_id varchar(256) NOT NULL,
            batch_id varchar(256),
            provider_id varchar(256),
            provider_name varchar(256),
            model_id varchar(256),
            model_name varchar(256),
            purpose varchar(64) NOT NULL,
            verification boolean NOT NULL,
            actor_id varchar(256),
            job_id varchar(256),
            resource_id varchar(256),
            agent_node_id varchar(256),
            success boolean NOT NULL,
            latency_ms bigint CHECK (latency_ms >= 0),
            retry_count integer NOT NULL CHECK (retry_count >= 0),
            error_code varchar(80),
            input_tokens bigint CHECK (input_tokens >= 0),
            output_tokens bigint CHECK (output_tokens >= 0),
            total_tokens bigint CHECK (total_tokens >= 0),
            estimated boolean NOT NULL
        )
    """)
    op.execute("CREATE INDEX ix_model_calls_time ON public.model_calls (called_at DESC, attempt_id DESC)")
    op.execute("CREATE INDEX ix_model_calls_provider ON public.model_calls (provider_id, called_at DESC)")
    op.execute("CREATE INDEX ix_model_calls_model ON public.model_calls (model_id, called_at DESC)")
    op.execute("GRANT SELECT, INSERT ON public.model_calls TO cdp_v5_app")
    op.execute("GRANT INSERT ON public.model_calls TO cdp_v5_worker")


def downgrade():
    raise RuntimeError("Model call history is forward-only")
