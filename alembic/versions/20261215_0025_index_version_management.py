"""S7.6. Add immutable multi-document Dense publication snapshots."""

from alembic import op

revision = "20261215_0025"
down_revision = "20261214_0024"


DDL = """
ALTER TABLE stored_objects
 ADD CONSTRAINT uq_stored_objects_id_attempt UNIQUE(object_id,attempt_id);

CREATE TABLE v5_index_publication_scopes (
 scope_id uuid PRIMARY KEY,
 kb_id uuid NOT NULL REFERENCES v5_knowledge_bases(kb_id) ON DELETE RESTRICT,
 model_identity jsonb NOT NULL CHECK(jsonb_typeof(model_identity)='object'),
 vector_space jsonb NOT NULL CHECK(jsonb_typeof(vector_space)='object'),
 vector_space_id text NOT NULL CHECK(vector_space_id ~ '^[0-9a-f]{64}$'),
 binding_rev bigint NOT NULL CHECK(binding_rev>=0),
 dimension bigint NOT NULL CHECK(dimension>0),
 metric text NOT NULL CHECK(metric IN ('cosine','l2','ip')),
 target_space text NOT NULL CHECK(target_space<>''),
 next_generation bigint NOT NULL DEFAULT 1 CHECK(next_generation>0),
 created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
 UNIQUE(kb_id,vector_space_id),
 UNIQUE(scope_id,kb_id,vector_space_id)
);
CREATE TABLE v5_dense_index_versions (
 index_version_id uuid PRIMARY KEY,
 scope_id uuid NOT NULL,
 kb_id uuid NOT NULL,
 generation bigint NOT NULL CHECK(generation>0),
 request_key text NOT NULL CHECK(request_key<>'' AND length(request_key)<=256),
 request_digest bytea NOT NULL CHECK(octet_length(request_digest)=32),
 model_identity jsonb NOT NULL CHECK(jsonb_typeof(model_identity)='object'),
 vector_space jsonb NOT NULL CHECK(jsonb_typeof(vector_space)='object'),
 vector_space_id text NOT NULL CHECK(vector_space_id ~ '^[0-9a-f]{64}$'),
 binding_rev bigint NOT NULL CHECK(binding_rev>=0),
 dimension bigint NOT NULL CHECK(dimension>0),
 metric text NOT NULL CHECK(metric IN ('cosine','l2','ip')),
 target_space text NOT NULL CHECK(target_space<>''),
 state text NOT NULL CHECK(state IN ('building','ready','current','historical','failed')),
 created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
 validated_at timestamptz,
 activated_at timestamptz,
 CHECK((state IN ('building','failed'))=(validated_at IS NULL)),
 CHECK((state IN ('current','historical'))=(activated_at IS NOT NULL)),
 UNIQUE(scope_id,generation),
 UNIQUE(scope_id,request_key),
 UNIQUE(scope_id,index_version_id,generation),
 FOREIGN KEY(scope_id,kb_id,vector_space_id)
   REFERENCES v5_index_publication_scopes(scope_id,kb_id,vector_space_id),
 FOREIGN KEY(kb_id) REFERENCES v5_knowledge_bases(kb_id) ON DELETE RESTRICT
);
CREATE UNIQUE INDEX uq_s76_one_current_version
 ON v5_dense_index_versions(scope_id) WHERE state='current';
CREATE INDEX ix_s76_version_scope_state
 ON v5_dense_index_versions(scope_id,state,generation DESC);

CREATE TABLE v5_index_version_resources (
 index_version_id uuid NOT NULL
   REFERENCES v5_dense_index_versions(index_version_id) ON DELETE RESTRICT,
 stored_object_id uuid NOT NULL REFERENCES stored_objects(object_id) ON DELETE RESTRICT,
 attempt_id uuid NOT NULL REFERENCES v5_attempts(attempt_id) ON DELETE RESTRICT,
 kb_id uuid NOT NULL,
 doc_id uuid NOT NULL,
 build_id uuid NOT NULL,
 embedding_id uuid NOT NULL,
 dense_generation bigint NOT NULL CHECK(dense_generation>0),
 dense_scope text NOT NULL CHECK(dense_scope ~ '^[0-9a-f]{64}$'),
 model_identity jsonb NOT NULL CHECK(jsonb_typeof(model_identity)='object'),
 vector_space jsonb NOT NULL CHECK(jsonb_typeof(vector_space)='object'),
 vector_space_id text NOT NULL CHECK(vector_space_id ~ '^[0-9a-f]{64}$'),
 binding_rev bigint NOT NULL CHECK(binding_rev>=0),
 dimension bigint NOT NULL CHECK(dimension>0),
 metric text NOT NULL CHECK(metric IN ('cosine','l2','ip')),
 target_space text NOT NULL CHECK(target_space<>''),
 object_key text NOT NULL,
 object_version text NOT NULL CHECK(object_version ~ '^[0-9]+$'),
 checksum bytea NOT NULL CHECK(octet_length(checksum)=32),
 bound_at timestamptz NOT NULL DEFAULT clock_timestamp(),
 PRIMARY KEY(index_version_id,stored_object_id),
 UNIQUE(index_version_id,dense_scope),
 FOREIGN KEY(stored_object_id,attempt_id)
   REFERENCES stored_objects(object_id,attempt_id),
 FOREIGN KEY(kb_id,doc_id)
   REFERENCES kb_documents(kb_id,kb_document_id),
 FOREIGN KEY(doc_id,build_id,embedding_id)
   REFERENCES v5_embeddings(doc_id,build_id,embedding_id)
);
CREATE INDEX ix_s76_resources_object ON v5_index_version_resources(stored_object_id);

CREATE TABLE v5_index_current_versions (
 scope_id uuid PRIMARY KEY REFERENCES v5_index_publication_scopes(scope_id) ON DELETE RESTRICT,
 index_version_id uuid NOT NULL,
 generation bigint NOT NULL CHECK(generation>0),
 rev bigint NOT NULL DEFAULT 1 CHECK(rev>0),
 switched_at timestamptz NOT NULL DEFAULT clock_timestamp(),
 FOREIGN KEY(scope_id,index_version_id,generation)
   REFERENCES v5_dense_index_versions(scope_id,index_version_id,generation)
     ON DELETE RESTRICT
);
"""


def install_guards():
    op.execute("""
        CREATE FUNCTION s76_index_scope_guard() RETURNS trigger
        LANGUAGE plpgsql SET search_path=pg_catalog,public AS $$
        BEGIN
            IF TG_OP='DELETE' THEN
                RAISE EXCEPTION 'publication scopes are retained' USING ERRCODE='23514';
            END IF;
            IF ROW(NEW.scope_id,NEW.kb_id,NEW.model_identity,NEW.vector_space,
                   NEW.vector_space_id,NEW.binding_rev,NEW.dimension,NEW.metric,
                   NEW.target_space,NEW.created_at)
               IS DISTINCT FROM
               ROW(OLD.scope_id,OLD.kb_id,OLD.model_identity,OLD.vector_space,
                   OLD.vector_space_id,OLD.binding_rev,OLD.dimension,OLD.metric,
                   OLD.target_space,OLD.created_at) THEN
                RAISE EXCEPTION 'publication scope identity is immutable' USING ERRCODE='23514';
            END IF;
            IF NEW.next_generation<OLD.next_generation THEN
                RAISE EXCEPTION 'generation cursor cannot move backwards' USING ERRCODE='23514';
            END IF;
            RETURN NEW;
        END;
        $$;
    """)
    op.execute("""
        CREATE TRIGGER s76_index_scope_guard BEFORE UPDATE OR DELETE
        ON v5_index_publication_scopes FOR EACH ROW
        EXECUTE FUNCTION s76_index_scope_guard();
    """)
    op.execute("""
        CREATE FUNCTION s76_index_version_guard() RETURNS trigger
        LANGUAGE plpgsql SET search_path=pg_catalog,public AS $$
        BEGIN
            IF TG_OP='DELETE' THEN
                RAISE EXCEPTION 'IndexVersion history is retained' USING ERRCODE='23514';
            END IF;
            IF ROW(NEW.index_version_id,NEW.scope_id,NEW.kb_id,NEW.generation,
                   NEW.request_key,NEW.request_digest,NEW.model_identity,NEW.vector_space,
                   NEW.vector_space_id,NEW.binding_rev,NEW.dimension,NEW.metric,
                   NEW.target_space,NEW.created_at)
               IS DISTINCT FROM
               ROW(OLD.index_version_id,OLD.scope_id,OLD.kb_id,OLD.generation,
                   OLD.request_key,OLD.request_digest,OLD.model_identity,OLD.vector_space,
                   OLD.vector_space_id,OLD.binding_rev,OLD.dimension,OLD.metric,
                   OLD.target_space,OLD.created_at) THEN
                RAISE EXCEPTION 'IndexVersion identity is immutable' USING ERRCODE='23514';
            END IF;
            IF NEW.state IS DISTINCT FROM OLD.state AND NOT (
                (OLD.state='building' AND NEW.state IN ('ready','failed')) OR
                (OLD.state='ready' AND NEW.state IN ('current','failed')) OR
                (OLD.state='current' AND NEW.state='historical') OR
                (OLD.state='historical' AND NEW.state='current')
            ) THEN
                RAISE EXCEPTION 'invalid IndexVersion state transition' USING ERRCODE='23514';
            END IF;
            RETURN NEW;
        END;
        $$;
    """)
    op.execute("""
        CREATE TRIGGER s76_index_version_guard BEFORE UPDATE OR DELETE
        ON v5_dense_index_versions FOR EACH ROW
        EXECUTE FUNCTION s76_index_version_guard();
    """)
    op.execute("""
        CREATE FUNCTION s76_binding_immutable() RETURNS trigger
        LANGUAGE plpgsql SET search_path=pg_catalog,public AS $$
        BEGIN
            RAISE EXCEPTION 'IndexVersion resource bindings are immutable' USING ERRCODE='23514';
        END;
        $$;
    """)
    op.execute("""
        CREATE TRIGGER s76_binding_immutable BEFORE UPDATE OR DELETE
        ON v5_index_version_resources FOR EACH ROW
        EXECUTE FUNCTION s76_binding_immutable();
    """)
    op.execute("""
        CREATE FUNCTION s76_current_pointer_check() RETURNS trigger
        LANGUAGE plpgsql SET search_path=pg_catalog,public AS $$
        DECLARE target v5_dense_index_versions%ROWTYPE;
        BEGIN
            IF TG_TABLE_NAME='v5_index_current_versions' THEN
                SELECT * INTO target FROM public.v5_dense_index_versions
                 WHERE index_version_id=NEW.index_version_id;
                IF NOT FOUND OR target.scope_id<>NEW.scope_id
                   OR target.generation<>NEW.generation OR target.state<>'current' THEN
                    RAISE EXCEPTION 'Current Pointer must identify its current IndexVersion'
                        USING ERRCODE='23514';
                END IF;
                RETURN NULL;
            END IF;
            IF NEW.state='current' THEN
                IF NOT EXISTS (SELECT FROM public.v5_index_current_versions
                    WHERE scope_id=NEW.scope_id AND index_version_id=NEW.index_version_id
                      AND generation=NEW.generation) THEN
                    RAISE EXCEPTION 'current IndexVersion requires its Current Pointer'
                        USING ERRCODE='23514';
                END IF;
            ELSIF OLD.state='current' THEN
                IF EXISTS (SELECT FROM public.v5_index_current_versions
                    WHERE scope_id=OLD.scope_id AND index_version_id=OLD.index_version_id
                      AND generation=OLD.generation) THEN
                    RAISE EXCEPTION 'former current IndexVersion still has a pointer'
                        USING ERRCODE='23514';
                END IF;
            END IF;
            RETURN NULL;
        END;
        $$;
    """)
    op.execute("""
        CREATE CONSTRAINT TRIGGER s76_current_pointer_check
        AFTER INSERT OR UPDATE ON v5_index_current_versions
        DEFERRABLE INITIALLY DEFERRED FOR EACH ROW
        EXECUTE FUNCTION s76_current_pointer_check();
    """)
    op.execute("""
        CREATE CONSTRAINT TRIGGER s76_current_pointer_check
        AFTER UPDATE OF state,scope_id,generation ON v5_dense_index_versions
        DEFERRABLE INITIALLY DEFERRED FOR EACH ROW
        EXECUTE FUNCTION s76_current_pointer_check();
    """)


def upgrade():
    for statement in DDL.split(";"):
        op.execute(statement.strip())
    install_guards()
    for statement in """
        REVOKE ALL ON v5_index_publication_scopes,v5_dense_index_versions,
            v5_index_version_resources,v5_index_current_versions FROM PUBLIC,cdp_v5_app;
        GRANT SELECT ON v5_index_publication_scopes,v5_dense_index_versions,
            v5_index_version_resources,v5_index_current_versions TO cdp_v5_app;
        GRANT INSERT ON v5_index_publication_scopes TO cdp_v5_app;
        GRANT UPDATE(next_generation) ON v5_index_publication_scopes TO cdp_v5_app;
        GRANT INSERT ON v5_dense_index_versions TO cdp_v5_app;
        GRANT UPDATE(state,validated_at,activated_at)
            ON v5_dense_index_versions TO cdp_v5_app;
        GRANT INSERT ON v5_index_version_resources TO cdp_v5_app;
        GRANT INSERT ON v5_index_current_versions TO cdp_v5_app;
        GRANT UPDATE(index_version_id,generation,rev,switched_at)
            ON v5_index_current_versions TO cdp_v5_app;
        REVOKE ALL ON FUNCTION s76_index_scope_guard(),s76_index_version_guard(),
            s76_binding_immutable(),s76_current_pointer_check()
            FROM PUBLIC,cdp_v5_app;
    """.split(";"):
        if statement.strip():
            op.execute(statement.strip())


def downgrade():
    raise RuntimeError("IndexVersion history is retained; restore a reconciled backup.")
