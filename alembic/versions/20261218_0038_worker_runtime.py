"""Worker-only ACL and RLS. Provision the LOGIN separately before upgrading."""
from alembic import op
from app.db.worker_acl_0038 import LOCK, RLS, UPDATE, grants

revision = "20261218_0038"
down_revision = "20261217_0037"
branch_labels = depends_on = None


def upgrade():
    for table, privilege in grants():
        action, _, col = privilege.partition(":")
        if col:
            action += f" ({col})"
        kind = "SEQUENCE" if action == "USAGE" else "TABLE"
        op.execute(f"GRANT {action} ON {kind} public.{table} TO cdp_v5_worker")
    for table in RLS:
        op.execute(f"CREATE POLICY worker_read ON {table} FOR SELECT TO cdp_v5_worker USING (true)")
        op.execute(f"CREATE POLICY worker_insert ON {table} FOR INSERT TO cdp_v5_worker WITH CHECK (true)")
        if table in UPDATE or table in LOCK:
            op.execute(f"CREATE POLICY worker_lock ON {table} FOR UPDATE TO cdp_v5_worker USING (true)")
    op.execute("""
        CREATE FUNCTION public.worker_lock_only() RETURNS trigger
        LANGUAGE plpgsql SET search_path = pg_catalog AS $$
        BEGIN
          RAISE EXCEPTION 'worker lock only' USING ERRCODE='42501';
        END $$""")
    op.execute("REVOKE ALL ON FUNCTION public.worker_lock_only() FROM PUBLIC")
    for table in LOCK:
        op.execute(f"""CREATE TRIGGER worker_lock_only BEFORE UPDATE ON {table}
            FOR EACH STATEMENT WHEN (current_user = 'cdp_v5_worker')
            EXECUTE FUNCTION public.worker_lock_only()""")


def downgrade():
    raise RuntimeError("Worker permissions are forward-only")
