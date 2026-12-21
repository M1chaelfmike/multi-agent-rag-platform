"""Only the Worker builds lexical rows. V5 application sessions are read-only here."""
from app.db import worker_acl_0041 as previous

WORKER = previous.WORKER
REVISION = "20261219_0042"
TABLES = ("v5_lexical_projections", "v5_lexical_terms")


def grants():
    yield from previous.grants()
    for table in TABLES:
        yield table, "SELECT"
        yield table, "INSERT"
    yield "v5_lexical_projections", "UPDATE:published"
    yield "cdp_lexemes(text)", "EXECUTE"
