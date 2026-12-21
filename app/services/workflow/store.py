"""Business entry points run inside one short Assets.transaction per operation."""
import json
from hashlib import sha256
from uuid import NAMESPACE_URL, uuid4, uuid5

from fastapi import HTTPException
from sqlalchemy import text

from app.repositories.knowledge import audit
from app.schemas.workflow import CURRENT_GRAPH
from . import configuration

# Stable identifiers separate the two editable schemes from old user data,
# including schemes that happen to have the same name.
NAMES = {"workflow": "知识问答", "agents": "多智能体分析"}
OFFICIAL = {mode: uuid5(NAMESPACE_URL, f"urn:cdp:workbench:{mode}") for mode in NAMES}

SCHEMES = """
    SELECT s.scheme_id,s.name,s.description,s.config,s.row_version,
           s.created_by,s.updated_by,s.created_at,s.updated_at,
           CASE WHEN c.status='DELETED' THEN '账号已删除' ELSE coalesce(c.name,'未知账号') END AS created_name,
           CASE WHEN u.status='DELETED' THEN '账号已删除' ELSE coalesce(u.name,'未知账号') END AS updated_name
    FROM v5_workflow_schemes s
    LEFT JOIN user_accounts c ON c.user_id=s.created_by
    LEFT JOIN user_accounts u ON u.user_id=s.updated_by
    WHERE s.deleted_at IS NULL
"""
SCOPE = " (actor_id=:actor OR :sa) "
SUMMARY = """run_id,actor_id,scheme_id,status,source,error_code,created_at,started_at,
             snapshot->>'graph_version' AS graph_version,
             finished_at,cancel_requested_at,last_seq,pruned_through,snapshot IS NOT NULL AS details_available"""


def encode(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)


def fail(code, status=409):
    raise HTTPException(status, {"code": code})


def require_admin(api):
    if api.actor.role not in ("ADMIN", "SUPER_ADMIN") or api.actor.password_change_required:
        fail("WORKFLOW_ADMIN_REQUIRED", 403)


class Store:
    def __init__(self, api):
        require_admin(api)
        self.managed = configuration.managed_workbench()
        self.created_run = None
        self.api, self.db, self.actor = api, api.db, api.actor.principal_id
        self.sa = api.actor.role == "SUPER_ADMIN"

    async def query(self, sql, **params):
        return await self.db.execute(text(sql), dict(actor=self.actor, sa=self.sa, **params))

    async def schemes(self, limit, offset):
        if self.managed:
            return (await self.query(SCHEMES + """
                AND s.scheme_id IN (:workflow, :agents)
                ORDER BY (s.scheme_id = :workflow) DESC LIMIT :n OFFSET :o
            """, **OFFICIAL, n=limit, o=offset)).mappings().all()
        return (await self.query(SCHEMES + " ORDER BY s.updated_at DESC,s.scheme_id LIMIT :n OFFSET :o",
                                 n=limit, o=offset)).mappings().all()

    async def scheme(self, key, version=None, *, lock=False):
        if self.managed and key not in OFFICIAL.values():
            fail("SCHEME_NOT_FOUND", 404)
        row = (await self.query(SCHEMES + " AND s.scheme_id=:id" + (" FOR UPDATE OF s" if lock else ""),
                                id=key)).mappings().first()
        if not row:
            fail("SCHEME_NOT_FOUND", 404)
        if version is not None and row["row_version"] != version:
            fail("SCHEME_VERSION_CONFLICT")
        return row

    async def create(self, name, description, config, *, copied_from=None):
        config = configuration.effective(configuration.defaults().model_dump(mode="json"), config)
        if self.managed:
            if copied_from or name != NAMES[config.mode]:
                fail("SCHEME_FIXED")
            key = OFFICIAL[config.mode]
        else:
            key = uuid4()
        created = await self.query("""
            INSERT INTO v5_workflow_schemes(scheme_id,name,description,config,created_by,updated_by)
            VALUES(:id,:name,:description,CAST(:config AS jsonb),:actor,:actor)
            ON CONFLICT (scheme_id) DO NOTHING RETURNING scheme_id
        """, id=key, name=name.strip(), description=description, config=encode(config.model_dump(mode="json")))
        if not created.scalar_one_or_none():
            fail("SCHEME_VERSION_CONFLICT")
        details = {"scheme_id": str(key)}
        if copied_from:
            details["copied_from"] = str(copied_from)
        await audit(self.db, self.actor, "workflow.copy" if copied_from else "workflow.create", details=details)
        return await self.scheme(key)

    async def change(self, key, version, body=None):
        await self.scheme(key, version, lock=True)
        if self.managed and (not body or key != OFFICIAL[body.config.mode] or body.name != NAMES[body.config.mode]):
            fail("SCHEME_FIXED")
        params = {}
        changes = "deleted_at=clock_timestamp()"
        if body:
            changes = "name=:name,description=:description,config=CAST(:config AS jsonb)"
            config = configuration.effective(configuration.defaults().model_dump(mode="json"),
                                             body.config.model_dump(mode="json", exclude_unset=True))
            params = dict(name=body.name.strip(), description=body.description,
                          config=encode(config.model_dump(mode="json")))
        await self.query(f"""UPDATE v5_workflow_schemes SET {changes},row_version=row_version+1,
                            updated_at=clock_timestamp(),updated_by=:actor WHERE scheme_id=:id""", id=key, **params)
        await audit(self.db, self.actor, "workflow.edit" if body else "workflow.delete",
                    details={"scheme_id": str(key), "row_version": version + 1})
        if body:
            return await self.scheme(key)

    async def validate(self, trial):
        scheme = await self.scheme(trial.scheme_id, trial.expected_row_version, lock=True) if trial.scheme_id else {}
        patch = trial.overrides.model_dump(exclude_unset=True, mode="json")
        base = scheme["config"] if scheme else configuration.defaults().model_dump(mode="json")
        config = configuration.effective(base, patch)
        if self.managed:
            key = OFFICIAL[config.mode]
            if scheme and trial.scheme_id != key:
                fail("SCHEME_FIXED")
            if not scheme:
                # Before the first save, run from the built-in defaults. After a
                # save the client must pin the current version of that same mode.
                if (await self.query("SELECT 1 FROM v5_workflow_schemes WHERE scheme_id=:id", id=key)).scalar():
                    fail("SCHEME_VERSION_CONFLICT")
                scheme = {"name": NAMES[config.mode]}
        checked = await configuration.preflight(self.db, config)
        if trial.source_scope and trial.source_scope.kind != "auto":
            from .tools import freeze_scope
            frozen = await freeze_scope(self.api, trial.source_scope, config.retrieval.profile_key)
            if frozen is None:
                checked["valid"] = False
                checked["errors"].append(dict(field="source_scope", code="SOURCE_SCOPE_UNAVAILABLE"))
            else:
                checked["snapshot"]["source_scope"] = frozen
        checked["snapshot"].update(scheme_name=scheme.get("name"), row_version=scheme.get("row_version"))
        return checked

    async def enqueue(self, body, key):
        from .journal import append
        self.created_run = None
        digest = sha256(encode(body.model_dump(mode="json", exclude_unset=True)).encode()).hexdigest()
        # Serialize duplicates before resolving a possibly edited or deleted scheme.
        await self.query("SELECT pg_advisory_xact_lock(hashtextextended(:key,0))", key=f"{self.actor}/{key}")
        old = (await self.query("""SELECT run_id,status,last_seq,request_digest,
                                 coalesce(snapshot->>'graph_version','s8.1') AS graph_version FROM v5_workflow_runs
                                 WHERE actor_id=:actor AND idempotency_key=:key""", key=key)).mappings().first()
        if old:
            if old["request_digest"] != digest:
                fail("IDEMPOTENCY_KEY_REUSED")
            return {k: old[k] for k in ("run_id", "status", "last_seq", "graph_version")}
        checked = await self.validate(body)
        if not checked["valid"]:
            raise HTTPException(422, {"code": "PREFLIGHT_FAILED", "errors": checked["errors"]})
        run = uuid4()
        await self.query("""
            INSERT INTO v5_workflow_runs(run_id,actor_id,scheme_id,idempotency_key,request_digest,
                                         snapshot,question,status,frozen_digest)
            VALUES(:run,:actor,:scheme,:key,:digest,CAST(:snapshot AS jsonb),:question,'queued',
                   sha256(convert_to(jsonb_build_array(CAST(:question AS text),CAST(:snapshot AS jsonb))::text,'UTF8')))
        """, run=run, scheme=body.scheme_id, key=key, digest=digest,
                         snapshot=encode(checked["snapshot"]), question=body.question)
        seq = await append(self.db, run, "run.queued")
        await audit(self.db, self.actor, "workflow.enqueue", details={"run_id": str(run)})
        self.created_run = run
        return dict(run_id=run, status="queued", last_seq=seq,
                    graph_version=checked["snapshot"].get("graph_version", CURRENT_GRAPH))

    async def history(self, limit, offset):
        return (await self.query(f"""SELECT {SUMMARY} FROM v5_workflow_runs WHERE {SCOPE}
            ORDER BY created_at DESC,run_id LIMIT :n OFFSET :o""", n=limit, o=offset)).mappings().all()

    async def run(self, run, *, lock=False, details=False):
        columns = SUMMARY + (",snapshot,question,result" if details else "")
        row = (await self.query(f"SELECT {columns} FROM v5_workflow_runs WHERE run_id=:run AND {SCOPE}" +
                                (" FOR UPDATE" if lock else ""), run=run)).mappings().first()
        if not row:
            fail("RUN_NOT_FOUND", 404)
        return row
