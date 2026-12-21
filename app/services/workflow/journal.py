"""Short transactions only. Each transition locks the run before updating its journal."""
from typing import get_args
from uuid import UUID, uuid4

from sqlalchemy import text

from app.repositories.knowledge import audit
from app.schemas.workflow import AgentMeta, AgentRole, EventKind, NodeKey, NodeStatus, Source
from app.services.model_calls import call_context
from .store import Store, encode, fail

TERMINAL = {"completed", "failed", "cancelled"}


def resource_refs(resources):
    result = []
    for item in resources:
        if (set(item) - {"kb_id", "document_id", "task", "search", "inventory"}
                or not (item.get("kb_id") or item.get("document_id"))
                or item.get("task") and not item.get("document_id")
                or (item.get("search") or item.get("inventory")) and not (item.get("kb_id") and item.get("document_id"))):
            raise ValueError("INVALID_RESOURCE_REFERENCE")
        ref = {key: str(UUID(str(item[key]))) for key in ("kb_id", "document_id") if item.get(key)}
        ref.update({key: True for key in ("task", "search", "inventory") if item.get(key)})
        result.append(ref)
    return result


async def append(db, run, kind, execution=None, **payload):
    if kind not in get_args(EventKind):
        raise ValueError("INVALID_EVENT")
    seq = await db.scalar(text("""
        UPDATE v5_workflow_runs SET last_seq=last_seq+1 WHERE run_id=:run RETURNING last_seq
    """), {"run": run})
    await db.execute(text("""
        INSERT INTO v5_workflow_events(run_id,seq,kind,execution_id,payload)
        VALUES(:run,:seq,:kind,:execution,CAST(:payload AS jsonb))
    """), dict(run=run, seq=seq, kind=kind, execution=execution, payload=encode(payload)))
    return seq


class Journal(Store):
    async def cancel(self, run):
        row = await self.run(run, lock=True)
        if row["status"] in TERMINAL:
            return dict(run_id=run, status=row["status"], last_seq=row["last_seq"],
                        graph_version=row["graph_version"] or "s8.1")
        await self.query("""UPDATE v5_workflow_runs SET status='cancelling',cancel_requested_at=clock_timestamp()
                            WHERE run_id=:run""", run=run)
        await append(self.db, run, "run.cancel_requested")
        active = (await self.query("""UPDATE v5_workflow_node_executions SET status='cancelled',
            finished_at=clock_timestamp() WHERE run_id=:run AND status='running' RETURNING execution_id""",
                                   run=run)).scalars().all()
        for execution in active:
            await append(self.db, run, "node.cancelled", execution)
        await self.query("""UPDATE v5_workflow_runs SET status='cancelled',finished_at=clock_timestamp(),
                            lease_until=NULL WHERE run_id=:run""", run=run)
        seq = await append(self.db, run, "run.cancelled")
        await audit(self.db, self.actor, "workflow.cancel", details={"run_id": str(run)})
        return dict(run_id=run, status="cancelled", last_seq=seq, graph_version=row["graph_version"] or "s8.1")

    async def _owned(self, run, expected="running"):
        row = await self.run(run, lock=True, details=True)
        if row["actor_id"] != self.actor or row["status"] != expected:
            fail("RUN_STATE_CONFLICT")
        if expected == "running" and not await self.db.scalar(text(
                "SELECT lease_until > clock_timestamp() FROM v5_workflow_runs WHERE run_id=:run"), {"run": run}):
            fail("EXECUTION_INTERRUPTED")
        return row

    async def start(self, run):
        await self._owned(run, "queued")
        await self.query("""UPDATE v5_workflow_runs SET status='running',started_at=clock_timestamp(),
                            lease_until=clock_timestamp()+interval '15 minutes' WHERE run_id=:run""", run=run)
        await append(self.db, run, "run.started")

    async def heartbeat(self, run):
        await self._owned(run)
        await self.query("""UPDATE v5_workflow_runs SET lease_until=clock_timestamp()+interval '15 minutes'
                            WHERE run_id=:run""", run=run)

    async def begin_node(self, run, key, round_no=1, *, inputs=None, resources=(), bypass=None, reason=None):
        row = await self._owned(run)
        cfg = row["snapshot"]["config"]
        payload = {}
        if row["snapshot"]["graph_version"] == "s8.2":
            # round_no is the role's ordinal. Plan version and task identity live in the immutable input.
            if (key not in get_args(AgentRole) or bypass or cfg.get("mode") != "agents"
                    or not 1 <= round_no <= (5 if key == "orchestrator" else 8)):
                fail("INVALID_NODE")
            active = (await self.query("""SELECT node_key FROM v5_workflow_node_executions
                WHERE run_id=:run AND status='running'""", run=run)).scalars().all()
            if len(active) >= 3 or active and (key == "orchestrator" or "orchestrator" in active):
                fail("NODE_STATE_CONFLICT")
            payload["agent"] = AgentMeta.model_validate(inputs).model_dump()
            inputs = dict(payload["agent"], question=row["question"])
        else:
            cap = cfg["max_corrections"] if key in ("generation", "verification") and (
                cfg["failure_policy"] == "self_correction") else 0
            if key not in get_args(NodeKey) or not 1 <= round_no <= cap + 1 or bypass not in (None, "skipped", "disabled"):
                fail("INVALID_NODE")
            previous = await self.db.scalar(text("""SELECT coalesce(max(round_no),0)
                FROM v5_workflow_node_executions WHERE run_id=:run AND node_key=:key"""), dict(run=run, key=key))
            if round_no != previous + 1 or await self._active(run):
                fail("NODE_STATE_CONFLICT")
        execution = uuid4()
        await self.query("""INSERT INTO v5_workflow_node_executions
            (execution_id,run_id,node_key,round_no,status,input_data,reason,finished_at)
            VALUES(:id,:run,:key,:n,:status,CAST(:inputs AS jsonb),:reason,
                   CASE WHEN :skip THEN clock_timestamp() END)""",
                         id=execution, run=run, key=key, n=round_no, status=bypass or "running",
                         inputs=encode(dict(data=inputs, resources=resource_refs(resources))), reason=reason, skip=bool(bypass))
        await append(self.db, run, "node." + (bypass or "started"), execution, reason=reason, **payload)
        return execution

    async def _active(self, run):
        return await self.db.scalar(text("""SELECT execution_id FROM v5_workflow_node_executions
            WHERE run_id=:run AND status='running'"""), {"run": run})

    async def _check(self, run, execution):
        await self._owned(run)
        if not execution or not await self.db.scalar(text("""SELECT EXISTS(
                SELECT FROM v5_workflow_node_executions
                WHERE run_id=:run AND execution_id=:id AND status='running')"""),
                dict(run=run, id=execution)):
            fail("NODE_STATE_CONFLICT")

    async def signal(self, run, execution, kind, *, delta=None, progress=None, retry=None):
        await self._check(run, execution)
        fields = {"node.delta": ("text", delta), "node.progress": ("percent", progress), "node.retry": ("retry", retry)}
        if kind not in fields:
            fail("INVALID_NODE_SIGNAL")
        name, value = fields[kind]
        if (kind == "node.delta" and (not isinstance(value, str) or not 0 < len(value) <= 4096)
                or kind != "node.delta" and (type(value) is not int or not 0 <= value <= 100)):
            fail("INVALID_NODE_SIGNAL")
        return await append(self.db, run, kind, execution, **{name: value})

    async def call(self, run, execution):
        # Obtain inside the transaction. Enter the returned context AFTER releasing it.
        await self._check(run, execution)
        return call_context(actor_id=self.actor, manager=self.db.bind, workflow_execution_id=execution,
                            agent_node_id=execution, logical_id=uuid4())

    async def finish_node(self, run, execution, status, *, outputs=None, reason=None, resources=(), elapsed_ms=None):
        await self._check(run, execution)
        if status not in get_args(NodeStatus) or status not in ("completed", "degraded", "failed"):
            fail("INVALID_NODE_RESULT")
        await self.query("""UPDATE v5_workflow_node_executions SET status=:status,reason=:reason,
                            output_data=CAST(:outputs AS jsonb),finished_at=clock_timestamp()
                            WHERE run_id=:run AND execution_id=:id""",
                         run=run, id=execution, status=status, reason=reason,
                         outputs=encode(dict(data=outputs, resources=resource_refs(resources),
                                             monotonic_ms=elapsed_ms)))
        await append(self.db, run, "node." + status, execution, reason=reason)

    async def evidence(self, run, execution, item, *, cite=True):
        from .history import check_evidence
        await self._check(run, execution)
        data = item.model_dump()
        await check_evidence(self.api, [data])
        await self._check_provenance(item)
        # The run lock in _check serializes allocation. A candidate need not be cited.
        if data["ref"] is not None:
            fail("SERVER_ASSIGNED_REFERENCE", 422)
        if cite:
            data["ref"] = await self.db.scalar(text("""SELECT coalesce(max(ref),0)+1
                FROM v5_workflow_evidence WHERE run_id=:run"""), {"run": run})
        data["provenance"] = encode(item.provenance.model_dump(mode="json"))
        await self.query("""INSERT INTO v5_workflow_evidence
            (run_id,evidence_id,ref,document_id,source_version_id,markdown_id,build_id,chunk_id,seq,
             index_version_id,kb_ids,provenance)
            VALUES(:run,:evidence_id,:ref,:document_id,:source_version_id,:markdown_id,:build_id,
                   :chunk_id,:seq,:index_version_id,:kb_ids,CAST(:provenance AS jsonb))""", run=run, **data)
        return data["ref"]

    async def _check_provenance(self, item):
        p = item.provenance
        if p.chunk_ranges:
            ids = [part.chunk_id for part in p.chunk_ranges]
            if (ids != (p.merged_chunks or [item.chunk_id]) or len(set(ids)) != len(ids)
                    or item.chunk_id not in ids or not set(p.hit_chunks).issubset(ids)):
                fail("INVALID_CHUNK_RANGES", 422)
            lengths = dict((await self.query("""
                SELECT chunk_id, char_length(text) FROM v5_chunks
                 WHERE build_id=:build AND chunk_id=ANY(CAST(:ids AS uuid[]))
            """, build=item.build_id, ids=ids)).all())
            if any(part.end > lengths.get(part.chunk_id, 0) for part in p.chunk_ranges):
                fail("INVALID_CHUNK_RANGES", 422)
        versions = {rank.index_version_id for rank in p.ranks if rank.index_version_id}
        if versions:
            found = (await self.query("""
                SELECT DISTINCT index_version_id FROM v5_index_version_resources
                 WHERE build_id=:build AND index_version_id=ANY(CAST(:ids AS uuid[]))
            """, build=item.build_id, ids=list(versions))).scalars()
            if set(found) != versions:
                fail("INVALID_RANK_VERSION", 422)

    async def finish(self, run, *, source=None, result=None, error_code=None):
        await self._owned(run)
        if await self._active(run) or source is not None and source not in get_args(Source):
            fail("INVALID_RUN_RESULT")
        status = "failed" if error_code else "completed"
        await self.query("""UPDATE v5_workflow_runs SET status=:status,source=:source,result=CAST(:result AS jsonb),
            error_code=:error,finished_at=clock_timestamp(),lease_until=NULL WHERE run_id=:run""",
                         run=run, status=status, source=source, result=encode(result), error=error_code)
        await append(self.db, run, "run." + status, source=source, error_code=error_code)
