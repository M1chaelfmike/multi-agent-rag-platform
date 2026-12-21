"""Reauthorize the inputs of derived outputs at delivery, including replay."""
from hashlib import sha256
from uuid import UUID

from sqlalchemy import select, text

from app.models.knowledge import KnowledgeBase
from app.services.document_access import DocumentAccessService
from app.services.task_center import TaskCenterService
from app.services.retrieval_console import RetrievalConsoleService
from app.services.retrieval_execution import RetrievalUnavailable
from .native_evidence import native_notes
from .store import Store, fail

USAGE = """
    SELECT count(c.attempt_id) AS attempts, count(DISTINCT c.logical_id) AS logical_calls,
           sum(c.input_tokens) AS input_tokens,sum(c.output_tokens) AS output_tokens,
           sum(c.cached_input_tokens) AS cached_input_tokens,sum(c.reasoning_tokens) AS reasoning_tokens,
           sum(c.total_tokens) AS total_tokens,
           count(*) FILTER (WHERE c.retry_count>0) AS retry_count,
           count(*) FILTER (WHERE c.total_tokens IS NULL) AS missing_usage
    FROM model_calls c JOIN v5_workflow_node_executions n ON n.execution_id::text=c.agent_node_id
"""


async def check_evidence(api, items):
    if not items:
        return
    service = RetrievalConsoleService(api)
    kb_ids = list({kb for item in items for kb in item["kb_ids"]})
    try:
        kbs = await service._authorized_kbs(kb_ids)
        documents = await service._authorized_documents(kb_ids, {k: v["name"] for k, v in kbs.items()})
    except RetrievalUnavailable:
        fail("RUN_RESOURCES_UNAVAILABLE", 404)
    allowed = {doc.document_id: doc for doc in documents}
    for item in items:
        doc = allowed.get(item["document_id"])
        if not doc or not set(item["kb_ids"]).issubset(doc.kb_ids):
            fail("RUN_RESOURCES_UNAVAILABLE", 404)
        if not await api.db.scalar(text("""
            SELECT EXISTS(SELECT FROM v5_chunks c JOIN v5_chunk_builds b ON b.build_id=c.build_id
              JOIN v5_document_markdown_versions m ON m.markdown_id=b.markdown_id
              JOIN v5_index_version_resources r ON r.doc_id=b.doc_id AND r.build_id=b.build_id
              JOIN v5_artifacts a ON a.artifact_id=b.build_id AND a.state='verified'
             WHERE c.chunk_id=:chunk_id AND c.seq=:seq AND b.build_id=:build_id
               AND b.doc_id=:doc AND b.markdown_id=:markdown_id AND m.document_id=:document_id
               AND m.source_version_id=:source_version_id AND r.index_version_id=:index_version_id)
        """), dict(item, doc=doc.processing_doc_id)):
            fail("RUN_RESOURCES_UNAVAILABLE", 404)


async def check_resources(api, resources):
    """Check every contributing source again before sending, replaying or delivering."""
    access = DocumentAccessService(api)
    kb_ids = {UUID(str(r["kb_id"])) for r in resources if r.get("kb_id")}
    if kb_ids:
        found = set((await api.db.execute(select(KnowledgeBase.kb_id).where(
            KnowledgeBase.kb_id.in_(kb_ids), api.policy.library_read()))).scalars())
        if found != kb_ids:
            fail("RUN_RESOURCES_UNAVAILABLE", 404)
    tasks = {UUID(str(r["document_id"])) for r in resources if r.get("task")}
    if tasks:
        service = TaskCenterService(api)
        condition, params = await service._authorized_document_ids_sql(*await service._require_admin_role())
        found = await api.db.scalar(text(f"""SELECT count(*) FROM v5_documents d
            WHERE d.document_id=ANY(CAST(:ids AS uuid[])) AND ({condition})"""), dict(params, ids=list(tasks)))
        if found != len(tasks):
            fail("RUN_RESOURCES_UNAVAILABLE", 404)
    for search in (False, True):
        expected = {(UUID(str(r["kb_id"])), UUID(str(r["document_id"]))) for r in resources
                    if r.get("inventory") and bool(r.get("search")) == search}
        if expected:
            groups = await access.document_inventory(list({kb for kb, _ in expected}), search=search)
            if not expected.issubset({(kb, doc) for kb, docs in groups.items() for doc in docs}):
                fail("RUN_RESOURCES_UNAVAILABLE", 404)
    searches = [r for r in resources if r.get("search") and not r.get("inventory")]
    if searches:
        service = RetrievalConsoleService(api)
        ids = list({UUID(str(r["kb_id"])) for r in searches})
        try:
            kbs = await service._authorized_kbs(ids)
            docs = await service._authorized_documents(ids, {k: v["name"] for k, v in kbs.items()})
        except RetrievalUnavailable:
            fail("RUN_RESOURCES_UNAVAILABLE", 404)
        pairs = {(str(d.document_id), str(k)) for d in docs for k in d.kb_ids}
        if any((str(r["document_id"]), str(r["kb_id"])) not in pairs for r in searches):
            fail("RUN_RESOURCES_UNAVAILABLE", 404)
    for dep in resources:
        if not dep.get("document_id") or dep.get("search") or dep.get("inventory"):
            continue
        kb = UUID(str(dep["kb_id"])) if dep.get("kb_id") else None
        if not await access.can_view_document(UUID(str(dep["document_id"])), kb):
            fail("RUN_RESOURCES_UNAVAILABLE", 404)


class History(Store):
    async def authorized(self, run, *, details=False):
        row = await self.run(run, details=details)
        if details and (row.get("snapshot") or {}).get("source_scope"):
            from app.schemas.workflow import FrozenScope
            from .tools import _libraries
            selected = FrozenScope.model_validate(row["snapshot"]["source_scope"])
            names = {r["kb_id"]: r["name"] for r in await _libraries(self.api, True)}
            permitted = set(names)
            if selected.kind == "only_documents":
                docs = await RetrievalConsoleService(self.api)._authorized_documents(list(names), names)
                permitted = {d.document_id for d in docs}
            if not set(selected.ids) <= permitted:
                fail("RUN_RESOURCES_UNAVAILABLE", 404)
        evidence = (await self.query("SELECT * FROM v5_workflow_evidence WHERE run_id=:run",
                                     run=run)).mappings().all()
        await check_evidence(self.api, evidence)
        # Read-only system tools register every contributing KB/document on their node.
        dependencies = (await self.query("""
            SELECT DISTINCT resource FROM v5_workflow_node_executions n,
            LATERAL jsonb_array_elements(coalesce(n.input_data->'resources','[]'::jsonb)
                                   || coalesce(n.output_data->'resources','[]'::jsonb)) resource
            WHERE run_id=:run
        """, run=run)).scalars()
        await check_resources(self.api, dependencies.all())
        return row, evidence

    async def verify_current(self, run, refs):
        # At delivery, require the precise current source and publication. History still
        # uses the authorized immutable build, even after a legitimate subsequent switch.
        valid = await self.db.scalar(text("""
            SELECT count(*) FROM v5_workflow_evidence e
            JOIN v5_documents d ON d.document_id=e.document_id AND d.state='active'
                                 AND d.current_source_version_id=e.source_version_id
            WHERE e.run_id=:run AND e.ref=ANY(CAST(:refs AS integer[])) AND EXISTS (
                SELECT FROM v5_index_current_versions v WHERE v.index_version_id=e.index_version_id
            ) AND NOT EXISTS (
                SELECT FROM jsonb_array_elements(e.provenance->'ranks') rank
                WHERE rank->>'lexical_projection_id' IS NOT NULL AND NOT EXISTS (
                    SELECT FROM v5_lexical_projections p
                    WHERE p.projection_id=CAST(rank->>'lexical_projection_id' AS uuid) AND p.published
                )
            )
        """), {"run": run, "refs": refs})
        if valid != len(refs):
            fail("RUN_RESOURCES_UNAVAILABLE", 404)

    async def detail(self, run):
        row, _ = await self.authorized(run, details=True)
        result = row["result"]
        if (row["status"] == "completed" and row["source"] == "RAG" and isinstance(result, dict)
                and result.get("answer_execution_id")):
            answer = await self.db.scalar(text("""
                SELECT output_data->'data'->>'draft' FROM v5_workflow_node_executions
                WHERE run_id=:run AND execution_id=:id AND node_key='generation'
                  AND status='completed' AND round_no=:round
            """), dict(run=run, id=UUID(result["answer_execution_id"]), round=result["round_no"]))
            if not answer:
                fail("WORKFLOW_ANSWER_UNAVAILABLE", 404)
            if result.get("inventory"):
                answer = result["inventory"] + "\n\n" + answer
            if result.get("missing_documents"):
                answer += "\n\n以下资料缺少可核实引用，未能完成完整对比：" + "、".join(result["missing_documents"])
            result = dict(result, answer=answer)
        return dict(row, result=result, usage=await self.usage(run))

    async def usage(self, run, execution=None):
        if execution is None:
            saved = await self.db.scalar(text("SELECT usage_summary FROM v5_workflow_runs WHERE run_id=:run"),
                                         {"run": run})
            if saved is not None:
                return saved
        return (await self.query(USAGE + """
            WHERE n.run_id=:run AND (CAST(:id AS uuid) IS NULL OR n.execution_id=:id)
        """, run=run, id=execution)).mappings().one()

    async def nodes(self, run, execution=None):
        await self.authorized(run)
        extra = ",input_data->'data' AS inputs,output_data->'data' AS outputs" if execution else ""
        rows = (await self.query(f"""
            SELECT execution_id,node_key,round_no,status,started_at,finished_at,reason,
                   CASE WHEN node_key IN ('orchestrator','research','analysis')
                        THEN (input_data->'data') - 'question' END AS agent,
                   coalesce((output_data->>'monotonic_ms')::bigint,
                            round(extract(epoch from (finished_at-started_at))*1000)::bigint) AS elapsed_ms {extra}
            FROM v5_workflow_node_executions n WHERE run_id=:run
            AND (CAST(:id AS uuid) IS NULL OR execution_id=:id)
            ORDER BY (SELECT min(e.seq) FROM v5_workflow_events e
                       WHERE e.run_id=n.run_id AND e.execution_id=n.execution_id),
                     started_at,execution_id
        """, run=run, id=execution)).mappings().all()
        if not execution:
            return rows
        if not rows:
            fail("NODE_NOT_FOUND", 404)
        calls = (await self.query("""
            SELECT attempt_id,logical_id,provider_id,model_id,model_name,purpose,called_at,success,
                   latency_ms,ttft_ms,retry_count,input_tokens,cached_input_tokens,output_tokens,
                   reasoning_tokens,total_tokens,estimated,error_code
            FROM model_calls WHERE agent_node_id=:id ORDER BY called_at,attempt_id
        """, id=str(execution))).mappings().all()
        return dict(rows[0], calls=calls, usage=await self.usage(run, execution))

    async def citation(self, run, ref):
        _, evidence = await self.authorized(run)
        item = next((e for e in evidence if e["ref"] == ref), None)
        if not item:
            fail("EVIDENCE_NOT_FOUND", 404)
        ids = {item["chunk_id"], *(UUID(x) for x in item["provenance"].get("merged_chunks", []))}
        rows = (await self.query("""SELECT chunk_id,seq,text,build_id,sha,span,metadata,metadata->'pages' AS pages,
            metadata->'heading_path' AS heading_path FROM v5_chunks
            WHERE build_id=:build AND chunk_id=ANY(CAST(:ids AS uuid[])) ORDER BY seq""",
                                   build=item["build_id"], ids=list(ids))).mappings().all()
        if len(rows) != len(ids):
            fail("EVIDENCE_NOT_FOUND", 404)
        chunks = [{k: row[k] for k in ("chunk_id", "seq", "text", "pages", "heading_path")} for row in rows]
        by_id = {str(row["chunk_id"]): (row, chunk) for row, chunk in zip(rows, chunks)}
        lengths = {str(c["chunk_id"]): len(c["text"]) for c in chunks}
        for part in item["provenance"].get("chunk_ranges", []):
            if not 0 <= part["start"] < part["end"] <= lengths.get(part["chunk_id"], 0):
                fail("EVIDENCE_NOT_FOUND", 404)
            if part.get("notes_sha256"):
                row, chunk = by_id[part["chunk_id"]]
                try:
                    notes = native_notes(row, None)
                except (IndexError, KeyError, TypeError, ValueError):
                    fail("EVIDENCE_NOT_FOUND", 404)
                if sha256("\n".join(notes).encode()).hexdigest() != part["notes_sha256"]:
                    fail("EVIDENCE_NOT_FOUND", 404)
                chunk["notes"] = list(notes)
        # authorized() checked every KB/document pair and the exact historic build above.
        names = (await self.query("""SELECT d.name AS document_name, k.name AS kb_name
            FROM v5_documents d CROSS JOIN v5_knowledge_bases k
            WHERE d.document_id=:doc AND k.kb_id=ANY(CAST(:ids AS uuid[])) ORDER BY k.name""",
                                  doc=item["document_id"], ids=item["kb_ids"])).mappings().all()
        from app.services.document_ai_read import version_titles
        titles = await version_titles(self.api.db, [item])
        return dict(item, chunks=chunks, display_title=titles.get((item["document_id"], item["markdown_id"])),
                    document_name=names[0]["document_name"] if names else None,
                    kb_names=[n["kb_name"] for n in names if n["kb_name"]])

    async def events(self, run, after):
        row, _ = await self.authorized(run)
        if after < row["pruned_through"]:
            fail("EVENT_CURSOR_EXPIRED", 410)
        if after > row["last_seq"]:
            fail("EVENT_CURSOR_AHEAD")
        rows = (await self.query("""
            SELECT e.run_id,e.seq,e.kind,e.execution_id,e.created_at,e.payload,n.node_key,n.round_no
            FROM v5_workflow_events e LEFT JOIN v5_workflow_node_executions n
              ON n.run_id=e.run_id AND n.execution_id=e.execution_id
            WHERE e.run_id=:run AND e.seq>:after AND e.seq<=:last ORDER BY e.seq LIMIT 100
        """, run=run, after=after, last=row["last_seq"])).mappings().all()
        return row, rows
