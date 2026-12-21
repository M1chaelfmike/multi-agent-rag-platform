"""Read-only V5 actions. No model-generated identifiers, SQL or service selection."""
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import re
from types import MappingProxyType

from fastapi.encoders import jsonable_encoder
from sqlalchemy import func, select, text
from sqlalchemy.exc import SQLAlchemyError

from app.services.index_version_contract import IndexVersionError

from app.models.knowledge import KnowledgeBase
from app.services.document_access import DocumentAccessService
from app.services.document_management import DocumentService
from app.services.knowledge import Knowledge
from app.services.model_directory import business_choices
from app.services.provider_configuration import provider_operation
from app.services.retrieval_console import RetrievalConsoleService
from app.services.retrieval_execution import RetrievalUnavailable
from app.services.task_center import TaskCenterService
from .interfaces import Halt, Scope
from .matching import COMPARE, aliases, candidate, explicit_names, normalized, rank_documents
from .inventory import COUNTS
from .policies.intent import Intent
from .store import require_admin


@dataclass(frozen=True)
class Facts:
    action: str
    total: int
    items: list[dict]
    resources: tuple[dict, ...] = ()
    clarification: str | None = None

    def public(self):
        return jsonable_encoder(dict(action=self.action, total=self.total, items=self.items))

    def answer(self):
        if not self.total:
            return "当前授权范围内没有符合条件的记录。"
        lines = [f"共 {self.total} 条。"]
        for item in self.public()["items"]:
            lines.append(" · ".join(f"{k} {v}" for k, v in item.items() if v is not None))
        return "\n".join(lines)


def _match(names, rows, field):
    if not names:
        return rows, None
    selected = []
    for name in names:
        matches = [r for r in rows if r[field].strip().casefold() == name.strip().casefold()]
        if len(matches) != 1:
            return [], Scope(clarification="请提供更明确的名称或所属知识库。",
                             candidates=tuple(r[field] for r in matches[:10]))
        selected.append(matches[0])
    return selected, None


def _since(value):
    if not value:
        return None
    now = datetime.now(timezone(timedelta(hours=8)))
    if value in ("今天", "today"):
        return now.replace(hour=0, minute=0, second=0, microsecond=0)
    days = {"近一周": 7, "最近一周": 7, "过去一周": 7, "近一个月": 30}.get(value)
    if match := re.fullmatch(r"(?:最近|近|过去)\s*([1-9]\d{0,3})\s*天", value):
        days = int(match[1])
    if not days:
        raise ValueError("TIME_RANGE_UNRESOLVED")
    return now - timedelta(days=days)


def _filter(rows, intent, *, default="updated_at", keywords=False):
    since = _since(intent.time_range)
    key = intent.sort_by or default
    if since:
        rows = [r for r in rows if r[key if key != "name" else default] >= since]
    if keywords and intent.keywords:
        words = [word.casefold() for word in intent.keywords]
        rows = [r for r in rows if any(w in (r["name"] + " " + r.get("extension", "")).casefold() for w in words)]
    return sorted(rows, key=lambda r: r[key], reverse=(intent.sort_order or ("asc" if key == "name" else "desc")) == "desc")


async def _libraries(api, search=False):
    kb = KnowledgeBase
    predicate = api.policy.library_search() if search else api.policy.library_read()
    name = func.coalesce(func.nullif(kb.name, ""), kb.slug).label("name")
    return (await api.db.execute(select(kb.kb_id, name, kb.created_at, kb.updated_at)
            .where(predicate, ~kb.settings.has_key("internal_kind"), kb.state == "active")
            .order_by(kb.name, kb.kb_id))).mappings().all()


async def _catalogue(api, names, profile_key=None):
    from app.services.document_ai_read import MARKDOWN
    service = RetrievalConsoleService(api)
    if not names:
        return [], {}
    pairs = {}
    for kb, doc in await service.searchable_pairs(list(names), profile_key=profile_key):
        pairs.setdefault(doc, set()).add(kb)
    if not pairs:
        return [], {}
    rows = (await api.db.execute(text(f"""
        SELECT d.document_id,d.name,d.extension,d.created_at,d.updated_at,sv.filename,
               coalesce(e.fields->>'title',ai.result->>'title',d.name) title,
               ai.result->>'title' ai_title,
               coalesce(e.fields->>'description',ai.result->>'description','') description,
               coalesce(e.fields->'keywords',ai.result->'keywords','[]'::jsonb) keywords
          FROM v5_documents d
          JOIN v5_document_source_versions sv ON sv.source_version_id=d.current_source_version_id
          LEFT JOIN LATERAL ({MARKDOWN}) md ON true
          LEFT JOIN v5_document_ai_edits e ON e.document_id=d.document_id AND e.markdown_id=md.markdown_id
          LEFT JOIN LATERAL (
              SELECT r.result FROM v5_document_ai_runs r JOIN v5_document_update_jobs j USING(job_id)
               WHERE r.document_id=d.document_id AND r.markdown_id=md.markdown_id
                 AND r.result IS NOT NULL ORDER BY j.run_number DESC LIMIT 1
          ) ai ON true
         WHERE d.document_id=ANY(CAST(:ids AS uuid[])) AND d.state='active'
         ORDER BY d.name,d.document_id"""), {"ids": list(pairs)})).mappings().all()
    return rows, pairs


async def source_options(api, kind, q, limit, offset):
    require_admin(api)
    names = {r["kb_id"]: r["name"] for r in await _libraries(api, True)}
    rows, pairs = await _catalogue(api, names)
    needle = normalized(q)
    if kind == "only_kb":
        active = {k for group in pairs.values() for k in group}
        items = [dict(id=k, title=v) for k, v in names.items() if k in active and needle in normalized(v)]
    else:
        items = [dict(id=r["document_id"], title=r["title"], filename=r["filename"],
                      kb_names=sorted(names[k] for k in pairs[r["document_id"]]),
                      description=r["description"], keywords=r["keywords"])
                 for r in rows if not needle or any(needle in normalized(value) for value in
                     (*aliases(r), r["description"], *r["keywords"]))]
    return dict(items=items[offset:offset+limit], total=len(items))


async def freeze_scope(api, source, profile_key):
    names = {r["kb_id"]: r["name"] for r in await _libraries(api, True)}
    if source.kind == "only_kb":
        names = {k: v for k, v in names.items() if k in source.ids}
    rows, pairs = await _catalogue(api, names, profile_key)
    if source.kind == "only_kb":
        labels = {k: names[k] for group in pairs.values() for k in group}
    else:
        labels = {r["document_id"]: r["filename"] for r in rows}
    if not set(source.ids) <= labels.keys():
        return None
    return dict(**source.model_dump(mode="json"), labels=[labels[i] for i in source.ids])


def _named(names, rows, pairs, libraries):
    chosen = {}
    for name in names:
        matches = [r for r in rows if normalized(name) in {normalized(a) for a in aliases(r)}]
        if len(matches) != 1:
            refs, labels = [], []
            for r in matches[:10]:
                doc = r["document_id"]
                labels.append(f"{r['name']}（{'、'.join(sorted(libraries[k] for k in pairs[doc]))}）")
                refs.extend(dict(kb_id=k, document_id=doc, search=True) for k in pairs[doc])
            return [], Scope(resources=tuple(refs), candidates=tuple(labels),
                             clarification="请核对文件名、标题或所属知识库，或直接指定可检索的文档。")
        chosen[matches[0]["document_id"]] = matches[0]
    return list(chosen.values()), None


async def resolve_scope(api, intent: Intent, *, select_recent=False, agent_selection=None,
                        source=None, question=None, profile_key=None):
    """Intersect live grants, published resources, manual selection and explicit targets."""
    require_admin(api)
    unavailable = Scope(clarification="指定资料不可检索或与当前范围冲突，请重新选择。")
    manual = source is not None and source.kind == "only_documents"
    libraries = source is not None and source.kind == "only_kb"
    async with api.transaction(share_identity=True):
        visible = await _libraries(api, True)
        if libraries:
            visible = [r for r in visible if r["kb_id"] in source.ids]
            if len(visible) != len(source.ids):
                return unavailable
        if agent_selection is not None:
            kbs, problem = agent_selection.libraries(intent, visible, _match)
        else:
            kbs, problem = _match(intent.kb_names, visible, "name")
        if problem:
            return problem
        names = {row["kb_id"]: row["name"] for row in kbs}
        if not names:
            return Scope(clarification="当前没有可用于检索的知识库。")
        rows, pairs = await _catalogue(api, names, profile_key)
        if libraries and not set(source.ids) <= {k for group in pairs.values() for k in group}:
            return unavailable
        text = normalized(question or "")
        mentioned = {a for r in rows for a in aliases(r)
                     if len(normalized(a)) >= 6 and normalized(a) in text}
        if manual:
            by_id = {r["document_id"]: r for r in rows}
            if not set(source.ids) <= by_id.keys():
                return unavailable
            rows = [by_id[i] for i in source.ids]
        literal = explicit_names(question or "", rows)
        if literal is None:
            return unavailable
        targets = list(literal) + sorted(mentioned)
        for name in intent.document_names:
            if (not question or name in literal or any(normalized(name) == normalized(a) for r in rows for a in aliases(r))
                    or re.search(r"\.[a-zA-Z]{2,5}$", name) or intent.source == "only_documents" and not agent_selection):
                targets.append(name)
        if targets:
            rows, problem = _named(targets, rows, pairs, names)
            if problem:
                return problem
        if not manual and not targets and (select_recent or intent.time_range):
            try:
                rows = _filter(rows, intent, default="created_at")
            except ValueError:
                return Scope(clarification="请明确时间范围，例如最近 7 天。")
        try:
            hints = rank_documents(rows, [question or "", *intent.keywords])
        except (TypeError, ValueError):
            hints = ()
        if targets or manual:
            hints = tuple(candidate(r, ["exact" if targets else "selected"]) for r in rows)
        elif agent_selection is not None and (agent_selection.by_time or intent.time_range):
            rows, problem = agent_selection.choose(rows, intent)
            if problem:
                return problem
        elif agent_selection is not None and hints:
            order = {m["document_id"]: i for i, m in enumerate(hints)}
            rows = sorted((r for r in rows if str(r["document_id"]) in order),
                          key=lambda r: order[str(r["document_id"])])
        elif select_recent and (agent_selection or intent.time_range or intent.sort_by or intent.limit):
            rows = rows[:intent.limit or 3]
        if not rows or (intent.intent == "document_compare" and len(rows) < 2):
            return Scope(clarification="请明确要分析的授权文档及所属知识库。")
        ids = tuple(r["document_id"] for r in rows)
        refs = tuple(dict(kb_id=k, document_id=d, search=True) for d in ids for k in sorted(pairs[d]))
        if not refs or {r["document_id"] for r in refs} != set(ids):
            raise Halt("SCOPE_CHANGED")
        comparison = bool((manual or targets or select_recent and (not agent_selection or agent_selection.by_time))
                          and len(ids) > 1
                          and (intent.intent == "document_compare" or COMPARE.search(question or "")))
        return Scope(tuple(dict.fromkeys(r["kb_id"] for r in refs)), ids, refs,
                     tuple(r["name"] for r in rows) if select_recent or targets or manual else (),
                     matches=hints, comparison=comparison, catalogue=tuple(rows))


async def _documents(api, intent, source=None):
    async with api.transaction(share_identity=True):
        kbs, problem = _match(intent.kb_names, await _libraries(api), "name")
        if problem:
            return Facts(intent.action, 0, [], clarification=problem.clarification)
        allowed = [r["kb_id"] for r in kbs]
        if source and source.kind == "only_kb":
            allowed = [k for k in allowed if k in source.ids]
        rows = (await api.db.execute(text("""SELECT d.document_id,d.name,d.extension,d.created_at,
            d.updated_at,d.size_bytes,d.latest_source_revision,l.kb_id FROM v5_documents d
            LEFT JOIN v5_document_kb_links l ON l.document_id=d.document_id AND l.state='active'
              AND l.kb_id=ANY(CAST(:allowed AS uuid[]))
            WHERE d.state='active' AND (l.kb_id IS NOT NULL OR :global_view)
            ORDER BY d.document_id,l.kb_id"""), dict(allowed=allowed,
                global_view=api.actor.role == "SUPER_ADMIN" and not intent.kb_names and not source))).mappings()
        access = DocumentAccessService(api)
        visible = {}
        for r in rows:
            doc = r["document_id"]
            if source and source.kind == "only_documents" and doc not in source.ids:
                continue
            if doc not in visible and await access.can_view_document(doc, r["kb_id"]):
                visible[doc] = r
    rows, problem = _match(intent.document_names, list(visible.values()), "name")
    if problem:
        return Facts(intent.action, 0, [], clarification=problem.clarification)
    rows = _filter(rows, intent, keywords=True)
    if intent.action in ("detail", "status", "versions") and len(rows) != 1:
        return Facts(intent.action, 0, [], clarification="请指定一份文档。")
    refs = tuple(dict(kb_id=r["kb_id"], document_id=r["document_id"]) for r in rows)
    items = []
    for r in rows[:intent.limit or 20] if intent.action != "count" else ():
        item = dict(name=r["name"], revision=r["latest_source_revision"], updated_at=r["updated_at"])
        service = DocumentService(api, None)
        if intent.action in ("detail", "status"):
            detail = await service.detail(r["document_id"])
            item.update(status=detail.status, size_bytes=detail.size_bytes, extension=detail.extension)
            if intent.action == "status":
                item["processing"] = [dict(chunker=c.chunker_id, status=c.status) for c in detail.matrix.cells]
        if intent.action == "versions":
            sources = await service.source_versions(r["document_id"])
            markdown = await service.markdown_versions(r["document_id"])
            item.update(source_revisions=[s.revision for s in sources],
                        markdown=[dict(source_revision=m.source_revision, kind=m.kind) for m in markdown])
        items.append(item)
    return Facts(intent.action, len(rows), items, refs)


async def _kb(api, intent):
    if intent.document_names:
        return Facts(intent.action, 0, [], clarification="请指定知识库查询条件。")
    if intent.action == "documents":
        return await _documents(api, intent)
    async with api.transaction(share_identity=True):
        rows, problem = _match(intent.kb_names, await _libraries(api), "name")
        if problem:
            return Facts(intent.action, 0, [], clarification="当前可见范围内未能唯一匹配该知识库，请核对名称。")
        rows = _filter(rows, intent, keywords=True)
        if intent.action in COUNTS:
            page = rows[:intent.limit or 20]
            items = [dict(name=row["name"]) for row in page]
            refs = [dict(kb_id=row["kb_id"]) for row in rows]
            access = DocumentAccessService(api)
            for field in COUNTS[intent.action]:
                search = field == "searchable_document_count"
                groups = await access.document_inventory([r["kb_id"] for r in page], search=search)
                for row, item in zip(page, items):
                    kb = row["kb_id"]
                    ids = groups.get(kb, ())
                    item[field] = len(ids)
                    refs.extend(dict(kb_id=kb, document_id=doc, inventory=True, search=search) for doc in ids)
            return Facts(intent.action, len(rows), items, tuple(refs))
    items = []
    for row in rows[:intent.limit or 20] if intent.action != "count" else ():
        item = dict(name=row["name"])
        if intent.action == "detail":
            kb = await Knowledge(api).read(row["kb_id"])
            item.update(visibility=kb.visibility, document_count=kb.document_count, updated_at=kb.updated_at)
        items.append(item)
    return Facts(intent.action, len(rows), items, tuple(dict(kb_id=r["kb_id"]) for r in rows))


async def _tasks(api, intent):
    if intent.action == "status" and not intent.document_names:
        return Facts(intent.action, 0, [], clarification="请提供要查询的任务对应的文档名称。")
    async with api.transaction(share_identity=True):
        service = TaskCenterService(api)
        page = await service.list_chains(limit=100, status="failed" if intent.action == "failed" else None,
                                         date_from=_since(intent.time_range))
        rows = list(page["items"])
        while len(rows) < page["total"]:
            more = await service.list_chains(limit=100, offset=len(rows),
                status="failed" if intent.action == "failed" else None, date_from=_since(intent.time_range))
            if not more["items"] or more["total"] != page["total"]:
                raise Halt("SCOPE_CHANGED")
            rows.extend(more["items"])
        kbs, problem = _match(intent.kb_names, await _libraries(api), "name")
        if problem:
            return Facts(intent.action, 0, [], clarification=problem.clarification)
        allowed = {k["kb_id"] for k in kbs}
        access = DocumentAccessService(api)
        rows = [r for r in rows if r["latest_run"] and
                (not intent.kb_names or r["context_kb_id"] in allowed) and
                await access.can_view_document(r["document_id"], r["context_kb_id"])]
    # One document can have several processing chains across source revisions.
    docs = {r["document_id"]: r for r in rows}
    selected, problem = _match(intent.document_names, list(docs.values()), "document_name")
    if problem:
        return Facts(intent.action, 0, [], clarification=problem.clarification)
    ids = {r["document_id"] for r in selected}
    rows = _filter([dict(r, name=r["document_name"], created_at=r["uploaded_at"])
                    for r in rows if r["document_id"] in ids], intent, keywords=True)
    refs = tuple(dict(document_id=r["document_id"], kb_id=r["context_kb_id"], task=True) for r in rows)
    items = [dict(name=r["document_name"], version=r["source_version_label"], status=r["status"],
                  updated_at=r["updated_at"]) for r in rows[:intent.limit or 20]]
    return Facts(intent.action, len(rows), [] if intent.action == "count" else items, refs)


async def _models(api, intent):
    if intent.kb_names or intent.document_names or intent.time_range:
        return Facts(intent.action, 0, [], clarification="请明确要查询的模型名称或能力。")
    async with api.transaction(share_identity=True):
        async with provider_operation(db=api.db, fresh=True) as settings:
            choices = await business_choices(api.db, settings)
    items = [dict(name=m["display_name"], capability=m["purpose"]) for m in choices
             if not intent.keywords or any(w.casefold() in (m["display_name"] + " " + m["purpose"]).casefold()
                                           for w in intent.keywords)]
    return Facts(intent.action, len(items), items[:intent.limit or 20])


REGISTRY = MappingProxyType({
    (kind, action): service
    for kind, service, actions in (
        ("kb_query", _kb, ("list", "count", "detail", *COUNTS, "documents")),
        ("document_query", _documents, ("list", "count", "detail", "search", "status", "versions")),
        ("task_query", _tasks, ("list", "count", "status", "failed")),
        ("model_query", _models, ("list", "capabilities")),
    )
    for action in actions
})


async def query(api, intent: Intent, source=None):
    require_admin(api)
    tool = REGISTRY.get((intent.intent, intent.action))
    if tool is None:
        raise Halt("ACTION_NOT_ALLOWED")
    try:
        _since(intent.time_range)
    except ValueError:
        return Facts(intent.action, 0, [], clarification="请明确时间范围，例如最近 7 天。")
    try:
        if source and (tool is _documents or tool is _kb and intent.action == "documents"):
            return await _documents(api, intent, source)
        return await tool(api, intent)
    except (SQLAlchemyError, IndexVersionError, RetrievalUnavailable) as exc:
        if intent.intent != "kb_query":
            raise
        raise Halt("INVENTORY_UNAVAILABLE") from exc
