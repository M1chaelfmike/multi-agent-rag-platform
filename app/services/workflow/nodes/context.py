"""Read only the intervals from the revalidated plan, then build citation ranges."""

import json
from dataclasses import dataclass
from uuid import uuid4

from sqlalchemy import text

from app.schemas.workflow import Evidence
from app.services import retrieval_text
from app.services.chunking.contracts import COMPACT_REV

from ..algorithms.context import Chunk, Context, available_budget, build_context
from ..algorithms.neighbors import ChunkKey, Scope, plan_neighbors
from .. import caption_links, page_cards
from ..interfaces import Step, bind_passage
from ..native_evidence import native_notes
from .retrieval import Ranked, recheck
from .runtime import NodeContext, NodeError, messages


@dataclass(frozen=True)
class Prepared:
    ranked: Ranked
    context: Context
    scores: dict[int, float | None]


_SCOPE = """
    SELECT c.chunk_id,c.build_id,c.seq,c.text,c.span,c.metadata,c.sha,d.name
      FROM jsonb_to_recordset(CAST(:windows AS jsonb)) AS w(
           document_id uuid, source_version_id uuid, markdown_id uuid, build_id uuid,
           first_seq integer, last_seq integer, attachment jsonb, page jsonb)
      JOIN v5_documents d ON d.document_id=w.document_id AND d.state='active'
                         AND d.current_source_version_id=w.source_version_id
      JOIN v5_document_markdown_versions m ON m.document_id=d.document_id
                         AND m.source_version_id=w.source_version_id AND m.markdown_id=w.markdown_id
      JOIN v5_chunk_builds b ON b.doc_id=d.processing_doc_id AND b.markdown_id=m.markdown_id
                         AND b.build_id=w.build_id
      JOIN v5_artifacts a ON a.artifact_id=b.build_id AND a.doc_id=b.doc_id
                         AND a.kind='build' AND a.state='verified'
      JOIN v5_chunks c ON c.build_id=b.build_id
"""
_READ = text(_SCOPE + " WHERE c.seq BETWEEN w.first_seq AND w.last_seq ORDER BY c.build_id,c.seq")
_PAGES = text(_SCOPE + " WHERE c.metadata->'pages'=w.page ORDER BY c.build_id,c.seq")
_RELATED = text(_SCOPE + """
     WHERE (c.metadata->'vlm_source' @> w.attachment
         OR c.metadata->'deferred_vlm' @> jsonb_build_array(w.attachment))
""")


async def read_chunks(ctx, windows, plans, *, with_associations=False):
    """Keep the interval-only reader available for existing offline callers."""
    if not windows:
        return ([], [], set(), []) if with_associations else []
    scopes = {w.scope.build_id: w.scope for w in windows}
    intervals = [dict(document_id=str(w.scope.document_id), source_version_id=str(w.scope.source_version_id),
                      markdown_id=str(w.scope.markdown_id), build_id=str(w.scope.build_id),
                      first_seq=w.first, last_seq=w.last) for w in windows]
    hits = {k.chunk_id: k for w in windows for _, k in w.hits}
    pairs = []
    async with ctx.api.transaction():
        rows = (await ctx.api.db.execute(_READ, {"windows": json.dumps(intervals)})).mappings().all()
        unique = {row["chunk_id"]: row for row in rows}
        if any(k.chunk_id not in unique or unique[k.chunk_id]["seq"] != k.seq
               or unique[k.chunk_id]["build_id"] != k.scope.build_id for k in hits.values()):
            raise NodeError("RETRIEVAL_RESOURCE_CHANGED")
        wanted, missing = caption_links.requests(rows, hits) if with_associations else ({}, set())
        if wanted:
            lookups = [caption_links.lookup(scope, ref) for scope, ref in wanted]
            extra = (await ctx.api.db.execute(_RELATED, {"windows": json.dumps(lookups)})).mappings()
            for row in extra.all():
                unique.setdefault(row["chunk_id"], row)
        if with_associations and ctx.config.context.neighbors:
            requested = page_cards.requests(rows, hits, ctx.question)
            if requested:
                same_page = (await ctx.api.db.execute(_PAGES, {"windows": json.dumps(requested)})).mappings()
                for title, card in page_cards.match(same_page.all(), hits, ctx.question, ctx.config.context):
                    for row in (title, card):
                        unique.setdefault(row["chunk_id"], row)
                    pairs.append((title["chunk_id"], card["chunk_id"]))
    chunks = {}
    for row in unique.values():
        key = ChunkKey(scopes[row["build_id"]], row["seq"], row["chunk_id"])
        span, meta = row["span"], row["metadata"]
        exact = (span.get("unit") == "unicode_codepoint" and meta.get("text_mode") == "source_exact"
                 and span["end"] - span["start"] == len(row["text"]))
        notes = ()
        if meta.get("implementation_rev") == COMPACT_REV:
            snapshots = [r.artifact.snapshot for plan in plans for r in plan.resources
                         if r.build.build_id == key.scope.build_id]
            try:
                if not snapshots or not all(snapshots):
                    raise ValueError("missing delivery snapshot")
                notes = native_notes(row, snapshots[0])
                for other in snapshots[1:]:
                    retrieval_text.resolve(row, other)
            except (IndexError, KeyError, TypeError, ValueError) as exc:
                raise NodeError("RETRIEVAL_RESOURCE_CHANGED") from exc
            # V2 normalized spans refer to verified Markdown slices. Generated
            # attachments are identified separately, never merged as author text.
            exact = not (meta.get("vlm_source") or meta.get("generated_spans"))
        detached = (meta.get("implementation_rev") == COMPACT_REV
                    and ("vlm_source" in meta or meta.get("generated_by") == "vlm"))
        chunks[key.chunk_id] = Chunk(
            key, row["text"], span["start"] if exact else None, row["name"],
            tuple(meta.get("heading_path") or ()), tuple(meta.get("pages") or ()),
            notes, not retrieval_text.knowledge_candidate(meta),
            appendix_start=span["start"] if detached else None,
            image=meta.get("implementation_rev") == COMPACT_REV and bool(meta.get("image_links")),
        )
    intervals_only = [chunks[r["chunk_id"]] for r in rows]
    if not with_associations:
        return intervals_only
    groups = caption_links.resolve(unique.values(), chunks, wanted, missing) if wanted else []
    return intervals_only, groups, missing, [(chunks[a], chunks[b]) for a, b in pairs]


def generation_values(ctx, preview, draft=None, issues=(), *, coverage="sufficient"):
    intent = ctx.intent.model_dump(mode="json")
    intent["coverage"] = coverage
    return dict(query=ctx.question, intent=intent, context=preview,
                draft=draft or "", issues=list(issues))


def _anchor(candidate, ranked, position):
    key = candidate.key
    hit = candidate.queries[0].sources[0]
    provenance = candidate.provenance()
    provenance.rerank_rank = position if ranked.applied else None
    provenance.rerank_score = ranked.scores.get(key)
    return Evidence(evidence_id=uuid4(), document_id=key.scope.document_id,
                    source_version_id=key.scope.source_version_id, markdown_id=key.scope.markdown_id,
                    build_id=key.scope.build_id, chunk_id=key.chunk_id, seq=key.seq,
                    index_version_id=hit.index_version_id, kb_ids=list(hit.kb_ids), provenance=provenance)


def _allocation(context: Context, hits: set[ChunkKey], rendered_cost) -> dict:
    """Charge overlapping spans once, giving hits priority. Never persist body text."""
    def body_cost(keys=None):
        cost = 0
        for passage in context.passages:
            end = 0
            for part in passage.parts:
                if keys is not None and part.key not in keys:
                    continue
                begin = max(end, part.begin)
                if begin < part.end:
                    cost += rendered_cost(passage.body[begin:part.end])
                    end = part.end
        return cost

    core = body_cost(hits)
    related = body_cost(context.associations)
    total = body_cost()
    missing = {o.key for o in context.omissions if not o.offset}
    partial = {o.key for o in context.omissions if o.offset}
    return dict(
        hits_full=len(hits - partial - missing), hits_partial=len(hits & partial),
        hits_omitted=len(hits & missing),
        associations_selected=len(context.associations - missing),
        associations_partial=len(partial & context.associations),
        associations_omitted=len(missing & context.associations),
        association_chunks=[str(k.chunk_id) for k in sorted(context.associations - missing)],
        neighbors_selected=sum(p.hit_rank is None and p.key not in context.associations
                               for a in context.passages for p in a.parts),
        neighbors_partial=len(partial - hits - context.associations),
        neighbors_omitted=len(missing - hits - context.associations),
        core_body_cost=core, association_body_cost=related, neighbor_body_cost=total - core - related,
        # Includes separators, metadata and any non-additive tokenizer boundary effects.
        rendering_overhead=context.tokens - total,
    )


async def prepare(ctx: NodeContext, ranked: Ranked, *, research_state: dict | None = None) -> Step:
    await recheck(ctx, ranked.search)
    options = ctx.config.context
    counts = {}
    for plan in ranked.search.plans:
        for resource in plan.resources:
            build = resource.build
            scope = Scope(build.document_id, build.source_version_id, build.markdown_id, build.build_id)
            counts[scope] = build.chunk_count
    if any(c.key.scope not in counts for c in ranked.selected):
        raise NodeError("RETRIEVAL_RESOURCE_CHANGED")
    windows = plan_neighbors([c.key for c in ranked.selected], counts, options)
    rows, groups, missing, pairs = await read_chunks(ctx, windows, ranked.search.plans, with_associations=True)
    await recheck(ctx, ranked.search)
    key = "research" if research_state is not None else "generation"
    binding = ctx.snapshot.bindings[key]
    counter = ctx.counter or (lambda value: len(value.encode("utf-8")))
    values = (dict(query=ctx.question, state=research_state) if research_state is not None
              else generation_values(ctx, ""))
    system, business = messages(ctx, key, values)
    budget = available_budget(options, window_tokens=binding["context_tokens"],
                              system_tokens=counter(system.content), prompt_tokens=counter(business.content),
                              output_tokens=binding["parameters"]["max_tokens"] or 0, safety_tokens=64)

    def rendered_cost(value):
        # B1 substitutes JSON strings. Include escapes, labels, metadata and separators.
        return counter(json.dumps(value, ensure_ascii=False)[1:-1])

    context = build_context(windows, rows, rendered_cost, options, budget=budget,
                            comparison=getattr(ctx, "comparison", False),
                            caption_groups=groups, page_pairs=pairs, incomplete=missing)
    if ranked.selected and not context.passages:
        raise NodeError("CONTEXT_BUDGET_EXHAUSTED")
    raw_order = {key: i for i, key in enumerate(ranked.scores, 1)}
    anchors = {c.key: _anchor(c, ranked, raw_order.get(c.key)) for c in ranked.selected}
    evidence = tuple(bind_passage(p, anchors[p.anchor], list(ranked.selected)) for p in context.passages)
    scores = {p.ref: anchors[p.anchor].provenance.rerank_score for p in context.passages}
    return Step(resources=ctx.resources, data=Prepared(ranked, context, scores), evidence=evidence, display=dict(
        budget=budget, tokens=context.tokens, counter="injected" if ctx.counter else "utf8_bytes_estimate",
        counter_mode="external" if ctx.counter else "estimate",
        hits=len(ranked.selected), expanded=sum(len(w.expanded) for w in windows),
        **_allocation(context, set(anchors), rendered_cost),
        association_missing=[dict(chunk_id=str(k.chunk_id), reason="incomplete_mapping") for k in sorted(missing)],
        passages=len(evidence), omitted=[dict(chunk_id=str(o.key.chunk_id), offset=o.offset,
                                             association=o.key in context.associations,
                                             reason=o.reason, hit=o.key in anchors)
                                       for o in context.omissions]))
