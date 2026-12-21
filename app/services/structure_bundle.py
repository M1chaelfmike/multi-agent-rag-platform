"""One immutable parse envelope per version, never repeated in chunk metadata."""
from bisect import bisect_right
from dataclasses import replace
from io import BytesIO
import json
import re
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from pydantic import TypeAdapter

from app.schemas.chat import GenerationOptions
from app.schemas.document_management import (
    CaptionOptions, DEFAULT_VLM_MAX_TOKENS, LEGACY_VLM_MAX_TOKENS, VlmMaxTokens,
)
from app.services.vlm_prompts import FIXED_CAPTION_PROMPTS
from app.services.document_structure import STRUCTURE_VERSION, normalize_markdown
from app.services import retrieval_text
from app.services.chunking.captions import CAPTION_REV
from app.services.chunking.contracts import (EVIDENCE_REVS, QUALITY_REV, QUALITY_STRATEGY_REV,
                                            SECTION_REV, SECTION_STRATEGY_REV, TABLE_REV, TABLE_STRATEGY_REV,
                                            FIGURE_REV, FIGURE_STRATEGY_REV, BUDGET_REV, BUDGET_STRATEGY_REV, REPAIR_REV, REPAIR_STRATEGY_REV,
                                            COMPACT_REV, COMPACT_STRATEGY_REV)

CAPTION_VERSION = "vlm-caption-v4"
RULES = dict(structure=STRUCTURE_VERSION, caption=CAPTION_VERSION, projection=retrieval_text.VERSION)
QUALITY_RULES = dict(RULES, caption=CAPTION_REV, projection=retrieval_text.QUALITY)
SECTION_RULES = dict(QUALITY_RULES, projection=retrieval_text.SECTION)
TABLE_RULES = dict(SECTION_RULES, projection=retrieval_text.TABLE)
FIGURE_RULES = dict(TABLE_RULES, projection=retrieval_text.FIGURE)
BUDGET_RULES = dict(FIGURE_RULES, projection=retrieval_text.BUDGET)
INSERTION = re.compile(r"\n\n> \*\*(?:Image description:|图片解读：)\*\* [^\n]*\S(?:\n> [^\n]*\S)*")


def prepare(raw, archive):
    normalized, report = normalize_markdown(raw, archive)
    summary = dict(version=STRUCTURE_VERSION, status=report["status"],
                   count=len(report["repairs"]), warnings=report["warnings"],
                   pages=sorted({r["page"] for r in report["repairs"] if r.get("page")}))
    stream = BytesIO()
    with ZipFile(stream, "w") as target:
        target.writestr(ZipInfo("base.md"), raw.encode(), compress_type=ZIP_DEFLATED)
        target.writestr(ZipInfo("layout.json"), json.dumps(report, ensure_ascii=False).encode(),
                        compress_type=ZIP_DEFLATED)
        if archive:
            target.writestr(ZipInfo("result.zip"), archive)
    return normalized, summary, stream.getvalue()


def extract(data, member):
    with ZipFile(BytesIO(data)) as bundle:
        return bundle.read(member)


def annotate(chunks, report, enhanced, *, appendix=False):
    """Translate caption insertions back to normalized offsets, then to original blocks."""
    starts, ends, removed = [], [], [0]
    for insertion in (() if appendix else INSERTION.finditer(enhanced)):
        starts.append(insertion.start())
        ends.append(insertion.end())
        removed.append(removed[-1] + len(insertion[0]))

    def offset(position):
        count = bisect_right(ends, position)
        if count < len(starts):
            position = min(position, starts[count])
        return position - removed[count]

    blocks = report["blocks"]
    boundaries = [b["end"] for b in blocks]
    result = []
    for chunk in chunks:
        a, b = offset(chunk.span["start"]), offset(chunk.span["end"])
        if chunk.metadata.get("vlm_source"):
            # Generated appendix coordinates stay distinct from the physical image page.
            a, b = chunk.metadata["vlm_source"]["image_span"]
        first = bisect_right(boundaries, max(a - 1, 0))
        sources = []
        for index in range(first, len(blocks)):
            block = blocks[index]
            if block["start"] >= b:
                break
            if block["end"] > a or a == b:
                sources.append(block)
        ranges = [[x["raw_start"], x["raw_end"]] for x in sources]
        if chunk.metadata.get("vlm_source"):
            result.append(replace(chunk, metadata=dict(chunk.metadata, image_raw_block_spans=ranges,
                pages=sorted({x["page"] for x in sources if x["page"]}), structure_version=report["version"])))
            continue
        metadata = dict(chunk.metadata, normalized_span=[a, b], raw_block_spans=ranges,
                        pages=sorted({x["page"] for x in sources if x["page"]}),
                        block_ids=[x["id"] for x in sources],
                        discontinuous=bool(chunk.metadata.get("attached_spans")) or any(
                            x["before"]+1 != y["before"] for x, y in zip(sources, sources[1:])),
                        structure_version=report["version"])
        result.append(replace(chunk, metadata=metadata))
    return tuple(result)


async def _layout(db, bundles, source):
    import asyncio
    from sqlalchemy import text
    from app.repositories import versions
    row = (await db.execute(text("""
        SELECT o.object_key,o.checksum,o.size,o.backend,
               a.snapshot->'compute'->'options'->>'structure_version' AS version,
               a.snapshot->'compute'->'options'->>'kind' AS kind
          FROM v5_markdown_versions m
          JOIN v5_artifacts a ON a.artifact_id=m.parse_id AND a.doc_id=m.doc_id
          JOIN stored_objects o ON (o.object_id,o.generation)=(a.object_id,a.generation)
         WHERE m.artifact_id=:markdown AND m.doc_id=:doc AND a.state='verified' AND o.state='live'
    """), dict(markdown=source.markdown_id, doc=source.doc_id))).one_or_none()
    if not row or not row.version:
        return None, None
    data, proof = await asyncio.to_thread(versions.read, bundles, row)
    proof.check()
    return json.loads(extract(data, "layout.json")), row.kind


async def annotate_build(db, bundles, source, chunks):
    report, _ = await _layout(db, bundles, source)
    return chunks if report is None else annotate(chunks, report, source.markdown)


async def quality_build(db, bundles, source, strategy, params):
    import asyncio
    report, kind = await _layout(db, bundles, source)
    if source.enhancement == CAPTION_REV and source.caption_manifest is None:
        raise ValueError("missing caption manifest")
    if source.caption_manifest is not None and source.enhancement != CAPTION_REV:
        raise ValueError("unexpected caption manifest")
    rows = await asyncio.to_thread(strategy.chunk, source.markdown, params, manifest=source.caption_manifest,
                                   mineru_layout=report if kind == "mineru" else None)
    # Every primary span precedes the appendix. Never regex-strip an authored quote.
    return rows if report is None else annotate(rows, report, source.markdown, appendix=True)


def quality_selection(rules, snapshot, *, before_chunk=False):
    """Check the frozen rules independently of current admission policy."""
    projection = rules.get("projection") if isinstance(rules, dict) else None
    quality = projection in retrieval_text.EVIDENCE_PROJECTIONS
    if projection == retrieval_text.BUDGET:
        expected, impl, revision = BUDGET_RULES, BUDGET_REV, BUDGET_STRATEGY_REV
        entry = snapshot.get("cdp_native") if isinstance(snapshot, dict) else None
        if isinstance(entry, dict) and entry.get("implementation_rev") == REPAIR_REV:
            impl, revision = REPAIR_REV, REPAIR_STRATEGY_REV
        elif isinstance(entry, dict) and entry.get("implementation_rev") == COMPACT_REV:
            impl, revision = COMPACT_REV, COMPACT_STRATEGY_REV
    elif projection == retrieval_text.FIGURE:
        expected, impl, revision = FIGURE_RULES, FIGURE_REV, FIGURE_STRATEGY_REV
    elif projection == retrieval_text.TABLE:
        expected, impl, revision = TABLE_RULES, TABLE_REV, TABLE_STRATEGY_REV
    elif projection == retrieval_text.SECTION:
        expected, impl, revision = SECTION_RULES, SECTION_REV, SECTION_STRATEGY_REV
    else:
        expected = QUALITY_RULES if quality else RULES
        impl, revision = QUALITY_REV, QUALITY_STRATEGY_REV
    if rules is not None and (not isinstance(rules, dict) or any(
            rules.get(k) != v for k, v in expected.items())):
        raise ValueError("unavailable document rules")
    if snapshot is not None and not isinstance(snapshot, dict):
        raise ValueError("invalid chunk snapshot")
    selected = {sid for sid, entry in (snapshot or {}).items()
                if isinstance(entry, dict) and entry.get("implementation_rev") in EVIDENCE_REVS}
    if quality:
        if before_chunk and snapshot is None and projection == retrieval_text.BUDGET:
            return True
        if (selected != {"cdp_native"} or len(snapshot) != 1
                or snapshot["cdp_native"]["implementation_rev"] != impl
                or snapshot["cdp_native"].get("strategy_revision") != revision):
            raise ValueError("incompatible quality snapshot")
    elif selected:
        raise ValueError("missing quality rules")
    return quality


_CAPTION_LIMIT = TypeAdapter(VlmMaxTokens)


def caption_max_tokens(rules):
    # Before this field was introduced the only possible request was 512.
    if not isinstance(rules, dict):
        raise ValueError("invalid caption rules")
    return _CAPTION_LIMIT.validate_python(rules.get("vlm_max_tokens", LEGACY_VLM_MAX_TOKENS))


CAPTION_TEMPERATURE = 0.1


def caption_generation(rules):
    limit = caption_max_tokens(rules)
    temperature = rules.get("vlm_temperature", CAPTION_TEMPERATURE)
    if type(temperature) not in (float, int):
        raise ValueError("invalid caption temperature")
    return GenerationOptions(max_tokens=limit, temperature=temperature, thinking=rules.get("vlm_thinking"))


def continued_caption(rules, request):
    current = caption_generation(rules)
    request = request or CaptionOptions()
    from app.services.vlm_caption_service import B4_PROMPT_VERSION
    prompt = request.vlm_prompt_version or rules.get("prompt") or B4_PROMPT_VERSION
    language = (FIXED_CAPTION_PROMPTS[prompt][0] if prompt in FIXED_CAPTION_PROMPTS
                else rules.get("language") or "auto")
    return dict(
        vlm_max_tokens=request.vlm_max_tokens or current.max_tokens,
        vlm_thinking=request.vlm_thinking or current.thinking,
        vlm_temperature=current.temperature, prompt=prompt, language=language,
    )


def require_native_job(details, *, before_chunk=False):
    """Gate execution and retries before touching source bytes or paid models."""
    from app.services.chunking.configuration import REGISTRY, execution_params
    if not isinstance(details, dict):
        raise ValueError("missing document snapshot")
    rules = details.get("document_rules")
    if not isinstance(rules, dict) or any(rules.get(k) != v for k, v in BUDGET_RULES.items()):
        raise ValueError("obsolete document rules")
    caption_generation(rules)
    if details.get("purpose") == "embedding_refresh":
        plan = details.get("refresh")
        builds = plan.get("builds") if isinstance(plan, dict) else None
        if (not isinstance(builds, list) or len(builds) != 1 or not isinstance(builds[0], dict)
                or builds[0].get("strategy_id") != "cdp_native"
                or builds[0].get("strategy_revision") != COMPACT_STRATEGY_REV):
            raise ValueError("obsolete refresh plan")
        return
    snapshot = details.get("chunk_snapshot")
    if before_chunk and snapshot is None:
        return
    if not isinstance(snapshot, dict) or set(snapshot) != {"cdp_native"}:
        raise ValueError("obsolete chunk snapshot")
    execution_params(REGISTRY.business_info(), snapshot["cdp_native"])


def parser_key(endpoint, backend, server):
    from app.services.document_pipeline_service import (
        FINAL_MARKDOWN_FORMAT_VERSION, RESULT_PROCESSOR_VERSION, PDF_TEXT_RECOVERY_VERSION,
    )
    return retrieval_text.digest(json.dumps([
        "mineru/auto", str(endpoint).rstrip("/"), backend, str(server or "").rstrip("/"),
        RESULT_PROCESSOR_VERSION, PDF_TEXT_RECOVERY_VERSION, FINAL_MARKDOWN_FORMAT_VERSION,
    ]))


# Apply these defaults only at admission. Missing fields in a persisted job
# still mean the original implicit wire, including the 512-token ceiling.
NEW_CAPTION_RULES = dict(prompt="G1-P1", vlm_max_tokens=DEFAULT_VLM_MAX_TOKENS,
                         vlm_thinking="disabled", vlm_temperature=CAPTION_TEMPERATURE)


async def accepted_rules(db, extension, *, refresh=False, caption: CaptionOptions | None = None,
                         inherited_caption=None):
    options = inherited_caption if inherited_caption is not None else continued_caption(NEW_CAPTION_RULES, caption)
    result = dict(BUDGET_RULES, **options)
    caption_generation(result)
    if extension == "pdf":
        from app.db.bootstrap_runtime import bootstrap_store
        if bootstrap_store().managed:
            from app.services.dynamic_configuration import get_dynamic_configuration
            key = "infrastructure.mineru"
            record = (await get_dynamic_configuration().resolve_many([key], db=db))[key]
            if not isinstance(record, Exception):
                cfg = record.settings
                result["parser"] = parser_key(cfg.endpoint, cfg.backend, cfg.vlm_server_url)
    return result
