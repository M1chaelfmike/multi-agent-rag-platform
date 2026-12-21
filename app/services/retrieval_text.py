"""Versioned document input. Queries never pass through this module."""
from functools import lru_cache
from hashlib import sha256
from html import unescape
import re

from app.services.chunking.contracts import QUALITY_REV, SECTION_REV, TABLE_REV, FIGURE_REV, BUDGET_REV, REPAIR_REV, COMPACT_REV

VERSION = "retrieval/1"
QUALITY = "retrieval/2"
SECTION = "retrieval/3"
TABLE = "retrieval/4"
FIGURE = "retrieval/5"
BUDGET = "retrieval/6"
SECTION_PROJECTIONS = (SECTION, TABLE, FIGURE, BUDGET)
EVIDENCE_PROJECTIONS = (QUALITY, *SECTION_PROJECTIONS)
LEGACY = "identity/utf8"
PARAMETERS = {"context": "B", "heading_limit": 96, "derived": "quarantine"}
IMAGE = re.compile(r"!\[([^\]\n]*)\]\((?:[^()\n]|\([^()\n]*\))*\)")
FILE = r"(?:[0-9a-f]{64}|[0-9a-f-]{32,36})\.(?:jpe?g|png|webp|gif|svg)"
ASSET = re.compile(
    rf"(?i)(?:https?://[^\s/()]+)?(?:/api/v1/assets/)?(?:documents/[0-9a-f]{{32}}/[0-9a-f]{{32}}/)?"
    rf"(?:images/)?{FILE}(?:\?[^\s)]*)?|(?:https?://[^\s/()]+)?/api/v1/assets/[^\s)]*"
)
EDGE = re.compile(
    r"(?i)^(?:[0-9a-f]{0,32}/){0,2}(?:images/)?[0-9a-f]{0,64}\.(?:jpe?g|png|webp)\)"
    r"|^(?:[a-z0-9.:/]+/)?(?:assets/)?documents/[0-9a-f/]+/images/[0-9a-f.]+\w*\)"
    r"|!\[[^\]\n]*\]\((?:https?://|/api/|images/)[^\s)]*$"
)
CAPTION = re.compile(r"(?m)^> *\*\*(?:Image description:|图片解读(?:（AI 生成，待核验）)?：|图片说明)\*\*[:： ]*")
CODE = re.compile(r"(?ms)^([\x60~]{3,})[^\n]*\n(.*?)^\1[ \t]*$|\x60([^\x60\n]+)\x60")
TAG = re.compile(r"(?is)</?(table|thead|tbody|tfoot|tr|td|th|p|div|span|strong|em|sup|sub|b|i|br|details|summary|img|a|li|ul|ol|figure|figcaption|caption|code|pre|h[1-6])\b[^>]*>")
DERIVED = re.compile(r"(?is)<details\b[^>]*>\s*<summary>[^<]*(?:chart|table|mermaid|图表|表格)[^<]*</summary>.*?</details>")


def parameters(version):
    if version == BUDGET:
        return {**parameters(FIGURE), "window": "structural", "overlap": "forced_only"}
    if version == FIGURE:
        return {**parameters(TABLE), "figures": 1, "attribute_limit": 64}
    if version == TABLE:
        return {**parameters(SECTION), "logical_tables": 1}
    if version == SECTION:
        return {**parameters(QUALITY), "heading_policy": "leaf-first", "navigation": "separate"}
    if version == QUALITY:
        return {**PARAMETERS, "derived": "verified-attachments", "table_context": 1}
    if version == VERSION:
        return PARAMETERS.copy()
    raise ValueError("unsupported retrieval projection")


def knowledge_candidate(metadata):
    return not (projection_for(metadata) in SECTION_PROJECTIONS and metadata.get("retrieval_purpose") == "navigation")


def projection_for(metadata):
    if (metadata or {}).get("implementation_rev") in (BUDGET_REV, REPAIR_REV, COMPACT_REV):
        return BUDGET
    if (metadata or {}).get("implementation_rev") == FIGURE_REV:
        return FIGURE
    if (metadata or {}).get("implementation_rev") == TABLE_REV:
        return TABLE
    if (metadata or {}).get("implementation_rev") == SECTION_REV:
        return SECTION
    return QUALITY if (metadata or {}).get("implementation_rev") == QUALITY_REV else VERSION


def _tag(match):
    tag = match[1].lower()
    if tag in ("th", "td"):
        if match[0].startswith("</"):
            return " | "
        spans = re.findall(r"""(?i)(rowspan|colspan)\s*=\s*["']?(\d+)""", match[0])
        return "".join(f"[{k}={v}] " for k, v in spans)
    if tag == "img":
        alt = re.search(r"""(?i)\balt=["']([^"']+)""", match[0])
        return alt[1] if alt else ""
    return "\n" if tag in ("tr", "p", "div", "br", "li", "summary") else ""


def _prose(text):
    text = IMAGE.sub(r"\1", text)
    text = re.sub(r"(?is)<(script|style)\b[^>]*>.*?</\1>", "", text)
    text = TAG.sub(_tag, text)
    text = re.sub(r"(?m)^[ \t]{0,3}(?:#{1,6}|>)[ \t]+", "", text)
    text = re.sub(r"(?m)^\s*\|?(?: *:?-{3,}:? *\|)+ *:?-*:?\s*$", "", text)
    return unescape(re.sub(r"(\*\*|__)([^\n]+?)\1", r"\2", text))


def project(body, metadata=None, *, context="B", title=None, _context_parts=None):
    """Return text and warnings, preserving a one-to-one evidence row."""
    if context not in ("A", "B", "C"):
        raise ValueError("unknown projection context")
    meta = metadata or {}
    warnings = []
    value = body
    budget = projection_for(meta) == BUDGET
    figures = budget or projection_for(meta) == FIGURE
    if budget and meta.get("vlm_source"):
        from .chunking.budget_native import generated_projection
        return generated_projection(body, meta), ["vlm_unverified"]
    edits = [(a, b, "") for a, b in meta.get("exclude_spans", [])]
    if figures and meta.get("image_links"):
        from app.services.chunking.figure_evidence import image_edits
        markers = list(image_edits(body, meta, meta["source_span"][0]))
        edits = [e for e in edits if not any(e[0] < b and a < e[1] for a, b, _ in markers)]
        edits.extend(markers)
    for a, b, origin in meta.get("generated_spans", []):
        if origin == "mineru" and meta.get("image_ids"):
            edits.append((a, b, ""))
            if "mineru_derived_unverified" not in warnings:
                warnings.append("mineru_derived_unverified")
        elif origin == "vlm" and not CAPTION.match(body[a:b]):
            edits.append((a, a, "[VLM · 待核验] "))
            warnings.append("vlm_unverified")
    for start, end, replacement in sorted(edits, reverse=True):
        if not 0 <= start <= end <= len(body):
            raise ValueError("invalid asset span")
        value = value[:start] + replacement + value[end:]
    quality = projection_for(meta) in EVIDENCE_PROJECTIONS
    if budget and meta.get("link_spans"):
        from .chunking.budget_native import compact_links
        value = compact_links(value)
    value = EDGE.sub("", value)
    # S7.9 excludes attested attachments at the evidence boundary. Ordinary
    # details, even ones with a chart-like summary, are authored content.
    value, removed = (value, 0) if quality else DERIVED.subn("", value)
    if (removed or meta.get("generated_by") == "mineru") and "mineru_derived_unverified" not in warnings:
        warnings.append("mineru_derived_unverified")
    if figures:
        # A text label alone does not authenticate the writer or the generator.
        value, quotes = CAPTION.subn(lambda m: "[来源未核验] " + m[0], value)
        if quotes:
            warnings.append("unverified_quote")
        captions = 0
    else:
        value, captions = CAPTION.subn("[VLM · 待核验] ", value)
    if (captions or meta.get("generated_by") == "vlm") and "vlm_unverified" not in warnings:
        warnings.append("vlm_unverified")
        if not captions:
            value = "[VLM · 待核验] " + value
    sections = []
    cursor = 0
    for match in CODE.finditer(value):
        sections.extend((_prose(value[cursor:match.start()]), match[2] or match[3] or ""))
        cursor = match.end()
    sections.append(_prose(value[cursor:]))
    if meta.get("code_fence"):
        value = re.sub(r"(?m)^[ \t]*(?:\x60{3,}|~{3,})[^\n]*$", "", value)
    else:
        value = "".join(sections)
    value = ASSET.sub("", value)
    value = re.sub(r"\n{3,}", "\n\n", value).strip()
    if meta.get("generated_by") == "mineru" and not removed and value:
        value = "[MinerU · 待核验] " + value
    table = meta.get("table_context") if quality else None
    if table and (figures or projection_for(meta) == TABLE) and table.get("grid"):
        from app.services.chunking.tables import render_table
        value = render_table(body, meta, context, value)
        warnings.extend(table["grid"]["diagnostics"])
    header = table["header"] if table else meta.get("table_header")
    fragment = meta.get("table_fragment")
    if fragment and "mineru_derived_unverified" not in warnings:
        note = "续" if fragment.get("continuation") else ""
        value = f"[原表第{fragment['row']}行 · 第{fragment['cell']}单元格{note}] " + value
    if header and header not in body and (not fragment or table) and "mineru_derived_unverified" not in warnings:
        value = ASSET.sub("", _prose(header)).strip() + "\n" + value
    if not value.strip(" \r\n\t|#*>-"):
        warnings.append("no_semantic_body")
        value = "[图表原件 · 需查看原文]" if ("![" in body or removed or meta.get("image_ids")) else "[原文结构片段]"
    if quality:
        if table:
            a, b = meta["source_span"]
            extra = [ASSET.sub("", _prose(f["text"])).strip() for f in table["fields"]
                     if not (a <= f["span"][0] and f["span"][1] <= b)]
            value = "\n".join([*extra, value])
        for item in meta.get("attached_spans", []):
            if item["kind"] == "mineru":
                warnings.append("mineru_derived_unverified")
                continue
            link = next(link for link in meta["image_links"] if link["image_span"] == item["image_span"])
            cell = link.get("physical_cell")
            where = f" · 第{cell['row']}行第{cell['cell']}格" if cell else ""
            if figures:
                where += f" · 系统图片@{link['image_span'][0]}"
            caption = ASSET.sub("", IMAGE.sub(r"\1", item["text"]))
            value += f"\n[VLM · 待核验{where}] " + caption.replace("\n", "\n> ")
            warnings.append("vlm_unverified")
    prefix = [title] if context == "C" and title else []
    if context != "A":
        prefix.extend(meta.get("heading_path") or [])
    lines = []
    heading_limit = meta.get("prefix_chars", PARAMETERS["heading_limit"]) if budget else PARAMETERS["heading_limit"]
    bounded = context == "B" and projection_for(meta) in SECTION_PROJECTIONS
    for heading in reversed(prefix) if bounded else prefix:
        clean = ASSET.sub("", _prose(heading)).strip()
        if (meta.get("implementation_rev") == COMPACT_REV
                and meta.get("merge_decision") == "appendix_first_child" and clean in value.splitlines()):
            continue
        if (figures or projection_for(meta) == TABLE) and table and clean in value.splitlines():
            continue
        if clean and clean not in lines and not value.startswith(clean):
            if context == "B" and sum(map(len, lines)) + len(clean) > heading_limit:
                remaining = heading_limit - sum(map(len, lines))
                if not bounded or remaining < 8:
                    continue
                # Shorten only the synthetic prefix. The complete source and path stay intact.
                half = remaining // 2
                clean = clean[:half] + "…" + clean[-(remaining - half - 1):]
                warnings.append("heading_prefix_compacted")
            lines.append(clean)
    if bounded:
        lines.reverse()
    if budget and meta.get("caption_source", {}).get("label"):
        lines.append("[图注续片 " + meta["caption_source"]["label"] + "]")
    if budget and _context_parts is not None:
        _context_parts.extend(lines)
        if table:
            _context_parts.extend(extra)
            grid = table["grid"]
            for path in grid["headers"]:
                _context_parts.extend(h["text"] for h in path if not a <= h["span"][0] < b)
            for row in grid["row_titles"].values():
                _context_parts.extend(h["text"] for h in row if not a <= h["span"][0] < b)
    if budget and meta.get("overlap"):
        lines.append("[上段重叠] " + meta["overlap"]["text"])
    return "\n".join([*lines, value]), warnings


def digest(value):
    return sha256(value.encode("utf8")).hexdigest()


def measure_input(body, value, *, target=None, seq=None, limits=None):
    from app.services.projection_budget import Limits, measure
    if limits is None:
        from app.services import embedding_real_contract as contract
        limits = Limits(contract.MODEL, contract.REVISION, contract.MODEL_MAX_INPUT_TOKENS, 32768)
    return measure(body, value, tokenizer(), limits, target=target, seq=seq)


def _input_metadata(chunk):
    meta = getattr(chunk, "metadata_json", None)
    if meta is not None:
        return meta
    # Only the opt-in revision accepts pure strategy outputs as embedding rows.
    candidate = getattr(chunk, "metadata", None)
    return candidate if isinstance(candidate, dict) and projection_for(candidate) in EVIDENCE_PROJECTIONS else {}


def inputs(chunks, version=VERSION):
    if version not in (VERSION, LEGACY, *EVIDENCE_PROJECTIONS):
        raise ValueError("unsupported retrieval projection")
    texts = []
    for chunk in chunks:
        if sha256(chunk.text.encode()).digest() != chunk.sha:
            raise ValueError("chunk hash mismatch")
        meta = _input_metadata(chunk)
        if (VERSION if version == LEGACY else version) != projection_for(meta):
            raise ValueError("chunk/projection revision mismatch")
        value = chunk.text if version == LEGACY else project(chunk.text, meta)[0]
        if version in EVIDENCE_PROJECTIONS:
            measured = measure_input(chunk.text, value, target=meta.get("token_size"), seq=chunk.seq)
            if version == BUDGET:
                if measured["retrieval_tokens"] > meta["max_tokens"]:
                    from .projection_budget import BudgetExceeded
                    raise BudgetExceeded("PROJECTION_LIMIT", measured)
                if measured["retrieval_tokens"] != meta["projection_tokens"]:
                    raise ValueError("inconsistent projection length")
        if (not value.strip() or len(value.encode()) > 32768
                or any(ord(c) < 32 and c not in "\t\n\r" for c in value)):
            raise ValueError("invalid retrieval input budget")
        texts.append(value)
    return texts


def bind(source, chunks, version):
    if version == LEGACY:
        if any(projection_for(_input_metadata(c)) in EVIDENCE_PROJECTIONS for c in chunks):
            raise ValueError("chunk/projection revision mismatch")
        return
    texts = inputs(chunks, version)
    source["projection"] = dict(version=version, parameters=parameters(version))
    for item, value in zip(source["ordered_chunk_identity"], texts, strict=True):
        item["input_sha256"] = digest(value)


def version_of(snapshot):
    projection = snapshot["compute"]["source"].get("projection")
    if projection is None:
        return LEGACY
    for version in (VERSION, *EVIDENCE_PROJECTIONS):
        if projection == dict(version=version, parameters=parameters(version)):
            return version
    raise ValueError("unsupported retrieval projection")


def resolve(chunk, snapshot):
    """Read a selected embedding's verified input, or preview without an embedding."""
    if digest(chunk["text"]) != bytes(chunk["sha"]).hex():
        raise ValueError("corrupt chunk")
    expected = projection_for(chunk.get("metadata"))
    version = version_of(snapshot) if snapshot is not None else expected
    if (VERSION if version == LEGACY else version) != expected:
        raise ValueError("chunk/projection revision mismatch")
    if version == LEGACY:
        value, warnings = chunk["text"], []
    else:
        value, warnings = project(chunk["text"], chunk.get("metadata"))
    if snapshot is not None:
        source = snapshot["compute"]["source"]
        item = source["ordered_chunk_identity"][chunk["seq"]]
        if (source["chunk_build_id"] != str(chunk["build_id"]) or item["seq"] != chunk["seq"]
                or item["chunk_id"] != str(chunk["chunk_id"]) or item["sha256"] != digest(chunk["text"])
                or item.get("input_sha256" if version != LEGACY else "sha256") != digest(value)):
            raise ValueError("projection mismatch")
    return value, version, warnings


@lru_cache(maxsize=1)
def tokenizer():
    from app.services.chunking.tokenizer import load_offline_tokenizer
    return load_offline_tokenizer()


def detail(chunk, snapshot=None, embedding_id=None):
    from app.services.chunking.contracts import TokenizerUnavailableError
    result = dict(embedding_id=embedding_id, status="unavailable", retrieval_text=None,
                  retrieval_text_hash=None, projection_version=None, char_count=None,
                  byte_count=None, token_count=None, token_source=None, parameters={},
                  body_tokens=None, retrieval_tokens=None,
                  warnings=[], content_verified=digest(chunk["text"]) == bytes(chunk["sha"]).hex())
    try:
        if embedding_id and not snapshot:
            return result
        value, version, warnings = resolve(chunk, snapshot)
    except (ValueError, IndexError, TypeError, KeyError, AttributeError):
        return result
    result.update(status="verified" if snapshot else "preview", retrieval_text=value,
                  retrieval_text_hash=digest(value), projection_version=version,
                  char_count=len(value), byte_count=len(value.encode()), warnings=warnings,
                  parameters=parameters(version) if version != LEGACY else {})
    try:
        body_tokens = len(tokenizer().encode(chunk["text"]))
        retrieval_tokens = body_tokens if value == chunk["text"] else len(tokenizer().encode(value))
        result.update(body_tokens=body_tokens, retrieval_tokens=retrieval_tokens,
                      token_count=retrieval_tokens, token_source="Qwen3-Embedding-0.6B (offline)")
    except (TokenizerUnavailableError, RuntimeError):
        pass
    return result


def rerank(chunk, artifact):
    # Historical identity inputs keep their original semantics for verification,
    # but display URLs should never be forwarded to the reranker.
    snapshot = getattr(artifact, "snapshot", None)
    if snapshot and snapshot.get("compute", {}).get("source", {}).get("projection"):
        return resolve(chunk, snapshot)[0]
    return project(chunk["text"], chunk.get("metadata"))[0]


def recover_evidence(row, snapshot=None):
    """For a delivery-checked v5_chunks mapping only. No storage or access decisions."""
    value, version, warnings = resolve(row, snapshot)
    meta = row["metadata"]
    if meta.get("implementation_rev") == COMPACT_REV:
        from .chunking.compact_native import restore_headings
        meta = dict(meta, heading_sources=restore_headings(meta))
    attachments = meta.get("attached_spans", [])
    heading = meta.get("heading_path", [])
    context, context_warnings = project(row["text"], meta, context="C")
    table = meta.get("table_context")
    if table:
        a, b = meta["source_span"]
        if (any(f["span"][0] < a or f["span"][1] > b for f in table["fields"])
                or table["header"] and table["header"] not in row["text"]):
            context = "[含关联表格上下文，原文范围见证据引用]\n" + context
    if any(a["kind"] == "mineru" for a in attachments):
        context += "\n[MinerU · 未核验附件，未作为原始事实引用]"
    extra = {}
    if version == BUDGET:
        extra = {k: meta[k] for k in ("overlap", "deferred_vlm", "vlm_source", "split", "caption_source") if k in meta}
        if "vlm_source" in meta:
            extra["derived_text"] = row["text"]
    return dict(chunk_id=row["chunk_id"], build_id=row["build_id"], seq=row["seq"], **extra,
                sha256=bytes(row["sha"]).hex(), span=row["span"], evidence_text="" if "vlm_source" in extra else row["text"],
                retrieval_text=value, projection_version=version, context_text=context,
                heading_path=heading, pages=meta.get("pages", []), table=meta.get("table_context"),
                **({key: meta.get(key) for key in ("heading_sources", "structure_type", "retrieval_purpose",
                                                    "toc_confidence", "toc_span")} if version in SECTION_PROJECTIONS else {}),
                images=meta.get("image_links", []), attachments=attachments,
                generated_spans=meta.get("generated_spans", []),
                raw_block_spans=meta.get("raw_block_spans", []), normalized_span=meta.get("normalized_span"),
                warnings=sorted(set(warnings+context_warnings)))


def current(snapshot, *, strategy_revision=None):
    try:
        implementation = (strategy_revision or "").removeprefix("1+")
        expected = projection_for({"implementation_rev": implementation})
        return version_of(snapshot) == expected
    except (LookupError, TypeError, ValueError, AttributeError):
        return False
