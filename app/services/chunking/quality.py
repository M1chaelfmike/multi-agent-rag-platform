"""Explicit S7.9-A Native revision. Historical Registry defaults remain frozen."""
import re

from app.services.chunk_processor import ChunkConfig
from .captions import digest, unpack
from .contracts import QUALITY_REV, QUALITY_STRATEGY_REV
from .linked import LinkedStructures, _GENERATED
from .native import CdpNativeStrategy
from .recursive import _analyze_source
from .structures import _CAPTION
from .table_context import cell_at, contexts

_CHART_DATA = re.compile(
    r"<details>\s*<summary>(?:chart|table|图表|表格)</summary>\s*\S.*</details>", re.S | re.I
)


def _managed(source, report, images):
    """Only an aligned chart block in a verified MinerU layout can attest a disclosure.

    The caller loads the layout from the immutable parse bundle. Never infer
    provenance from a user-authored image, VLM-looking quote or summary.
    """
    if not report or report.get("warnings") or not report.get("source"):
        return
    for block in report["blocks"]:
        if block["type"] != "chart" or not block.get("page") or not block.get("bbox"):
            continue
        start, end = block["start"], block["end"]
        image = images.get(start)
        if not image or not image.end < end <= len(source):
            continue
        a = image.end
        while a < end and source[a].isspace():
            a += 1
        close = re.search(r"(?i)</details\s*>", source[a:end])
        if not close:
            continue
        tail = source[a + close.end() : end].strip()
        if tail and not _CAPTION.fullmatch(tail):
            continue
        end = a + close.end()
        value = source[a:end]
        if not (_GENERATED.fullmatch(value) or _CHART_DATA.fullmatch(value)):
            continue
        if len(re.findall(r"(?i)</?details\b", value)) != 2:
            continue
        yield dict(
            kind="mineru",
            start=a,
            end=end,
            sha256=digest(value),
            image_id=image.image,
            image_span=[start, image.end],
            block_id=block["id"],
        )


class _EvidenceLayout(LinkedStructures):
    disclosures = staticmethod(_managed)

    def __init__(self, source, size, owners, report):
        layout = self.scan = _analyze_source(source)
        super().__init__(source, layout, infer_generated=False)
        self.size = size
        self.owners = owners
        self.image_regions = {r.start: r for r in self.regions if r.kind == "image"}
        self.attachments = {a["start"]: a for a in self.disclosures(source, report, self.image_regions)}
        self.edges = sorted(self.attachments)
        self.tables = [r for r in self.regions if r.kind in ("html_table", "table")]
        self.contexts = contexts(source, layout, self.tables)

    def section_edges(self, boundaries):
        edges = set(super().section_edges(boundaries))
        for item in self.contexts:
            start, end = item["span"]
            spans = [f["span"] for f in item["fields"]]
            a = min([start, *(x for x, _ in spans)])
            b = max([end, *(y for _, y in spans)])
            previous = max((edge for edge in edges if edge < a), default=a)
            if b - previous <= self.size and self.only_headings(previous, a):
                a = previous
            if b - a <= self.size:
                edges.difference_update(e for e in tuple(edges) if a < e < b)
                edges.update((a, b))
            else:
                # A heading attached to a large table would consume the row budget.
                edges.update((start, end))
        for attachment in self.attachments.values():
            edges.update((attachment["start"], attachment["end"]))
        return sorted(edges)

    def metadata(self, start, end, reason):
        meta = super().metadata(start, end, reason)
        meta["source_span"] = [start, end]
        meta["normalized_span"] = [start, end]
        for table, item in zip(self.tables, self.contexts):
            if start < table.end and table.start < end:
                meta["table_context"] = item
                if "table_header" in meta and meta["table_header"] != item["header"]:
                    meta.pop("table_header")
                break
        for pos, image in self.image_regions.items():
            if not start <= pos < end:
                continue
            link = dict(image_span=[pos, image.end], image_id=image.image)
            for table in self.tables:
                if table.start <= pos and image.end <= table.end:
                    link["table_span"] = [table.start, table.end]
                    link["physical_cell"] = cell_at(self.source, table, image)
                    break
            meta.setdefault("image_links", []).append(link)
            if pos in self.owners:
                self._attach(meta, self.owners[pos])
            for item in self.attachments.values():
                if item["image_span"][0] == pos:
                    self._attach(meta, item)
        return meta

    @staticmethod
    def _attach(meta, item):
        meta.setdefault("attached_spans", []).append(item)
        meta["discontinuous"] = True
        if item["kind"] not in meta["sources"]:
            meta["sources"].append(item["kind"])


def _validate(source, chunks, expected):
    """Account for every non-whitespace code point, including non-contiguous attachments."""
    cursor = 0
    ranges = []
    for seq, c in enumerate(chunks):
        a, b = c.span["start"], c.span["end"]
        if c.seq != seq or a < cursor or source[a:b] != c.text:
            raise ValueError("invalid evidence span")
        ranges.append((a, b))
        cursor = b
        for item in c.metadata.get("attached_spans", []):
            start, end = item["start"], item["end"]
            if (
                expected.pop(start, None) != item
                or not a <= item["image_span"][0] < b
                or item["image_id"] not in c.metadata["image_ids"]
                or digest(source[start:end]) != item["sha256"]
            ):
                raise ValueError("invalid evidence ownership")
            ranges.append((start, end))
    cursor = 0
    for start, end in sorted(ranges):
        if start < cursor or source[cursor:start].strip():
            raise ValueError("evidence gap or overlap")
        cursor = end
    if expected or source[cursor:].strip():
        raise ValueError("incomplete evidence")


class QualityNative(CdpNativeStrategy):
    implementation_rev = QUALITY_REV
    strategy_rev = QUALITY_STRATEGY_REV

    def chunk(self, markdown, config=None, *, manifest=None, mineru_layout=None):
        config = ChunkConfig(**self.normalize_config(config))
        source, owners = unpack(markdown, manifest)
        layout = _EvidenceLayout(source, config.max_chars, owners, mineru_layout)
        chunks = self._sections(source, config, structures=layout)
        expected = {a["start"]: a for a in [*owners.values(), *layout.attachments.values()]}
        _validate(markdown, chunks, expected)
        return chunks
