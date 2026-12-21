"""Opt-in Native D. Association never changes Markdown or reorders source blocks."""
from .contracts import FIGURE_REV, FIGURE_STRATEGY_REV
from .figure_evidence import describe_image
from .figure_links import Relations
from .tables import TableNative, _Tables


class _Figures(_Tables):
    relation_class = Relations

    def __init__(self, source, size, owners, report):
        super().__init__(source, size, owners, report)
        self.relations = self.relation_class(self, report)

    def section_edges(self, boundaries):
        edges = set(super().section_edges(boundaries))
        rel = self.relations
        edges.update(rel.boundaries)
        for a, b in rel.packs:
            if any(a <= p < b for p in self.edges):
                continue
            if b - a <= self.size:
                edges.difference_update(e for e in tuple(edges) if a < e < b)
            edges.update((a, b))
        return sorted(edges)

    def metadata(self, start, end, reason):
        meta = super().metadata(start, end, reason)
        rel = self.relations
        if meta.get("retrieval_purpose") == "navigation":
            return meta
        captions = [c for offset, c in rel.captions.items() if start <= offset < end]
        if captions:
            meta["figure_captions"] = captions
        elif meta["structure_type"] == "caption":
            # Do not let the inherited short-pair heuristic override negative evidence.
            meta["structure_type"] = "unbound_caption"
        for link in meta.get("image_links", []):
            a, b = link["image_span"]
            describe_image(self.source, link)
            if page := rel.page(a, b):
                link["page"] = page
            ids = rel.by_image.get(a, [])
            if ids:
                link["captions"] = ids
                labels = [
                    rel.captions[p]["label"]
                    for p in ids
                    if not start <= p < end and "label" in rel.captions[p]
                ]
                if labels:
                    link["remote_labels"] = labels
        for ref in rel.refs:
            pos = ref["span"][0]
            if start <= pos < end:
                edge = ref
                table = meta.get("table_context")
                if table:
                    for cell in table["grid"]["cells"]:
                        if cell["span"][0] <= pos < cell["span"][1]:
                            edge = dict(ref, logical=cell["logical"], cell_span=cell["span"])
                            break
                meta.setdefault("figure_refs", []).append(edge)
        if meta.get("figure_refs") and meta["structure_type"] == "unbound_caption":
            meta["structure_type"] = "paragraph"
            meta["block_kinds"] = ["paragraph" if k == "caption" else k for k in meta["block_kinds"]]
            meta["sources"] = [s for s in meta["sources"] if s != "caption"]
        return meta


class FigureNative(TableNative):
    implementation_rev = FIGURE_REV
    strategy_rev = FIGURE_STRATEGY_REV
    layout_class = _Figures
