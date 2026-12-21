"""K2 verifies source accounting without assigning derived material an index position."""
from dataclasses import replace
from hashlib import sha256

import pytest

from app.services.chunking.configuration import REGISTRY, fixed
from app.services.chunking.linked import validate_attachments
from app.services.retrieval_text import project


@pytest.fixture(params=("cdp_native", "recursive", "token_window"))
def split(request):
    name = request.param
    config = {
        "cdp_native": dict(max_chars=240, min_chars=20),
        "recursive": dict(chunk_size=240, overlap=10),
        "token_window": dict(**fixed(REGISTRY.info(name)), token_size=80, token_overlap=6),
    }[name]

    def checked(source, revision=None):
        chunks = REGISTRY.get(name, revision).chunk(source, config)
        if revision is None:
            validate_attachments(source, chunks)
            for chunk in chunks:
                assert chunk.metadata["implementation_rev"] == "s7.58k.2"
                if name == "token_window":
                    assert chunk.metadata["token_count"] <= 80
                else:
                    assert len(chunk.text) <= 240
        return chunks

    return checked


IMAGE = "![](images/" + "a" * 64 + ".png)"
VLM = "> **Image description:** A query moves through one encoder and then to a scorer."
DISCLOSURE = "<details>\n<summary>flowchart</summary>\n\n```mermaid\ngraph LR\n" + "A --> B\n" * 120 + "```\n</details>"


def test_derived_material_linked_once_and_historical_replay(split):
    source = "\n\n".join(("# 2 Model", IMAGE, VLM, DISCLOSURE, "Figure 3. Architecture", "A new paragraph."))
    chunks = split(source)
    owners = [c for c in chunks if c.metadata.get("attached_spans")]
    assert len(owners) == 1
    owner = owners[0]
    assert owner.metadata["discontinuous"] and owner.metadata["image_ids"] == ["a" * 64]
    attachment, = owner.metadata["attached_spans"]
    assert source[attachment["start"]:attachment["end"]] == DISCLOSURE
    assert attachment["sha256"] == sha256(DISCLOSURE.encode()).hexdigest()
    assert all("no_semantic_body" not in project(c.text, c.metadata)[1] for c in chunks)
    assert all("A --> B" not in c.text for c in chunks)
    assert sum(c.text.count("one encoder") for c in chunks) == 1
    for bad in ([], [attachment, attachment], [{**attachment, "sha256": "0" * 64}],
                [{**attachment, "end": len(source)}], [{**attachment, "image_id": "b" * 64}]):
        altered = list(chunks)
        altered[owner.seq] = replace(owner, metadata={**owner.metadata, "attached_spans": bad})
        with pytest.raises(ValueError):
            validate_attachments(source, altered)
    old = split(source, "s7.58k.1")
    assert all(c.metadata["implementation_rev"] == "s7.58k.1" for c in old)
    assert any("A --> B" in c.text for c in old)
    assert all("attached_spans" not in c.metadata for c in old)


def test_no_disclosure_without_figure_proof(split):
    source = "\n\n".join((IMAGE, VLM, "<details><summary>Sources</summary>Source A</details>",
                          "Author notes.", DISCLOSURE))
    chunks = split(source)
    assert all("attached_spans" not in c.metadata for c in chunks)
    assert any("Source A" in c.text for c in chunks)


def test_numbered_and_appendix_paths_need_an_active_parent(split):
    headings = ("2 Model", "2.1 Encoder", "2.1.3 Layers", "3.1 Missing", "Appendix B Notes", "B.1 Details")
    source = "\n\n".join(f"# {h}\n\n" + "Scoring and voting. " * 55 for h in headings)
    chunks = split(source)
    paths = [c.metadata["heading_path"] for c in chunks]
    assert list(headings[:3]) in paths
    assert ["3.1 Missing"] in paths
    assert list(headings[4:]) in paths
    assert not any(c.text.strip() in {"# " + h for h in headings} for c in chunks)


def test_citation_does_not_label_following_section_and_terms_survive(split):
    source = "# ACM Reference format:\n\nJ. Doe\n\n# 1 Overview\n\nDPR\n\n$$x=1$$\n\n" + "Examples. " * 40
    chunks = split(source)
    assert all("ACM Reference format:" not in c.metadata["heading_path"] for c in chunks)
    assert next(c for c in chunks if "DPR" in c.text).metadata["heading_path"] == ["1 Overview"]
    assert any("$$x=1$$" in c.text for c in chunks)


def test_attachment_separator_at_exact_window_end():
    prefix = IMAGE + "\n\n" + VLM
    source = prefix + "\n\n" + DISCLOSURE + "\n\nFigure 2. Direction"
    chunks = REGISTRY.get("recursive").chunk(source, dict(chunk_size=len(prefix)))
    validate_attachments(source, chunks)
    assert all(c.text.strip() for c in chunks)
