from uuid import uuid4

import pytest

from app.services import retrieval_text as rt
from app.services.chunking import configuration as cfg
from app.services.chunking.contracts import COMPACT_REV
from app.services.workflow.native_evidence import native_notes
from tests.fixtures.s79e_markdown import inputs_e


@pytest.mark.parametrize("case", ["vlm", "table_vlm"])
def test_native_notes_are_checked_against_the_actual_embedding_and_historical_row(case):
    markdown, options = inputs_e(case)
    params = cfg.accept(cfg.defaults())["cdp_native"]["params"]
    chunks = cfg.REGISTRY.get("cdp_native", COMPACT_REV).chunk(markdown, params, **options)
    build = uuid4()
    rows = [dict(chunk_id=uuid4(), build_id=build, seq=c.seq, text=c.text,
                 sha=c.sha, span=c.span, metadata=c.metadata) for c in chunks]
    source = dict(chunk_build_id=str(build), ordered_chunk_identity=[
        dict(chunk_id=str(r["chunk_id"]), seq=r["seq"], sha256=r["sha"].hex()) for r in rows])
    rt.bind(source, chunks, rt.BUDGET)
    snapshot = {"compute": {"source": source}}
    evidence = []
    for row in rows:
        notes = native_notes(row, snapshot)
        assert native_notes(row, None) == notes
        evidence.extend(notes)
    assert any("VLM" in note and "待核验" in note for note in evidence)
    with pytest.raises(ValueError, match="native evidence span"):
        native_notes(dict(rows[0], span={**rows[0]["span"], "end": -1}), snapshot)
    with pytest.raises(ValueError, match="corrupt chunk"):
        native_notes(dict(rows[0], sha=b"0" * 32), snapshot)
    source["ordered_chunk_identity"][0]["input_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="projection mismatch"):
        native_notes(rows[0], snapshot)
