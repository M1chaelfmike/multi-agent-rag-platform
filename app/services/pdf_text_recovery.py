from __future__ import annotations

import difflib
import json
import re
from pathlib import Path
from typing import Any


PDF_TEXT_RECOVERY_VERSION = "1.0"
REPLACEMENT_CHAR = "\ufffd"


def _write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(path.name + ".tmp")
    temp_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temp_path.replace(path)


def _compact_with_positions(value: str) -> tuple[str, list[int]]:
    """Remove whitespace while retaining offsets into the original string."""
    compact: list[str] = []
    positions: list[int] = []

    for index, char in enumerate(value):
        if not char.isspace():
            compact.append(char)
            positions.append(index)

    return "".join(compact), positions


def _align_span_text(
    mineru_text: str,
    pdf_text: str,
) -> tuple[str | None, list[dict[str, Any]]]:
    """
    Recover only replacement-character runs that align exactly with PDF text.

    Whitespace is ignored during alignment because PDF text extraction may omit
    a space around a mathematical glyph. All non-damaged characters must still
    match exactly. Each damaged run must map to exactly one Unicode code point.
    """
    expected, expected_positions = _compact_with_positions(mineru_text)
    source, source_positions = _compact_with_positions(pdf_text)

    if REPLACEMENT_CHAR not in expected:
        return mineru_text, []

    matcher = difflib.SequenceMatcher(
        a=expected,
        b=source,
        autojunk=False,
    )

    replacements: list[dict[str, Any]] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue

        expected_part = expected[i1:i2]
        source_part = source[j1:j2]

        # The only accepted mismatch is one or more MinerU replacement
        # characters being replaced by exactly one real PDF Unicode character.
        if (
            tag != "replace"
            or not expected_part
            or set(expected_part) != {REPLACEMENT_CHAR}
            or len(source_part) != 1
            or source_part == REPLACEMENT_CHAR
            or not source_part.isprintable()
        ):
            return None, []

        original_start = expected_positions[i1]
        original_end = expected_positions[i2 - 1] + 1

        # Do not consume whitespace or any other character around the damaged
        # run. This keeps the original Markdown spacing unchanged.
        if set(mineru_text[original_start:original_end]) != {REPLACEMENT_CHAR}:
            return None, []

        replacement_char = source_part
        replacements.append(
            {
                "start": original_start,
                "end": original_end,
                "original": mineru_text[original_start:original_end],
                "replacement": replacement_char,
            }
        )

    if not replacements:
        return None, []

    recovered = mineru_text
    for item in reversed(replacements):
        recovered = (
            recovered[: item["start"]]
            + item["replacement"]
            + recovered[item["end"] :]
        )

    return recovered, replacements


def _extract_pdf_text_in_bbox(
    page: Any,
    bbox: list[float] | tuple[float, ...],
    page_size: list[float] | tuple[float, ...] | None,
) -> str:
    """Extract PDF characters whose centers fall inside a MinerU span bbox."""
    import fitz  # PyMuPDF is installed with the MinerU environment.

    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return ""

    target = fitz.Rect(*(float(value) for value in bbox))
    if target.is_empty or not all(
        value == value and abs(value) != float("inf")
        for value in target
    ):
        return ""

    if (
        isinstance(page_size, (list, tuple))
        and len(page_size) == 2
        and float(page_size[0]) > 0
        and float(page_size[1]) > 0
    ):
        scale_x = page.rect.width / float(page_size[0])
        scale_y = page.rect.height / float(page_size[1])
        target = fitz.Rect(
            target.x0 * scale_x,
            target.y0 * scale_y,
            target.x1 * scale_x,
            target.y1 * scale_y,
        )

    raw = page.get_text("rawdict")
    extracted: list[str] = []

    # Keep PyMuPDF's native block/line/span/character order. Sorting individual
    # glyphs by their y coordinate can incorrectly move raised math symbols.
    for block in raw.get("blocks", []):
        if block.get("type", 0) != 0:
            continue

        for line in block.get("lines", []):
            for span in line.get("spans", []):
                for char_info in span.get("chars", []):
                    char = char_info.get("c", "")
                    char_bbox = char_info.get("bbox")

                    if not char or not char_bbox:
                        continue

                    char_rect = fitz.Rect(char_bbox)
                    center_x = (char_rect.x0 + char_rect.x1) / 2
                    center_y = (char_rect.y0 + char_rect.y1) / 2

                    tolerance = 0.5
                    if (
                        target.x0 - tolerance <= center_x <= target.x1 + tolerance
                        and target.y0 - tolerance <= center_y <= target.y1 + tolerance
                    ):
                        extracted.append(char)

    return "".join(extracted)


def _walk_damaged_spans(value: Any):
    """Yield span dictionaries containing replacement characters."""
    if isinstance(value, dict):
        content = value.get("content")
        if (
            isinstance(content, str)
            and REPLACEMENT_CHAR in content
            and isinstance(value.get("bbox"), (list, tuple))
        ):
            yield value

        for child in value.values():
            yield from _walk_damaged_spans(child)

    elif isinstance(value, list):
        for child in value:
            yield from _walk_damaged_spans(child)


def _count_replacement_runs(value: str) -> list[str]:
    return re.findall(r"\ufffd+", value)


def recover_markdown_from_pdf(
    pdf_path: Path,
    markdown_path: Path,
    middle_json_path: Path | None,
    recovery_manifest_path: Path,
) -> dict[str, Any]:
    """
    Create a recovered Markdown sidecar using text and coordinates from the
    original PDF. The original MinerU Markdown and JSON are never overwritten.
    """
    original_markdown = markdown_path.read_text(encoding="utf-8")
    original_runs = _count_replacement_runs(original_markdown)
    original_chars = original_markdown.count(REPLACEMENT_CHAR)

    base_result: dict[str, Any] = {
        "version": PDF_TEXT_RECOVERY_VERSION,
        "method": "pymupdf_rawdict_bbox_sequence_alignment",
        "source_pdf": pdf_path.name,
        "source_markdown": markdown_path.name,
        "recovered_markdown": None,
        "original_replacement_chars": original_chars,
        "original_replacement_runs": len(original_runs),
        "recovered_runs": 0,
        "unresolved_runs": len(original_runs),
        "remaining_replacement_chars": original_chars,
        "markdown_run_count_matches": False,
        "span_results": [],
    }

    if not original_runs:
        base_result.update(
            {
                "status": "no_damage",
                "unresolved_runs": 0,
                "remaining_replacement_chars": 0,
                "markdown_run_count_matches": True,
            }
        )
        _write_json_atomic(recovery_manifest_path, base_result)
        return base_result

    if not pdf_path.is_file():
        base_result["status"] = "skipped_pdf_missing"
        base_result["error"] = f"Source PDF not found: {pdf_path}"
        _write_json_atomic(recovery_manifest_path, base_result)
        return base_result

    if middle_json_path is None or not middle_json_path.is_file():
        base_result["status"] = "skipped_middle_json_missing"
        base_result["error"] = "MinerU middle JSON was not found."
        _write_json_atomic(recovery_manifest_path, base_result)
        return base_result

    try:
        import fitz
    except ImportError:
        base_result["status"] = "skipped_pymupdf_missing"
        base_result["error"] = "PyMuPDF (fitz) is not installed."
        _write_json_atomic(recovery_manifest_path, base_result)
        return base_result

    try:
        middle = json.loads(middle_json_path.read_text(encoding="utf-8"))
        pdf_info = middle.get("pdf_info")
        if not isinstance(pdf_info, list):
            raise ValueError("Invalid MinerU middle JSON: pdf_info is missing.")

        pdf_document = fitz.open(str(pdf_path))
    except Exception as exc:
        base_result["status"] = "skipped_source_read_error"
        base_result["error"] = f"{type(exc).__name__}: {exc}"
        _write_json_atomic(recovery_manifest_path, base_result)
        return base_result

    try:
        damaged_spans: list[dict[str, Any]] = []
        seen: set[tuple[Any, ...]] = set()

        for page_position, page_info in enumerate(pdf_info):
            if not isinstance(page_info, dict):
                continue

            page_index = page_info.get("page_idx", page_position)
            try:
                page_index = int(page_index)
            except (TypeError, ValueError):
                page_index = page_position

            for span in _walk_damaged_spans(page_info.get("para_blocks", [])):
                bbox = span.get("bbox")
                content = span.get("content")
                if not isinstance(content, str) or not isinstance(bbox, (list, tuple)):
                    continue

                key = (
                    page_index,
                    tuple(round(float(v), 3) for v in bbox),
                    content,
                )
                if key in seen:
                    continue
                seen.add(key)

                damaged_spans.append(
                    {
                        "page_index": page_index,
                        "bbox": list(bbox),
                        "content": content,
                        "page_size": page_info.get("page_size"),
                    }
                )

        damaged_spans.sort(
            key=lambda item: (
                item["page_index"],
                float(item["bbox"][1]),
                float(item["bbox"][0]),
            )
        )

        all_run_results: list[dict[str, Any]] = []

        for span in damaged_spans:
            page_index = span["page_index"]
            span_result: dict[str, Any] = {
                "page": page_index + 1,
                "bbox": span["bbox"],
                "original_text": span["content"],
                "recovered_text": None,
                "status": "unresolved",
                "replacements": [],
            }

            if page_index < 0 or page_index >= len(pdf_document):
                span_result["error"] = "Page index is outside the source PDF."
                all_run_results.extend(
                    {
                        "replacement": None,
                        "original": run,
                        "page": page_index + 1,
                    }
                    for run in _count_replacement_runs(span["content"])
                )
                base_result["span_results"].append(span_result)
                continue

            try:
                pdf_text = _extract_pdf_text_in_bbox(
                    pdf_document[page_index],
                    span["bbox"],
                    span["page_size"],
                )
                recovered_text, replacements = _align_span_text(
                    span["content"],
                    pdf_text,
                )
            except Exception as exc:
                span_result["error"] = f"{type(exc).__name__}: {exc}"
                recovered_text, replacements = None, []

            if recovered_text is None:
                runs = _count_replacement_runs(span["content"])
                all_run_results.extend(
                    {
                        "replacement": None,
                        "original": run,
                        "page": page_index + 1,
                    }
                    for run in runs
                )
            else:
                span_result["recovered_text"] = recovered_text
                span_result["status"] = "recovered"
                span_result["replacements"] = replacements
                all_run_results.extend(
                    {
                        "replacement": item["replacement"],
                        "original": item["original"],
                        "page": page_index + 1,
                    }
                    for item in replacements
                )

            base_result["span_results"].append(span_result)

        pdf_document.close()

        base_result["detected_damaged_spans"] = len(damaged_spans)
        base_result["markdown_run_count_matches"] = (
            len(original_runs) == len(all_run_results)
        )

        if len(original_runs) != len(all_run_results):
            base_result["status"] = "markdown_mapping_ambiguous"
            base_result["error"] = (
                "The number of damaged runs in Markdown does not match "
                "the number of damaged runs found in MinerU middle JSON."
            )
            _write_json_atomic(recovery_manifest_path, base_result)
            return base_result

        recovered_run_count = sum(
            item["replacement"] is not None for item in all_run_results
        )
        unresolved_run_count = len(all_run_results) - recovered_run_count

        if recovered_run_count:
            run_index = 0

            def replace_run(match: re.Match[str]) -> str:
                nonlocal run_index
                item = all_run_results[run_index]
                run_index += 1
                return (
                    item["replacement"]
                    if item["replacement"] is not None
                    else match.group(0)
                )

            recovered_markdown = re.sub(
                r"\ufffd+",
                replace_run,
                original_markdown,
            )

            recovered_path = markdown_path.with_name(
                markdown_path.name + ".recovered"
            )
            temp_path = recovered_path.with_name(
                recovered_path.name + ".tmp"
            )
            temp_path.write_text(
                recovered_markdown,
                encoding="utf-8",
            )
            temp_path.replace(recovered_path)

            base_result["recovered_markdown"] = recovered_path.name
            base_result["remaining_replacement_chars"] = (
                recovered_markdown.count(REPLACEMENT_CHAR)
            )

        base_result["recovered_runs"] = recovered_run_count
        base_result["unresolved_runs"] = unresolved_run_count

        if recovered_run_count == 0:
            base_result["status"] = "unresolved"
        elif unresolved_run_count == 0:
            base_result["status"] = "completed"
        else:
            base_result["status"] = "partial"

        _write_json_atomic(recovery_manifest_path, base_result)
        return base_result

    except Exception as exc:
        try:
            pdf_document.close()
        except Exception:
            pass

        base_result["status"] = "error"
        base_result["error"] = f"{type(exc).__name__}: {exc}"
        _write_json_atomic(recovery_manifest_path, base_result)
        return base_result
