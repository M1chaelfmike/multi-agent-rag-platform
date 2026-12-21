import base64
import hashlib
import json
import mimetypes
import re
import time
from collections import Counter
from contextlib import ExitStack
from pathlib import Path, PurePosixPath
from typing import Any

import httpx

from app.core.config import Settings
from app.services.vlm_prompts import CaptionLanguage, build_evidence_grounded_prompt


B4_EXPERIMENT_ID = "B4"
B4_LEGACY_PROMPT_VERSION = "B4-evidence-grounded-caption-v1"
B4_PROMPT_VERSION = "B4-evidence-grounded-caption-v2"
B4_CONTEXT_WINDOW = 4096
CAPTION_LANGUAGE_NEARBY_LINES = 12
B4_RANDOM_SEED = 42
B4_MAX_TOKENS = 1024
B4_REQUEST_PARAMETERS = {
    "temperature": 0.0,
    "top_p": 0.85,
    "top_k": 20,
    "seed": B4_RANDOM_SEED,
    "max_tokens": B4_MAX_TOKENS,
    "thinking": False,
    "reasoning_format": "deepseek",
}

FIGURE_PATTERN = re.compile(
    r"^(?:(?:Figure|Fig\.)\s*\d+\s*[:.：]|图\s*\d+(?:\s*[:.：]|\s+|(?=[\u3400-\u9fff])))",
    re.IGNORECASE,
)
_LEGACY_FIGURE_PATTERN = re.compile(r"^(Figure|Fig\.|图)\s*\d+\s*[:.：]", re.IGNORECASE)

TABLE_PATTERN = re.compile(
    r"^(Table|Tab\.|表)\s*\d+",
    re.IGNORECASE,
)
_HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U000323af]")
_LATIN_WORD = re.compile(r"\b[A-Za-z]{2,}\b")
_MARKDOWN_LINK = re.compile(r"!?\[([^\]]*)\]\([^)]+\)")
_FENCE = re.compile(r"^(`{3,}|~{3,})")

SUPPORTED_IMAGE_TYPES = {
    "image/jpeg",
    "image/png",
    "image/webp",
}


def _validate_hex_id(value: str) -> None:
    if re.fullmatch(r"[0-9a-f]{32}", value) is None:
        raise ValueError(f"Invalid ID: {value}")


def _safe_relative_path(root: Path, value: str, label: str) -> Path:
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError(f"Invalid {label}")

    relative = PurePosixPath(value)
    if (
        relative.is_absolute()
        or not relative.parts
        or any(part in {"", ".", ".."} for part in relative.parts)
    ):
        raise ValueError(f"Unsafe {label}: {value}")

    root_resolved = root.resolve()
    resolved = root_resolved.joinpath(*relative.parts).resolve()

    if not resolved.is_relative_to(root_resolved):
        raise ValueError(f"Unsafe {label}: {value}")

    return resolved


def _image_to_data_url(image_path: Path) -> str:
    mime_type, _ = mimetypes.guess_type(image_path.name)

    if mime_type not in SUPPORTED_IMAGE_TYPES:
        raise ValueError(f"Unsupported image type: {image_path}")

    image_bytes = image_path.read_bytes()
    image_base64 = base64.b64encode(image_bytes).decode("ascii")

    return f"data:{mime_type};base64,{image_base64}"


def _is_boundary(line: str, figure_pattern: re.Pattern[str]) -> bool:
    text = line.strip()

    if not text:
        return True

    if text.startswith((
        "#",
        "![",
        "|",
        "```",
        "<table",
        "</table>",
    )):
        return True

    if figure_pattern.match(text):
        return True

    if TABLE_PATTERN.match(text):
        return True

    return False


def _extract_figure_caption(
    lines: list[str],
    image_index: int,
    figure_pattern: re.Pattern[str],
) -> tuple[str, int]:
    """Keep the B4 experiment's original figure-caption extraction logic."""

    search_end = min(len(lines), image_index + 12)
    caption_index = None

    for index in range(image_index + 1, search_end):
        text = lines[index].strip()

        if not text:
            continue

        if text.startswith("!["):
            break

        if figure_pattern.match(text):
            caption_index = index
            break

        # Match the experiment: do not skip unrelated text to find a caption.
        break

    if caption_index is None:
        return "", image_index

    parts = [lines[caption_index].strip()]
    end_index = caption_index

    for index in range(caption_index + 1, len(lines)):
        text = lines[index].strip()

        if not text or _is_boundary(text, figure_pattern):
            break

        parts.append(text)
        end_index = index

        if len(" ".join(parts)) >= 1000:
            break

    caption = " ".join(parts)
    return caption[:700], end_index


def _text_language(text: str) -> CaptionLanguage | None:
    text = _MARKDOWN_LINK.sub(r"\1", text)
    text = re.sub(r"https?://\S+|<[^>]*>|`[^`]*`", "", text)
    han = len(_HAN.findall(text))
    latin = sum(not word.isupper() for word in _LATIN_WORD.findall(text))
    if han >= 4 and han >= 2 * latin:
        return "zh"
    if latin >= 3 and 2 * latin > han:
        return "en"
    return None


def _body_languages(markdown_lines: list[str]) -> dict[int, CaptionLanguage]:
    languages: dict[int, CaptionLanguage] = {}
    fence = ""
    for index, line in enumerate(markdown_lines):
        text = line.strip()
        if fence:
            if text.rstrip(fence[0]) == "" and len(text) >= len(fence):
                fence = ""
            continue
        marker = _FENCE.match(text)
        if marker:
            fence = marker[1]
            continue
        if (not text or text.startswith(("![", "|", "<", "$$"))
                or FIGURE_PATTERN.match(text) or TABLE_PATTERN.match(text)):
            continue
        language = _text_language(text[:B4_CONTEXT_WINDOW])
        if language:
            languages[index] = language
    return languages


def _get_caption_context(markdown_lines: list[str], image_ref: str,
                         body_languages: dict[int, CaptionLanguage],
                         document_language: CaptionLanguage | None) -> tuple[str, CaptionLanguage | None]:
    legacy = document_language is None
    image_marker = image_ref if legacy else f"]({image_ref})"
    image_index = next(
        (
            index
            for index, line in enumerate(markdown_lines)
            if image_marker in line and "![" in line
        ),
        None,
    )

    if image_index is None:
        raise ValueError(
            f"Cannot locate image in Markdown: {image_ref}"
        )

    figure_pattern = _LEGACY_FIGURE_PATTERN if legacy else FIGURE_PATTERN
    caption, caption_end = _extract_figure_caption(markdown_lines, image_index, figure_pattern)
    if legacy:
        return f"【原论文图注】\n{caption or '未找到原论文图注。'}", None
    # Walk outward from the image, preferring preceding prose when equidistant.
    # Nearby prose chooses the language. The visual prompt still gets only the figure caption.
    for distance in range(1, CAPTION_LANGUAGE_NEARBY_LINES + 1):
        for index in (image_index - distance, image_index + distance):
            if index in body_languages and not image_index < index <= caption_end:
                return caption, body_languages[index]
    return caption, _text_language(FIGURE_PATTERN.sub("", caption)) or document_language


def caption_context_plan(
    markdown_lines: list[str],
    image_refs: list[str],
    *,
    prompt_version: str = B4_PROMPT_VERSION,
    configured_language: str = "auto",
) -> dict[str, tuple[str, str, CaptionLanguage | None]]:
    """Resolve the established per-image prompt and output language."""
    if prompt_version not in {B4_LEGACY_PROMPT_VERSION, B4_PROMPT_VERSION}:
        raise ValueError("Unsupported B4 prompt version")
    unique_refs = list(dict.fromkeys(image_refs))
    detect_language = prompt_version == B4_PROMPT_VERSION
    body_languages = _body_languages(markdown_lines) if detect_language and unique_refs else {}
    counts = Counter(body_languages.values()).most_common(1)
    document_language = (counts[0][0] if counts else "en") if detect_language else None
    plan: dict[str, tuple[str, str, CaptionLanguage | None]] = {}
    for image_ref in unique_refs:
        figure_context, language = _get_caption_context(
            markdown_lines, image_ref, body_languages, document_language,
        )
        if configured_language in ("en", "zh"):
            language = configured_language
        plan[image_ref] = (
            figure_context,
            build_evidence_grounded_prompt(figure_context, language),
            language,
        )
    return plan


def _write_manifest(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(path.name + ".tmp")

    temp_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temp_path.replace(path)


def is_current_b4_caption_manifest(
    manifest_path: Path,
    batch_id: str,
    document_id: str,
    image_refs: list[str],
    model: str,
    prompt_version: str = B4_PROMPT_VERSION,
) -> bool:
    """Return True only when a complete manifest matches the current B4 setup."""

    if not manifest_path.is_file():
        return False

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False

    if not isinstance(manifest, dict):
        return False

    if (
        manifest.get("batch_id") != batch_id
        or manifest.get("document_id") != document_id
        or manifest.get("experiment") != B4_EXPERIMENT_ID
        or manifest.get("prompt_version") != prompt_version
        or manifest.get("model") != model
        or manifest.get("status") != "completed"
        or manifest.get("context_window") != B4_CONTEXT_WINDOW
        or manifest.get("context_type") != "caption"
        or manifest.get("request_parameters") != B4_REQUEST_PARAMETERS
    ):
        return False

    expected_refs = list(dict.fromkeys(image_refs))
    items = manifest.get("images")

    if not isinstance(items, list):
        return False

    actual_refs = []
    for item in items:
        if not isinstance(item, dict):
            return False
        image_ref = item.get("image_ref")
        caption = item.get("caption")
        if not isinstance(image_ref, str) or not isinstance(caption, str) or not caption.strip():
            return False
        actual_refs.append(image_ref)

    return actual_refs == expected_refs


def _p4_serial_caption_markdown_images(
    settings: Settings,
    batch_id: str,
    document_id: str,
    transport: httpx.BaseTransport | None = None,
) -> dict:
    """Generate evidence-grounded captions using the selected B4 experiment."""

    _validate_hex_id(batch_id)
    _validate_hex_id(document_id)

    result_dir = settings.mineru_dir / batch_id / document_id
    extracted_dir = result_dir / "extracted"
    manifest_path = result_dir / "result_manifest.json"

    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    if (
        manifest.get("batch_id") != batch_id
        or manifest.get("document_id") != document_id
    ):
        raise ValueError("Manifest ID mismatch")

    markdown_relative = manifest.get("markdown")
    markdown_path = _safe_relative_path(
        extracted_dir,
        markdown_relative,
        "Markdown path",
    )

    if not markdown_path.is_file():
        raise FileNotFoundError(markdown_path)

    image_refs = manifest.get("markdown_image_references", [])
    if not isinstance(image_refs, list) or any(
        not isinstance(item, str) for item in image_refs
    ):
        raise ValueError("Invalid markdown_image_references in result manifest")

    # Preserve order but only send one request for each distinct image reference.
    unique_image_refs = list(dict.fromkeys(image_refs))
    markdown_lines = markdown_path.read_text(encoding="utf-8").splitlines()
    prompt_version = settings.VLM_PROMPT_VERSION or B4_PROMPT_VERSION
    caption_language = getattr(settings, "VLM_CAPTION_LANGUAGE", "auto")
    caption_plan = caption_context_plan(
        markdown_lines,
        unique_image_refs,
        prompt_version=prompt_version,
        configured_language=caption_language,
    )

    results: list[dict[str, Any]] = []
    progress_path = result_dir / "caption_progress.json"
    try:
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        if (not isinstance(progress, dict) or progress.get("version") != 1
                or progress.get("batch_id") != batch_id
                or progress.get("document_id") != document_id
                or not isinstance(progress.get("images"), dict)):
            progress = {}
    except (OSError, ValueError):
        progress = {}
    cached = progress.get("images", {})
    progress = {"version": 1, "batch_id": batch_id, "document_id": document_id,
                "images": {ref: cached[ref] for ref in unique_image_refs if ref in cached}}

    if unique_image_refs:
        with ExitStack() as stack:
            client = None
            for image_ref in unique_image_refs:
                reference_path = PurePosixPath(image_ref)

                if (
                    reference_path.is_absolute()
                    or not reference_path.parts
                    or reference_path.parts[0] != "images"
                    or any(part in {"", ".", ".."} for part in reference_path.parts)
                    or "\\" in image_ref
                ):
                    raise ValueError(f"Unsafe Markdown image reference: {image_ref}")

                markdown_parent = PurePosixPath(markdown_relative).parent
                image_relative = (markdown_parent / reference_path).as_posix()
                image_path = _safe_relative_path(
                    extracted_dir,
                    image_relative,
                    "image path",
                )

                if not image_path.is_file():
                    raise FileNotFoundError(
                        f"Referenced image not found: {image_ref}"
                    )

                figure_context, prompt, language = caption_plan[image_ref]

                payload = {
                    "model": settings.VLM_MODEL,
                    "stream": False,
                    "temperature": B4_REQUEST_PARAMETERS["temperature"],
                    "top_p": B4_REQUEST_PARAMETERS["top_p"],
                    "top_k": B4_REQUEST_PARAMETERS["top_k"],
                    "seed": B4_RANDOM_SEED,
                    "max_tokens": B4_MAX_TOKENS,
                    "enable_thinking": False,
                    **({} if getattr(settings, "VLM_PROVIDER_ID", "") == "dashscope"
                       else {"reasoning_format": "deepseek"}),
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "text",
                                    "text": prompt,
                                },
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": _image_to_data_url(image_path)
                                    },
                                },
                            ],
                        }
                    ],
                }

                request_sha256 = hashlib.sha256(json.dumps(
                    {"provider": settings.VLM_API_BASE_URL.rstrip("/"),
                     "prompt_version": prompt_version, "payload": payload},
                    sort_keys=True, ensure_ascii=True,
                ).encode()).hexdigest()
                saved = cached.get(image_ref)
                if (isinstance(saved, dict) and saved.get("request_sha256") == request_sha256
                        and isinstance(saved.get("result"), dict)
                        and saved["result"].get("image_ref") == image_ref
                        and saved["result"].get("model") == settings.VLM_MODEL
                        and saved["result"].get("finish_reason") == "stop"
                        and isinstance(saved["result"].get("caption"), str)
                        and saved["result"]["caption"].strip()):
                    results.append(saved["result"])
                    progress["images"][image_ref] = saved
                    print(f"[Resume] Verified completed caption: {image_ref}")
                    continue
                if client is None:
                    from app.services.provider_transport import model_transport

                    api_key = settings.VLM_API_KEY.get_secret_value().strip()
                    if not api_key and settings.VLM_PROVIDER_ID != "local":
                        raise RuntimeError("VLM_API_KEY is not configured")
                    headers = {"Content-Type": "application/json"}
                    if api_key:
                        headers["Authorization"] = f"Bearer {api_key}"
                    client = stack.enter_context(httpx.Client(
                        base_url=settings.VLM_API_BASE_URL.rstrip("/") + "/",
                        headers=headers,
                        timeout=httpx.Timeout(connect=15.0, read=settings.VLM_TIMEOUT_SECONDS,
                                              write=120.0, pool=10.0),
                        trust_env=False, transport=transport or model_transport(settings.VLM_API_BASE_URL, synchronous=True),
                    ))

                from app.services.model_calls import ProviderAttempt
                from app.services.model_egress import require_target
                provider = getattr(settings, "VLM_PROVIDER_ID", "") or "unknown"
                require_target(provider, settings.VLM_API_BASE_URL)
                with ProviderAttempt(provider_id=provider, model_name=settings.VLM_MODEL, purpose="vlm_caption",
                                     batch_id=batch_id, resource_id=document_id,
                                     capture_only=getattr(settings, "_capture_only", False)) as observation:
                    start = time.perf_counter()
                    response = client.post(
                        "chat/completions",
                        json=payload,
                    )
                    observation.received(response)
                    response.raise_for_status()

                    elapsed = time.perf_counter() - start
                    data = response.json()
                    observation.usage(data)

                    choices = data.get("choices")
                    if not isinstance(choices, list) or not choices:
                        raise RuntimeError(
                            f"VLM returned no choices for image: {image_ref}"
                        )

                    choice = choices[0]
                    message = choice.get("message") or {}
                    finish_reason = choice.get("finish_reason")
                    caption = (message.get("content") or "").strip()

                    # Match the experiment's usable-output criterion.
                    if finish_reason != "stop" or not caption:
                        raise RuntimeError(
                            "VLM returned an incomplete caption: "
                            f"image={image_ref}, finish_reason={finish_reason!r}, "
                            f"content_empty={not bool(caption)}"
                        )

                    usage = data.get("usage") or {}
                timings = data.get("timings") or {}

                print(f"\n[VLM B4] Image: {image_path.name}")
                print(f"[VLM B4] Duration: {elapsed:.2f}s")
                print(f"[VLM B4] Finish reason: {finish_reason}")
                print(f"[VLM B4] Prompt tokens: {usage.get('prompt_tokens')}")
                print(f"[VLM B4] Completion tokens: {usage.get('completion_tokens')}")
                print("[VLM B4] Reasoning content present:",
                      bool(message.get("reasoning_content")))

                results.append({
                    "image_ref": image_ref,
                    "caption": caption,
                    "model": settings.VLM_MODEL,
                    "image_name": image_path.name,
                    "finish_reason": finish_reason,
                    "duration_seconds": round(elapsed, 3),
                    "prompt_tokens": usage.get("prompt_tokens"),
                    "completion_tokens": usage.get("completion_tokens"),
                    "timings": timings,
                    "context_chars": len(figure_context),
                })
                if language:
                    results[-1]["language"] = language
                progress["images"][image_ref] = {
                    "request_sha256": request_sha256, "result": results[-1],
                }
                # Persist every successful image before starting the next request.
                _write_manifest(progress_path, progress)

    output = {
        "batch_id": batch_id,
        "document_id": document_id,
        "status": "completed",
        "experiment": B4_EXPERIMENT_ID,
        "prompt_version": prompt_version,
        "model": settings.VLM_MODEL,
        "context_window": B4_CONTEXT_WINDOW,
        "context_type": "caption",
        "request_parameters": B4_REQUEST_PARAMETERS,
        "markdown_image_occurrences": len(image_refs),
        "unique_image_references": len(unique_image_refs),
        "captioned_images": len(results),
        "images": results,
    }

    output_path = result_dir / "caption_manifest.json"
    _write_manifest(output_path, output)

    return output

def caption_markdown_images(
    settings: Settings,
    batch_id: str,
    document_id: str,
    transport: httpx.BaseTransport | None = None,
) -> dict:
    # P4_B4_CONCURRENT_ADAPTER: retains exact original serial B4 as a payload factory.
    from app.services.vlm_caption_parallel import caption_markdown_images_parallel
    return caption_markdown_images_parallel(settings, batch_id, document_id, transport=transport)
