import json
import re
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

from app.core.config import Settings
from app.services.vlm_prompts import caption_label


IMAGE_PATTERN = re.compile(
    r"!\[[^\]\n]*\]\((?P<url>https?://[^)\s]+)\)"
)
FINAL_MARKDOWN_FORMAT_VERSION = 3
_CAPTION_PREFIX = re.compile(
    r"^>[ \t]*\*\*(?:图片解读(?:（AI 生成，待核验）)?：|Image description:|表格解读：|Table description:)\*\*[ \t]*",
    re.MULTILINE,
)


def without_caption_label(markdown: str) -> str:
    """Keep the caption text while omitting the generated label from retrieval."""
    return _CAPTION_PREFIX.sub("", markdown)


def _validate_identifier(value: str) -> None:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{32}", value) is None:
        raise ValueError("Invalid batch or document ID")


def _load_manifest(
    result_dir: Path,
    filename: str,
    batch_id: str,
    document_id: str,
    *,
    required: bool = True,
) -> dict | None:
    path = result_dir / filename

    if not path.is_file():
        if required:
            raise FileNotFoundError(path)
        return None

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON manifest: {filename}") from exc

    if not isinstance(data, dict):
        raise ValueError(f"Manifest must contain a JSON object: {filename}")

    if (
        data.get("batch_id") != batch_id
        or data.get("document_id") != document_id
    ):
        raise ValueError(f"Manifest ID mismatch: {filename}")

    return data


def _safe_posix_path(value: str, label: str) -> PurePosixPath:
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError(f"Invalid {label}")

    path = PurePosixPath(value)
    if (
        path.is_absolute()
        or not path.parts
        or any(part in {"", ".", ".."} for part in path.parts)
    ):
        raise ValueError(f"Unsafe {label}: {value}")

    return path


def _safe_object_filename(
    object_key_value: str,
    batch_id: str,
    document_id: str,
) -> str:
    if not isinstance(object_key_value, str) or "\\" in object_key_value:
        raise ValueError("Invalid MinIO object key")

    object_key = PurePosixPath(object_key_value)
    expected_prefix = (
        "documents",
        batch_id,
        document_id,
        "images",
    )

    if (
        object_key.is_absolute()
        or ".." in object_key.parts
        or object_key.parts[:4] != expected_prefix
        or len(object_key.parts) != 5
        or object_key.name in {"", ".", ".."}
    ):
        raise ValueError(f"Unsafe MinIO object key: {object_key_value}")

    return object_key.name


def finalize_markdown(
    settings: Settings,
    batch_id: str,
    document_id: str,
    *,
    assets_path: Path | None = None,
) -> dict:
    """Insert B4 VLM captions after their corresponding Markdown images."""

    # 1. Validate identifiers.
    _validate_identifier(batch_id)
    _validate_identifier(document_id)

    result_dir = settings.mineru_dir / batch_id / document_id
    output_dir = settings.output_dir / batch_id / document_id
    assets_path = assets_path or output_dir / "assets.md"

    if not assets_path.is_file():
        raise FileNotFoundError(assets_path)

    # 2. Load manifests. A missing caption manifest is acceptable only when
    # the source document contains no Markdown image references.
    resource = _load_manifest(
        result_dir,
        "result_manifest.json",
        batch_id,
        document_id,
    )
    minio = _load_manifest(
        result_dir,
        "minio_manifest.json",
        batch_id,
        document_id,
    )

    references = resource.get("markdown_image_references", [])
    if not isinstance(references, list) or any(
        not isinstance(item, str) for item in references
    ):
        raise ValueError("Invalid markdown_image_references in result manifest")

    captions = _load_manifest(
        result_dir,
        "caption_manifest.json",
        batch_id,
        document_id,
        required=bool(references),
    )

    if captions is None:
        captions = {
            "batch_id": batch_id,
            "document_id": document_id,
            "captioned_images": 0,
            "images": [],
        }

    if minio.get("bucket") != settings.MINIO_BUCKET:
        raise ValueError("MinIO bucket mismatch")

    # 3. Build source path -> MinIO object filename mapping.
    markdown_value = resource.get("markdown")
    markdown_relative = _safe_posix_path(
        markdown_value,
        "Markdown path",
    )
    markdown_parent = markdown_relative.parent

    image_by_source: dict[str, str] = {}
    expected_prefix_parts = (
        "documents",
        batch_id,
        document_id,
        "images",
    )

    minio_images = minio.get("images", [])
    if not isinstance(minio_images, list):
        raise ValueError("Invalid images list in minio_manifest.json")

    for image in minio_images:
        if not isinstance(image, dict):
            raise ValueError("Invalid image entry in minio_manifest.json")

        source = _safe_posix_path(
            image.get("source"),
            "MinIO image source",
        )
        object_key_value = image.get("object_key")
        object_filename = _safe_object_filename(
            object_key_value,
            batch_id,
            document_id,
        )

        source_key = source.as_posix()
        if source_key in image_by_source:
            raise ValueError(f"Duplicate MinIO source mapping: {source_key}")

        object_key = PurePosixPath(object_key_value)
        if object_key.parts[:4] != expected_prefix_parts:
            raise ValueError("MinIO object prefix mismatch")

        image_by_source[source_key] = object_filename

    # 4. Build image reference -> caption mapping.
    caption_items = captions.get("images", [])
    if not isinstance(caption_items, list):
        raise ValueError("Invalid images list in caption_manifest.json")
    deferred = captions.get("status") == "deferred"
    if deferred and (caption_items or captions.get("deferred_image_references") != references):
        raise ValueError("Invalid deferred caption references")

    reference_set = set(references)
    captions_by_ref: dict[str, str] = {}

    for item in caption_items:
        if not isinstance(item, dict):
            raise ValueError("Invalid caption entry in caption_manifest.json")

        image_ref = item.get("image_ref")
        if not isinstance(image_ref, str) or image_ref not in reference_set:
            raise ValueError(
                f"Caption references an unknown Markdown image: {image_ref}"
            )

        caption_value = item.get("caption")
        if not isinstance(caption_value, str):
            raise ValueError(f"Invalid caption value: {image_ref}")

        caption = " ".join(caption_value.split())
        if not caption:
            raise ValueError(f"Empty caption: {image_ref}")

        if image_ref in captions_by_ref:
            raise ValueError(f"Duplicate caption: {image_ref}")

        label = caption_label(item.get("language"))
        captions_by_ref[image_ref] = f"> **{label}** {caption}"

    # 5. Associate each reference with its actual FastAPI asset URL path.
    captions_by_url_path: dict[str, str | None] = {}

    for image_ref in references:
        relative = _safe_posix_path(
            image_ref,
            "Markdown image reference",
        )
        source = (markdown_parent / relative).as_posix()

        object_filename = image_by_source.get(source)
        caption = captions_by_ref.get(image_ref)

        if object_filename is None:
            raise ValueError(f"Missing MinIO image mapping: {image_ref}")
        if caption is None and not deferred:
            raise ValueError(f"Missing VLM caption: {image_ref}")

        url_path = (
            f"/api/v1/assets/documents/"
            f"{batch_id}/{document_id}/images/{object_filename}"
        )

        existing_caption = captions_by_url_path.get(url_path)
        if existing_caption is not None and existing_caption != caption:
            raise ValueError(f"Conflicting captions for asset URL: {url_path}")

        captions_by_url_path[url_path] = caption

    # 6. Insert captions after the corresponding image links.
    assets_markdown = assets_path.read_text(encoding="utf-8")

    actual_image_count = len(IMAGE_PATTERN.findall(assets_markdown))
    expected_image_count = len(references)

    if actual_image_count != expected_image_count:
        raise ValueError(
            "Asset Markdown image count mismatch: "
            f"{actual_image_count} != {expected_image_count}"
        )

    inserted_count = 0

    def insert_caption(match: re.Match) -> str:
        nonlocal inserted_count

        url_path = urlsplit(match.group("url")).path
        if url_path not in captions_by_url_path:
            raise ValueError(
                f"No VLM caption mapping for Markdown asset: {url_path}"
            )
        caption = captions_by_url_path[url_path]
        if caption is None:
            return match.group(0)

        inserted_count += 1
        return (
            match.group(0)
            + "\n\n"
            + caption
            + "\n"
        )

    final_markdown = IMAGE_PATTERN.sub(
        insert_caption,
        assets_markdown,
    )

    if not deferred and inserted_count != expected_image_count:
        raise ValueError(
            "Caption insertion mismatch: "
            f"{inserted_count} != {expected_image_count}"
        )

    # 7. Atomically write final.md without modifying assets.md.
    output_dir.mkdir(parents=True, exist_ok=True)

    final_path = output_dir / "final.md"
    temp_path = output_dir / "final.md.tmp"

    temp_path.write_text(final_markdown, encoding="utf-8")
    temp_path.replace(final_path)

    return {
        "batch_id": batch_id,
        "document_id": document_id,
        "output_path": str(final_path),
        "inserted_captions": inserted_count,
        "total_images": expected_image_count,
        "review_status": "pending",
    }
