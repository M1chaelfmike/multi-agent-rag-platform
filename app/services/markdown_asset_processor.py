import json
import re
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

from app.core.config import Settings


# Match MinerU Markdown image links such as:
# ![](images/example.jpg)
IMAGE_PATTERN = re.compile(
    r"(?P<prefix>!\[[^\]]*\]\()"
    r"(?P<path>images/[^)\s]+)"
    r"(?P<suffix>\))"
)


def _validate_identifier(value: str) -> None:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{32}", value) is None:
        raise ValueError("Invalid batch or document ID")


def _load_json(path: Path, label: str) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON manifest: {label}") from exc

    if not isinstance(data, dict):
        raise ValueError(f"Manifest must contain a JSON object: {label}")

    return data


def _validate_manifest_ids(
    manifest: dict,
    batch_id: str,
    document_id: str,
    label: str,
) -> None:
    if (
        manifest.get("batch_id") != batch_id
        or manifest.get("document_id") != document_id
    ):
        raise ValueError(f"Manifest ID mismatch: {label}")


def _safe_relative_path(root: Path, value: str, label: str) -> Path:
    """Resolve a manifest path and ensure it remains inside root."""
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


def _resolve_base_url(settings: Settings, base_url: str | None) -> str:
    """
    Resolve the public FastAPI asset base URL.

    Explicit function argument takes precedence. Settings.ASSET_BASE_URL is
    supported when present. The localhost fallback preserves compatibility
    with the existing local development setup.
    """
    configured = (
        base_url
        or getattr(settings, "ASSET_BASE_URL", None)
        or "http://127.0.0.1:18181"
    )

    if not isinstance(configured, str) or not configured.strip():
        raise ValueError("Asset base URL must be a non-empty string")

    configured = configured.strip().rstrip("/")
    parsed = urlsplit(configured)

    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.netloc
        or parsed.path not in {"", "/"}
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(
            "Asset base URL must be an HTTP(S) origin without path, query or fragment"
        )

    return configured


def build_asset_markdown(
    settings: Settings,
    batch_id: str,
    document_id: str,
    base_url: str | None = None,
) -> dict:
    """Replace MinerU local image links with FastAPI asset URLs."""

    # 1. Validate identifiers.
    _validate_identifier(batch_id)
    _validate_identifier(document_id)

    # 2. Locate and validate manifests.
    result_dir = settings.mineru_dir / batch_id / document_id
    extracted_dir = result_dir / "extracted"

    resource_manifest = _load_json(
        result_dir / "result_manifest.json",
        "result_manifest.json",
    )
    minio_manifest = _load_json(
        result_dir / "minio_manifest.json",
        "minio_manifest.json",
    )

    for manifest, label in (
        (resource_manifest, "result_manifest.json"),
        (minio_manifest, "minio_manifest.json"),
    ):
        _validate_manifest_ids(manifest, batch_id, document_id, label)

    if not extracted_dir.is_dir():
        raise FileNotFoundError(extracted_dir)

    # 3. Resolve the original Markdown path safely.
    markdown_relative = resource_manifest.get("markdown")
    markdown_path = _safe_relative_path(
        extracted_dir,
        markdown_relative,
        "Markdown path",
    )

    if not markdown_path.is_file():
        raise FileNotFoundError(markdown_path)

    markdown = markdown_path.read_text(encoding="utf-8")

    references = resource_manifest.get("markdown_image_references", [])
    if not isinstance(references, list) or any(
        not isinstance(item, str) for item in references
    ):
        raise ValueError("Invalid markdown_image_references in result manifest")

    # 4. Build local image path -> MinIO URL mapping.
    images = minio_manifest.get("images", [])
    if not isinstance(images, list):
        raise ValueError("Invalid images list in minio_manifest.json")

    image_urls: dict[Path, str] = {}
    expected_prefix_parts = (
        "documents",
        batch_id,
        document_id,
        "images",
    )
    public_base_url = _resolve_base_url(settings, base_url)

    for image in images:
        if not isinstance(image, dict):
            raise ValueError("Invalid image entry in minio_manifest.json")

        source_path = _safe_relative_path(
            extracted_dir,
            image.get("source"),
            "MinIO image source",
        )
        if not source_path.is_file():
            raise FileNotFoundError(source_path)

        object_key_value = image.get("object_key")
        if (
            not isinstance(object_key_value, str)
            or "\\" in object_key_value
        ):
            raise ValueError("Invalid MinIO object key")

        object_key = PurePosixPath(object_key_value)
        if (
            object_key.is_absolute()
            or ".." in object_key.parts
            or object_key.parts[:4] != expected_prefix_parts
            or len(object_key.parts) != 5
            or object_key.name in {"", ".", ".."}
        ):
            raise ValueError(f"Unexpected MinIO object key: {object_key_value}")

        filename = object_key.name
        image_url = (
            f"{public_base_url}/api/v1/assets/documents/"
            f"{batch_id}/{document_id}/images/{filename}"
        )

        if source_path in image_urls and image_urls[source_path] != image_url:
            raise ValueError(f"Duplicate MinIO source mapping: {image.get('source')}")

        image_urls[source_path] = image_url

    # 5. Validate that every Markdown reference has a corresponding stored image.
    expected_markdown_image_count = len(references)
    actual_markdown_image_count = len(IMAGE_PATTERN.findall(markdown))

    if actual_markdown_image_count != expected_markdown_image_count:
        raise ValueError(
            "Markdown image reference count mismatch: "
            f"{actual_markdown_image_count} != {expected_markdown_image_count}"
        )

    replaced_count = 0

    def replace_image(match: re.Match) -> str:
        nonlocal replaced_count

        relative_path = match.group("path")
        local_path = _safe_relative_path(
            markdown_path.parent,
            relative_path,
            "Markdown image reference",
        )

        image_url = image_urls.get(local_path)
        if image_url is None:
            raise ValueError(
                f"Image has no MinIO mapping: {relative_path}"
            )

        replaced_count += 1
        return (
            match.group("prefix")
            + image_url
            + match.group("suffix")
        )

    updated_markdown = IMAGE_PATTERN.sub(replace_image, markdown)

    if replaced_count != expected_markdown_image_count:
        raise ValueError(
            "Markdown image replacement mismatch: "
            f"{replaced_count} != {expected_markdown_image_count}"
        )

    # 6. Save separately; preserve the original MinerU Markdown.
    output_dir = settings.output_dir / batch_id / document_id
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "assets.md"
    temp_path = output_dir / "assets.md.tmp"

    temp_path.write_text(updated_markdown, encoding="utf-8")
    temp_path.replace(output_path)

    return {
        "batch_id": batch_id,
        "document_id": document_id,
        "output_path": str(output_path),
        "replaced_images": replaced_count,
        "total_stored_images": len(image_urls),
        "asset_base_url": public_base_url,
    }
