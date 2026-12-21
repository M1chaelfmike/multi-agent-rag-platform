"""P1-06: deterministic configuration fingerprint with fail-closed provenance.

This fingerprint does not identify a document: SourceFile.sha256 does that.
The fingerprint identifies a *processing recipe* and relevant code files.
No credentials or secret URLs are included. Incomplete provenance always disables reuse.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Relevant source files for the existing seven-stage pipeline. Any missing file
# means that this installation cannot assert a complete processing recipe.
PIPELINE_SOURCE_FILES = (
    "app/core/config.py",
    "app/services/document_pipeline_service.py",
    "app/services/mineru_client.py",
    "app/services/mineru_result_processor.py",
    "app/services/pdf_text_recovery.py",
    "app/services/minio_asset_service.py",
    "app/services/markdown_asset_processor.py",
    "app/services/vlm_caption_service.py",
    "app/services/vlm_prompts.py",
    "app/services/table_caption_service.py",
    "app/services/chunk_processor.py",
    "app/services/structured_chunks.py",
    "app/services/markdown_finalizer.py",
)


def canonical_sha256(payload: Mapping[str, Any]) -> str:
    """Stable across dict insertion order, platform paths, and whitespace."""
    canonical = json.dumps(
        payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def pipeline_source_digests(root: Path) -> tuple[dict[str, str], tuple[str, ...]]:
    root = root.resolve()
    observed: dict[str, str] = {}
    missing: list[str] = []
    for relative in PIPELINE_SOURCE_FILES:
        path = root / relative
        # Do not silently follow an unexpected symlink or read outside root.
        if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root):
            missing.append(relative)
        else:
            observed[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return observed, tuple(missing)


class FingerprintProvenance(BaseSettings):
    """Non-secret model/prompt provenance not represented in the old config.

    Until these fields are pinned to actual serving configuration, no processing
    run may be considered equivalent to another. An arbitrary label is not
    evidence of a provider's immutable model weights.
    """
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8",
        case_sensitive=False, extra="ignore",
    )

    P1_FP_MINERU_MODEL_REVISION: str = ""
    P1_FP_VLM_MODEL_REVISION: str = ""
    P1_FP_VLM_PROVIDER_ID: str = ""
    P1_FP_PROMPT_VERSION: str = ""
    P1_FP_VLM_PARAMETERS_JSON: str = ""

    @field_validator(
        "P1_FP_MINERU_MODEL_REVISION", "P1_FP_VLM_MODEL_REVISION",
        "P1_FP_VLM_PROVIDER_ID", "P1_FP_PROMPT_VERSION",
    )
    @classmethod
    def strip_nonsecret_fields(cls, value: str) -> str:
        return value.strip()


@dataclass(frozen=True)
class ProcessingFingerprint:
    value: str
    complete: bool
    missing_provenance: tuple[str, ...]
    canonical_recipe: dict[str, Any]

    def safe_summary(self) -> dict[str, Any]:
        # Contains only non-secret fields and digests, not .env values.
        return {
            "fingerprint": self.value,
            "provenance_complete": self.complete,
            "missing_fields": list(self.missing_provenance),
            "schema_version": "p1_fp_v1",
        }


def build_processing_fingerprint(
    *, root: Path, settings: object,
    provenance: FingerprintProvenance | None = None,
) -> ProcessingFingerprint:
    """Capture the resolved runtime recipe, returning nonreusable if incomplete.

    Do NOT pass credentials as metadata and do NOT infer serving model revisions
    from the friendly model name. The code source hash catches local edits.
    """
    p = provenance or FingerprintProvenance()
    file_hashes, missing_files = pipeline_source_digests(root)
    missing = [f"file:{item}" for item in missing_files]
    fields = {
        "P1_FP_MINERU_MODEL_REVISION": p.P1_FP_MINERU_MODEL_REVISION,
        "P1_FP_VLM_MODEL_REVISION": p.P1_FP_VLM_MODEL_REVISION,
        "P1_FP_VLM_PROVIDER_ID": p.P1_FP_VLM_PROVIDER_ID,
        "P1_FP_PROMPT_VERSION": p.P1_FP_PROMPT_VERSION,
        "P1_FP_VLM_PARAMETERS_JSON": p.P1_FP_VLM_PARAMETERS_JSON,
    }
    for key, value in fields.items():
        if not value.strip():
            missing.append(key)

    params: dict[str, Any] | None = None
    if p.P1_FP_VLM_PARAMETERS_JSON.strip():
        try:
            decoded = json.loads(p.P1_FP_VLM_PARAMETERS_JSON)
            if isinstance(decoded, dict) and all(isinstance(k, str) for k in decoded):
                # Never include fields which could be credentials.
                if any(any(s in k.lower() for s in ("key", "token", "secret", "password", "auth")) for k in decoded):
                    missing.append("P1_FP_VLM_PARAMETERS_JSON:contains_sensitive_key")
                else:
                    canonical_sha256(decoded)  # validates serializability and finite floats
                    params = decoded
            else:
                missing.append("P1_FP_VLM_PARAMETERS_JSON:must_be_object")
        except (ValueError, TypeError, OverflowError):
            missing.append("P1_FP_VLM_PARAMETERS_JSON:invalid_json")

    backend = getattr(settings, "MINERU_BACKEND", None)
    model = getattr(settings, "VLM_MODEL", None)
    if not isinstance(backend, str) or not backend.strip():
        missing.append("settings.MINERU_BACKEND")
    if not isinstance(model, str) or not model.strip():
        missing.append("settings.VLM_MODEL")

    recipe = {
        "schema_version": "p1_fp_v1",
        "code_sha256": file_hashes,
        "mineru": {
            "backend": backend if isinstance(backend, str) else "",
            "model_revision": p.P1_FP_MINERU_MODEL_REVISION,
        },
        "vlm": {
            "provider_id": p.P1_FP_VLM_PROVIDER_ID,
            "model_name": model if isinstance(model, str) else "",
            "model_revision": p.P1_FP_VLM_MODEL_REVISION,
            "prompt_version": p.P1_FP_PROMPT_VERSION,
            "request_parameters": params,
        },
    }
    # Incomplete recipes still produce a diagnostic hash, but it MUST NOT be
    # persisted as a reusable run or used to make a cache hit.
    missing_tuple = tuple(sorted(set(missing)))
    return ProcessingFingerprint(
        value=canonical_sha256(recipe),
        complete=(not missing_tuple),
        missing_provenance=missing_tuple,
        canonical_recipe=recipe,
    )
