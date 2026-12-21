"""P4 B4 VLM: bounded async HTTP, per-image retry and durable per-image checkpoint.

The public caption_markdown_images signature remains synchronous because P3 calls it
in asyncio.to_thread.  No database or P3 lease changes are made here.
"""
from __future__ import annotations

import asyncio
import base64
import contextlib
import copy
import io
from importlib import import_module
import shutil
import tempfile
import hashlib
import json
import os
import random
import time
import uuid
from pathlib import Path, PurePosixPath
from typing import Any

import httpx
from pydantic import SecretStr
from app.services.provider_retry import retry_after
from app.services.model_registry import bearer_headers, effective_caption_concurrency

CACHE_VERSION = 1
RETRYABLE_HTTP = {408, 429, 500, 502, 503, 504}


def _atomic_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{uuid.uuid4().hex}.tmp")
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as fp:
            json.dump(data, fp, ensure_ascii=False, indent=2)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _safe_file(root: Path, relative: str, *, label: str) -> Path:
    if not isinstance(relative, str) or not relative or "\\" in relative:
        raise ValueError(f"Invalid {label}")
    normalized = PurePosixPath(relative)
    if (normalized.is_absolute() or any(part in (".", "..", "") for part in normalized.parts)
            or not normalized.parts or ":" in normalized.parts[0]):
        raise ValueError(f"Unsafe {label}: {relative}")
    root = root.resolve()
    target = root.joinpath(*normalized.parts).resolve()
    if not target.is_relative_to(root):
        raise ValueError(f"Unsafe {label}: {relative}")
    if not target.is_file():
        raise FileNotFoundError(target)
    return target


def _setting(settings: Any, name: str, default: int, minimum: int, maximum: int) -> int:
    # S5.2: Never bypass locked task snapshots or unified config via raw os.environ.
    raw = getattr(settings, name, default)
    if isinstance(raw, bool):
        raise ValueError(f"{name} must be an integer")
    try:
        val = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if not minimum <= val <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
    return val


def _b4_params(b4: Any) -> dict[str, Any]:
    # These are the selected production B4 settings, not a new prompt version.
    return {
        "temperature": getattr(b4, "B4_TEMPERATURE", 0.0),
        "top_p": getattr(b4, "B4_TOP_P", 0.85),
        "top_k": getattr(b4, "B4_TOP_K", 20),
        "seed": getattr(b4, "B4_RANDOM_SEED", 42),
        "max_tokens": getattr(b4, "B4_MAX_TOKENS", 1024),
        "thinking": False,
        "reasoning_format": "deepseek",
    }


def _cache_key(*, image_sha: str, image_ref: str, payload: dict,
               api_base: str, prompt_version: str, model_fingerprint: str = "") -> str:
    # Include the EXACT original B4 request JSON (including prompt, parameters,
    # image bytes, model). Never match a cached result after a source change.
    material = {
        "cache_version": CACHE_VERSION,
        "image_sha256": image_sha, "image_ref": image_ref,
        "request": payload, "api_base": api_base,
        "prompt_version": prompt_version,
    }
    if model_fingerprint:
        material["model_fingerprint"] = model_fingerprint
    raw = json.dumps(material, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class _SandboxSettings:
    """Prevent the serial B4 payload recorder from writing user artifacts."""
    def __init__(self, original: Any, mineru_dir: Path, sandbox_root: Path):
        self._original = original
        self.mineru_dir = mineru_dir
        self.output_dir = sandbox_root / "outputs"
        self.upload_dir = sandbox_root / "uploads"
        self.VLM_API_KEY = SecretStr("b4-request-recorder")
        self._capture_only = True

    def __getattr__(self, name: str) -> Any:
        return getattr(self._original, name)


def _capture_original_requests(
    b4: Any, settings: Any, batch_id: str, document_id: str,
    manifest: dict, unique_refs: list[str], extracted: Path,
) -> tuple[list[dict], dict]:
    """Capture EXACT production B4 payloads with a network-free MockTransport.

    Original serial function runs ONLY on copied files under TemporaryDirectory.
    No real caption manifest is changed, no HTTP request is sent, no API billed.
    """
    original = getattr(b4, "_p4_serial_caption_markdown_images", None)
    if not callable(original):
        raise RuntimeError("Original B4 serial payload factory missing; installation incomplete")
    markdown_rel = manifest.get("markdown")
    markdown = _safe_file(extracted, markdown_rel, label="Markdown path")
    parent = PurePosixPath(markdown_rel).parent
    captured: list[dict] = []

    def mock_response(req: httpx.Request) -> httpx.Response:
        if req.method != "POST" or not req.url.path.rstrip("/").endswith("/chat/completions"):
            raise RuntimeError("B4 recorder intercepted an unexpected HTTP request")
        payload = json.loads(req.content)
        if not isinstance(payload, dict):
            raise RuntimeError("B4 recorder rejected invalid JSON payload")
        captured.append(payload)
        return httpx.Response(200, json={
            "id": "mock-b4-recording", "object": "chat.completion",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": "该图展示了系统组成、主要模块和相互关系。" * 9}}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 80},
        })

    # Never access production MinIO, DB, artifacts, or caption_manifest here.
    with tempfile.TemporaryDirectory(prefix="cdp_b4_request_capture_") as dirname:
        root = Path(dirname)
        fake_mineru = root / "mineru"
        fake_result = fake_mineru / batch_id / document_id
        fake_extract = fake_result / "extracted"
        fake_extract.mkdir(parents=True)
        source_manifest = settings.mineru_dir / batch_id / document_id / "result_manifest.json"
        shutil.copyfile(source_manifest, fake_result / "result_manifest.json")
        fake_markdown = fake_extract.joinpath(*PurePosixPath(markdown_rel).parts)
        fake_markdown.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(markdown, fake_markdown)
        for ref in unique_refs:
            name = (parent / PurePosixPath(ref)).as_posix()
            source = _safe_file(extracted, name, label="Image reference")
            fake_image = fake_extract.joinpath(*PurePosixPath(name).parts)
            fake_image.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, fake_image)
        fake = _SandboxSettings(settings, fake_mineru, root)
        # Ignore original B4's logging of the dummy responses, but propagate errors.
        with contextlib.redirect_stdout(io.StringIO()):
            serial = original(fake, batch_id, document_id, transport=httpx.MockTransport(mock_response))

    if len(captured) != len(unique_refs):
        raise RuntimeError(f"B4 recorder expected {len(unique_refs)} calls, got {len(captured)}")
    if not isinstance(serial, dict) or serial.get("batch_id") != batch_id or serial.get("document_id") != document_id:
        raise RuntimeError("B4 serial manifest schema not recognized; refusing live requests")
    original_images = serial.get("images", [])
    if not isinstance(original_images, list) or len(original_images) != len(unique_refs):
        raise RuntimeError("B4 serial manifest image schema not recognized")
    # Match requests to images by original B4 order and byte-identical contents.
    # If B4 changes image preprocessing/order in future, fail before spending.
    for ref, payload, record in zip(unique_refs, captured, original_images):
        if record.get("image_ref") != ref:
            raise RuntimeError("B4 recorder response order differs from Markdown references")
        if payload.get("model") != settings.VLM_MODEL or payload.get("stream") is not False:
            raise RuntimeError("B4 recorder model/stream mismatch")
        try:
            content = payload["messages"][0]["content"]
            image_data = next(c["image_url"]["url"] for c in content if c.get("type") == "image_url")
            _, b64 = image_data.split(",", 1)
            actual_sha = hashlib.sha256(base64.b64decode(b64, validate=True)).hexdigest()
        except (KeyError, TypeError, ValueError, StopIteration) as exc:
            raise RuntimeError("B4 recorder image payload is not supported") from exc
        img = _safe_file(extracted, (parent / PurePosixPath(ref)).as_posix(), label="Image reference")
        if actual_sha != hashlib.sha256(img.read_bytes()).hexdigest():
            raise RuntimeError("B4 recorder image differs from the source image")
    return captured, serial


def _cached_item(path: Path, *, key: str, image_ref: str, model: str) -> dict | None:
    if not path.is_file():
        return None
    try:
        wrapper = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if not isinstance(wrapper, dict) or wrapper.get("cache_version") != CACHE_VERSION or wrapper.get("key") != key:
        return None
    item = wrapper.get("item")
    if (not isinstance(item, dict) or item.get("image_ref") != image_ref
            or item.get("model") != model or not isinstance(item.get("caption"), str)
            or not item["caption"].strip()):
        return None
    return item


class CaptionLanguageMismatch(ValueError):
    pass


def _retryable(exc: BaseException) -> bool:
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in RETRYABLE_HTTP
    return isinstance(exc, (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError,
                            CaptionLanguageMismatch))


async def _run(settings: Any, batch_id: str, document_id: str,
               transport: httpx.AsyncBaseTransport | None) -> dict:
    # Import lazily to reuse B4's exact established prompt builder and validator.
    b4 = import_module("app.services.vlm_caption_service")

    b4._validate_hex_id(batch_id)
    b4._validate_hex_id(document_id)
    result_dir = settings.mineru_dir / batch_id / document_id
    extracted = result_dir / "extracted"
    manifest_path = result_dir / "result_manifest.json"
    resource = json.loads(manifest_path.read_text(encoding="utf-8"))
    if resource.get("batch_id") != batch_id or resource.get("document_id") != document_id:
        raise ValueError("Result manifest ID mismatch")
    refs = resource.get("markdown_image_references", [])
    if not isinstance(refs, list) or any(not isinstance(r, str) for r in refs):
        raise ValueError("Invalid markdown_image_references")
    unique_refs = list(dict.fromkeys(refs))
    markdown_rel = resource.get("markdown")
    markdown = _safe_file(extracted, markdown_rel, label="Markdown path")
    parent = PurePosixPath(markdown_rel).parent

    model = str(settings.VLM_MODEL).strip()
    api_base = str(settings.VLM_API_BASE_URL).rstrip("/")
    if not model or not api_base.startswith("https://") and not api_base.startswith("http://"):
        raise ValueError("Invalid VLM model / endpoint")
    version = getattr(settings, "VLM_PROMPT_VERSION", "") or getattr(b4, "B4_PROMPT_VERSION", None)
    if not isinstance(version, str) or not version.startswith("B4-"):
        raise RuntimeError("B4 prompt version not detected; refusing to change caption semantics")
    params = _b4_params(b4)
    requested_concurrency = _setting(settings, "VLM_MAX_CONCURRENCY", 3, 1, 8)
    max_retries = _setting(settings, "VLM_MAX_RETRIES", 2, 0, 5)
    language = getattr(settings, "VLM_CAPTION_LANGUAGE", "auto")
    provider = getattr(settings, "VLM_PROVIDER_ID", "")
    concurrency, runtime_cap = effective_caption_concurrency(
        settings, requested=requested_concurrency, provider_id=provider,
    )
    if concurrency < requested_concurrency:
        print(
            f"[VLM B4] Concurrency capped by runtime limit: "
            f"requested={requested_concurrency} effective={concurrency} cap={runtime_cap}",
            flush=True,
        )

    # Precompute before HTTP calls; unsafe/missing files must fail before any expense.
    checkpoint_dir = settings.mineru_dir.parent / "vlm_checkpoints" / batch_id / document_id
    # Build the request bodies by running the exact existing B4 function only
    # inside a temporary copy, with a synchronous MockTransport (no network).
    payloads, serial_template = _capture_original_requests(
        b4, settings, batch_id, document_id, resource, unique_refs, extracted)
    original_records = serial_template["images"]
    provider = getattr(settings, "VLM_PROVIDER_ID", "")
    adapter = getattr(settings, "_caption_adapter", "")
    model_fingerprint = getattr(settings, "VLM_CONFIG_FINGERPRINT", "")
    work = []
    for ref, payload, original_record in zip(unique_refs, payloads, original_records):
        if adapter == "llama_cpp" or (not adapter and provider == "local"):
            payload = {key: value for key, value in payload.items()
                       if key not in {"thinking", "enable_thinking", "reasoning_format"}}
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        elif adapter == "deepseek_chat":
            payload = {key: payload[key] for key in ("model", "messages", "max_tokens", "temperature", "stream")
                       if key in payload}
            payload["thinking"] = {"type": "disabled"}
        joined = (parent / PurePosixPath(ref)).as_posix()
        img = _safe_file(extracted, joined, label="image reference")
        sha = hashlib.sha256(img.read_bytes()).hexdigest()
        key = _cache_key(image_sha=sha, image_ref=ref, payload=payload,
                         api_base=api_base, prompt_version=version, model_fingerprint=model_fingerprint)
        work.append({"ref": ref, "path": img, "payload": payload,
                     "original_record": original_record, "key": key,
                     "cache": checkpoint_dir / "images" / f"{key}.json"})

    # `caption_manifest.json` is only written when every image succeeds.
    progress_path = checkpoint_dir / "progress.json"
    done = 0
    cache_hits = 0
    failed = 0
    results: dict[str, dict] = {}
    failures: dict[str, str] = {}

    def progress(status: str) -> None:
        _atomic_json(progress_path, {
            "batch_id": batch_id, "document_id": document_id,
            "status": status, "model": model,
            "total_images": len(unique_refs), "completed_images": done,
            "cached_images": cache_hits, "failed_images": failed,
        })
        print(f"[VLM B4] Progress {done}/{len(unique_refs)} cached={cache_hits} failed={failed}", flush=True)

    progress("running")
    api_key = settings.VLM_API_KEY.get_secret_value().strip() if unique_refs else ""
    if unique_refs and not api_key and provider != "local":
        raise RuntimeError("VLM_API_KEY missing")
    timeout = httpx.Timeout(connect=15.0, read=float(settings.VLM_TIMEOUT_SECONDS),
                            write=120.0, pool=30.0)
    sem = asyncio.Semaphore(concurrency)
    limits = httpx.Limits(max_connections=max(4, concurrency), max_keepalive_connections=max(4, concurrency))

    from app.services.provider_transport import model_transport

    async with httpx.AsyncClient(
        base_url=api_base + "/", headers=bearer_headers(api_key),
        timeout=timeout, transport=transport or model_transport(api_base), limits=limits, trust_env=False,
    ) as client:
        async def one(item: dict) -> tuple[str, dict, bool]:
            cached = _cached_item(item["cache"], key=item["key"], image_ref=item["ref"], model=model)
            if cached is not None:
                return item["ref"], cached, True

            async with sem:
                # Payload was generated by original B4 and verified against the
                # actual source image. No prompt or request parameter is rewritten.
                payload = item["payload"]
                from uuid import uuid4
                from app.services.model_calls import ProviderAttempt
                from app.services.model_egress import require_target
                require_target(provider, api_base)
                logical_id = str(uuid4())
                for attempt in range(max_retries + 1):
                    start = time.perf_counter()
                    try:
                        async with ProviderAttempt(provider_id=provider or "unknown", model_name=model,
                                                   purpose="vlm_caption", resource_id=document_id,
                                                   batch_id=batch_id, logical_id=logical_id,
                                                   retry_count=attempt) as observation:
                            response = await client.post("chat/completions", json=payload)
                            observation.received(response)
                            response.raise_for_status()
                            data = response.json()
                            observation.usage(data)
                            choice = data["choices"][0]
                            message = choice["message"]
                            caption = message.get("content")
                            if not isinstance(caption, str) or not caption.strip():
                                raise ValueError("Empty/non-text VLM caption")
                            if choice.get("finish_reason") == "length":
                                raise ValueError("VLM output truncated: increase B4_MAX_TOKENS")
                            if language in ("en", "zh") and b4._text_language(caption) in ({"en", "zh"} - {language}):
                                raise CaptionLanguageMismatch("VLM description language differs from the selected language")
                            usage = data.get("usage") or {}
                        timing = data.get("timings") or {}
                        elapsed = round(time.perf_counter() - start, 3)
                        record = {
                            "image_ref": item["ref"], "caption": caption.strip(),
                            "model": model, "image_name": item["path"].name,
                            "finish_reason": choice.get("finish_reason"),
                            "duration_seconds": elapsed,
                            "prompt_tokens": usage.get("prompt_tokens"),
                            "completion_tokens": usage.get("completion_tokens"),
                            "timings": timing,
                            "context_chars": item["original_record"].get("context_chars", 0),
                        }
                        if "language" in item["original_record"]:
                            record["language"] = item["original_record"]["language"]
                        # Write a durable checkpoint BEFORE counting success.
                        _atomic_json(item["cache"], {
                            "cache_version": CACHE_VERSION, "key": item["key"],
                            "item": record,
                        })
                        print(f"[VLM B4] Image={item['path'].name} Duration={elapsed}s attempt={attempt + 1}", flush=True)
                        return item["ref"], record, False
                    except Exception as exc:
                        if attempt >= max_retries or not _retryable(exc):
                            raise
                        delay = min(12, (2 ** attempt) * 0.8) + random.uniform(0, .2)
                        if isinstance(exc, httpx.HTTPStatusError):
                            delay = max(delay, retry_after(exc.response.headers.get("Retry-After")))
                            if delay > 30:
                                raise
                        code = (f"HTTP_{exc.response.status_code}" if isinstance(exc, httpx.HTTPStatusError)
                                else type(exc).__name__)
                        print(f"[VLM B4] Retry image={item['path'].name} error={code} "
                              f"attempt={attempt + 1}/{max_retries + 1}", flush=True)
                        await asyncio.sleep(delay)
                raise AssertionError("unreachable")

        tasks = [asyncio.create_task(one(item)) for item in work]
        # as_completed stores successful checkpoints even when another image fails.
        for fut in asyncio.as_completed(tasks):
            try:
                ref, item, cached = await fut
                results[ref] = item
                done += 1
                cache_hits += int(cached)
            except Exception as exc:
                failed += 1
                failures[str(failed)] = type(exc).__name__  # no API secrets or payloads
            progress("running")

    if failures:
        progress("partial_failed")
        raise RuntimeError(f"VLM_B4_PARTIAL_FAILURE: completed={done}/{len(unique_refs)} "
                           f"failures={failures}; checkpoints preserved at {checkpoint_dir}")

    output = copy.deepcopy(serial_template)
    output["images"] = [results[r] for r in unique_refs]
    output["captioned_images"] = len(unique_refs)
    if model_fingerprint:
        output["provider"] = provider
        output["model_fingerprint"] = model_fingerprint
    dest = result_dir / "caption_manifest.json"
    candidate = result_dir / f"caption_manifest.json.{uuid.uuid4().hex}.tmp"
    try:
        _atomic_json(candidate, output)
        # B4's pre-existing validator is the compatibility gate for finalize / P3.
        if not b4.is_current_b4_caption_manifest(
                manifest_path=candidate, batch_id=batch_id, document_id=document_id,
                image_refs=refs, model=model, prompt_version=version):
            raise RuntimeError("Generated manifest rejected by existing B4 validator; "
                               "original caption_manifest.json was not replaced")
        os.replace(candidate, dest)
    finally:
        candidate.unlink(missing_ok=True)
    progress("completed")
    return output


def caption_markdown_images_parallel(settings: Any, batch_id: str, document_id: str,
                                      transport: httpx.AsyncBaseTransport | None = None) -> dict:
    """Synchronous interface for existing P3 asyncio.to_thread call sites."""
    return asyncio.run(_run(settings, batch_id, document_id, transport))
