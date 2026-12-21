"""MinerU pipeline protocol and immutable parse bundle. Never extract an archive."""
import asyncio
from dataclasses import dataclass
from hashlib import sha256
import io
import json
import os
import zlib
from pathlib import PurePosixPath, PureWindowsPath
import re
import stat
from types import SimpleNamespace
from uuid import UUID
import zipfile

from pydantic import Field, StrictBool
from minio.error import S3Error

from app.schemas.knowledge import Input
from app.services.asset_storage import Unavailable, stamp
from app.services.mineru_client import MinerUClient

LIMIT = 32 * 1024**2
SCHEMA = "mineru-parse-zip/1"
IMPLEMENTATION = "pipeline-adapter/1"


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                             allow_nan=False).encode()).digest()


class Options(Input):
    language: str = Field(default="ch", pattern="^(ch|en|chinese_cht|japan|korean)$")
    ocr: StrictBool = False
    table: StrictBool = True


@dataclass(frozen=True)
class Binding:
    """Installed by the operator, never read from a request or a KB."""
    service: UUID
    build_sha256: str
    weights_sha256: str

    def specification(self):
        if not all(isinstance(x, str) and re.fullmatch("[a-f0-9]{64}", x)
                   for x in (self.build_sha256, self.weights_sha256)):
            raise Unavailable
        return dict(provider="mineru", registry="pipeline", build=self.build_sha256,
                    weights=self.weights_sha256, layout="pipeline-default", preprocessing="pdf/1")


def computation(source, options, binding):
    model = binding.specification()
    data = dict(schema=SCHEMA, implementation=IMPLEMENTATION, model=model,
                options=options.model_dump(), source=source, parents=[], kind="parse", slot="root")
    return data


def fingerprints(spec):
    return dict(i=digest([1, spec["source"], spec["parents"]]), c=digest([1, spec["options"]]),
                m=digest([1, spec["model"], spec["options"]]), impl=spec["implementation"],
                schema=spec["schema"])


def safe_name(name):
    if not name or len(name) > 240 or len(name.split("/")) > 12:
        raise ValueError
    for part in name.split("/"):
        if (not re.fullmatch(r"[\w.-]+", part) or part.endswith(".")
                or PureWindowsPath(part).is_reserved()):
            raise ValueError
    return name


def manifest(raw):
    try:
        return _manifest(raw)
    except (zipfile.BadZipFile, zlib.error, RecursionError, UnicodeError, NotImplementedError) as error:
        raise ValueError("Malformed parse bundle") from error


def _manifest(raw):
    if not 0 < len(raw) <= LIMIT or not raw.startswith(b"PK\x03\x04"):
        raise ValueError
    entries, images, names, total = {}, set(), set(), 0
    markdown = None
    # Cap central-directory expansion before ZipFile builds ZipInfo objects.
    if raw.count(b"PK\x01\x02") > 1024:
        raise ValueError
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        for entry in archive.infolist():
            if entry.orig_filename != entry.filename or entry.flag_bits & 1:
                raise ValueError
            name = safe_name(entry.filename.removesuffix("/"))
            mode = stat.S_IFMT(entry.external_attr >> 16)
            if mode and mode != (stat.S_IFDIR if entry.is_dir() else stat.S_IFREG):
                raise ValueError
            if name.casefold() in names or entry.compress_type not in (0, 8):
                raise ValueError
            names.add(name.casefold())
            if entry.is_dir():
                continue
            total += entry.file_size
            if total > 2 * LIMIT or not 0 < entry.file_size <= min(LIMIT, 200 * entry.compress_size):
                raise ValueError
            body = archive.read(entry)
            if len(body) != entry.file_size:
                raise ValueError
            if name.endswith(".md"):
                if markdown is not None or not body.strip():
                    raise ValueError
                markdown = (PurePosixPath(name).parent, body.decode("utf8"))
            elif name.endswith(".json"):
                parsed = json.loads(body)
                if not isinstance(parsed, (list, dict)):
                    raise ValueError
                if name.endswith("_middle.json") and not (isinstance(parsed, dict)
                                                          and isinstance(parsed.get("pdf_info"), list)):
                    raise ValueError
                if name.endswith("_content_list.json") and not isinstance(parsed, list):
                    raise ValueError
            elif name.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
                if not body.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"RIFF")):
                    raise ValueError
                images.add(name)
            else:
                raise ValueError
            entries[name] = [len(body), sha256(body).hexdigest()]
    if (not markdown or sum(n.endswith("_middle.json") for n in entries) != 1
            or sum(n.endswith("_content_list.json") for n in entries) != 1):
        raise ValueError
    folder, text = markdown
    refs = re.findall(r"!\[[^\]]*\]\(([^)]*)\)", text)
    if (len(refs) != text.count("![") or re.search(r"<\s*img\b", text, re.I)
            or any(str(folder / safe_name(ref)) not in images for ref in refs)):
        raise ValueError
    return dict(entries=entries, images=sorted(images), references=refs)


@dataclass(frozen=True)
class RemoteProof:
    bundles: object
    bucket: str
    key: str
    checksum: bytes
    size: int

    def check(self):
        self.bundles._read_minio_bytes(self.key, self.checksum, self.size)


class Bundles:
    """Authority-owned immutable store; local canonical, MinIO optional per object."""

    def __init__(self, originals):
        self.root = originals.directory("sealed")
        self._remote = None

    @staticmethod
    def _validate_key(key):
        if not re.fullmatch(r"([0-9a-f]{32}/){3}[1-9]\d*/[0-9a-f]{32}\.[1-9]\d*\.zip", key):
            raise Unavailable
        return key

    def _remote_config(self):
        if self._remote is None:
            from minio import Minio
            from app.core.config import get_settings

            settings = get_settings()
            endpoint = settings.MINIO_ENDPOINT.strip()
            access = settings.MINIO_ACCESS_KEY.get_secret_value()
            secret = settings.MINIO_SECRET_KEY.get_secret_value()
            bucket = settings.MINIO_ARTIFACTS_BUCKET.strip()
            if not endpoint or not access or not secret or not bucket:
                self._remote = False
            else:
                self._remote = (
                    Minio(endpoint, access_key=access, secret_key=secret,
                          secure=settings.MINIO_SECURE),
                    bucket,
                )
        return self._remote or None

    def remote_available(self):
        return self._remote_config() is not None

    def path(self, key):
        self._validate_key(key)
        path = self.root / key
        if path.resolve() != path:
            raise Unavailable
        return path

    def _read_minio_bytes(self, key, checksum, size):
        remote = self._remote_config()
        if remote is None:
            raise Unavailable
        client, bucket = remote
        try:
            response = client.get_object(bucket, key)
            raw = bytearray()
            try:
                for part in response.stream(64 * 1024):
                    raw.extend(part)
                    if len(raw) > LIMIT or len(raw) > size:
                        raise Unavailable
            finally:
                response.close()
                response.release_conn()
        except Unavailable:
            raise
        except (OSError, S3Error):
            raise Unavailable from None
        if len(raw) != size or sha256(raw).digest() != checksum:
            raise Unavailable
        return bytes(raw)

    def read_remote(self, obj):
        remote = self._remote_config()
        if remote is None or getattr(obj, "backend", "") != "minio":
            raise Unavailable
        self._validate_key(obj.object_key)
        if not 0 < obj.size <= LIMIT:
            raise Unavailable
        raw = self._read_minio_bytes(obj.object_key, obj.checksum, obj.size)
        return raw, RemoteProof(
            self, remote[1], obj.object_key, obj.checksum, obj.size,
        )

    def seal(self, key, data, *, backend="local"):
        self._validate_key(key)
        if backend == "minio":
            remote = self._remote_config()
            if remote is None or not 0 < len(data) <= LIMIT:
                raise Unavailable
            client, bucket = remote
            try:
                try:
                    client.stat_object(bucket, key)
                except S3Error as exc:
                    if exc.code not in {"NoSuchKey", "NoSuchObject"}:
                        raise
                else:
                    raise Unavailable
                client.put_object(
                    bucket, key, io.BytesIO(data), len(data),
                    content_type="application/zip",
                    metadata={"sha256": sha256(data).hexdigest()},
                )
                self._read_minio_bytes(key, sha256(data).digest(), len(data))
                return
            except Unavailable:
                self._remove_minio_quietly(client, bucket, key)
                raise
            except (OSError, S3Error):
                self._remove_minio_quietly(client, bucket, key)
                raise Unavailable from None
        if backend != "local":
            raise Unavailable
        path = self.path(key)
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        path.chmod(0o400)

    @staticmethod
    def _remove_minio_quietly(client, bucket, key):
        try:
            client.remove_object(bucket, key)
        except Exception:
            pass

    def verify(self, obj):
        path = self.path(obj.object_key)
        before = stamp(path)
        if before[2] != obj.size or obj.size > LIMIT or path.stat().st_mode & 0o222:
            raise Unavailable
        raw = path.read_bytes()
        if sha256(raw).digest() != obj.checksum or stamp(path) != before:
            raise Unavailable
        return manifest(raw), before


class Pipeline:
    """Explicit managed transport only. No ambient URL, provider discovery or redirects."""
    def __init__(self, binding, transport, base_url):
        import httpx
        from app.services.infrastructure_clients import PinnedMineruTransport
        if not isinstance(transport, (httpx.MockTransport, PinnedMineruTransport)):
            raise Unavailable
        self.binding, self.transport = binding, transport
        self.settings = SimpleNamespace(MINERU_API_BASE_URL=base_url)

    async def parse(self, pdf, options, guard):
        from app.services.infrastructure_clients import PinnedMineruTransport
        transport = self.transport
        if isinstance(transport, PinnedMineruTransport):
            transport = PinnedMineruTransport(transport.target)
        async with MinerUClient(self.settings, transport) as client:
            data = dict(backend="pipeline", parse_method="ocr" if options["ocr"] else "auto",
                        lang_list=options["language"], table_enable=str(options["table"]).lower(),
                        return_md="true", return_images="true", return_middle_json="true",
                        return_content_list="true", response_format_zip="true")
            await guard()
            response = await client.client.post("/tasks", data=data,
                                                files={"files": ("source.pdf", pdf, "application/pdf")})
            response.raise_for_status()
            task = response.json()["task_id"]
            client._check_task_id(task)
            while True:
                await guard()
                current = await client.get_task(task)
                if current.get("task_id", task) != task:
                    raise ValueError
                state = current["status"].lower()
                if state == "completed":
                    break
                if state not in ("pending", "queued", "running", "processing"):
                    raise ValueError
                await asyncio.sleep(0.25)
            await guard()
            async with client.client.stream("GET", f"/tasks/{task}/result",
                                            headers={"Accept-Encoding": "identity"}) as result:
                result.raise_for_status()
                if result.status_code != 200 or result.headers.get("content-encoding", "identity") != "identity":
                    raise ValueError
                raw = bytearray()
                async for part in result.aiter_bytes():
                    if len(raw) + len(part) > LIMIT:
                        raise ValueError
                    raw.extend(part)
                return bytes(raw)
