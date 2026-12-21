"""Private local originals. Only UUID + immutable generation can address a file."""
from contextlib import asynccontextmanager, nullcontext
from dataclasses import dataclass
from hashlib import sha256
import logging
import os
from pathlib import Path
import stat
from uuid import UUID, uuid4

from anyio import to_thread

from app.services.library_document_service import pdf_sha256

BLOCK = 64 * 1024
logger = logging.getLogger(__name__)


class InvalidUpload(Exception):
    pass


class Unavailable(Exception):
    pass


@dataclass(frozen=True)
class Manifest:
    object_id: UUID
    generation: int
    checksum: bytes
    size: int

    @property
    def key(self):
        return f"{self.object_id.hex}.{self.generation}"


def stamp(path):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or path.is_symlink():
        raise Unavailable
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


@dataclass(frozen=True)
class Proof:
    path: Path
    identity: tuple
    checksum: bytes
    size: int
    blocks: tuple = ()

    def check(self):
        if stamp(self.path) != self.identity:
            raise Unavailable


class LocalOriginals:
    def __init__(self, root: Path, limit: int):
        self.root = root.absolute()
        self.limit = limit

    def directory(self, name):
        folder = self.root / name
        if folder.resolve() != folder:
            raise Unavailable
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        return folder

    @asynccontextmanager
    async def stage(self, stream):
        path = self.directory("staging") / uuid4().hex
        digest, size = sha256(), 0
        handle = path.open("xb")
        try:
            with handle:
                async for chunk in stream:
                    size += len(chunk)
                    if size > self.limit:
                        raise InvalidUpload
                    for start in range(0, len(chunk), BLOCK):
                        part = memoryview(chunk)[start:start + BLOCK]
                        digest.update(part)
                        await to_thread.run_sync(handle.write, part)
                handle.flush()
                await to_thread.run_sync(os.fsync, handle.fileno())
            try:
                actual = await to_thread.run_sync(pdf_sha256, path)
            except ValueError:
                raise InvalidUpload from None
            if actual != (digest.hexdigest(), size):
                raise Unavailable
            yield Proof(path, stamp(path), digest.digest(), size)
        finally:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                logger.error("Private staging cleanup pending request=%s", path.name)

    def publish(self, staged, manifest):
        if (staged.checksum, staged.size) != (manifest.checksum, manifest.size):
            raise Unavailable
        staged.check()
        # Same volume only. A hard link publishes the complete, closed inode without replacement.
        target = self.directory("originals") / manifest.key
        os.link(staged.path, target)
        if stamp(target) != staged.identity:
            raise Unavailable
        if os.name == "posix":
            fd = os.open(target.parent, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)

    def verify(self, manifest, incoming=None):
        path = self.directory("originals") / manifest.key
        try:
            before = stamp(path)
            digest, blocks = sha256(), []
            if before[2] != manifest.size:
                raise Unavailable
            if incoming:
                incoming.check()
            compare = incoming.path.open("rb") if incoming else nullcontext()
            with path.open("rb") as source, compare as other:
                while part := source.read(BLOCK):
                    if other and other.read(BLOCK) != part:
                        raise Unavailable
                    digest.update(part)
                    blocks.append(sha256(part).digest())
                if other and other.read(1):
                    raise Unavailable
            if digest.digest() != manifest.checksum or stamp(path) != before:
                raise Unavailable
            return Proof(path, before, digest.digest(), before[2], tuple(blocks))
        except (OSError, Unavailable):
            logger.error("Original verification failed object=%s", manifest.key)
            raise Unavailable from None
