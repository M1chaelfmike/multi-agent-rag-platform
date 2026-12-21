"""Authenticated intermediate image captions, scoped to a single processing Run."""
from hashlib import sha256
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from Crypto.Cipher import AES
from Crypto.Hash import SHA256
from Crypto.Protocol.KDF import HKDF


class CaptionCheckpoint:
    @classmethod
    def create(cls, store, job_id, markdown_id, identity, revision):
        master = store.read_master_key()
        if master is None:  # Unmanaged fixtures have no deployment-bound key.
            return None
        scope = f"cdp/caption/1/{job_id}/{markdown_id}/{identity}/{revision}".encode()
        return cls(store.root.parent / "state" / "caption-checkpoints", master, scope)

    def __init__(self, directory: Path, master: bytes, scope: bytes):
        self.directory = directory
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        if directory.is_symlink():
            raise ValueError("CAPTION_CHECKPOINT_DIRECTORY")
        self.scope = scope
        self.key = HKDF(master, 32, b"", SHA256, context=scope)

    def path(self, image):
        return self.directory / sha256(self.scope + b"\0" + image.encode()).hexdigest()

    def read(self, image):
        try:
            raw = self.path(image).read_bytes()
        except FileNotFoundError:
            return None
        cipher = AES.new(self.key, AES.MODE_GCM, nonce=raw[:12])
        cipher.update(image.encode())
        return cipher.decrypt_and_verify(raw[12:-16], raw[-16:]).decode()

    def write(self, image, caption):
        nonce = os.urandom(12)
        cipher = AES.new(self.key, AES.MODE_GCM, nonce=nonce)
        cipher.update(image.encode())
        encrypted, tag = cipher.encrypt_and_digest(caption.encode())
        raw = nonce + encrypted + tag
        with NamedTemporaryFile(dir=self.directory, delete=False) as tmp:
            tmp.write(raw)
        try:
            os.link(tmp.name, self.path(image))
        except FileExistsError:
            self.read(image)  # First validated response wins.
        finally:
            Path(tmp.name).unlink(missing_ok=True)

    def discard(self, images):
        for image in images:
            try:
                self.path(image).unlink(missing_ok=True)
            except OSError:
                # Cleanup must not turn an already committed artifact into a failure.
                continue
