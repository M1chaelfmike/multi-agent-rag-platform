"""Local first-run state, independent of PostgreSQL and deployment YAML."""

from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from secrets import token_bytes
import stat
from tempfile import mkstemp
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator


CONFIG_NAME = "database.json"
PASSWORD_NAME = "postgres.password"
MASTER_KEY_NAME = "credential-master-v1.key"
_DEPLOYMENT = os.environ.get("CDP_DEPLOYMENT_TARGET", "development")
if _DEPLOYMENT not in {"development", "production"}:
    raise RuntimeError("INVALID_DEPLOYMENT_TARGET")
V5_PRODUCTION = _DEPLOYMENT == "production"
V5_DB = "cdp_v5_prod" if V5_PRODUCTION else "cdp_v5_dev"
V5_APP = "cdp_v5_app"
V5_MIGRATOR = "cdp_v5_migrator"


class BootstrapError(RuntimeError):
    pass


V5_ENDPOINTS = (
    frozenset({("cdp-v5-prod-postgres-1", 5432)}) if V5_PRODUCTION else
    frozenset({("127.0.0.1", 25432), ("cdp-v5-dev-postgres-1", 5432)})
)


class Target(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    host: str = Field(min_length=1, max_length=253)
    port: int = Field(default=5432, ge=1, le=65535)
    database: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_-]{0,62}$")
    username: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_-]{0,62}$")
    ssl_mode: Literal["disable", "require", "verify-ca", "verify-full"] = "require"

    @field_validator("host")
    @classmethod
    def validate_host(cls, host: str) -> str:
        from ipaddress import ip_address

        try:
            return str(ip_address(host))
        except ValueError:
            if any(not re.fullmatch(r"[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?", part)
                   for part in host.split(".")):
                raise ValueError("Invalid database host") from None
            return host.lower()

    @property
    def v5(self):
        return (V5_PRODUCTION or self.database.startswith("cdp_v5_") or self.username.startswith("cdp_v5_")
                or (self.host, self.port) in V5_ENDPOINTS)

    def require_role(self, role: str):
        if (self.host, self.port) not in V5_ENDPOINTS or (self.database, self.username) != (V5_DB, role):
            raise BootstrapError("DATABASE_TARGET_UNSAFE")

    def database_settings(self, password: SecretStr):
        from app.db.settings import DatabaseSettings

        if self.v5:
            self.require_role(V5_APP)

        return DatabaseSettings.from_bootstrap(
            DATABASE_HOST=self.host,
            DATABASE_PORT=self.port,
            DATABASE_NAME=self.database,
            DATABASE_USER=self.username,
            DATABASE_SSL_MODE=self.ssl_mode,
            DATABASE_PASSWORD=password,
            DATABASE_POOL_SIZE=3,
            DATABASE_MAX_OVERFLOW=2,
            DATABASE_POOL_TIMEOUT_SECONDS=10,
            DATABASE_CONNECT_TIMEOUT_SECONDS=4,
        )


class Candidate(Target):
    password: SecretStr = Field(min_length=1, max_length=1024)

    @property
    def target(self) -> Target:
        return Target(**self.model_dump(include=set(Target.model_fields)))

    def confirmation(self, action: str, revision: str | None, identity: str | None) -> str:
        # Use exact, canonical values to bind confirmation to the tested candidate.
        # The API returns an HMAC of this digest, never the digest itself.
        value = [self.target.model_dump(), self.password.get_secret_value(), action, revision, identity]
        return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


class Committed(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: Literal[1] = 1
    state: Literal["committed"] = "committed"
    postgres: Target
    password_ref: Literal["postgres.password"] = PASSWORD_NAME


def _is_link(info: os.stat_result) -> bool:
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & 0x400)


def _regular_fd(path: Path, flags: int) -> int:
    try:
        before = path.lstat()
    except FileNotFoundError:
        before = None
    if before and (_is_link(before) or not stat.S_ISREG(before.st_mode) or before.st_nlink != 1):
        raise BootstrapError("BOOTSTRAP_INVALID")
    fd = os.open(path, flags | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0), 0o600)
    try:
        info = os.fstat(fd)
        after = path.lstat()
        if (_is_link(after) or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                or not os.path.samestat(info, after) or (before and not os.path.samestat(before, info))
                or (os.name == "posix" and info.st_mode & 0o077)):
            raise BootstrapError("BOOTSTRAP_INVALID")
        return fd
    except BaseException:
        os.close(fd)
        raise


def _read(path: Path, limit: int) -> bytes:
    with os.fdopen(_regular_fd(path, os.O_RDONLY | getattr(os, "O_BINARY", 0)), "rb") as stream:
        value = stream.read(limit + 1)
    if not value or len(value) > limit:
        raise BootstrapError("BOOTSTRAP_INVALID")
    return value


def _replace(path: Path, data: bytes) -> None:
    if os.path.lexists(path):
        os.close(_regular_fd(path, os.O_RDONLY))
    fd, temp = mkstemp(prefix=".stage-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
        if os.name == "posix":
            dir_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
    finally:
        Path(temp).unlink(missing_ok=True)


class BootstrapStore:
    def __init__(self, data_dir: Path):
        self.root = data_dir.absolute() / "bootstrap"

    @property
    def managed(self) -> bool:
        return (V5_PRODUCTION or os.environ.get("CDP_DATABASE_BOOTSTRAP") == "1"
                or os.path.lexists(self.root / CONFIG_NAME))

    def _validate_directory(self, create: bool = False) -> None:
        # DATA_DIR is deployment-owned. Reject links in the path, including Windows junctions.
        for path in reversed(self.root.parents):
            info = path.lstat()
            if _is_link(info) or not stat.S_ISDIR(info.st_mode):
                raise BootstrapError("BOOTSTRAP_INVALID")
        if create:
            self.root.mkdir(mode=0o700, exist_ok=True)
        info = self.root.lstat()
        if (_is_link(info) or not stat.S_ISDIR(info.st_mode)
                or (os.name == "posix" and info.st_mode & 0o077)):
            raise BootstrapError("BOOTSTRAP_INVALID")

    def load(self) -> tuple[Target, SecretStr] | None:
        if not os.path.lexists(self.root):
            return None
        try:
            self._validate_directory()
            if not os.path.lexists(self.root / CONFIG_NAME):
                return None
            committed = Committed.model_validate_json(_read(self.root / CONFIG_NAME, 8192))
            if committed.postgres.v5:
                committed.postgres.require_role(V5_APP)
            password = _read(self.root / committed.password_ref, 4096).decode("utf8")
            return committed.postgres, SecretStr(password)
        except (OSError, ValueError):
            raise BootstrapError("BOOTSTRAP_INVALID") from None

    @contextmanager
    def lock(self, *, create: bool = True):
        with self._lock_file(".setup.lock", create=create):
            yield

    @contextmanager
    def _lock_file(self, name: str, *, create: bool = True, blocking: bool = False):
        self._validate_directory(create=create)
        flags = os.O_RDWR | getattr(os, "O_BINARY", 0)
        fd = _regular_fd(self.root / name, flags | (os.O_CREAT if create else 0))
        try:
            try:
                if os.name == "posix":
                    import fcntl

                    fcntl.flock(fd, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
                else:
                    import msvcrt

                    msvcrt.locking(fd, msvcrt.LK_LOCK if blocking else msvcrt.LK_NBLCK, 1)
            except OSError:
                raise BootstrapError("INITIALIZING") from None
            yield
        finally:
            os.close(fd)

    def initializing(self) -> bool:
        if not os.path.lexists(self.root / ".setup.lock"):
            return False
        try:
            with self.lock(create=False):
                return False
        except BootstrapError as exc:
            if str(exc) != "INITIALIZING":
                raise
            return True

    def commit(self, candidate: Candidate) -> None:
        if candidate.v5:
            candidate.require_role(V5_APP)
        if self.load() is not None:
            raise BootstrapError("SETUP_LOCKED")
        _replace(self.root / PASSWORD_NAME, candidate.password.get_secret_value().encode())
        _replace(self.root / CONFIG_NAME, Committed(postgres=candidate.target).model_dump_json().encode())

    def worker_candidate(self) -> Candidate:
        """Same pinned DB as the application, independent worker-only secret mount."""
        from app.db.worker_acl_0042 import WORKER

        try:
            pair = self.load()
            if pair is None:
                raise BootstrapError("WORKER_DATABASE_SETUP_REQUIRED")
            target, app_password = pair
            target.require_role(V5_APP)
            password = _read(Path("/run/secrets/cdp_v5_worker_password"), 1024).decode("ascii").rstrip("\r\n")
            if not password.strip() or password == app_password.get_secret_value():
                raise BootstrapError("WORKER_CREDENTIAL_REQUIRED")
            return Candidate(**target.model_dump(exclude={"username"}),
                             username=WORKER, password=SecretStr(password))
        except (OSError, ValueError, BootstrapError):
            raise BootstrapError("WORKER_CREDENTIAL_REQUIRED") from None

    def migration_candidate(self, app: Candidate) -> Candidate:
        """Operator only. Never consulted by load(), status or runtime pools."""
        app.require_role(V5_APP)
        self._validate_directory()
        directory = self.root.parent / "operator"
        try:
            info = directory.lstat()
            if (_is_link(info) or not stat.S_ISDIR(info.st_mode)
                    or (os.name == "posix" and info.st_mode & 0o077)):
                raise BootstrapError("DATABASE_MIGRATION_CREDENTIAL_REQUIRED")
            password = _read(directory / "migration.password", 1024).decode("ascii")
            if not password or password == app.password.get_secret_value():
                raise BootstrapError("DATABASE_MIGRATION_CREDENTIAL_REQUIRED")
            return Candidate(**app.target.model_dump(exclude={"username"}),
                             username=V5_MIGRATOR, password=SecretStr(password))
        except (OSError, ValueError):
            raise BootstrapError("DATABASE_MIGRATION_CREDENTIAL_REQUIRED") from None

    def proof_key(self) -> bytes:
        # Independent from the credential key. Needed even before database setup.
        path = self.root / "confirmation.key"
        with self._lock_file(".confirmation.lock", blocking=True):
            if not os.path.lexists(path):
                _replace(path, token_bytes(32))
            key = _read(path, 32)
            if len(key) != 32:
                raise BootstrapError("BOOTSTRAP_INVALID")
            return key

    @contextmanager
    def admin_sessions(self):
        # No network I/O under this lock. Only hashes of opaque IDs are persisted.
        path = self.root / "sessions.json"
        with self._lock_file(".sessions.lock", blocking=True):
            sessions = json.loads(_read(path, 65536)) if os.path.lexists(path) else {}
            yield sessions
            _replace(path, json.dumps(sessions).encode())

    def read_master_key(self) -> bytes | None:
        path = self.root / MASTER_KEY_NAME
        if not os.path.lexists(path):
            return None
        self._validate_directory()
        key = _read(path, 32)
        if len(key) != 32:
            raise BootstrapError("BOOTSTRAP_INVALID")
        return key

    def initialize_master_key(self) -> bytes:
        # Called only after PostgreSQL confirms there is no existing key binding.
        with self._lock_file(".credential-master.lock"):
            existing = self.read_master_key()
            if existing is not None:
                return existing
            key = token_bytes(32)
            _replace(self.root / MASTER_KEY_NAME, key)
            return key
