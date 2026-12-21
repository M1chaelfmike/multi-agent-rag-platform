"""AES-GCM envelopes and the PostgreSQL binding to the offline master key."""

from dataclasses import dataclass, field
from hashlib import sha256
import hmac
import json
from secrets import token_bytes
from uuid import UUID, uuid4

from Crypto.Cipher import AES
from pydantic import SecretStr
from sqlalchemy import text

from app.db.bootstrap_store import BootstrapError, BootstrapStore
from app.schemas.dynamic_configuration import ConfigurationError, CredentialKind


ALGORITHM = "AES-256-GCM"
KEY_VERSION = 1
KEY_INIT_LOCK = 4209411102


@dataclass(frozen=True)
class MasterKey:
    raw: bytes = field(repr=False)

    @property
    def key_id(self) -> str:
        return hmac.new(self.raw, b"CDP dynamic configuration master key v1", sha256).hexdigest()


def _read_key(store: BootstrapStore) -> MasterKey | None:
    try:
        raw = store.read_master_key()
    except (BootstrapError, OSError):
        raise ConfigurationError("CREDENTIAL_MASTER_KEY_INVALID") from None
    return MasterKey(raw) if raw is not None else None


async def master_key(connection, store: BootstrapStore, *, initialize: bool = False) -> MasterKey | None:
    statement = text("SELECT key_version, key_id FROM dynamic_config_keys ORDER BY key_version")
    bindings = (await connection.execute(statement)).all()
    if initialize and not bindings:
        await connection.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": KEY_INIT_LOCK})
        bindings = (await connection.execute(statement)).all()
    if bindings:
        key = _read_key(store)
        if key is None:
            raise ConfigurationError("CREDENTIAL_MASTER_KEY_MISSING")
        if len(bindings) != 1 or bindings[0].key_version != KEY_VERSION:
            raise ConfigurationError("CREDENTIAL_KEY_VERSION_UNSUPPORTED")
        if not hmac.compare_digest(bindings[0].key_id, key.key_id):
            raise ConfigurationError("CREDENTIAL_MASTER_KEY_MISMATCH")
        return key
    if not initialize:
        return None
    if (await connection.execute(text("SELECT EXISTS (SELECT 1 FROM dynamic_configuration)"))).scalar_one():
        raise ConfigurationError("CREDENTIAL_MASTER_KEY_UNBOUND")
    # The local file may survive an aborted transaction. Bind that same key on retry.
    try:
        key = MasterKey(store.initialize_master_key())
    except (BootstrapError, OSError):
        raise ConfigurationError("CREDENTIAL_MASTER_KEY_UNAVAILABLE") from None
    await connection.execute(text("INSERT INTO dynamic_config_keys (key_version,key_id) VALUES (:version,:id)"),
                             {"version": KEY_VERSION, "id": key.key_id})
    return key


@dataclass(frozen=True)
class CredentialIdentity:
    config_id: str
    slot: str
    kind: CredentialKind
    scope: str

    def aad(self, credential_id: UUID, key: MasterKey) -> bytes:
        return json.dumps(["cdp.dynamic-credential", ALGORITHM, KEY_VERSION, key.key_id,
                           str(credential_id), self.config_id, self.slot, self.kind, self.scope],
                          separators=(",", ":")).encode()


def encrypt(key: MasterKey, identity: CredentialIdentity, value: SecretStr) -> dict:
    try:
        nonce = token_bytes(12)
        credential_id = uuid4()
        cipher = AES.new(key.raw, AES.MODE_GCM, nonce=nonce, mac_len=16)
        cipher.update(identity.aad(credential_id, key))
        ciphertext, tag = cipher.encrypt_and_digest(value.get_secret_value().encode("utf-8"))
        return {"config_id": identity.config_id, "slot": identity.slot, "kind": identity.kind,
                "scope": identity.scope, "credential_id": credential_id, "key_version": KEY_VERSION,
                "algorithm": ALGORITHM, "key_id": key.key_id, "nonce": nonce, "ciphertext": ciphertext + tag}
    except (TypeError, ValueError):
        raise ConfigurationError("CREDENTIAL_ENCRYPTION_FAILED") from None


def decrypt(key: MasterKey, identity: CredentialIdentity, row) -> SecretStr:
    try:
        if (row["kind"] != identity.kind or row["scope"] != identity.scope
                or row["key_version"] != KEY_VERSION or row["algorithm"] != ALGORITHM
                or not hmac.compare_digest(row["key_id"], key.key_id)):
            raise ValueError("Credential context mismatch")
        cipher = AES.new(key.raw, AES.MODE_GCM, nonce=row["nonce"], mac_len=16)
        cipher.update(identity.aad(row["credential_id"], key))
        payload = row["ciphertext"]
        return SecretStr(cipher.decrypt_and_verify(payload[:-16], payload[-16:]).decode("utf-8"))
    except (TypeError, ValueError):
        raise ConfigurationError("CREDENTIAL_DECRYPTION_FAILED") from None
