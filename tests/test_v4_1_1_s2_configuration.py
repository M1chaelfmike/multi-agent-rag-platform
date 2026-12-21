import asyncio
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase, TestCase, skipUnless
from unittest.mock import patch

from pydantic import SecretStr, ValidationError
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

from app.db.bootstrap_store import MASTER_KEY_NAME, BootstrapStore
from app.schemas.dynamic_configuration import ConfigurationError, CredentialKind, Restore, Save
from app.services.configuration_credentials import CredentialIdentity, MasterKey, decrypt, encrypt
from app.services.dynamic_configuration import DynamicConfiguration, Repository
from tests.test_v4_s3_model_registry import fixture_database


FIRST = "synthetic-s2-first-key"
SECOND = "synthetic-s2-second-key"
DEEPSEEK = "provider.deepseek"
SILICONFLOW = "provider.siliconflow"
MINIO = "infrastructure.minio"
MILVUS = "infrastructure.milvus"


def save(revision=0, endpoint="https://fixture.example/v1", credentials=None, *, enabled=True):
    return Save.model_validate({"expected_revision": revision,
                                "settings": {"endpoint": endpoint, "enabled": enabled},
                                "credentials": credentials or {}})


def replacement(value, slot="api_key"):
    return {slot: {"action": "REPLACE", "value": value}}


class ConfigurationContractTests(TestCase):
    def test_schema_rejects_credential_fields_in_settings_and_ambiguous_secret_actions(self):
        for endpoint in ("https://user:p@fixture.example", "https://fixture.example/?auth=key",
                         "https://fixture.example/#secret", "https://fixture.example/path-credential", "file:///tmp/value"):
            with self.subTest(endpoint=endpoint), self.assertRaises(ValidationError):
                save(endpoint=endpoint)
        for action in ({"action": "KEEP", "value": None}, {"action": "CLEAR", "value": ""},
                       {"action": "REPLACE", "value": ""}, {"action": "REPLACE", "value": "   "}):
            with self.subTest(action=action), self.assertRaises(ValidationError):
                save(credentials={"api_key": action})
        with self.assertRaises(ValidationError):
            Save.model_validate({"expected_revision": 0, "settings": {"endpoint": "https://fixture.example", "secret": FIRST}})

    def test_cipher_binds_identity_slot_kind_and_scope_for_each_credential_kind(self):
        key = MasterKey(bytes(range(32)))
        for kind in CredentialKind:
            identity = CredentialIdentity("provider.a", "auth", kind, "https://fixture.example/")
            row = encrypt(key, identity, SecretStr(FIRST))
            self.assertNotIn(FIRST.encode(), row["ciphertext"])
            self.assertNotEqual(encrypt(key, identity, SecretStr(FIRST))["nonce"], row["nonce"])
            self.assertEqual(decrypt(key, identity, row).get_secret_value(), FIRST)
            for changed in (CredentialIdentity("provider.b", identity.slot, kind, identity.scope),
                            CredentialIdentity(identity.config_id, "other", kind, identity.scope),
                            CredentialIdentity(identity.config_id, identity.slot, kind, "https://other.example/")):
                with self.assertRaisesRegex(ConfigurationError, "CREDENTIAL_DECRYPTION_FAILED"):
                    decrypt(key, changed, row)
            corrupt = row["ciphertext"][:-1] + bytes([row["ciphertext"][-1] ^ 1])
            with self.assertRaisesRegex(ConfigurationError, "CREDENTIAL_DECRYPTION_FAILED"):
                decrypt(key, identity, {**row, "ciphertext": corrupt})


@skipUnless(os.environ.get("CDP_S2_DB_TEST") == "1", "requires disposable PostgreSQL at 0016")
class ConfigurationPostgresTests(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        database = fixture_database()
        temp = TemporaryDirectory(prefix="s2-configuration-")
        self.addCleanup(temp.cleanup)
        self.addAsyncCleanup(database.dispose)
        self.db = database
        self.store = BootstrapStore(Path(temp.name))
        self.service = DynamicConfiguration(database, self.store)

    async def scalar(self, statement):
        async with self.db.engine.connect() as conn:
            return (await conn.execute(text(statement))).scalar_one()

    async def test_real_transactions_key_lifecycle_and_history(self):
        svc = self.service
        self.assertEqual(await svc.readiness(), {"state": "KEY_UNINITIALIZED", "revisions": {}})
        with self.assertRaisesRegex(ConfigurationError, "CONFIGURATION_UNSET"):
            await svc.resolve(DEEPSEEK)

        api, worker = svc, DynamicConfiguration(self.db, self.store)
        first, second = await asyncio.gather(
            api.save(DEEPSEEK, save(credentials=replacement(FIRST)), "manager-a"),
            worker.save(SILICONFLOW, save(0, "https://retrieval.example/v1", replacement(SECOND)), "manager-b"),
        )
        self.assertEqual((first["revision"], second["revision"]), (1, 1))
        self.assertEqual(await self.scalar("SELECT count(*) FROM dynamic_config_keys"), 1)
        self.assertEqual(await self.scalar("SELECT count(DISTINCT key_id) FROM dynamic_credentials"), 1)
        key_file = self.store.root / MASTER_KEY_NAME
        self.assertEqual(key_file.stat().st_mode & 0o777, 0o600)
        original_key = key_file.read_bytes()
        self.assertEqual(len(original_key), 32)
        self.assertEqual((await worker.resolve(DEEPSEEK)).credentials["api_key"].get_secret_value(), FIRST)

        pending = save(1, credentials={"api_key": {"action": "KEEP"}})
        races = await asyncio.gather(api.save(DEEPSEEK, pending, "manager-a"), worker.save(DEEPSEEK, pending, "manager-b"),
                                     return_exceptions=True)
        winner, conflict = next(row for row in races if isinstance(row, dict)), next(row for row in races if isinstance(row, ConfigurationError))
        self.assertEqual((winner["revision"], conflict.status, str(conflict)), (2, 409, "CONFIGURATION_REVISION_CONFLICT"))
        with self.assertRaisesRegex(ConfigurationError, "CONFIGURATION_CREDENTIAL_SCOPE_CHANGED"):
            await svc.save(DEEPSEEK, save(2, "https://changed.example"), "manager-a")
        await svc.save(DEEPSEEK, save(2, "https://changed.example", replacement(SECOND)), "manager-a")
        resolved = await worker.resolve(DEEPSEEK)
        self.assertEqual(resolved.reference.revision, 3)
        self.assertEqual(resolved.credentials["api_key"].get_secret_value(), SECOND)
        self.assertNotIn(SECOND, resolved.reference.model_dump_json())
        self.assertNotIn(SECOND, repr(resolved))

        restore = Restore(expected_revision=3, source_revision=1)
        with self.assertRaisesRegex(ConfigurationError, "CONFIGURATION_CREDENTIAL_SCOPE_CHANGED"):
            await svc.save(DEEPSEEK, restore, "manager-a")
        clear = Restore(expected_revision=3, source_revision=1, credentials={"api_key": {"action": "CLEAR"}})
        public = await svc.save(DEEPSEEK, clear, "manager-a")
        self.assertEqual((public["revision"], public["credentials"]["api_key"]), (4, "unset"))
        with self.assertRaisesRegex(ConfigurationError, "CONFIGURATION_CREDENTIAL_UNSET"):
            await worker.resolve(DEEPSEEK)
        events = await svc.history(DEEPSEEK)
        self.assertEqual([event["revision"] for event in events], [4, 3, 2, 1])
        self.assertEqual(events[0]["restored_from"], 1)
        self.assertEqual(events[0]["credential_actions"], {"api_key": "CLEAR"})
        for value in (FIRST, SECOND):
            self.assertNotIn(value, json.dumps([public, events], default=str))
        with self.assertRaises(DBAPIError):
            async with self.db.engine.begin() as conn:
                await conn.execute(text("UPDATE dynamic_config_events SET actor='invalid rewrite'"))

        await self._assert_rollback()

        # Wrong and missing keys are read-time failures. A rejected save cannot replace either file.
        key_file.write_bytes(bytes([0xA5]) * 32)
        with self.assertRaisesRegex(ConfigurationError, "CREDENTIAL_MASTER_KEY_MISMATCH"):
            await worker.resolve(SILICONFLOW)
        key_file.unlink()
        with self.assertRaisesRegex(ConfigurationError, "CREDENTIAL_MASTER_KEY_MISSING"):
            await svc.save(SILICONFLOW, save(1, "https://retrieval.example/v1"), "manager-a")
        self.assertFalse(key_file.exists())
        self.store.root.joinpath("backup.key").write_bytes(original_key)
        self.store.root.joinpath("backup.key").chmod(0o600)
        self.store.root.joinpath("backup.key").replace(key_file)
        self.assertEqual((await worker.resolve(SILICONFLOW)).credentials["api_key"].get_secret_value(), SECOND)
        self.assertEqual((await svc.readiness())["revisions"], {DEEPSEEK: 4, SILICONFLOW: 1})

        async with self.db.engine.begin() as conn:
            await conn.execute(text("UPDATE dynamic_credentials SET ciphertext=set_byte(ciphertext,0,get_byte(ciphertext,0)#1)"))
        with self.assertRaisesRegex(ConfigurationError, "CREDENTIAL_DECRYPTION_FAILED"):
            await worker.resolve(SILICONFLOW)
        self.assertEqual(await self.scalar("""SELECT count(*) FROM dynamic_credentials k
            LEFT JOIN dynamic_configuration c ON c.config_id=k.config_id WHERE c.config_id IS NULL"""), 0)

    async def _assert_rollback(self):
        async def broken_audit(conn, *args, **kwargs):
            await conn.execute(text("SELECT 1/0"))

        with patch.object(Repository, "write_event", new=staticmethod(broken_audit)):
            with self.assertRaisesRegex(ConfigurationError, "CONFIGURATION_SAVE_FAILED"):
                await self.service.save(MILVUS, save(credentials=replacement(FIRST, "token")), "manager-a")
        self.assertEqual((await self.service.read(MILVUS))["revision"], 0)

        write_credential = Repository.write_credential

        async def broken_second_write(conn, envelope):
            if envelope["slot"] == "secret_key":
                await conn.execute(text("SELECT 1/0"))
            await write_credential(conn, envelope)

        with patch.object(Repository, "write_credential", new=staticmethod(broken_second_write)):
            with self.assertRaisesRegex(ConfigurationError, "CONFIGURATION_SAVE_FAILED"):
                await self.service.save(MINIO, save(credentials=replacement(FIRST, "access_key") |
                                                    replacement(SECOND, "secret_key")), "manager-a")
        self.assertEqual((await self.service.read(MINIO))["revision"], 0)
        self.assertEqual(await self.service.history(MINIO), [])
        self.assertEqual(await self.scalar("SELECT count(*) FROM dynamic_credentials"), 1)
