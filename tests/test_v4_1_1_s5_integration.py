import asyncio
import os
import socket
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

from app.db.bootstrap_store import BootstrapStore
from app.schemas.dynamic_configuration import ConfigurationError
from app.schemas.infrastructure import InfrastructureDraft
from app.services.dynamic_configuration import DynamicConfiguration
from app.services.infrastructure_clients import authorize
from app.services.infrastructure_configuration import _proof, parse_draft, verify_proof, _check_minio
from app.services.provider_configuration import provider_reachable


class IntegrationTests(IsolatedAsyncioTestCase):
    def test_kb_management_paths_are_admitted(self):
        from app.api.infrastructure_runtime import dependencies

        for suffix in ("embedding", "reranker"):
            self.assertEqual(dependencies("PUT", "/api/v1/knowledge-bases/id/" + suffix), ())
        self.assertEqual(dependencies("POST", "/api/v1/knowledge-bases/id/vector-indexes/compatibility"), ())
        self.assertIsNone(dependencies("POST", "/api/v1/knowledge-bases/id/other"))

    def test_legacy_cli_cannot_use_environment_in_bootstrap(self):
        from app.services.p5_index_preflight import load_p5_cli_settings

        with patch.dict(os.environ, CDP_DATABASE_BOOTSTRAP="1", CDP_EMBEDDING_BASE_URL="https://legacy.invalid"):
            with self.assertRaisesRegex(ValueError, "BOOTSTRAP_USE_MANAGED_INDEX_API"):
                load_p5_cli_settings()

    def test_milvus_tls_channels_are_dedicated(self):
        from app.services.infrastructure_clients import Target, milvus_client

        with patch("pymilvus.MilvusClient") as client:
            target = Target("https", "vectors", 19530, "10.0.0.12")
            milvus_client(target, SimpleNamespace(database="dedicated", timeout_seconds=3), {})
            client.assert_called_once_with(uri="https://10.0.0.12:19530", token="", db_name="dedicated", timeout=3,
                                           dedicated=True, secure=True, server_name="vectors")

    def test_shared_proofs_expiry_and_scope(self):
        draft = InfrastructureDraft(expected_revision=1, settings={"endpoint": "https://parser:9000"})
        record = parse_draft("mineru", draft)
        with TemporaryDirectory() as directory, TemporaryDirectory() as other:
            a, b = BootstrapStore(Path(directory)), BootstrapStore(Path(directory))
            for ttl in (60, -1):
                proof = _proof(a.proof_key(), "mineru", record, draft, "actor", "ready", int(time()) + ttl)
                signed = draft.model_copy(update={"proof": proof})
                if ttl > 0:
                    verify_proof(b.proof_key(), "mineru", record, signed, "actor", "ready")
                else:
                    with self.assertRaises(ConfigurationError):
                        verify_proof(b.proof_key(), "mineru", record, signed, "actor", "ready")
                with self.assertRaises(ConfigurationError):
                    verify_proof(BootstrapStore(Path(other)).proof_key(), "mineru", record, signed, "actor", "ready")

    async def test_fake_ip_even_with_broad_network(self):
        answer = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("198.19.0.91", 8000))]
        with patch.dict(os.environ, CDP_INFRASTRUCTURE_TARGETS="mineru=parser:8000",
                        CDP_INFRASTRUCTURE_NETWORKS="0.0.0.0/0"), patch.object(
                asyncio.get_running_loop(), "getaddrinfo", AsyncMock(return_value=answer)):
            with self.assertRaisesRegex(ConfigurationError, "ADDRESS_DENIED"):
                await authorize("mineru", "https://parser:8000")

    async def test_history_must_match_revalidated_candidate(self):
        svc = DynamicConfiguration(None, None)
        record = parse_draft("mineru", InfrastructureDraft(expected_revision=3, settings={"endpoint": "https://parser"}))
        svc.history = AsyncMock(return_value=[{"settings": record.model_dump(mode="json"), "schema_version": 2}])
        await svc.restore_candidate("infrastructure.mineru", 1, record)
        with self.assertRaisesRegex(ConfigurationError, "HISTORY_MISMATCH"):
            await svc.restore_candidate("infrastructure.mineru", 1, record.model_copy(update={"enabled": True}))
        svc.history.assert_called_with("infrastructure.mineru", 1)

    async def test_provider_outage_waits_and_recovers_on_next_scan(self):
        model = SimpleNamespace(provider="cloud", provider_revision=1)
        config = SimpleNamespace(reference=SimpleNamespace(revision=1), settings=None, credentials={})
        with patch("app.services.provider_configuration.get_dynamic_configuration") as store, patch(
                "app.services.provider_configuration.probe", side_effect=[ConfigurationError("OFFLINE"), {}]) as check:
            store.return_value.resolve = AsyncMock(return_value=config)
            scan = {}
            self.assertFalse(await provider_reachable(model, scan))
            self.assertFalse(await provider_reachable(model, scan))
            self.assertTrue(await provider_reachable(model, {}))
            self.assertEqual(check.await_count, 2)
            config.reference.revision = 2
            self.assertFalse(await provider_reachable(model, {}))

    def test_partial_initialization_only_creates_missing_buckets(self):
        from unittest.mock import Mock
        client, pool = Mock(), Mock()
        buckets = set()
        calls = []
        def create(name):
            calls.append(name)
            if len(calls) == 2:
                raise OSError()
            buckets.add(name)
        client.bucket_exists.side_effect = buckets.__contains__
        client.make_bucket.side_effect = create
        client.list_objects.return_value = []
        record = SimpleNamespace(buckets=("originals", "assets", "artifacts"), timeout_seconds=5)
        with patch("app.services.infrastructure_configuration.minio_client", return_value=(client, pool)):
            with self.assertRaises(OSError):
                _check_minio(record, None, {}, True)
            for _ in range(2):
                self.assertTrue(_check_minio(record, None, {}, True)["read"])
        self.assertEqual(calls, ["originals", "assets", "assets", "artifacts"])
        self.assertEqual(pool.clear.call_count, 3)
