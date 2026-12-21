import asyncio
import os
import socket
from time import time
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock, patch

from app.api.infrastructure_runtime import dependencies
from app.schemas.dynamic_configuration import ConfigurationError
from app.schemas.infrastructure import InfrastructureDraft, MilvusSettings, MinioSettings, MineruSettings
from app.services.infrastructure_clients import authorize, owned_resources
from app.services.infrastructure_configuration import _proof, parse_draft, verify_proof


class InfrastructureContractTests(TestCase):
    def test_parser_backward_compatibility_and_origin_contract(self):
        legacy = MineruSettings(endpoint="http://parser:18080", enabled=True)
        self.assertEqual(legacy.backend, "pipeline")
        self.assertIsNone(legacy.vlm_server_url)
        for backend, url in (("vlm-http-client", None), ("pipeline", "http://vlm:8080"),
                             ("unknown", None), ("vlm-http-client", "http://vlm:8080/v1"),
                             ("vlm-http-client", "https://user:secret@vlm"),
                             ("vlm-http-client", "https://vlm?key=secret"),
                             ("vlm-http-client", "file:///tmp/model")):
            with self.subTest(backend=backend, url=url), self.assertRaisesRegex(ConfigurationError, "CONFIGURATION_INVALID"):
                parse_draft("mineru", InfrastructureDraft(expected_revision=0, settings={
                    "endpoint": "http://parser", "backend": backend, "vlm_server_url": url}))

    def test_parser_proof_binds_inference_target(self):
        draft = InfrastructureDraft(expected_revision=1, settings={
            "endpoint": "http://parser", "backend": "vlm-http-client", "vlm_server_url": "http://vlm:8080"})
        record = parse_draft("mineru", draft)
        proof = _proof(bytes(32), "mineru", record, draft, "actor", "ready", int(time()) + 30)
        changed = MineruSettings(**{**draft.settings, "vlm_server_url": "http://other:8080"})
        with self.assertRaisesRegex(ConfigurationError, "RETEST_REQUIRED"):
            verify_proof(bytes(32), "mineru", changed, draft.model_copy(update={"proof": proof}), "actor", "ready")

    def test_preview_routes_reach_settings_validation_without_opening_writes(self):
        for section in ("processing", "worker", "chunking", "retrieval", "providers"):
            path = f"/api/v1/settings/{section}/preview"
            self.assertEqual(dependencies("POST", path), ())
            self.assertIsNone(dependencies("PUT", path))
        self.assertIsNone(dependencies("POST", "/api/v1/settings/worker/apply"))
        self.assertIsNone(dependencies("POST", "/api/v1/settings/unknown/preview"))

    def test_dependency_admission_keeps_postgresql_paths_usable(self):
        self.assertEqual(dependencies("GET", "/api/v1/knowledge-bases"), ())
        self.assertEqual(dependencies("POST", "/api/v1/documents/upload"), ("minio",))
        self.assertEqual(dependencies("POST", "/api/v1/knowledge-bases/123/vector-index-jobs"), ("minio", "milvus"))
        self.assertEqual(dependencies("GET", "/api/v1/processing-runs/123/content"), ("minio",))
        self.assertEqual(dependencies("POST", "/api/v1/processing-runs/123/regenerate-captions"), ("minio", "mineru"))

    def test_draft_proof_binds_actor_revision_credentials_and_transition(self):
        body = {"expected_revision": 4, "settings": {"endpoint": "http://parser:18080", "enabled": True}}
        draft = InfrastructureDraft.model_validate(body)
        settings = parse_draft("mineru", draft)
        key = bytes(32)
        draft = draft.model_copy(update={"proof": _proof(key, "mineru", settings, draft, "actor", "ready", int(time()) + 30)})
        verify_proof(key, "mineru", settings, draft, "actor", "ready")
        for changed, actor, kind in ((draft, "other", "ready"), (draft, "actor", "missing"),
                                     (draft.model_copy(update={"expected_revision": 5}), "actor", "ready"),
                                     (draft.model_copy(update={"credentials": {"token": InfrastructureDraft.model_validate(
                                         {**body, "credentials": {"token": {"action": "CLEAR"}}}).credentials["token"]}}), "actor", "ready")):
            with self.assertRaisesRegex(ConfigurationError, "INFRASTRUCTURE_RETEST_REQUIRED"):
                verify_proof(key, "mineru", settings, changed, actor, kind)

    def test_storage_namespace_requires_explicit_deployment_ownership(self):
        with patch.dict(os.environ, {"CDP_INFRASTRUCTURE_BUCKETS": "cdp-originals,cdp-artifacts,cdp-assets",
                                     "CDP_INFRASTRUCTURE_MILVUS_DATABASES": "cdp_owned"}):
            owned_resources(MinioSettings(endpoint="http://objects:9000", originals_bucket="cdp-originals",
                                          artifacts_bucket="cdp-artifacts", assets_bucket="cdp-assets"))
            with self.assertRaisesRegex(ConfigurationError, "INFRASTRUCTURE_BUCKET_NOT_OWNED"):
                owned_resources(MinioSettings(endpoint="http://objects:9000", originals_bucket="cdp-originals",
                                              artifacts_bucket="cdp-artifacts", assets_bucket="other-assets"))
            with self.assertRaisesRegex(ConfigurationError, "INFRASTRUCTURE_DATABASE_NOT_OWNED"):
                owned_resources(MilvusSettings(endpoint="http://vectors:19530", database="other_db"))


class InfrastructureAdmissionTests(IsolatedAsyncioTestCase):
    async def test_vlm_requires_separate_authorization_and_rejects_fake_ip(self):
        with patch.dict(os.environ, CDP_INFRASTRUCTURE_TARGETS="mineru=parser:8080,mineru_vlm=vlm:8080",
                        CDP_INFRASTRUCTURE_NETWORKS="198.18.0.0/15"), patch.object(
                asyncio.get_running_loop(), "getaddrinfo", AsyncMock(return_value=[
                    (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("198.18.0.5", 8080))])):
            with self.assertRaisesRegex(ConfigurationError, "TARGET_DENIED"):
                await authorize("mineru_vlm", "http://parser:8080")
            with self.assertRaisesRegex(ConfigurationError, "ADDRESS_DENIED"):
                await authorize("mineru_vlm", "http://vlm:8080")

    async def test_all_dns_addresses_are_checked_before_connecting(self):
        def address(ip):
            return (socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, 9000))

        with patch.dict(os.environ, {"CDP_INFRASTRUCTURE_TARGETS": "minio=objects:9000",
                                     "CDP_INFRASTRUCTURE_NETWORKS": "172.30.96.0/24"}), patch.object(
            asyncio.get_running_loop(), "getaddrinfo", AsyncMock(return_value=[address("172.30.96.5"), address("169.254.169.254")])
        ) as resolve:
            with self.assertRaisesRegex(ConfigurationError, "INFRASTRUCTURE_ADDRESS_DENIED"):
                await authorize("minio", "http://objects:9000")
            resolve.return_value = [address("172.30.96.5")]
            self.assertEqual((await authorize("minio", "http://objects:9000")).address, "172.30.96.5")
            with self.assertRaisesRegex(ConfigurationError, "INFRASTRUCTURE_TARGET_DENIED"):
                await authorize("mineru", "http://objects:9000")
