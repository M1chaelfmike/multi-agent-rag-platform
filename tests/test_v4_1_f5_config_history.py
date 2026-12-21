"""F5 journal, recovery safety and actual host transaction regressions."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from tests.release_identity_fixture import human_client, sign_in

from app.api import system_settings as settings_api
from app.core.config_loader import load_config
from app.services import config_history as history, credential_management as creds, system_settings as settings
from app.services.model_availability import DirectoryError
from app.services.worker_runtime_status import write_worker_instance_heartbeat
from scripts.v4_1_apply_settings import apply_candidate, maintain_history
from tests.test_v4_1_ui3_credentials import TEST_ADMIN_TOKEN, _make_scratch_env


class HistoryTests(unittest.TestCase):
    password = "synthetic-f5-private-value"

    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        self.config, self.secrets, self.data, _ = _make_scratch_env(folder, secrets={"DATABASE_PASSWORD": self.password})
        self.env = {"CDP_SECRETS_DIR": str(self.secrets), "CDP_MODEL_ADMIN_ID": "fixture", "CDP_MODEL_ADMIN_TOKEN": TEST_ADMIN_TOKEN}
        self.enterContext(patch.dict(os.environ, self.env, clear=True))
        self.opts = {"config_dir": self.config, "profile": "docker", "secrets_dir": self.secrets}
        self.journal_path = self.config / history._JOURNAL
        self.candidate_path = Path(folder) / "candidate.json"
        self.overlay = self.config / "environments" / "docker.yaml"

    def bundle(self, **env):
        bundle = load_config(mode="yaml", **self.opts, environ={**self.env, **env})
        bundle.settings.DATA_DIR = self.data
        return bundle

    def preview(self, section, changes, **kwargs):
        bundle = self.bundle()
        result = settings.preview(bundle, section, settings.Draft(revision=settings.settings_revision(bundle), changes=changes, **kwargs))
        self.candidate_path.write_text(json.dumps(result["candidate"]), encoding="utf-8")
        return result

    def apply(self, **kwargs):
        return apply_candidate(candidate_path=self.candidate_path, **self.opts, audit_data_dir=self.data,
                               confirm_endpoint=True, confirm_data_compatibility=True, **kwargs)

    def evidence(self, version, *, worker_version=None):
        marker = self.data / "state" / "settings-api.json"
        marker.parent.mkdir(exist_ok=True)
        marker.write_text(json.dumps({"version": version, "digest": "a" * 64,
                                     "at": history.datetime.now(history.timezone.utc).isoformat()}), encoding="utf-8")
        write_worker_instance_heartbeat(data_dir=self.data, worker_id="fixture", shared_config_digest="a" * 64,
                                        settings_version_id=worker_version or version)

    def initialize(self):
        return maintain_history("initialize", **self.opts, data_dir=self.data)

    def confirm(self):
        return maintain_history("confirm", **self.opts, data_dir=self.data)

    def test_only_host_apply_publishes_versions_and_confirmation_requires_both_roles(self):
        self.preview("worker", {"processing.worker.poll_seconds": 8})
        self.assertFalse(self.journal_path.exists())
        baseline = self.initialize()
        self.assertEqual(baseline["state"], "unknown")
        with self.assertRaisesRegex(DirectoryError, "RUNTIME_UNCONFIRMED"):
            self.confirm()
        self.evidence(baseline["history_id"], worker_version="1" * 32)
        with self.assertRaisesRegex(DirectoryError, "RUNTIME_UNCONFIRMED"):
            self.confirm()
        self.evidence(baseline["history_id"])
        self.assertEqual(self.confirm()["state"], "confirmed")
        new = self.apply()
        self.assertEqual(new["history_state"], "restart_required")
        self.assertNotEqual(new["history_id"], baseline["history_id"])
        with self.assertRaisesRegex(DirectoryError, "RUNTIME_UNCONFIRMED"):
            self.confirm()
        runtime = self.bundle()
        self.assertEqual(history.runtime_version(runtime), new["history_id"])
        rows = history.list_versions(runtime, "worker", "worker")["items"]
        self.assertEqual([(item["kind"], item["state"]) for item in rows], [("apply", "restart_required"), ("baseline", "confirmed")])
        self.evidence(new["history_id"])
        self.assertEqual(self.confirm()["state"], "confirmed")
        detail = history.details(self.bundle(), "worker", "worker", baseline["history_id"], new["new_revision"], None)
        self.assertEqual(detail["changes"], {"processing.worker.poll_seconds": 5.0})
        self.preview("worker", detail["changes"], history_restores={"worker": baseline["history_id"]},
                     secret_revision=creds.secret_metadata_revision(runtime))
        restored = self.apply()
        self.assertNotEqual(restored["history_id"], baseline["history_id"])
        newest = history.list_versions(self.bundle(), "worker", "worker")["items"][0]
        self.assertEqual((newest["kind"], newest["restored_from"]), ("restore", baseline["history_id"]))

    def test_failed_apply_preserves_data_and_records_only_failure(self):
        original = self.overlay.read_bytes().replace(b"\r\n", b"\n")
        self.overlay.write_bytes(original.replace(b"\n", b"\r\n"))
        baseline = self.initialize()
        raw = self.overlay.read_bytes()
        self.preview("infrastructure", {"infrastructure.database.pool.size": 4},
                     secret_revision=creds.secret_metadata_revision(self.bundle()),
                     secret_changes={"infrastructure.database.password": creds.SecretPlanAction(action="replace")})

        def fail():
            raise OSError("controlled write failure")

        attempted = "synthetic-failed-credential"
        with self.assertRaisesRegex(RuntimeError, "rolled_back"):
            self.apply(secret_values_override={"DATABASE_PASSWORD": attempted}, post_write_hook=fail)
        self.assertEqual(self.overlay.read_bytes(), raw)
        self.assertEqual((self.secrets / "DATABASE_PASSWORD").read_text().strip(), self.password)
        profile = history.load(self.config).profiles["docker"]
        self.assertEqual(profile.current_id, baseline["history_id"])
        self.assertEqual([version.state for version in profile.versions], ["unknown", "rolled_back"])
        output = self.journal_path.read_text()
        self.assertNotIn(self.password, output)
        self.assertNotIn(attempted, output)
        self.preview("infrastructure", {"infrastructure.database.pool.size": 4},
                     secret_revision=creds.secret_metadata_revision(self.bundle()),
                     secret_changes={"infrastructure.database.password": creds.SecretPlanAction(action="replace")})
        with patch("scripts.v4_1_apply_settings._restore_snapshots", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "recovery_backup"):
                self.apply(secret_values_override={"DATABASE_PASSWORD": attempted}, post_write_hook=fail)
        self.assertEqual(len(list(self.config.glob(".cdp-apply-bak-*"))), 1)

    def test_recovery_reentry_required_and_overrides_preserved(self):
        baseline = self.initialize()["history_id"]
        self.evidence(baseline)
        self.confirm()
        self.preview("infrastructure", {"infrastructure.database.host": "isolated-db-alias"})
        applied = self.apply()
        self.evidence(applied["history_id"])
        self.confirm()
        runtime = self.bundle()
        secret_revision = creds.secret_metadata_revision(runtime)
        change = history.details(runtime, "infrastructure", "database", baseline, applied["new_revision"], secret_revision)
        requirement = change["credentials"][0]
        self.assertEqual((requirement["logical_name"], requirement["allow_clear"]), ("infrastructure.database.password", False))
        with self.assertRaisesRegex(DirectoryError, "HISTORY_CREDENTIALS_REQUIRED"):
            self.preview("infrastructure", change["changes"], history_restores={"database": baseline}, secret_revision=secret_revision)
        with self.assertRaisesRegex(DirectoryError, "SECRET_REVISION_CHANGED"):
            self.preview("infrastructure", change["changes"], history_restores={"database": baseline}, secret_revision="0" * 64)
        result = self.preview("infrastructure", change["changes"], history_restores={"database": baseline},
                              secret_revision=secret_revision, secret_changes={requirement["logical_name"]:
                              creds.SecretPlanAction(action="replace")})
        self.assertTrue(result["requires_data_compatibility_review"])
        self.assertTrue(result["requires_endpoint_confirmation"])
        self.assertNotIn(self.password, self.candidate_path.read_text())
        with patch.dict(os.environ, {"DATABASE_HOST": "override-db"}):
            value = history.details(self.bundle(DATABASE_HOST="override-db"), "infrastructure", "database",
                                    baseline, applied["new_revision"], secret_revision)
            self.assertEqual(value["changes"], {})
            self.assertEqual(value["diff"][0]["effective"], "override-db")
            self.assertTrue(value["diff"][0]["overridden"])

    def test_api_is_admin_only_no_store_and_corruption_does_not_touch_configuration(self):
        baseline = self.initialize()["history_id"]
        runtime = self.bundle()
        app = FastAPI()
        app.include_router(settings_api.router, prefix="/api/v1")
        client = self.enterContext(human_client(app))
        url = "/api/v1/settings/history/infrastructure/database"
        auth = {"Authorization": f"Bearer {TEST_ADMIN_TOKEN}"}
        raw = self.overlay.read_bytes()
        with patch.object(settings_api, "get_config_bundle", return_value=runtime), patch.object(
            settings_api, "get_database_manager", side_effect=AssertionError("history must be independent of PostgreSQL")
        ):
            self.assertEqual(client.get(url).status_code, 401)
            self.assertEqual(client.get(url, headers=auth).status_code, 401)
            sign_in(client)
            response = client.get(url, headers=auth)
            self.assertEqual(response.headers["cache-control"], "no-store")
            self.assertEqual(response.json()["items"][0]["id"], baseline)
            revision = settings.settings_revision(runtime)
            self.assertEqual(client.get(url + "/not-a-version", headers=auth, params={"revision": revision}).status_code, 404)
            response = client.get(url + "/" + baseline, headers=auth, params={"revision": revision})
            self.assertEqual(response.status_code, 200)
            self.assertNotIn(self.password, response.text)
            self.assertNotIn("credential_versions", response.text)
            self.assertEqual(client.get(url + "/" + baseline, headers=auth,
                                        params={"revision": "4" * 64}).status_code, 409)
            self.journal_path.write_text("{", encoding="utf-8")
            self.assertEqual(client.get(url, headers=auth).status_code, 503)
            self.assertEqual(self.overlay.read_bytes(), raw)

    def test_retention_preserves_current_and_source_of_pending_recovery(self):
        ready = [history.Version(kind="apply", state="confirmed", revision="0" * 64) for _ in range(14)]
        pending = history.Version(kind="restore", state="restart_required", revision="0" * 64,
                                  restored_from={"database": ready[0].id})
        keep = history.ProfileHistory(current_id=pending.id, versions=[*ready, pending])
        history.retain(keep)
        self.assertEqual(keep.versions, [ready[0], *ready[-10:], pending])
