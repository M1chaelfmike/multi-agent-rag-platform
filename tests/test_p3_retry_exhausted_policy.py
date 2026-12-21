import importlib.util
from datetime import datetime, timedelta, timezone
from pathlib import Path
import unittest

PATH = Path(__file__).resolve().parents[1] / 'scripts' / 'p3_retry_exhausted_run.py'
spec = importlib.util.spec_from_file_location('p3_retry_exhausted_run', PATH)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class RetryPolicyTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2026, 11, 24, 7, 0, 28, tzinfo=timezone.utc)

    def check(self, status, attempts, maximum, expiry=None):
        return mod.eligible_for_single_retry(status=status, attempt_count=attempts,
              max_attempts=maximum, lease_expires_at=expiry, now=self.now)

    def test_exhausted_expired_run_is_eligible(self):
        self.assertEqual(self.check('running', 3, 3, self.now - timedelta(seconds=22)), 'ELIGIBLE')

    def test_running_live_lease_is_not_eligible(self):
        self.assertEqual(self.check('running', 3, 3, self.now + timedelta(seconds=22)), 'RUNNING_LEASE_STILL_VALID')

    def test_running_unknown_expiry_is_not_eligible(self):
        self.assertEqual(self.check('running', 3, 3), 'RUNNING_WITHOUT_EXPIRY_MANUAL_REVIEW')

    def test_failed_exhausted_is_eligible(self):
        self.assertEqual(self.check('failed', 3, 3), 'ELIGIBLE')

    def test_no_reset_if_already_queued(self):
        self.assertEqual(self.check('queued', 3, 4), 'NOT_FAILED_OR_EXPIRED_RUNNING')

    def test_no_reset_if_completed(self):
        self.assertEqual(self.check('completed', 3, 3), 'NOT_FAILED_OR_EXPIRED_RUNNING')

    def test_attempt_must_be_exhausted(self):
        self.assertEqual(self.check('running', 2, 3, self.now-timedelta(seconds=1)), 'NOT_EXHAUSTED_AT_MAX_ATTEMPTS')


if __name__ == '__main__': unittest.main()
