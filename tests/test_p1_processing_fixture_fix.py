"""Fast offline tests for FK insertion order; no live database connection."""
import unittest
from types import SimpleNamespace

from tests.test_p1_processing_reuse_integration import seed_source_and_document


class FakeSession:
    def __init__(self, fail_on_first_flush=False):
        self.events = []
        self.fail_on_first_flush = fail_on_first_flush

    def add(self, obj):
        self.events.append(("add", obj.label))

    async def flush(self):
        self.events.append(("flush", None))
        if self.fail_on_first_flush and len([e for e in self.events if e[0] == "flush"]) == 1:
            raise RuntimeError("simulated source insert error")


class FixtureOrderTests(unittest.IsolatedAsyncioTestCase):
    async def test_source_flushed_before_document(self):
        sess = FakeSession()
        await seed_source_and_document(sess, SimpleNamespace(label="source"), SimpleNamespace(label="document"))
        self.assertEqual(
            [("add", "source"), ("flush", None), ("add", "document"), ("flush", None)],
            sess.events,
        )

    async def test_failed_source_flush_never_adds_document(self):
        sess = FakeSession(fail_on_first_flush=True)
        with self.assertRaisesRegex(RuntimeError, "source insert error"):
            await seed_source_and_document(sess, SimpleNamespace(label="source"), SimpleNamespace(label="document"))
        self.assertEqual([("add", "source"), ("flush", None)], sess.events)


if __name__ == "__main__":
    unittest.main()
