"""Transactional lifecycle for verified Dense resources in PostgreSQL."""
from dataclasses import dataclass
from datetime import datetime, timezone

from app.repositories import dense_resources
from app.repositories.dense_resources import RegisteredDenseObject
from app.services.dense_receipt import VerificationReceipt, build_receipt


@dataclass(frozen=True)
class RegisteredDenseResource:
    receipt: VerificationReceipt
    stored_object: RegisteredDenseObject

    @property
    def sealed(self):
        return self.stored_object.sealed


def _utcnow():
    return datetime.now(timezone.utc)


class DenseResourceService:
    """Mint Receipts and commit registration/sealing in short PG transactions.

    The service consumes a server-produced ``Verified`` value. It does not
    accept a caller-supplied PASS flag and performs no Milvus writes.
    """

    def __init__(self, factory, *, clock=None):
        if factory is None or not hasattr(factory, "begin"):
            raise ValueError("an async SQLAlchemy session factory is required")
        self.factory = factory
        self.clock = clock or _utcnow

    def issue_receipt(self, verified) -> VerificationReceipt:
        return build_receipt(verified, verified_at=self.clock())

    async def register(self, verified) -> RegisteredDenseResource:
        """Create or replay the staged StoredObject for a verified Attempt."""
        receipt = self.issue_receipt(verified)
        async with self.factory.begin() as db:
            stored = await dense_resources.register(db, verified, receipt)
        return RegisteredDenseResource(receipt, stored)

    async def seal(self, verified) -> RegisteredDenseResource:
        """Register and seal, or idempotently return the committed live object."""
        receipt = self.issue_receipt(verified)
        async with self.factory.begin() as db:
            stored = await dense_resources.seal(db, verified, receipt)
        return RegisteredDenseResource(receipt, stored)

    async def lookup(self, attempt_id):
        """Read the registered Milvus locator without changing resource state."""
        async with self.factory.begin() as db:
            return await dense_resources.lookup(db, attempt_id)
