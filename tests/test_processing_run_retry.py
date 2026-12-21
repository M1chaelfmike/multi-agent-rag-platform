"""HTTP contract tests without a database or model service."""
from contextlib import asynccontextmanager
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from httpx import ASGITransport, AsyncClient

from app.api.processing_runs import router
from app.db.session import get_db_session


class Session:
    @asynccontextmanager
    async def begin(self):
        yield


class RetryHttpTests(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.app = FastAPI()
        self.app.include_router(router, prefix="/api/v1")
        async def session():
            yield Session()
        self.app.dependency_overrides[get_db_session] = session
        self.client = AsyncClient(transport=ASGITransport(app=self.app), base_url="http://test")
        self.run_id = uuid4()
        self.url = f"/api/v1/processing-runs/{self.run_id}/retry"

    async def asyncTearDown(self):
        await self.client.aclose()

    async def test_accepts_empty_body_and_returns_queue_contract(self):
        queued = dict(run_id=self.run_id, batch_id=uuid4().hex, document_id=uuid4().hex,
                      attempt_count=3, max_attempts=4, already_queued=False)
        with patch("app.api.processing_runs.retry_processing_run", AsyncMock(return_value=queued)) as retry:
            response = await self.client.post(self.url)
        self.assertEqual(202, response.status_code, response.text)
        self.assertEqual("queued", response.json()["status"])
        self.assertEqual("checkpoint", response.json()["resume_strategy"])
        self.assertEqual("Manual retry", retry.call_args.kwargs["reason"])

    async def test_invalid_uuid_and_attempt_override_are_rejected_before_writing(self):
        with patch("app.api.processing_runs.retry_processing_run", AsyncMock()) as retry:
            for url, body in ((self.url.replace(str(self.run_id), "bad-id"), {}),
                              (self.url, {"max_attempts": 999}), (self.url, {"reason": " "})):
                response = await self.client.post(url, json=body)
                self.assertEqual(422, response.status_code, response.text)
            retry.assert_not_awaited()

    async def test_conflict_propagates_as_409(self):
        with patch("app.api.processing_runs.retry_processing_run", AsyncMock(
            side_effect=HTTPException(409, {"code": "RETRY_REQUIRES_FAILED_OR_INTERRUPTED_RUN"}),
        )):
            response = await self.client.post(self.url, json={"reason": "Dependency is available again"})
        self.assertEqual(409, response.status_code)
