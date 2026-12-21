"""Managed V5 Task Center access must fail closed until V5 scoping exists."""

from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from fastapi import HTTPException

from app.api import model_dispatch
from app.api.processing_runs import router as processing_runs_router
from app.api.task_access import require_task_center_access
from app.services.authentication import PrincipalContext


def principal(role: str) -> PrincipalContext:
    return PrincipalContext(
        principal_id=uuid4(),
        auth_epoch=1,
        role=role,
        employee_id=f"{role}-1",
        name=role,
        can_view_confidential=role in {"ADMIN", "SUPER_ADMIN"},
    )


class TaskCenterAccessTests(IsolatedAsyncioTestCase):
    async def test_legacy_mode_preserves_existing_contract(self):
        with patch(
            "app.api.task_access.bootstrap_store",
            return_value=SimpleNamespace(managed=False),
        ), patch(
            "app.api.task_access.current_principal",
            AsyncMock(side_effect=AssertionError("legacy mode must not require V5 principal")),
        ):
            self.assertIsNone(await require_task_center_access(object(), object()))

    async def test_managed_super_admin_keeps_existing_global_view(self):
        actor = principal("SUPER_ADMIN")
        with patch(
            "app.api.task_access.bootstrap_store",
            return_value=SimpleNamespace(managed=True),
        ), patch(
            "app.api.task_access.current_principal",
            AsyncMock(return_value=actor),
        ):
            self.assertIs(actor, await require_task_center_access(object(), object()))

    async def test_managed_admin_and_user_fail_closed_without_v5_task_scope(self):
        with patch(
            "app.api.task_access.bootstrap_store",
            return_value=SimpleNamespace(managed=True),
        ):
            for role in ("ADMIN", "USER"):
                with self.subTest(role=role), patch(
                    "app.api.task_access.current_principal",
                    AsyncMock(return_value=principal(role)),
                ):
                    with self.assertRaises(HTTPException) as caught:
                        await require_task_center_access(object(), object())
                    self.assertEqual(403, caught.exception.status_code)
                    self.assertEqual(
                        "TASK_CENTER_V5_SCOPE_UNAVAILABLE",
                        caught.exception.detail,
                    )

    def test_task_center_routes_are_wired_to_the_fail_closed_guard(self):
        self.assertIn(
            require_task_center_access,
            [dependency.dependency for dependency in processing_runs_router.dependencies],
        )

        expected = {
            ("/api/v1/knowledge-bases/{kb_id}/embedding", "GET"),
            ("/api/v1/knowledge-bases/{kb_id}/embedding/rebuild", "POST"),
            ("/api/v1/knowledge-bases/{kb_id}/vector-index-jobs", "GET"),
            ("/api/v1/knowledge-bases/{kb_id}/vector-index-jobs", "POST"),
            ("/api/v1/vector-index-jobs/{job_id}", "GET"),
            ("/api/v1/vector-index-jobs/{job_id}/retry", "POST"),
        }
        observed = set()
        for route in model_dispatch.router.routes:
            path = "/api/v1" + route.path
            for method in route.methods:
                key = (path, method)
                if key not in expected:
                    continue
                calls = {
                    dependency.call
                    for dependency in route.dependant.dependencies
                }
                self.assertIn(require_task_center_access, calls, key)
                observed.add(key)
        self.assertEqual(expected, observed)
