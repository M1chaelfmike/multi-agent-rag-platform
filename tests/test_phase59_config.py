"""SA-only retrieval settings, revision safety and YAML isolation."""
from types import SimpleNamespace

from fastapi import FastAPI
import httpx
import pytest
from sqlalchemy.exc import SQLAlchemyError

from app.api import authentication, retrieval_configuration as api, system_settings
from app.db import bootstrap_runtime
from app.schemas.dynamic_configuration import ConfigurationError
from app.services import retrieval_configuration as policy
from app.services.dynamic_configuration import DynamicConfiguration
from tests.test_phase4_pipeline_task_center import integration


PATH = "/api/v1/settings/retrieval-defaults"


@pytest.mark.parametrize("override", [
    {"modes": []}, {"modes": ["dense", "dense"]}, {"modes": ["lexical"]},
    {"default_mode": "auto"}, {"modes": ["dense", "other"]},
    {"dense_top_k": True}, {"lexical_top_k": 101}, {"fusion_top_k": 0},
    {"top_n": 11}, {"top_n": 0}, {"rrf_k": 0}, {"rrf_k": 1001},
    {"rerank": "false"}, {"min_rerank_score": -0.1}, {"min_rerank_score": 1.1},
    {"min_rerank_score": float("nan")}, {"provider_url": "invalid"},
])
def test_strict_policy(override):
    with pytest.raises(ConfigurationError, match="RETRIEVAL_CONFIGURATION_INVALID"):
        policy.decode(1, policy.defaults().model_dump() | override)


def test_only_open_paths_constrain_default_top_n():
    raw = policy.defaults().model_dump() | dict(modes=["lexical"], default_mode="lexical",
                                               dense_top_k=1, fusion_top_k=1, rerank=False)
    assert policy.decode(1, raw).top_n == 10
    with pytest.raises(ConfigurationError, match="VERSION_UNSUPPORTED"):
        policy.decode(2, raw)


@pytest.mark.asyncio
async def test_caller_connection_and_no_fallback_on_broken_config(monkeypatch):
    db = object()
    records = iter([None, {"namespace": "provider"},
                    dict(namespace="infrastructure", revision=4, schema_version=1, config={})])

    async def read(conn, config_id):
        assert conn is db and config_id == "infrastructure.retrieval"
        try:
            return next(records)
        except StopIteration:
            raise SQLAlchemyError("sensitive connection details")

    monkeypatch.setattr(policy.Repository, "record", read)
    revision, settings = await policy.load(db)
    assert revision == 0 and settings.default_mode == "dense"
    assert settings.modes == ["dense", "lexical", "hybrid"]
    for code in ("INVALID", "INVALID", "UNAVAILABLE"):
        with pytest.raises(ConfigurationError, match=f"^RETRIEVAL_CONFIGURATION_{code}$"):
            await policy.load(db)


def client(actor):
    app = FastAPI()
    app.include_router(api.router, prefix="/api/v1")
    app.include_router(system_settings.router, prefix="/api/v1")
    app.dependency_overrides[authentication.current_principal] = lambda: actor
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="https://test")


@pytest.mark.asyncio
async def test_role_checked_before_payload_and_legacy_read_and_preview_locked(monkeypatch):
    monkeypatch.setattr(bootstrap_runtime, "bootstrap_store", lambda: SimpleNamespace(managed=True))
    actor = SimpleNamespace(role="USER", employee_id="test-sa")
    async with client(actor) as http:
        for role in ("USER", "ADMIN"):
            actor.role = role
            for method, suffix in (("GET", ""), ("GET", "/history"), ("PUT", ""), ("POST", "/restore")):
                response = await http.request(method, PATH + suffix, json={"unknown": "private-value"})
                assert response.status_code == 403 and "private-value" not in response.text
                assert response.headers["Cache-Control"] == "no-store"
        actor.role = "SUPER_ADMIN"
        old = "/api/v1/settings/retrieval"
        for response in (await http.get(old), await http.post(old + "/preview", json={"revision": "a" * 64})):
            assert response.status_code == 409 and response.json()["detail"] == "CONFIGURATION_USE_MANAGEMENT_API"
        response = await http.put(PATH, json={"unknown": "private-value"})
        assert response.status_code == 422 and "private-value" not in response.text


@integration
async def test_transactional_history_conflict_and_restore(app_factory, mig_factory, monkeypatch):
    """Requires the isolated Phase 4 PG17 fixture. No persistent development DB."""
    service = DynamicConfiguration(SimpleNamespace(engine=app_factory.kw["bind"]), None)
    monkeypatch.setattr(api, "get_dynamic_configuration", lambda: service)
    async with client(SimpleNamespace(role="SUPER_ADMIN", employee_id="test-sa")) as http:
        initial = (await http.get(PATH)).json()
        assert initial["revision"] == 0
        settings = initial["settings"] | dict(default_mode="lexical", rrf_k=20)
        first = dict(expected_revision=0, settings=settings)
        assert (await http.put(PATH, json=first)).json() == dict(revision=1, settings=settings)
        assert (await http.put(PATH, json=first)).status_code == 409
        second = dict(expected_revision=1, settings=initial["settings"])
        assert (await http.put(PATH, json=second)).json()["revision"] == 2
        restore = dict(expected_revision=2, source_revision=1)
        assert (await http.post(PATH + "/restore", json={**restore, "source_revision": 9})).status_code == 404
        restored = await http.post(PATH + "/restore", json=restore)
        assert restored.json() == dict(revision=3, settings=settings)
        assert (await http.post(PATH + "/restore", json=restore)).status_code == 409
        assert (await http.get(PATH)).json() == restored.json()
        events = (await http.get(PATH + "/history")).json()
        assert [e["revision"] for e in events] == [3, 2, 1]
        assert events[0]["restored_from"] == 1 and events[0]["actor"] == "test-sa"
        assert events[0]["changes"]["rrf_k"] == {"before": 60, "after": 20}
