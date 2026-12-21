import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.authentication import current_principal
from app.api.model_calls import router
from app.db.session import get_db_session
from app.services import model_calls as calls


def test_telemetry_context_and_redaction(monkeypatch, caplog):
    sink = AsyncMock()
    monkeypatch.setattr(calls, "_write", sink)
    with calls.call_context(manager="mock", actor_id="user", purpose="chat") as logical:
        with calls.call_context(batch_id="batch"):
            calls.record_call(input_tokens=0, success=True, prompt="secret", attempt_id="first")
            asyncio.run(calls.record_call_async(retry_count=1, error_code="Bearer secret", model_name="sk-abcdefghijk"))
        calls.record_call(verification=True, estimated=True, total_tokens=14)
    a, b, c = [item.args[1] for item in sink.await_args_list]
    assert a["logical_id"] == b["logical_id"] == c["logical_id"] == logical
    assert a["batch_id"] == b["batch_id"] == "batch" and c["batch_id"] is None
    assert a["attempt_id"] == "first" and a["input_tokens"] == 0 and a["total_tokens"] is None
    assert b["attempt_id"] != a["attempt_id"] and b["retry_count"] == 1
    assert b["model_name"] is None and b["error_code"] is None and "prompt" not in a
    assert c["estimated"] and c["verification"] and c["total_tokens"] == 14
    assert "ON CONFLICT DO NOTHING" in str(calls._insert)
    sink.side_effect = RuntimeError("secret")
    calls.record_call(manager="mock")
    assert "model_call_write_failed" in caplog.text and "secret" not in caplog.text


def test_stats_access_filters_and_bounds():
    app = FastAPI()
    app.include_router(router)
    db = AsyncMock()
    app.dependency_overrides[get_db_session] = lambda: db
    actor = SimpleNamespace(role="USER", employee_id="test")
    app.dependency_overrides[current_principal] = lambda: actor
    client = TestClient(app)
    for actor.role in ["USER", "ADMIN"]:
        assert client.get("/model-calls").status_code == 403
    actor.role = "SUPER_ADMIN"
    for query in ("page=0", "size=101", "start=2021-01-01T00:00Z&end=2023-01-01T00:00Z"):
        assert client.get("/model-calls?" + query).status_code == 422
    db.execute.assert_not_awaited()
    result = MagicMock()
    result.mappings.return_value.all.side_effect = [[{"requests": 0}], [], []]
    db.execute.return_value = result
    response = client.get("/model-calls?model=test-model&provider=test-provider&success=false&verification=true&page=2")
    assert response.json() == {"summary": {"requests": 0}, "usage": [], "items": []}
    statement, values = db.execute.await_args.args
    assert "test-model" not in str(statement)
    assert values["model"] == "test-model" and values["provider"] == "test-provider"
    assert values["success"] is False and values["verification"] and values["offset"] == 20


def test_embedding_attempts_share_batch_and_exclude_mock_capture(monkeypatch):
    import httpx
    import pytest
    from app.services.model_egress import content_scope
    from app.schemas.dynamic_configuration import ConfigurationError
    from app.services.p5_vector_index import embed_texts

    sink = AsyncMock()
    monkeypatch.setattr(calls, "_write", sink)
    monkeypatch.setattr("app.services.p5_vector_index.time.sleep", lambda _: None)
    responses = iter([httpx.Response(503), httpx.Response(200, json={
        "usage": {"prompt_tokens": 2}, "data": [{"index": 0, "embedding": [1, 2]}],
    })])
    options = dict(base_url="https://example.invalid/v1", model="example", token="", dimension=2,
                   timeout=1, retries=1, transport=httpx.MockTransport(lambda _: next(responses)))
    with calls.call_context(manager="mock", provider_id="external", purpose="query_embedding"):
        with calls.ProviderAttempt(capture_only=True) as capture:
            capture.usage({"usage": {"prompt_tokens": 120}})
        with content_scope(True), pytest.raises(ConfigurationError):
            embed_texts(["private"], **options)
        sink.assert_not_awaited()
        embed_texts(["private"], **options)
    first, last = [item.args[1] for item in sink.await_args_list]
    assert first["batch_id"] == last["batch_id"] and first["batch_id"]
    assert first["logical_id"] == last["logical_id"] and first["attempt_id"] != last["attempt_id"]
    assert first["error_code"] == "HTTP_503" and not first["success"]
    assert last["retry_count"] == 1 and last["success"] and last["provider_id"] == "external"
    assert last["input_tokens"] == 2 and last["output_tokens"] is None and last["total_tokens"] is None
