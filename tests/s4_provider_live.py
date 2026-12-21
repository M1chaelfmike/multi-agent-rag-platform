"""Opt-in checks against the dedicated S4 API, PostgreSQL and real TLS fixture."""

import os
from pathlib import Path
import ssl
import sys
from time import monotonic, sleep
from uuid import uuid4

import httpx


ROOT = "/api/v1"
SETTINGS = "/settings/provider-runtime"
ORIGIN = "http://127.0.0.1:28195"
PROVIDERS = {"local": "https://local-s4:8443/v1", "cloud": "https://cloud-s4:8443/v1",
             "deepseek": "https://deepseek-s4:8443"}
KEY = "s4-fixture-alpha"
ROTATED_KEY = "s4-fixture-bravo"


def check(client, method, path, status, **kwargs):
    response = client.request(method, ROOT + path, **kwargs)
    assert response.status_code == status, (path, response.status_code, response.text[:400])
    assert KEY not in response.text and ROTATED_KEY not in response.text
    if path.startswith(SETTINGS):
        assert response.headers["Cache-Control"] == "no-store"
    return response.json() if response.content else None


def draft(provider, revision=0, enabled=False, *, endpoint=None, action="REPLACE", secret=KEY):
    credentials = {"action": action}
    if action == "REPLACE":
        credentials["value"] = secret
    return {"expected_revision": revision, "settings": {"endpoint": endpoint or PROVIDERS[provider], "enabled": enabled,
            "timeout_seconds": 15}, "credentials": {"api_key": credentials}}


def configure_database(client):
    assert check(client, "GET", "/setup/status", 200)["state"] == "SETUP_REQUIRED"
    candidate = {"host": "pg", "port": 5432, "database": "cdp_s4_empty", "username": "s4_test",
                 "password": "s4-lab-user-only", "ssl_mode": "disable"}
    result = check(client, "POST", "/setup/postgres/test", 200, json=candidate)
    assert result["action"] == "initialize"
    result = check(client, "POST", "/setup/postgres/initialize", 200,
                   json={**candidate, "action": "initialize", "proof": result["proof"]})
    assert result["state"] == "DATABASE_READY"
    directory = check(client, "GET", "/models", 200)
    assert not directory["models"], directory
    initial = check(client, "GET", SETTINGS, 200)["providers"]
    assert {row["id"] for row in initial} == set(PROVIDERS)
    assert all(row["state"] == "unconfigured" and row["credentials"]["api_key"] == "unset" for row in initial)
    print("PASS fresh PostgreSQL: three disabled templates, empty model registry, no credentials", flush=True)


def configure_providers(client):
    path = SETTINGS + "/cloud"
    bad = {"https://wrong-s4:8443/v1": "PROVIDER_TLS_FAILED",
           "https://untrusted-s4:8444/v1": "PROVIDER_TLS_FAILED", "https://fake-s4:8443/v1": "PROVIDER_DNS_NOT_AUTHORIZED",
           "https://redirect-s4:8443/v1": "PROVIDER_REDIRECT_DENIED", "https://sink-s4:8443/v1": "PROVIDER_TARGET_DENIED"}
    for url, code in bad.items():
        response = check(client, "POST", path + "/test", 422, json=draft("cloud", endpoint=url))
        assert response["detail"] == code, (url, response)
    response = check(client, "POST", path + "/test", 422, json=draft("cloud", secret="fixture-rejected"))
    assert response["detail"] == "PROVIDER_AUTH_FAILED"
    assert check(client, "POST", path + "/test", 200, json=draft("cloud"))["authenticated"]
    assert check(client, "GET", SETTINGS, 200)["providers"][1]["revision"] == 0
    for provider in PROVIDERS:
        response = check(client, "PUT", SETTINGS + "/" + provider, 200, json=draft(provider, enabled=True,
                         action="CLEAR" if provider == "local" else "REPLACE"))
        assert response["state"] == "enabled" and response["revision"] == 1
        assert check(client, "POST", SETTINGS + "/" + provider + "/test-current", 200)["model_count"] == 4
    assert check(client, "PUT", path, 409, json=draft("cloud", enabled=True))["detail"] == "CONFIGURATION_REVISION_CONFLICT"
    assert check(client, "POST", path + "/test", 409, json=draft("cloud", 1, endpoint=PROVIDERS["deepseek"],
                                                                action="KEEP"))["detail"] == "CONFIGURATION_CREDENTIAL_SCOPE_CHANGED"
    mine = "/settings/infrastructure-runtime/mineru/test"
    def mineru(url):
        return {"expected_revision": 0, "settings": {"enabled": True, "endpoint": url}, "credentials": {}}
    assert check(client, "POST", mine, 200, json=mineru("https://cloud-s4:8443"))["healthy"]
    for url in ("https://wrong-s4:8443", "https://untrusted-s4:8444"):
        assert check(client, "POST", mine, 422, json=mineru(url))["detail"] == "INFRASTRUCTURE_TLS_FAILED"
    print("PASS real HTTPS for all Provider templates and S3 MinerU health; wrong CA, host, fake IP, redirect and bad Key denied", flush=True)


def registry(client):
    models = {}
    existing = check(client, "GET", "/models?include_hidden=true", 200)["models"]
    for purpose, name in (("chat", "chat"), ("vlm_caption", "vision"), ("embedding", "embed"), ("reranker", "rerank")):
        data = {"provider_id": "cloud", "capability": purpose, "api_model_name": "s4-" + name, "display_name": "S4 " + name}
        row = next((model for model in existing if model["provider"] == "cloud" and model["purpose"] == purpose
                    and model.get("api_model_name", model.get("model")) == data["api_model_name"]), None)
        if row is None:
            row = check(client, "POST", "/models", 201, json=data)
        verified = check(client, "POST", f"/models/{row['id']}/verify", 200, json={"request_id": str(uuid4())})
        assert verified["attempt"]["status"] == "verified", (purpose, verified["attempt"])
        row = verified["model"]
        models[purpose] = check(client, "PATCH", f"/models/{row['id']}", 200,
                                json={"row_version": row["row_version"], "enabled": True})
    print("PASS Registry used actual managed HTTPS Chat, VLM, Embedding and Reranker probes", flush=True)
    return models


def infrastructure(client):
    configs = {
        "minio": ({"endpoint": "http://s4-objects:9000", "originals_bucket": "cdp-s4-originals",
                   "artifacts_bucket": "cdp-s4-artifacts", "assets_bucket": "cdp-s4-assets"},
                  {"access_key": {"action": "REPLACE", "value": "s4-minio-fixture"},
                   "secret_key": {"action": "REPLACE", "value": "s4-minio-disposable-pass"}}),
        "milvus": ({"endpoint": "http://s4-vectors:19530", "database": "cdp_s4_vectors"}, {}),
        "mineru": ({"endpoint": "http://s4-parser:18080"}, {}),
    }
    for name, (settings, credentials) in configs.items():
        path = f"/settings/infrastructure-runtime/{name}"
        revision = check(client, "GET", path, 200)["revision"]
        proposal = {"expected_revision": revision, "settings": {"enabled": True, **settings}, "credentials": credentials}
        outcome = check(client, "POST", path + "/test", 200, json=proposal)
        if outcome.get("missing"):
            check(client, "POST", path + "/initialize-resources", 200, json={**proposal, "proof": outcome["proof"]})
            outcome = check(client, "POST", path + "/test", 200, json=proposal)
        assert not outcome.get("missing")
        check(client, "PUT", path, 200, json={**proposal, "proof": outcome["proof"]})
    print("PASS isolated PostgreSQL, MinIO, Milvus and MinerU are ready", flush=True)


def fixture_pdf():
    import pymupdf

    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((55, 93), "S4 Provider Workflow Acceptance", fontsize=23)
    source = ("A synthetic clinical education example describes how an electrocardiogram records heart rhythm. "
              "The example compares labelled measurements and explains how reliable citations support retrieval. ") * 5
    assert page.insert_textbox(pymupdf.Rect(55, 125, 525, 350), source, fontsize=12) > 0
    with pymupdf.open() as artwork:
        chart = artwork.new_page(width=360, height=150)
        chart.draw_rect(chart.rect, fill=(0.94, 0.96, 1))
        for index, color in enumerate(((0.1, 0.3, 0.75), (0.8, 0.15, 0.1), (0.05, 0.55, 0.28))):
            x = 38 + index * 95
            chart.draw_rect(pymupdf.Rect(x, 80 - 15 * index, x + 64, 120), fill=color)
            chart.insert_text((x, 140), f"Run {index + 1}")
        page.insert_image(pymupdf.Rect(75, 315, 510, 495), stream=chart.get_pixmap().tobytes("png"))
    page.insert_text((80, 516), "Figure 1. Synthetic heart rhythm analysis.", fontsize=12)
    page.insert_text((70, 580), f"Acceptance fixture {uuid4()}")
    data = pdf.tobytes()
    pdf.close()
    return data


def pipeline(client):
    import json

    models = {item["purpose"]: item for item in check(client, "GET", "/models", 200)["models"] if item["provider"] == "cloud"}
    kb = check(client, "POST", "/knowledge-bases", 201, json={"name": f"S4 isolated {uuid4().hex[:7]}",
               "embedding_model_id": models["embedding"]["id"], "reranker_model_id": models["reranker"]["id"]})["id"]
    batch = check(client, "POST", "/documents/upload", 201, data={"kb_id": kb, "auto_index": "true",
                  "vlm_config": json.dumps({"provider": "cloud", "model": "s4-vision"})},
                  files=[("files", ("s4-isolated.pdf", fixture_pdf(), "application/pdf"))])["batch_id"]
    start = monotonic()
    while monotonic() - start < 210:
        result = check(client, "GET", f"/batches/{batch}/status", 200)["documents"][0]
        if result["status"] == "completed":
            run_id = result["run_id"]
            content = check(client, "GET", f"/processing-runs/{run_id}/content", 200)
            assert "electrocardiogram" in content["markdown"].lower()
            break
        assert result["status"] not in {"failed", "cancelled"}, result
        sleep(3)
    else:
        raise AssertionError("Worker did not publish the synthetic PDF")
    print(f"PASS Worker published synthetic PDF Markdown in {monotonic()-start:.1f}s", flush=True)
    deadline = monotonic() + 150
    while monotonic() < deadline:
        results = check(client, "GET", f"/knowledge-bases/{kb}/vector-indexes", 200)
        if any(row["status"] == "ready" for row in results["items"]):
            break
        sleep(3)
    else:
        raise AssertionError("The worker did not publish an embedding index")
    verify_retrieval(client, kb)
    return kb


def verify_retrieval(client, kb):
    search = {"query": "heart rhythm and electrocardiogram", "mode": "vector", "rerank_mode": "default"}
    result = check(client, "POST", f"/knowledge-bases/{kb}/search", 200, json=search)
    assert result["matches"] and result["reranked"], result.get("reranker_status")
    print(f"PASS Worker Embedding published to real Milvus; API search reranked {len(result['matches'])} matches", flush=True)


def endpoint_guard(client):
    path = SETTINGS + "/cloud"
    row = check(client, "GET", SETTINGS, 200)["providers"][1]
    draft_change = draft("cloud", row["revision"], enabled=True, endpoint="https://deepseek-s4:8443/v1")
    change = check(client, "POST", path + "/impact", 200, json=draft_change)
    assert change["blocked"] and change["counts"]["active_vector_indexes"] > 0
    error = check(client, "PUT", path, 409, json={**draft_change, "impact_digest": change["impact_digest"]})
    assert error["detail"] == "PROVIDER_ENDPOINT_IN_USE"
    print("PASS verified endpoint replacement is blocked with an existing vector index", flush=True)


def lifecycle(client, peer):
    path = SETTINGS + "/cloud"
    row = check(client, "GET", SETTINGS, 200)["providers"][1]
    revision = row["revision"]
    assert check(client, "POST", path + "/test-current", 200)["revision"] == revision
    assert check(peer, "POST", path + "/test-current", 200)["revision"] == revision
    candidate = draft("cloud", revision, enabled=True, secret=ROTATED_KEY)
    assert check(client, "POST", path + "/test", 200, json=candidate)["authenticated"]
    result = check(peer, "PUT", path, 200, json=candidate)
    assert result["revision"] == revision + 1
    assert check(client, "POST", path + "/test-current", 200)["revision"] == revision + 1
    disabled = draft("cloud", revision + 1, action="KEEP")
    impact = check(client, "POST", path + "/impact", 200, json=disabled)
    assert impact["required"] and not impact["blocked"] and impact["counts"]["models"] > 0
    assert check(client, "PUT", path, 409, json=disabled)["detail"] == "PROVIDER_IMPACT_CONFIRMATION_REQUIRED"
    check(client, "PUT", path, 200, json={**disabled, "impact_digest": impact["impact_digest"]})
    probe = check(client, "POST", path + "/test-current", 200)
    assert probe["authenticated"]
    directory = check(client, "GET", "/providers", 200)["providers"]
    assert not next(item for item in directory if item["id"] == "cloud")["available"]
    kb = check(client, "GET", "/knowledge-bases?limit=1", 200)["items"][0]["id"]
    response = client.post(ROOT + f"/knowledge-bases/{kb}/search", json={"query": "heart rhythm", "mode": "vector"})
    assert response.status_code in {409, 503}, response.status_code
    cleared = check(client, "PUT", path, 200, json=draft("cloud", revision + 2, action="CLEAR"))
    assert cleared["credentials"]["api_key"] == "unset"
    check(client, "POST", path + "/test-current", 409)
    check(client, "PUT", path, 200, json=draft("cloud", revision + 3, enabled=True, secret=ROTATED_KEY))
    print("PASS two API peers shared configuration, cross-peer save, confirmation, disable, diagnostic and CLEAR", flush=True)
    endpoint_guard(client)


def upstream_count(route):
    with httpx.Client(verify=ssl.create_default_context(), trust_env=False, timeout=2) as upstream:
        observations = upstream.get("https://cloud-s4:8443/fixture-observations").json()
    return sum(row["count"] for row in observations if row["host"] == "cloud-s4" and row["path"] == route)


def worker_change(client, peer, *, retry=False):
    path = SETTINGS + "/cloud"
    row = check(client, "GET", SETTINGS, 200)["providers"][1]
    observed = upstream_count("/v1/chat/completions")
    batch = check(client, "POST", "/documents/upload", 201,
                  data={"vlm_config": '{"provider":"cloud","model":"s4-vision"}'},
                  files=[("files", ("s4-running-provider.pdf", fixture_pdf(), "application/pdf"))])["batch_id"]
    deadline = monotonic() + 170
    changed = False
    retried = False
    while monotonic() < deadline:
        row_run = check(client, "GET", f"/batches/{batch}/status", 200)["documents"][0]
        if not changed and row_run["status"] == "running" and retry:
            command = draft("cloud", row["revision"], action="KEEP")
            impact = check(peer, "POST", path + "/impact", 200, json=command)
            check(peer, "PUT", path, 200, json={**command, "impact_digest": impact["impact_digest"]})
            changed = True
        elif not changed and row_run["status"] == "running" and upstream_count("/v1/chat/completions") > observed:
            check(peer, "PUT", path, 200, json=draft("cloud", row["revision"], enabled=True, secret=KEY))
            changed = True
        if row_run["status"] == "failed" and retry and not retried:
            assert "PROVIDER_DISABLED" in str(row_run["error"]), row_run
            check(peer, "PUT", path, 200, json=draft("cloud", row["revision"] + 1, enabled=True, action="KEEP"))
            check(client, "POST", f"/processing-runs/{row_run['run_id']}/retry", 202)
            retried = True
        elif row_run["status"] == "completed":
            content = check(client, "GET", f"/processing-runs/{row_run['run_id']}/content", 200)["markdown"]
            assert changed and (not retry or retried)
            assert "synthetic picture" in content.lower(), content[:300]
            print("PASS original VLM snapshot retried and published after provider re-enable" if retry else
                  "PASS real Worker VLM call completed and published during a cross-peer credential rotation", flush=True)
            return
        elif row_run["status"] == "failed":
            raise AssertionError(row_run)
        sleep(0.4)
    raise AssertionError("Timed out waiting for the Worker provider lifecycle")


async def inflight(client, peer):
    import asyncio

    from app.db.bootstrap_runtime import Runtime
    from app.services.model_registry import provider_model
    from app.services.p5_vector_index import embed_texts
    from app.services.provider_configuration import provider_operation

    runtime = Runtime()
    path = SETTINGS + "/cloud"
    try:
        for action in ("rotate", "disable"):
            async with provider_operation() as settings:
                model = provider_model(settings, "cloud", "embedding", "s4-embed")
                observed = upstream_count("/v1/embeddings")
                task = asyncio.create_task(asyncio.to_thread(
                    embed_texts, ["S4 in-flight fixture"], base_url=model.endpoint, token=model.token.get_secret_value(),
                    model=model.model, dimension=3, timeout=15, retries=0,
                ))
                while upstream_count("/v1/embeddings") <= observed and not task.done():
                    await asyncio.sleep(0.1)
                assert not task.done(), "Fixture request must be in flight"
                opening_revision = model.provider_revision
                if action == "rotate":
                    key = KEY if model.token.get_secret_value() == ROTATED_KEY else ROTATED_KEY
                    check(peer, "PUT", path, 200, json=draft("cloud", opening_revision, enabled=True, secret=key))
                else:
                    command = draft("cloud", opening_revision, action="KEEP")
                    impact = check(peer, "POST", path + "/impact", 200, json=command)
                    check(peer, "PUT", path, 200, json={**command, "impact_digest": impact["impact_digest"]})
                assert await task == [[1.0, 0.0, 0.0]]
            async with provider_operation(fresh=True) as current:
                if action == "rotate":
                    resolved = provider_model(current, "cloud", "embedding", "s4-embed")
                    assert resolved.provider_revision == opening_revision + 1 and resolved.token.get_secret_value() == key
                else:
                    assert not current._provider_entries["cloud"].enabled
                    check(client, "PUT", path, 200,
                          json=draft("cloud", opening_revision + 1, enabled=True, action="KEEP"))
        print("PASS actual in-flight HTTPS embedding completed during credential rotation and provider disable; new scope saw each change", flush=True)
    finally:
        await runtime.close()


def main():
    assert os.environ.get("CDP_PROVIDER_LOCAL_NETWORKS") == "93.184.216.0/24"
    token = Path(os.environ["CDP_MODEL_ADMIN_TOKEN_FILE"]).read_text().strip()
    with httpx.Client(base_url="http://127.0.0.1:18181", timeout=90, trust_env=False,
                      headers={"Authorization": f"Bearer {token}", "Origin": ORIGIN}) as client:
        if sys.argv[1] == "initialize":
            configure_database(client)
        elif sys.argv[1] == "configure":
            configure_providers(client)
        elif sys.argv[1] == "registry":
            registry(client)
        elif sys.argv[1] == "infrastructure":
            infrastructure(client)
        elif sys.argv[1] == "pipeline":
            pipeline(client)
        elif sys.argv[1] == "retrieve-existing":
            latest = check(client, "GET", "/knowledge-bases?limit=1", 200)["items"][0]["id"]
            verify_retrieval(client, latest)
        elif sys.argv[1] == "endpoint-guard":
            endpoint_guard(client)
        elif sys.argv[1] in {"lifecycle", "inflight", "worker-rotation", "worker-retry"}:
            with httpx.Client(base_url="http://cdp-s4-peer:18181", timeout=30, trust_env=False,
                              headers={"Authorization": f"Bearer {token}", "Origin": ORIGIN}) as peer:
                if sys.argv[1] == "inflight":
                    import asyncio

                    asyncio.run(inflight(client, peer))
                elif sys.argv[1] == "lifecycle":
                    lifecycle(client, peer)
                else:
                    worker_change(client, peer, retry=sys.argv[1] == "worker-retry")


if __name__ == "__main__":
    main()
