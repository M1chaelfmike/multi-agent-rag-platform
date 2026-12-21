"""PG17-backed ASGI harness. The standalone TLS server only runs in the S8.2 container."""
import os
import subprocess
import tempfile
from contextlib import asynccontextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import SecretStr
from sqlalchemy import text

from app.api import authentication, workflows
from app.db.session import get_db_session
from app.schemas.workflow import WorkflowConfig
from app.services import chat_gateway, model_registry
from app.services.workflow import configuration
from app.services.workflow.adapter import ServiceAdapter
from app.services.workflow.host import Host
from app.services.workflow.nodes import retrieval, runtime
from tests.fixtures.s82_corpus import DEFAULT_REPORTS, fixture_plan, isolated
from tests.fixtures.s82_model import INPUT, Model


def install(corpus, patch, model):
    # Exercise real generation option resolution, message rendering, preflight and admission checks.
    metadata = dict(features=dict.fromkeys(("reasoning", "json_object", "streaming"), "verified"))
    local = model_registry.Model("local", "S8.2 受控模型", "chat", "llama_cpp", "https://fixture.invalid",
                                 SecretStr(""), registry_id=uuid4(), metadata=metadata, context_tokens=65536)
    metadata["feature_verification"] = {
        key: dict(digest=chat_gateway.feature_verification_digest(local, key, request_version=2),
                  request_contract_version=2) for key in metadata["features"]
    }
    entry = dict(id=str(local.registry_id), provider="local", display_name=local.model, purpose="chat",
                 model=local.model, dimension=None, context_tokens=local.context_tokens, default=True,
                 generation_capabilities=configuration.generation_capabilities(local))
    patch.setattr(configuration, "resolve_global_default_chat", AsyncMock(return_value=local))
    patch.setattr(configuration.directory, "business_choices", AsyncMock(return_value=[entry]))
    patch.setattr(configuration.directory, "select_business", AsyncMock(return_value=local))
    patch.setattr(configuration.directory, "get_model", AsyncMock(return_value=dict(
        enabled=True, visible=True, attempt_id=None, verification_status="verified", identity_id=uuid4())))
    patch.setattr(configuration.directory, "identity_row", AsyncMock(return_value=dict(enabled=True, visible=True)))
    for module in (configuration, runtime):
        patch.setattr(module, "provider_operation", lambda **kwargs: nullcontext(None))
    from app.services import retrieval_console
    for module in (configuration, retrieval, retrieval_console):
        patch.setattr(module, "load_embedding_profile_catalog", AsyncMock(return_value=corpus.profiles))
    patch.setattr(retrieval.RetrievalConsoleService, "_plan", fixture_plan)
    patch.setattr(workflows, "get_database_manager", lambda: SimpleNamespace(session_factory=corpus.sessions))

    capabilities = configuration.capabilities
    render = runtime.messages

    async def methods(db):
        data = await capabilities(db)
        data["defaults"] = WorkflowConfig(retrieval={"mode": "lexical"}, rerank={"enabled": False}, streaming=False)
        return data

    def messages(ctx, key, values, **kwargs):
        rendered = render(ctx, key, values, **kwargs)
        INPUT.set((key, values))
        return rendered

    async def stream(*args, **kwargs):
        result = await model.invoke(*args, **kwargs)
        yield {"type": "content", "delta": result.content}
        yield {"type": "completed", "result": result}

    patch.setattr(configuration, "capabilities", methods)
    patch.setattr(runtime, "messages", messages)
    patch.setattr(chat_gateway, "invoke_chat", model.invoke)
    patch.setattr(chat_gateway, "stream_chat", stream)


@asynccontextmanager
async def harness(*, browser=False, reports=DEFAULT_REPORTS):
    async with isolated(reports=reports) as corpus:
        with pytest.MonkeyPatch.context() as patch:
            corpus.model = Model(corpus, browser=browser)
            install(corpus, patch, corpus.model)

            async def session():
                async with corpus.sessions() as db:
                    yield db

            app = FastAPI()
            app.dependency_overrides[get_db_session] = session
            app.include_router(authentication.router, prefix="/api/v1")
            app.include_router(workflows.router, prefix="/api/v1")
            app.state.workflow_host = Host(ServiceAdapter())
            try:
                yield app, corpus
            finally:
                await app.state.workflow_host.close()


INVENTORY_REPORTS = tuple((f"样本{i}", i) for i in range(35))


async def inventory_library(lab):
    async with lab.factory.begin() as db:
        await db.execute(text("UPDATE v5_knowledge_bases SET name=:name WHERE kb_id=:id"),
                         dict(id=lab.kb, name="MMLongBench-Doc"))
        # The S8.2 fixture also seeds a second, unrelated private library and one file.
        # Retire only that synthetic example so the global SA list can be compared directly.
        other = dict(owner=lab.other.principal_id)
        archived = await db.scalar(text("""UPDATE v5_knowledge_bases SET state='archived'
            WHERE owner_id=:owner RETURNING kb_id"""), other)
        assert archived and archived != lab.kb
        assert (await db.execute(text("""UPDATE v5_documents SET state='deleted'
            WHERE document_id IN (SELECT document_id FROM v5_document_kb_links WHERE kb_id=:kb)"""),
            dict(kb=archived))).rowcount == 1


async def serve():
    import uvicorn
    if os.getenv("CDP_S82_TEST") != "cdp-s82-pg":
        raise RuntimeError("Use the disposable fixture network")
    with tempfile.TemporaryDirectory() as tmp:
        cert, key = Path(tmp, "cert.pem"), Path(tmp, "key.pem")
        subprocess.run(["openssl", "req", "-new", "-x509", "-newkey", "rsa:2048", "-nodes",
                        "-subj", "/CN=127.0.0.1", "-addext", "subjectAltName=IP:127.0.0.1",
                        "-days", "1", "-out", cert, "-keyout", key], check=True, capture_output=True)
        inventory = os.getenv("CDP_S82_INVENTORY") == "1"
        async with harness(browser=True, reports=INVENTORY_REPORTS if inventory else DEFAULT_REPORTS) as (app, corpus):
            if inventory:
                await inventory_library(corpus)
            app.mount("/ui-v2", StaticFiles(directory="frontend/dist", html=True), name="ui")

            @app.get("/fixture")
            async def fixture():
                response = RedirectResponse("/ui-v2/#/workflows")
                response.set_cookie(authentication.COOKIE, corpus.admin.token, secure=True, httponly=True,
                                    samesite="strict")
                return response

            await uvicorn.Server(uvicorn.Config(app, host="0.0.0.0", port=8000, ssl_certfile=str(cert),
                                                ssl_keyfile=str(key), access_log=False)).serve()


if __name__ == "__main__":
    import asyncio
    asyncio.run(serve())
