"""Exercise the actual Worker payload and identity without any external calls."""
import base64
from contextlib import asynccontextmanager
from hashlib import sha256
from io import BytesIO
import json
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import httpx
import pytest
from pydantic import ValidationError

from app.schemas.task_center import StartRunRequest
from app.services import document_update_worker as worker, structure_bundle
from app.services import infrastructure_configuration, model_availability, model_directory, provider_configuration
from app.services import model_attempt, caption_checkpoint, chat_gateway
from app.services.model_registry import Model
from app.services.infrastructure_clients import active_infrastructure
from app.services.vlm_caption_service import B4_PROMPT_VERSION


def test_strict_caption_request():
    request = dict(document_id=uuid4(), source_version_id=uuid4(), target_stage="VLM_CAPTION")
    assert StartRunRequest(**request, vlm_max_tokens=2048).vlm_max_tokens == 2048
    candidate = StartRunRequest(**request, vlm_prompt_version="G1-P1", vlm_thinking="disabled")
    assert candidate.vlm_thinking == "disabled"
    for invalid in ({"vlm_thinking": True}, {"vlm_prompt_version": "arbitrary prompt"}):
        with pytest.raises(ValidationError):
            StartRunRequest(**request, **invalid)
    for bad in (0, -1, 2049, True, 1.2, "2048"):
        with pytest.raises(ValidationError):
            StartRunRequest(**request, vlm_max_tokens=bad)


def test_legacy_digest_and_invalid_snapshot():
    row = dict(id=uuid4(), identity_id=uuid4(), provider_id="cloud", api_model_name="offline",
               model_metadata={"version": "1"})
    args = ("endpoint", "src", "md", "prompt", "zh", [("image", "digest", "text")])
    legacy = [str(row["id"]), str(row["identity_id"]), "cloud", "offline", "1", *args,
              {"temperature": 0.1, "max_tokens": 512, "implementation": "vlm-caption-v3"}]
    digest = sha256(json.dumps(legacy, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert worker.caption_identity(row, *args) == digest
    assert worker.caption_identity(row, *args, parameters=dict(temperature=0.1, max_tokens=512)) == digest
    assert worker.caption_identity(row, *args, parameters=dict(temperature=0.1, max_tokens=2048)) != digest
    assert structure_bundle.caption_max_tokens({}) == 512
    for bad in (None, False, "512", 0, 2049):
        with pytest.raises(ValueError):
            structure_bundle.caption_max_tokens({"vlm_max_tokens": bad})
    for bad in (None, False, "0.1", 3):
        with pytest.raises(ValueError):
            structure_bundle.caption_generation({"vlm_temperature": bad})


def mock_provider(monkeypatch, transport, image, *, provider="cloud", adapter="openai_vision",
                  name="offline", endpoint="https://caption.invalid"):
    runtime = NS(provider=provider, endpoint=endpoint, revision=3, timeout=5,
                 key=NS(get_secret_value=lambda: ""), transport=lambda: httpx.MockTransport(transport))
    model = dict(id=uuid4(), identity_id=uuid4(), api_model_name=name, display_name="Offline caption",
                 model_metadata={"version": "fixed"}, provider_id=runtime.provider, verified_policy="verified")
    monkeypatch.setattr(worker, "caption_model", AsyncMock(return_value=model))
    monkeypatch.setattr(worker, "execution_provider", AsyncMock(return_value=runtime))
    monkeypatch.setattr(model_attempt, "record_call_async", AsyncMock())
    monkeypatch.setattr(model_directory, "require_eligible", lambda *_: Model(
        provider=provider, adapter=adapter, model=name, purpose="vlm_caption", endpoint=runtime.endpoint,
        provider_revision=runtime.revision, token=runtime.key, metadata=model["model_metadata"]))
    monkeypatch.setattr(model_availability, "model_policy_digest", lambda *_: "verified")

    class Image(BytesIO):
        def release_conn(self):
            self.close()

    @asynccontextmanager
    async def local(*args, **kwargs):
        token = active_infrastructure.set(NS(
            minio=lambda: NS(get_object=lambda bucket, key: Image(image)),
            services={"minio": [NS(settings=NS(assets_bucket="offline"))]}))
        try:
            yield None
        finally:
            active_infrastructure.reset(token)

    monkeypatch.setattr(infrastructure_configuration, "operation", local)
    monkeypatch.setattr(provider_configuration, "provider_operation", local)
    return model


@pytest.mark.asyncio
async def test_payload_checkpoint_and_historical_identity(monkeypatch):
    image = b"offline"
    key = f"documents/{'a'*32}/{'b'*32}/images/{sha256(image).hexdigest()}.png"
    markdown = f"![](/api/v1/assets/{key})\n\n图1 产量"
    base = dict(markdown_kind="mineru", object_key="offline", checksum=b"x"*32, size=len(markdown.encode()),
                parse_id=uuid4(), caption_set_id=uuid4())
    monkeypatch.setattr(worker.version_repo, "read", lambda *_: (markdown.encode(), NS(check=lambda: None)))
    monkeypatch.setattr(worker, "get_settings", lambda: NS())
    from app.db import bootstrap_runtime
    monkeypatch.setattr(bootstrap_runtime, "bootstrap_store", lambda: None)
    saved = MagicMock()
    saved.read.return_value = None
    checkpoint = MagicMock(return_value=saved)
    monkeypatch.setattr(caption_checkpoint.CaptionCheckpoint, "create", checkpoint)
    sent = []
    choice = dict(finish_reason="length", message=dict(content="图中显示产量上升"))

    def transport(req):
        assert req.url.path == "/chat/completions"
        sent.append(json.loads(req.content))
        return httpx.Response(200, json={"choices": [choice]})

    mock_provider(monkeypatch, transport, image)
    cache = {}
    lookup = []
    db = MagicMock()
    db.execute = AsyncMock()
    db.execute.return_value = MagicMock()
    db.execute.return_value.mappings.return_value.one_or_none.return_value = base

    async def match(sql, params):
        assert params["legacy"] == 512
        lookup.append(params["identity"])
        return cache.get(params["identity"])

    db.scalar = match

    @asynccontextmanager
    async def factory():
        yield db

    obj = NS(factory=factory, originals=MagicMock())
    doc, sv, md, actor, job = [uuid4() for _ in range(5)]
    rules = dict(structure_bundle.BUDGET_RULES, prompt=B4_PROMPT_VERSION, language="zh")

    async def run(limit=None):
        frozen = rules if limit is None else {**rules, "vlm_max_tokens": limit}
        return await worker.DocumentUpdateCoordinator._materialize_vlm_caption(
            obj, doc, sv, md, actor_id=actor, job_id=job, force_rebuild=False, rules=frozen)

    for limit in (None, 512, 2048, 512):
        with pytest.raises(worker.DocumentWorkerError, match="VLM_CAPTION_INCOMPLETE"):
            await run(limit)
        assert sent[-1]["max_tokens"] == (limit or 512)
        assert lookup[-1] == checkpoint.call_args.args[3]
    assert lookup[0] == lookup[1] == lookup[3] != lookup[2]
    assert sent[0] == sent[1] == sent[3]
    for limit, other, i in ((512, 2048, 0), (2048, 512, 2)):
        cache.clear()
        cache[lookup[i]] = uuid4()
        assert (await run(limit))[0] == cache[lookup[i]]
        with pytest.raises(worker.DocumentWorkerError, match="VLM_CAPTION_INCOMPLETE"):
            await run(other)
    cache.clear()
    for reason, body in [("stop", "  "), ("content_filter", "有内容"), (None, "有内容"),
                         ("stop", "only wrong language words"), ("stop", "![](url)"), ("stop", "\0")]:
        choice.update(finish_reason=reason, message=dict(content=body))
        with pytest.raises(worker.DocumentWorkerError):
            await run(2048)
    for extra in ({"refusal": "refused"}, {"role": "user"}, {"tool_calls": [{}]}):
        choice.update(finish_reason="stop", message=dict(content="看起来正常", **extra))
        with pytest.raises(worker.DocumentWorkerError, match="VLM_CAPTION_INCOMPLETE"):
            await run(2048)
    saved.read.return_value = "![](url)"
    with pytest.raises(worker.DocumentWorkerError, match="VLM_CAPTION_EMPTY"):
        await run(2048)
    saved.write.assert_not_called()

    saved.read.return_value = None
    choice.update(finish_reason="length", message=dict(content="Partial text"))
    registered = mock_provider(monkeypatch, transport, image, **CANDIDATE)
    rules = await structure_bundle.accepted_rules(db, "md")
    assert (rules["prompt"], rules["language"], rules["vlm_max_tokens"],
            rules["vlm_thinking"], rules["vlm_temperature"]) == ("G1-P1", "en", 2048, "disabled", 0.1)
    with pytest.raises(worker.DocumentWorkerError, match="VLM_CAPTION_INCOMPLETE"):
        await run()
    assert_candidate(sent[-1], image)
    candidate = lookup[-1]
    assert candidate == checkpoint.call_args.args[3]
    cache[candidate] = uuid4()
    assert (await run(2048))[0] == cache[candidate]
    for override in (dict(vlm_thinking=None), dict(prompt=B4_PROMPT_VERSION),
                     dict(vlm_temperature=0.2), dict(vlm_max_tokens=512)):
        with monkeypatch.context() as mp:
            for name, value in override.items():
                mp.setitem(rules, name, value)
            with pytest.raises(worker.DocumentWorkerError, match="VLM_CAPTION_INCOMPLETE"):
                await run(override.get("vlm_max_tokens", 2048))
            assert lookup[-1] != candidate
            assert checkpoint.call_args.args[3] == lookup[-1]
    assert len({candidate, *lookup[-4:]}) == 5
    assert "thinking" not in sent[-4]
    assert sent[-2]["temperature"] == 0.2
    registered["model_metadata"]["version"] = "next"
    with pytest.raises(worker.DocumentWorkerError, match="VLM_CAPTION_INCOMPLETE"):
        await run(2048)
    assert lookup[-1] != candidate
    saved.write.assert_not_called()


CANDIDATE = dict(provider="deepseek", adapter="deepseek_chat", name="deepseek-flash",
                 endpoint="https://api.deepseek.com")
P1_SHA256 = "5f77a719542f050618fe6d596fd5398d96e11e77fb5d011da26392588fbb541b"


def assert_candidate(wire, image):
    # Compare the exact serialized Worker JSON with the experiment and the existing adapter.
    message, = wire["messages"]
    text, picture = message["content"]
    prompt = text["text"]
    assert sha256(prompt.encode("utf-8")).hexdigest() == P1_SHA256
    url = "data:image/png;base64," + base64.b64encode(image).decode("ascii")
    assert picture == {"type": "image_url", "image_url": {"url": url}}
    assert message == dict(role="user", content=[dict(type="text", text=prompt), picture])
    assert wire == dict(model="deepseek-flash", messages=[message], stream=False,
                        temperature=0.1, max_tokens=2048, thinking=dict(type="disabled"))
    model = Model(provider="deepseek", model="deepseek-flash", purpose="vlm_caption",
                  adapter="deepseek_chat", endpoint=CANDIDATE["endpoint"], token=None)
    options = chat_gateway.GenerationOptions(max_tokens=2048, temperature=0.1, thinking="disabled")
    assert wire == chat_gateway.build_payload(model, [chat_gateway.Message(**message)], options)


@pytest.mark.parametrize(("adapter", "expected"), [
    ("openai_vision", dict(enable_thinking=False)),
    ("llama_cpp", dict(chat_template_kwargs=dict(enable_thinking=False))),
    ("deepseek_chat", dict(thinking=dict(type="disabled"))),
])
def test_registered_adapter_and_limits(adapter, expected):
    model = Model(provider="fixture", model="fixture", purpose="vlm_caption", adapter=adapter,
                  endpoint="https://caption.invalid", token=None, metadata={"max_output_tokens": 2048})
    options = structure_bundle.caption_generation(dict(vlm_max_tokens=2048, vlm_thinking="disabled"))
    assert worker.caption_parameters(model, options) == dict(temperature=0.1, max_tokens=2048, stream=False, **expected)
    model.metadata["max_output_tokens"] = 1024
    with pytest.raises(ValueError, match="MODEL_MAX_TOKENS_EXCEEDED"):
        worker.caption_parameters(model, options)


@pytest.mark.asyncio
async def test_caption_inherits_only_on_continuation():
    request = StartRunRequest(document_id=uuid4(), source_version_id=uuid4(), target_stage="VLM_CAPTION",
                              vlm_max_tokens=None, vlm_thinking=None, vlm_prompt_version=None)
    fresh = await structure_bundle.accepted_rules(None, "md", caption=request)
    assert fresh == await structure_bundle.accepted_rules(None, "md")
    assert fresh["vlm_thinking"] == "disabled" and fresh["vlm_max_tokens"] == 2048
    assert fresh["prompt"] == "G1-P1" and fresh["language"] == "en"
    for parent in (dict(prompt=B4_PROMPT_VERSION, language="zh"), fresh):
        inherited = structure_bundle.continued_caption(parent, request)
        frozen = await structure_bundle.accepted_rules(None, "md", inherited_caption=inherited)
        assert frozen["prompt"] == parent["prompt"] and frozen["language"] == parent["language"]
        assert frozen["vlm_thinking"] == parent.get("vlm_thinking")
        assert frozen["vlm_max_tokens"] == parent.get("vlm_max_tokens", 512)
        assert frozen["vlm_temperature"] == 0.1


@pytest.mark.asyncio
async def test_deepseek_caption_requires_managed_route_and_credential(monkeypatch):
    from app.services.model_egress import content_scope
    from app.schemas.dynamic_configuration import ConfigurationError
    from pydantic import SecretStr

    pc = provider_configuration
    config = NS(reference=NS(revision=2, schema_version=pc.PROVIDER_SCHEMA_VERSION),
                settings=NS(endpoint=CANDIDATE["endpoint"], timeout_seconds=300),
                credentials={"api_key": SecretStr(uuid4().hex)})
    dynamic = NS(resolve=AsyncMock(return_value=config))
    monkeypatch.setattr(pc, "get_dynamic_configuration", lambda: dynamic)
    resolved = await pc.execution_provider("deepseek", "vlm_caption")
    dynamic.resolve.assert_awaited_once_with("provider.deepseek")
    assert resolved.revision == 2 and resolved.timeout == 240
    assert resolved.endpoint == CANDIDATE["endpoint"] and resolved.key == config.credentials["api_key"]
    with content_scope(True), pytest.raises(ConfigurationError, match="CONFIDENTIAL_TARGET_DENIED"):
        await pc.execution_provider("deepseek", "vlm_caption")
    with pytest.raises(ConfigurationError, match="PROVIDER_CAPABILITY_UNSUPPORTED"):
        await pc.execution_provider("deepseek", "embedding")
    config.settings.endpoint = "https://denied.invalid"
    with pytest.raises(ConfigurationError):
        await pc.execution_provider("deepseek", "vlm_caption")
    config.settings.endpoint = CANDIDATE["endpoint"]
    config.credentials.clear()
    with pytest.raises(ConfigurationError, match="PROVIDER_CREDENTIAL_UNAVAILABLE"):
        await pc.execution_provider("deepseek", "vlm_caption")
