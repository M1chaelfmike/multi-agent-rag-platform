"""S6 vision boundary. Trusted host installs the service, default and revocable send policy."""
from base64 import b64encode
from dataclasses import dataclass
import json
import re
import unicodedata
from uuid import UUID

import httpx
from pydantic import Field
from sqlalchemy import text

from app.schemas.knowledge import Input
from app.schemas.providers import provider_config_id
from app.services import chat_gateway as gateway, model_directory as directory, provider_transport as net
from app.services.asset_storage import Unavailable
from app.services.model_registry import bearer_headers, model_url
from app.services.parse_bundle import digest
from app.services.provider_configuration import capture_settings
from app.services.vlm_caption_service import B4_PROMPT_VERSION
from app.services.vlm_prompts import build_evidence_grounded_prompt


class VisionOptions(Input):
    model_id: UUID | None = None
    language: str = Field(default="zh", pattern="^(zh|en)$")
    max_tokens: int = Field(default=512, strict=True, ge=16, le=1024)


def prompt(language):
    return build_evidence_grounded_prompt("", language)


def payload(model, config, data_url=None):
    parts = (gateway.TextPart(type="text", text=prompt(config["language"])),)
    if data_url is not None:
        parts += (gateway.ImagePart(type="image_url", image_url={"url": data_url}),)
    message = gateway.Message(role="user", content=parts if data_url is not None else parts[0].text)
    options = gateway.GenerationOptions(max_tokens=config["max_tokens"], temperature=0.0,
                                        streaming=False, thinking="disabled")
    return gateway.build_payload(model, [message], options)


def description(value):
    if not isinstance(value, str) or not value.strip() or len(value.encode()) > 4096:
        raise ValueError
    if (any(unicodedata.category(c)[0] == "C" or c in "\u2028\u2029" for c in value)
            or re.search(r"[<>\[\]{}\\\x60]|://|(?:data|file|javascript):", value, re.I)):
        raise ValueError
    return value.strip()


def decode(raw, model):
    def unique(pairs):
        if len(dict(pairs)) != len(pairs):
            raise ValueError
        return dict(pairs)
    result = json.loads(raw.decode("utf8"), object_pairs_hook=unique)
    if not isinstance(result, dict) or result.get("model") != model.model:
        raise ValueError
    choices = result.get("choices")
    if (not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict)
            or choices[0].get("finish_reason") != "stop" or not isinstance(choices[0].get("message"), dict)):
        raise ValueError
    message = choices[0]["message"]
    if (message.get("role") != "assistant" or message.get("tool_calls") or message.get("function_call")
            or message.get("refusal")):
        raise ValueError
    return description(message["content"])


async def send(model, wire, policy, handoff):
    target, networks = policy
    transport = net.ProviderAsyncTransport({target: networks}, handoff=handoff)
    async with httpx.AsyncClient(transport=transport, trust_env=False, follow_redirects=False,
                                 timeout=min(90, model.timeout_seconds)) as client:
        headers = {**bearer_headers(model.token.get_secret_value()), "Accept-Encoding": "identity"}
        async with client.stream("POST", model_url(model, "chat/completions"), json=wire, headers=headers) as reply:
            if (reply.status_code != 200 or reply.headers.get("content-encoding", "identity") != "identity"
                    or reply.headers.get("content-type", "").split(";")[0].strip() != "application/json"):
                if reply.status_code >= 500 or reply.status_code in (408, 429):
                    raise TimeoutError
                raise ValueError
            data = bytearray()
            async for block in reply.aiter_bytes():
                if len(data) + len(block) > 32768:
                    raise ValueError
                data.extend(block)
            return decode(data, model)


@dataclass(frozen=True)
class Vision:
    default: UUID
    # Exact actor, document, service, registry, semantics, destination and current provider revision.
    # A host policy replacement/revocation is visible on the next guard.
    grants: set

    async def settings(self, db, provider):
        from app.core.config import get_settings
        revision = await db.scalar(text("""SELECT revision FROM dynamic_configuration
            WHERE config_id=:id FOR SHARE"""), {"id": provider_config_id(provider)})
        settings, _ = await capture_settings(get_settings(), db=db)
        if not revision or settings._managed_provider_revisions.get(provider) != revision:
            raise Unavailable
        return settings

    async def resolve(self, db, options):
        try:
            key = options.model_id or self.default
            record = await directory.get_model(db, key, share=True)
            settings = await self.settings(db, record["provider_id"])
            model = await directory.select_business(db, settings, "vlm_caption", model_id=key, lock=True)
            revision = (model.metadata or {}).get("model_revision")
            if (not isinstance(revision, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:+/-]{0,127}", revision)
                    or revision.lower() in ("unknown", "latest", "default", "none", "unverified")
                    or not directory.current_vision_evidence(record, model) or model.provider_revision is None
                    or not model.token.get_secret_value().strip()):
                raise Unavailable
            policy = net.destination_policy(model.provider, model.endpoint)
            if net.origin(model_url(model, "chat/completions")) != policy[0]:
                raise Unavailable
            identity = model.task_snapshot()
            identity.pop("endpoint")
            identity.update(revision=revision, identity=str(record["identity_id"]))
            config = dict(language=options.language, max_tokens=options.max_tokens, prompt=B4_PROMPT_VERSION,
                          prompt_sha=digest(prompt(options.language)).hex())
            # Derive the transport options with the very same adapter as the real request.
            wire = payload(model, config)
            config["wire"] = {k: v for k, v in wire.items() if k != "messages"}
            return dict(options=config, model=identity), model, policy
        except (ValueError, KeyError, TypeError, AttributeError, RuntimeError):
            raise Unavailable from None

    @staticmethod
    def grant_key(actor, doc, service, identity, provider_revision):
        return actor, doc, service, UUID(identity["registry_id"]), digest(identity), provider_revision

    async def current(self, db, doc, actor, service, frozen, *, outbound):
        config = frozen["options"]
        spec, model, policy = await self.resolve(db, VisionOptions(
            model_id=frozen["model"]["registry_id"], language=config["language"], max_tokens=config["max_tokens"]))
        if spec != frozen:
            raise Unavailable
        if outbound and (doc.confidential or self.grant_key(
                actor, doc.kb_document_id, service, spec["model"], model.provider_revision) not in self.grants):
            raise Unavailable
        return model, policy

    @staticmethod
    def request(model, spec, data):
        if data.startswith(b"\x89PNG\r\n\x1a\n"):
            mime = "png"
        elif data.startswith(b"\xff\xd8\xff"):
            mime = "jpeg"
        elif data.startswith(b"RIFF") and data[8:12] == b"WEBP":
            mime = "webp"
        else:
            raise ValueError
        wire = payload(model, spec["options"], f"data:image/{mime};base64," + b64encode(data).decode("ascii"))
        if {k: v for k, v in wire.items() if k != "messages"} != spec["options"]["wire"]:
            raise Unavailable
        return wire
