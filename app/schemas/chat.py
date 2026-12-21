"""Provider-neutral chat and generation contracts."""
import re
from typing import Annotated, Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class TextPart(Contract):
    type: Literal["text"]
    text: str = Field(min_length=1, max_length=1_000_000)


class ImageURL(Contract):
    url: str = Field(pattern=r"^data:image/(png|jpeg|gif|webp);base64,[A-Za-z0-9+/]+={0,2}$",
                     max_length=6_000_000)


class ImagePart(Contract):
    type: Literal["image_url"]
    image_url: ImageURL


ContentPart = Annotated[TextPart | ImagePart, Field(discriminator="type")]
Key = Annotated[str, Field(min_length=1, max_length=100, pattern=r"^[a-zA-Z0-9_.:-]+$")]


class FunctionCall(Contract):
    name: Key
    arguments: str = Field(max_length=1_000_000)


class ToolCall(Contract):
    id: Key
    type: Literal["function"] = "function"
    function: FunctionCall


class ReasoningState(Contract):
    provider: Key
    model: str
    content: str = Field(repr=False, max_length=2_000_000)


class Message(Contract):
    role: Literal["system", "user", "assistant", "tool"]
    content: str | tuple[ContentPart, ...] | None = None
    tool_calls: tuple[ToolCall, ...] = Field(default=(), max_length=128)
    tool_call_id: Key | None = None
    reasoning: ReasoningState | None = Field(default=None, repr=False)

    @model_validator(mode="after")
    def validate_role(self):
        if isinstance(self.content, tuple) and (self.role != "user" or not self.content):
            raise ValueError("Content parts require a user message")
        if self.role != "assistant" and (self.content is None or self.reasoning or self.tool_calls):
            raise ValueError("Assistant state requires an assistant message")
        if self.role == "assistant" and self.content is None and not self.tool_calls:
            raise ValueError("Assistant content or tool calls required")
        if (self.role == "tool") != (self.tool_call_id is not None):
            raise ValueError("Tool messages require a call ID")
        return self


class ToolDefinition(Contract):
    name: str = Field(min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9_-]+$")
    description: str = Field(default="", max_length=4096)
    parameters: dict[str, Any]


class ResponseFormat(Contract):
    type: Literal["text", "json_object", "json_schema"] = "text"
    schema_: dict[str, Any] | None = Field(default=None, alias="schema")

    @model_validator(mode="after")
    def validate_schema(self):
        if (self.type == "json_schema") != (self.schema_ is not None):
            raise ValueError("JSON schema mode requires a schema")
        return self


class GenerationOptions(Contract):
    temperature: float | None = Field(default=None, ge=0, le=2)
    max_tokens: int | None = Field(default=None, ge=1, le=384000)
    timeout_seconds: float | None = Field(default=None, gt=0, le=600)
    thinking: Literal["enabled", "disabled"] | None = None
    reasoning_effort: Literal["low", "high", "max"] | None = None
    streaming: bool = False
    response_format: ResponseFormat = Field(default_factory=ResponseFormat)

    @model_validator(mode="after")
    def validate_thinking(self):
        if self.thinking == "disabled" and self.reasoning_effort:
            raise ValueError("Reasoning effort requires thinking")
        return self


class Qwen35BOptions(GenerationOptions):
    """Request-only options for DashScope qwen4-35b-a3b. No profile schema change."""
    thinking_budget: int | None = Field(default=None, strict=True, ge=1, le=262144)

    @model_validator(mode="before")
    @classmethod
    def canonical_effort(cls, data):
        if not isinstance(data, dict):
            return data
        effort = data.get("reasoning_effort")
        if effort == "none":
            if data.get("thinking") == "enabled":
                raise ValueError("Conflicting thinking controls")
            return {**data, "thinking": "disabled", "reasoning_effort": None}
        aliases = {"minimal": "low", "medium": "high", "xhigh": "max"}
        if isinstance(effort, str) and effort in aliases:
            return {**data, "reasoning_effort": aliases[effort]}
        return data

    @model_validator(mode="after")
    def validate_budget(self):
        if self.thinking_budget is not None and (self.thinking == "disabled" or self.reasoning_effort):
            raise ValueError("Thinking budget conflicts with disabled thinking or effort")
        return self


class InvocationContext(Contract):
    request_id: UUID | None = None
    invocation_id: UUID | None = None
    graph_key: Key | None = None
    graph_version: Key | None = None
    profile_key: Key | None = None
    profile_version: int | None = Field(default=None, ge=1)
    graph_execution_id: Key | None = None
    parent_graph_execution_id: Key | None = None
    node_key: Key | None = None
    node_path: tuple[Key, ...] = Field(default=(), max_length=32)
    node_execution_id: Key | None = None
    binding_key: Key | None = None
    run_id: Key | None = None
    attempt: int = Field(default=1, ge=1)
    trace_id: Key | None = None


class ChatResult(Contract):
    content: str | None = None
    reasoning: ReasoningState | None = Field(default=None, repr=False)
    tool_calls: tuple[ToolCall, ...] = ()
    finish_reason: str
    usage: dict[str, int] = Field(default_factory=dict)
    provider_id: str
    model: str
    model_id: UUID | None
    request_id: UUID
    invocation_id: UUID | None = None
    latency_ms: float
    provider_response_id: str | None = None
