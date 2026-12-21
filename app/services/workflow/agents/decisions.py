"""The model proposes one action. Only the host issues task IDs and document handles."""
from typing import Annotated, Literal

from pydantic import Field, model_validator

from ..interfaces import Halt
from ..policies._model import ModelOutput, OutputError, Ref, Text, _validation_error
from ..policies.intent import Intent, route

Label = Annotated[Text, Field(max_length=512)]


class Decision(ModelOutput):
    plan: list[Label] = Field(default_factory=list, max_length=12)
    reason: Label | None = None


class Arguments(ModelOutput):
    action: Label | None = None
    subject: Label | None = None
    kb_names: list[Label] = Field(default_factory=list, max_length=8)
    document_names: list[Label] = Field(default_factory=list, max_length=8)
    keywords: list[Label] = Field(default_factory=list, max_length=12)
    limit: int | None = Field(None, ge=1, le=100)
    time_range: Label | None = None
    sort_by: Literal["created_at", "updated_at", "name"] | None = None
    sort_order: Literal["asc", "desc"] | None = None


class Call(Decision):
    action: Literal["CALL_TOOL"]
    tool: Literal["select_documents", "kb_query", "document_query", "task_query", "model_query"]
    arguments: Arguments

    def validated_intent(self, *, required=None):
        fields = self.arguments.model_dump(exclude_none=True, exclude={"subject"})
        if self.tool == "select_documents":
            if "action" in fields:
                raise OutputError("OUTPUT_ACTION_CONFLICT", "arguments.action")
            if (self.arguments.limit or 0) > 8:
                raise Halt("INVALID_SELECTION")
            fields.update(intent="rag_qa", action="select_documents")
            fields.setdefault("limit", len(set(self.arguments.document_names)) or min(required or 5, 8))
            fields.setdefault("sort_by", "created_at")
            fields.setdefault("sort_order", "desc")
        else:
            if self.arguments.subject is not None:
                raise OutputError("OUTPUT_ACTION_CONFLICT", "arguments.subject")
            fields["intent"] = self.tool
        try:
            intent = Intent.parse(fields)
        except OutputError as exc:
            path = exc.diagnostic.get("path")
            exc.diagnostic["path"] = "arguments." + path if path else "arguments"
            raise
        if route(intent).path not in ("select_then_rag", "system"):
            raise Halt("INVALID_TOOL_SCOPE")
        return intent


class Assignment(ModelOutput):
    role: Literal["research", "analysis"]
    goal: Label
    documents: list[Annotated[str, Field(pattern=r"^d[1-8]$")]] = Field(default_factory=list, max_length=1)
    depends_on: list[Annotated[str, Field(pattern=r"^[ra][1-8]$")]] = Field(default_factory=list, max_length=8)
    refs: list[Ref] = Field(default_factory=list, max_length=150)

    @model_validator(mode="after")
    def scope(self):
        if self.role == "research":
            if not self.documents or self.refs:
                raise ValueError("RESEARCH_REQUIRES_DOCUMENT")
        elif self.documents or not self.refs or not self.depends_on:
            raise ValueError("ANALYSIS_REQUIRES_EVIDENCE")
        if len(set(self.refs)) != len(self.refs) or len(set(self.depends_on)) != len(self.depends_on):
            raise ValueError("DUPLICATE_INPUT")
        return self


class Delegate(Decision):
    action: Literal["DELEGATE"]
    tasks: list[Assignment] = Field(min_length=1, max_length=8)


class Answer(Decision):
    action: Literal["FINISH", "CLARIFY"]
    answer: Text = Field(max_length=32000)


ACTIONS = {"CALL_TOOL": Call, "DELEGATE": Delegate, "CLARIFY": Answer, "FINISH": Answer}


def action_error(cls, exc, raw, actions, children):
    """Report only known schema locations. Never echo a model-supplied key."""
    first = exc.errors(include_input=False, include_url=False)[0]
    kind = first["type"]
    action = raw.get("action")
    valid = isinstance(action, str) and action in actions
    if not valid:
        code = ("OUTPUT_FIELD_MISSING" if "action" not in raw else
                "OUTPUT_ENUM_INVALID" if isinstance(action, str) else "OUTPUT_TYPE_INVALID")
        return OutputError(code, "action", stage="schema")
    path = ""
    fields = actions[action].model_fields
    for part in first["loc"][2:]:  # wrapper and validated discriminator
        if isinstance(part, int):
            path += "[]"
        elif part in fields:
            path += ("." if path else "") + part
            fields = children[part].model_fields if part in children else {}
        else:
            break
    code = _validation_error(cls, exc).diagnostic["code"]
    if (kind == "extra_forbidden" and not path
            and any(first["loc"][-1] in model.model_fields for model in actions.values())):
        code = "OUTPUT_ACTION_CONFLICT"
    if kind == "value_error" and path == "tasks[]":
        code = "OUTPUT_RESOURCE_INVALID"
    if kind == "string_pattern_mismatch" and path.startswith("tasks[]"):
        code = "OUTPUT_RESOURCE_INVALID"
    return OutputError(code, path or "$", stage="schema", action=action)


class Proposal(ModelOutput):
    value: Call | Delegate | Answer = Field(discriminator="action")

    @model_validator(mode="before")
    @classmethod
    def wrap(cls, data):
        return {"value": data}

    @classmethod
    def _schema_error(cls, exc, raw):
        return action_error(cls, exc, raw, ACTIONS, {"arguments": Arguments, "tasks": Assignment})
