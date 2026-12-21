"""Internal model output boundary, independent of workflow storage and HTTP schemas."""

import json
from collections.abc import Iterable
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Ref = Annotated[int, Field(gt=0, le=2147483647)]
Block = Literal["permission_denied", "confidentiality_denied", "resource_unavailable",
                "technical_failure"]


class OutputError(ValueError):
    """Only server-defined codes and schema locations may leave the parser."""

    def __init__(self, code: str, path: str | None = None, *, stage="business", **details):
        super().__init__(code)
        self.diagnostic = dict(stage=stage, code=code, **details)
        if path:
            self.diagnostic["path"] = path


def _validation_error(model, exc: ValidationError) -> OutputError:
    # Never stringify errors or include their input, message, arbitrary keys or context.
    first = exc.errors(include_input=False, include_url=False)[0]
    cause = first.get("ctx", {}).get("error")
    if isinstance(cause, OutputError):
        return cause
    kind = first["type"]
    loc = first["loc"]
    path = ""
    for part in loc:
        if isinstance(part, int):
            path += "[]"
        elif not path and part in model.model_fields:
            path = part
        elif path == "issues[]" and part in ("refs", "code", "detail"):
            path += "." + part
        else:
            break  # extra_forbidden locations can contain arbitrary response text
    code = {
        "missing": "OUTPUT_FIELD_MISSING",
        "literal_error": "OUTPUT_ENUM_INVALID",
        "extra_forbidden": "OUTPUT_EXTRA_FIELD",
    }.get(kind, "OUTPUT_TYPE_INVALID" if kind.endswith("_type") else "OUTPUT_CONSTRAINT_INVALID")
    return OutputError(code, path, stage="schema", validation=kind)


def _unique_keys(pairs: list[tuple]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise OutputError("JSON_DUPLICATE_KEY", stage="schema")
        result[key] = value
    return result


def _reject_constant(_value):
    raise OutputError("JSON_SYNTAX_INVALID", stage="schema")


class ModelOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)

    @classmethod
    def _extra_diagnostic(cls, raw: dict) -> dict:
        return {}

    @classmethod
    def _schema_error(cls, exc, raw):
        return _validation_error(cls, exc)

    @classmethod
    def parse(cls, raw: str | dict) -> Self:
        if isinstance(raw, str):
            try:
                raw = json.loads(raw, object_pairs_hook=_unique_keys, parse_constant=_reject_constant)
            except OutputError:
                raise
            except (ValueError, RecursionError) as exc:
                position = exc.pos if isinstance(exc, json.JSONDecodeError) else None
                raise OutputError("JSON_SYNTAX_INVALID", stage="schema", position=position) from None
        if not isinstance(raw, dict):
            raise OutputError("JSON_ROOT_NOT_OBJECT", stage="schema")
        try:
            return cls.model_validate(raw)
        except ValidationError as exc:
            error = cls._schema_error(exc, raw)
            error.diagnostic.update(cls._extra_diagnostic(raw))
            raise error from None


def checked_refs(refs: Iterable[int]) -> frozenset[int]:
    values = tuple(refs)
    if any(type(r) is not int or not 1 <= r <= 2147483647 for r in values):
        raise ValueError("invalid evidence reference")
    return frozenset(values)
