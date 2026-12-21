"""Render system and business content separately. Only send authorized, scrubbed values."""

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass

from .templates import DEFAULT_PROMPTS, SYSTEM, TEMPLATES, Template

__all__ = ["DEFAULT_PROMPTS", "TEMPLATES", "RenderedPrompt", "render_prompt"]

_VARIABLE = re.compile(r"(?<!{){{\s*([a-z_]+)\s*}}(?!})")


@dataclass(frozen=True)
class RenderedPrompt:
    system: str
    business: str


def render_prompt(template_id: str | Template, values: Mapping[str, object], *, business: str | None = None,
                  multi_query: bool = False, allow_supplement: bool = False,
                  fallback: bool = False) -> RenderedPrompt:
    """Flags come from server policy decisions only. Never substitute into the system message."""
    # Server-owned prompts outside the graph must not become editable graph slots.
    spec = template_id if isinstance(template_id, Template) else TEMPLATES[template_id]
    template_id = spec.id
    text = spec.business if business is None else business
    remainder = _VARIABLE.sub("", text)
    if not text.strip() or "{{" in remainder or "}}" in remainder:
        raise ValueError("invalid business template")
    names = set(_VARIABLE.findall(text))
    if (names | set(values)) - set(spec.variables):
        raise ValueError("unknown template variable")
    if names - set(values):
        raise ValueError("missing template variable")

    # A custom business instruction cannot remove the assigned scope or original question.
    if "state" in spec.variables:
        for field in spec.variables:
            if field not in names:
                text += "\n" + field + " {{" + field + "}}"

    def substitute(match: re.Match) -> str:
        return json.dumps(values[match[1]], ensure_ascii=False, allow_nan=False)

    constraints = [SYSTEM, spec.output]
    if template_id == "P02":
        constraints.append("按需要提供最多三条改写。" if multi_query else "仅提供一条改写。")
    if template_id in {"P04", "P06"}:
        constraints.append("知识库结论与模型补充必须分段标明。补充仅限通识，不得推断资料事实。"
                           if allow_supplement else "仅依据给定证据，缺失处明确说明，不得用模型知识补充。")
    if template_id == "P07":
        constraints.append("开头明确声明未找到充分资料，以下来自模型知识。" if fallback
                           else "直接回答，不得暗示已查询系统或检索资料。")
    return RenderedPrompt("\n".join(constraints), _VARIABLE.sub(substitute, text))
