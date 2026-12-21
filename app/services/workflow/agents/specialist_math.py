"""Decimal arithmetic over bounded, evidence-backed operands. No expression language."""

import re
from decimal import Decimal, localcontext
from statistics import median
from typing import Annotated, Literal

from pydantic import Field

from ..interfaces import Halt
from ..policies._model import ModelOutput, Ref, Text
from .contracts import Passage


class Operand(ModelOutput):
    ref: Ref
    metric: Text | None = Field(None, max_length=100)
    period: Text | None = Field(None, max_length=40)
    unit: Text | None = Field(None, max_length=24)
    value: Annotated[str, Field(pattern=r"^-?(?:0|[1-9][0-9]{0,17})(?:\.[0-9]{1,12})?$")] | None = None


_CURRENCY = {"元": 1, "万元": 10_000, "亿元": 100_000_000}


class Calculate(ModelOutput):
    action: Literal["CALCULATE"]
    target_unit: Literal["元", "万元", "亿元"] | None = None
    operation: Literal["sum", "mean", "median", "min", "max", "difference", "ratio", "product", "change_rate", "share"]
    operands: list[Operand] = Field(min_length=1, max_length=32)


def _period(value):
    """Compare like periods only. No inference from upload dates or document order."""
    match = re.fullmatch(r"([0-9]{4})(?:(?:年|[-/])(0?[1-9]|1[0-2])月?|(?:年|-)?[Qq]([1-4])|年)?",
                         value or "")
    if not match:
        return None
    year, month, quarter = match.groups()
    return ("month" if month else "quarter" if quarter else "year", int(year), int(month or quarter or 0))


def _grounded(item, text):
    if not (item.metric and item.unit and item.value) or "VLM 图片描述，待核验" in text:
        return False
    # Require a local, unambiguous association. Refuse free-floating table cells,
    # signed-number suffixes and values attributed to another period or metric.
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text.replace("−", "-"))
    text = re.sub(r"([+-])\s+(?=\d)", r"\1", text)
    token = re.compile(r"(?<![\d.,+-])(-?[0-9]+(?:\.[0-9]+)?)\s*" + re.escape(item.unit))
    candidates = set()
    for line in re.split(r"[\r\n。；;]", text):
        if line.lstrip().startswith(">") or item.metric not in line:
            continue
        if item.period and item.period not in line:
            continue
        for cell in re.split(r"[,，]", line):
            if item.metric not in cell:
                continue
            if item.period and item.period not in cell and len(re.findall(r"[0-9]{4}", line)) != 1:
                continue
            found = token.findall(cell)
            if len(found) > 1:
                return False
            candidates.update(found)
    return candidates == {item.value}


def _card_value(item, passage):
    """Count labels on a host-bound, single-subject page. No free-form image arithmetic."""
    card = passage.card
    # A literal source locator can be echoed as a period. Accept it only
    # when it matches the unique physical page, never as a date or interval.
    if item.period and (not card or not card.page or not re.fullmatch(
            rf"p\.\s*{card.page}", item.period, re.I)):
        return None
    if not (card and card.title and item.metric and item.value and
            item.metric == item.unit and item.value.isdecimal()):
        return None
    # Permit direct label/value pairs, including a label explicitly described
    # on an image. Never use an arbitrary nearby number or another column.
    label = r'(?<!\w)' + re.escape(item.metric) + r'(?!\w)'
    direct = (label + r'''["'”]?\s*(?:(?:with|above|shows?)\s+(?:the\s+)?(?:value|number)\s*)?'''
              r'''[:：]?\s*["'“]?([0-9]+)(?![\w%]|[,.][0-9])''')
    body = re.sub(r'(?<=\d),(?=\d{3}(?!\d))', '', card.body)
    found = re.findall(direct, body, re.I)
    if set(found) != {item.value} or len(found) != len(re.findall(label, body, re.I)):
        return None
    return dict(ref=item.ref, subject=card.title, value=item.value,
                unverified="VLM 图片描述 · 待核验" in body)


def _adjacent(current, previous):
    width = {"month": 12, "quarter": 4, "year": 1}[current[0]]
    return (current[1] - previous[1]) * width + current[2] - previous[2] == 1


def calculate(call: Calculate, evidence: dict[int, Passage], *, adjacent=False) -> dict:
    args, op = call.operands, call.operation
    refs = list(dict.fromkeys(item.ref for item in args))
    if not evidence.keys() >= set(refs):
        raise Halt("SPECIALIST_REFERENCE_DENIED")

    def missing(message):
        return dict(refs=refs, gap=message)

    if op in {"difference", "product", "ratio", "change_rate"} and len(args) != 2:
        return missing("此运算要求两个操作数。")
    if op == "share" and len(args) < 2:
        return missing("占比需要列出各分项，首项为分子。")
    cards = [_card_value(item, evidence[item.ref]) for item in args]
    if any(cards):
        if not all(cards) or op not in {"sum", "difference", "share", "mean", "min", "max"}:
            return missing("数字卡片缺少可直接核对的同页主体、指标或数值。")
        if len({card["subject"].casefold() for card in cards}) != len(args):
            return missing("主体重复或数值冲突，不能重复计入。")
    elif not all(_grounded(item, evidence[item.ref].text) for item in args):
        return missing("证据缺少可直接核对的指标、期间、数值或单位。")
    if op in {"sum", "share"} and len({(a.ref, a.metric, a.value, a.period) for a in args}) != len(args):
        return missing("操作数重复，不能重复计入。")
    if len({item.metric for item in args}) != 1:
        return missing("指标或单位不一致，无法直接比较。")
    if call.target_unit:
        if any(item.unit not in _CURRENCY for item in args):
            return missing("单位不一致，缺少可核实的换算关系。")
    elif len({item.unit for item in args}) != 1:
        return missing("指标或单位不一致，无法直接比较。")
    if op == "change_rate":
        current, previous = (_period(item.period) for item in args)
        if not current or not previous or current[0] != previous[0] or current <= previous:
            return missing("期间不明、口径不同或本期未晚于基期。")

        if adjacent and not _adjacent(current, previous):
            return missing("期间不相邻，不能计算环比。")

    unit = call.target_unit or args[0].unit
    values = [Decimal(item.value) for item in args]
    if op in {"ratio", "change_rate"} and values[1] == 0:
        return missing("基数为零，无法计算比例。")
    with localcontext() as decimal:
        decimal.prec = 64
        details = {}
        if any(cards):
            details["items"] = cards
            if any(c["unverified"] for c in cards):
                details["warning"] = "依据同页数字卡片的图片描述条件计算，图中数值待核验。"
        if call.target_unit:
            values = [v * _CURRENCY[a.unit] / _CURRENCY[unit] for v, a in zip(values, args, strict=True)]
        if op == "sum":
            number = sum(values)
            # A count breakdown can supply both the total and the individual
            # shares without a second call referring to an ungrounded subtotal.
            if cards[0] and number and len(cards) > 1:
                with localcontext() as ratios:
                    ratios.prec = 24
                    for card, value in zip(cards, values, strict=True):
                        card["share_percent"] = format((value * 100 / number).normalize(), "f")
        elif op == "share":
            total = sum(values)
            if not total:
                return missing("合计为零，无法计算占比。")
            details.update(total=format(total.normalize(), "f"), total_unit=unit)
            number, unit = values[0] * 100 / total, "%"
        elif op == "mean":
            number = sum(values) / len(values)
        elif op == "median":
            number = median(values)
        elif op == "min":
            number = min(values)
        elif op == "max":
            number = max(values)
        elif op == "difference":
            number = values[0] - values[1]
            if unit == "%":
                unit = "个百分点"
        elif op == "product":
            number, unit = values[0] * values[1], unit + "²"
        elif op == "ratio":
            number, unit = values[0] / values[1], "倍"
        elif op == "change_rate":
            number, unit = (values[0] - values[1]) * 100 / values[1], "%"
        else:
            raise Halt("INVALID_SPECIALIST_DECISION")
        if op in {"ratio", "change_rate", "mean", "share"}:
            decimal.prec = 24
        return dict(refs=refs, result=format(number.normalize(), "f"), unit=unit, **details)
