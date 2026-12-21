"""Agent-only document selection over the complete, ACL-filtered catalogue."""
import re
from dataclasses import dataclass

from ..interfaces import Scope

_MONTH = re.compile(r"(?<!\d)(?:(\d{4})\s*[年/-]\s*)?(1[0-2]|0?[1-9])(?:\s*月|(?!\d))")
_COUNT = re.compile(r"(?:最近|最新|近|前)\s*([一两二三四五六七八九十]|[1-9]\d{0,3})\s*(?:份|篇|期|个月)")
_NUMBERS = dict(zip("一二三四五六七八九十", range(1, 11)), 两=2)
_SOURCE = re.compile(r"知识库|资料库|库名|指定库|在.{1,24}库[中内里]")


def periods(text):
    """A bare month may inherit a year in the same title or question."""
    year = None
    found = set()
    for match in _MONTH.finditer(text):
        if match[1]:
            year = int(match[1])
        elif not match[0].endswith("月"):
            continue
        if year:
            found.add(year * 12 + int(match[2]))
    return found


def normalized(text):
    return re.sub(r"\s+", "", text.casefold())


def title_match(row, words):
    title = normalized(row["name"] + " " + (row.get("extension") or ""))
    return not words or any(normalized(word) in title for word in words)


def subject_prefix(name, subject):
    # A short business name alone is not proof that a longer company name matches.
    name, subject = name.casefold().strip(), subject.casefold().strip()
    return name == subject or (name.startswith(subject) and bool(re.match(
        r"[\s·_\-.（(【/]|[12]\d{3}年|经营|月报|年报|财务|资料|报告|知识库", name[len(subject):])))


@dataclass
class Selection:
    question: str
    subject: str | None = None

    def __post_init__(self):
        self.months = periods(self.question)
        count = _COUNT.search(self.question)
        self.required = len(self.months) or None
        if count:
            self.required = max(self.required or 0, _NUMBERS.get(count[1]) or int(count[1]))
        self.by_period = bool(self.months or "月报" in self.question or "环比" in self.question)
        self.by_time = bool(self.by_period or count or re.search(
            r"最近|最新|最早|按(?:上传|创建|更新|发布)(?:日期|时间)|\b(?:latest|recent|newest|earliest)\b",
            self.question, re.I))
        self.title_subject = None

    def libraries(self, intent, visible, match):
        names = intent.kb_names
        explicit = _SOURCE.search(self.question)
        subject = self.subject
        if explicit and (not names or any(normalized(n) not in normalized(self.question) for n in names)):
            return [], Scope(clarification="请明确指定知识库的完整名称。")
        if not explicit and len(names) == 1 and normalized(names[0]) in normalized(self.question):
            if not subject or normalized(subject) == normalized(names[0]):
                subject, names = names[0], []
        libraries, problem = match(names, visible, "name")
        # For thematic searches an organization is a hint, never an implicit KB or filename.
        if problem or not subject or not self.by_time:
            return libraries, problem
        if normalized(subject) not in normalized(self.question):
            return [], Scope(clarification="请确认业务主体名称。")
        candidates = [row for row in libraries if subject_prefix(row["name"], subject)]
        if len(candidates) > 1:
            return [], Scope(clarification="该主体对应多个授权来源，请明确知识库或文档。")
        if candidates:
            return candidates, None
        # Never widen an explicit source. Search titles within the resolved ACL only.
        self.title_subject = subject
        return libraries, None

    def choose(self, rows, intent):
        """Consume all authorized results before ranking or applying a return cap."""
        def matches(row):
            if not title_match(row, intent.keywords):
                return False
            if not self.title_subject:
                return True
            parts = re.split(r"[\s·_\-（(【/]+", row["name"])
            return any(subject_prefix(part, self.title_subject) for part in parts)

        rows = [row for row in rows if matches(row)]
        if not rows:
            return [], Scope(clarification="当前授权范围内没有匹配的文档，请核对主体、文件名或报告期。")
        count = self.required or len(intent.document_names) or None
        if count and count > intent.limit:
            return [], Scope(clarification="本次返回上限小于所需份数，请明确较小的文档范围。")
        take = count or intent.limit
        if self.by_period:
            by_month = {}
            for row in rows:
                dates = periods(row["name"])
                if len(dates) != 1:
                    return [], Scope(clarification="无法从文档名唯一确认报告期，请指定文档。")
                month, = dates
                by_month.setdefault(month, []).append(row)
            months = sorted(self.months or by_month, reverse=True)[:take]
            if not set(months) <= by_month.keys():
                return [], Scope(clarification="授权范围内缺少指定报告期的文档，请补充资料。")
            if any(len(by_month[m]) != 1 for m in months):
                return [], Scope(clarification="同一期间存在多份文档，请明确采用的版本或来源。")
            if "环比" in self.question and any(a - b != 1 for a, b in zip(months, months[1:])):
                return [], Scope(clarification="报告期不连续，缺少环比所需的相邻期间，请补充资料。")
            rows = [by_month[m][0] for m in months]
        return rows[:take], None
