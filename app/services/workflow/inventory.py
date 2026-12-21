"""Conservative recognition of pure catalog questions. Never infer a scope from a result size."""
import re

from .interfaces import Halt
from .policies.intent import Intent

COUNTS = {
    "stats": ("document_count",),
    "searchable_stats": ("searchable_document_count",),
    "coverage": ("document_count", "searchable_document_count"),
}
_SEARCH = r"(?:可(?:以)?(?:被)?(?:检索|搜索|搜到|查到)|能(?:被)?(?:检索|搜索|搜到|查到)|已发布)"
_KB = re.compile(r"知识库|资料库|各库|每库|每个库|各个库|库名|哪些库|几个库")
_CONTENT = re.compile(r"分析|总结|比较|对比|解释|概括|概述|根据|报告|论文|原文")
_DOCUMENT = r"(?:文档|文件|资料(?!库)|文章)"
_AMOUNT = r"(?:多少|几|数量|数目|总数|篇数|份数|计数|统计|数)"
# Every word must be accounted for. Unrecognized filters and content requests stay on the normal graph.
_WORDS = re.compile(
    r"知识库|资料库|每个库|各个库|每库|各库|哪些库|几个库|每个|每一|每|各自|各|分别|其中|一共|总共|总计|库里|"
    r"它们|对应|分别是|以及|只看|只要|仅统计|仅看|"
    r"麻烦|请问|请|帮我|给我|告诉我|看看|看下|看一看|一下|查询|查下|显示|列出来|列出|列举|列一下|罗列|统计|"
    r"系统|目前|当前|现在|现有|已有|全部|所有|可访问|可见|可用|能访问|能看到|可以访问|可以看到|能用|我们|我|"
    r"哪些|哪几个|什么|名称|名字|库名|列表|清单|明细|都|包含|包括|拥有|共有|共|有|"
    r"上传了|收录了|收录|存了|包含了|里面|里|中|内|的|了|和|及|与|并|是|个|份|篇|条|多少|几|"
    r"数量|数目|总数|数|呢|吗|下|" + _DOCUMENT + "|" + _SEARCH + r"|[\s,，、。？?！!；;：:]"
)


def inventory_intent(question: str) -> Intent | None:
    text = question.strip()
    if not _KB.search(text):
        # A leading quoted label or a hyphenated identifier can also name the target.
        # Only the narrow count form is accepted, and the name must match an authorized KB.
        if not re.match(r'^(?:[“「《"][^“”「」《》"]{1,128}[”」》"]|[a-zA-Z0-9]+(?:-[a-zA-Z0-9]+)+)'
                        r'\s*(?:里|中|内)?(?:一共|共有|有|包含|的文档数)', text):
            return None
        text = "知识库 " + text
    limit = None
    if match := re.search(r"(?:只(?:展示|显示|列出)|前)\s*([1-9]\d?|100)\s*个", text):
        limit = int(match[1])
        text = text[:match.start()] + text[match.end():]
    names = []
    quoted = re.findall(r'[“「《"]([^“”「」《》"]{1,128})[”」》"]', text)
    if len(quoted) == 1:
        names = quoted
        text = text.replace(quoted[0], "", 1).translate(str.maketrans("", "", '“”「」《》"'))
    if residue := _WORDS.sub("", text):
        # Bare names must be adjacent to the KB noun. Do not silently drop an unknown qualifier.
        if names or not re.fullmatch(r"[\w.()（）-]{1,128}", residue):
            return None
        if not re.search(r"(?:知识库|资料库)\s*" + re.escape(residue) +
                         r"|" + re.escape(residue) + r"\s*(?:知识库|资料库)", text):
            return None
        if re.search(r"分析|总结|比较|删除|新建|创建|对比|修改|最近|版本|内容|处理|失败", residue):
            return None
        names = [residue]
    if re.search(_DOCUMENT, text) or re.search(_SEARCH, text) or re.search(r"(?:多少|几)[份篇]", text):
        if not re.search(_AMOUNT, text):
            return None
        action = "stats"
        if re.search(_SEARCH, text):
            action = "coverage" if len(re.findall(_DOCUMENT, text)) > 1 or "其中" in text else "searchable_stats"
    elif re.search(_AMOUNT, text) and not re.search(r"列|名称|名字|库名|哪些|什么", text):
        action = "count"
    elif re.search(r"列|名称|名字|库名|哪些|什么|清单|哪几个", text):
        action = "list"
    else:
        return None
    return Intent(intent="kb_query", action=action, kb_names=names, limit=limit)


def split_inventory(question):
    """Split an independent catalog clause. Keep source-qualified content on the original path."""
    if not _KB.search(question) or not _CONTENT.search(question):
        return None, question
    matches = []
    for sep in re.finditer(r"(?:[，,；;。？?]\s*(?:并且|然后|同时|再|并)?|并且|然后|同时|并)", question):
        left, right = question[:sep.start()].strip(), question[sep.end():].strip()
        for query, content in ((left, right), (right, left)):
            if not _CONTENT.search(content):
                continue
            intent = inventory_intent(query)
            if intent and all(name in content for name in intent.kb_names):
                matches.append((intent, content))
    return min(matches, key=lambda pair: len(pair[1]), default=(None, question))


def render_inventory(intent, facts):
    if facts.action != intent.action or type(facts.total) is not int or facts.total < 0:
        raise Halt("INVENTORY_INCOMPLETE")
    if facts.total == 0:
        if facts.items:
            raise Halt("INVENTORY_INCOMPLETE")
        if intent.keywords or intent.time_range or intent.kb_names:
            return "当前可见范围内没有匹配的知识库。"
        return "当前没有可见的知识库。"
    filtered = intent.kb_names or intent.keywords or intent.time_range
    answer = f"当前匹配 {facts.total} 个知识库。" if filtered else f"当前可访问 {facts.total} 个知识库。"
    if intent.action == "count":
        return answer
    if not facts.items or len(facts.items) > facts.total:
        raise Halt("INVENTORY_INCOMPLETE")
    for item in facts.items:
        name = item.get("name")
        if not isinstance(name, str) or not name.strip():
            raise Halt("INVENTORY_INCOMPLETE")
        fields = COUNTS.get(intent.action, ())
        if any(type(item.get(key)) is not int or item[key] < 0 for key in fields):
            raise Halt("INVENTORY_INCOMPLETE")
        if len(fields) == 2 and item[fields[1]] > item[fields[0]]:
            raise Halt("INVENTORY_INCOMPLETE")
        if not fields:
            answer += name + "。"
        elif intent.action == "searchable_stats":
            answer += f"{name} 有 {item['searchable_document_count']} 份可检索文档。"
        else:
            answer += f"{name} 有 {item['document_count']} 份文档"
            if len(fields) == 2:
                answer += f"，其中 {item['searchable_document_count']} 份可检索"
            answer += "。"
    if facts.total > len(facts.items):
        answer += f"仅展示前 {len(facts.items)} 个，其余 {facts.total - len(facts.items)} 个未展示。"
    return answer
