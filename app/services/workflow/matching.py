"""Local catalogue hints only. Never use metadata as evidence or as a query instruction."""
import re
import unicodedata

_EXT = re.compile(r"\.(?:pdf|pptx?|docx?|xlsx?|md|txt|html?)\s*$", re.I)
_FILE = re.compile(r"\.(?:pdf|pptx?|docx?|xlsx?|md|txt|html?)(?![a-z0-9])", re.I)
_GENERIC = re.compile(r"请|比较|对比|这两份|报告|文档|资料|文章|研究|分别|引用|原文|注明|出处|关于|找出|情况|如何|什么|哪些|问题|分析|调查|发布|机构|年份|标题|英文|中心|受访者中|the|report[s]?|compare|document[s]?|please", re.I)
COMPARE = re.compile(r"对比|比较|异同|差异|相比|分别|compare|contrast|differen", re.I)


def normalized(value):
    return re.sub(r"[\W_]+", "", _EXT.sub("", unicodedata.normalize("NFKC", value).casefold()))


def aliases(row):
    return tuple(filter(None, (row.get(k) for k in ("name", "filename", "title", "ai_title"))))


def explicit_names(question, rows):
    """Recognise quoted titles and literal filenames even if intent extraction missed them."""
    names = re.findall(r"《([^》]+)》", question)
    for token in _FILE.finditer(question):
        prefix = normalized(question[:token.start()])
        possible = [a for r in rows for a in aliases(r)
                    if a.casefold().endswith(token[0].casefold()) and prefix.endswith(normalized(a))]
        if not possible:
            return None
        name = max(possible, key=lambda s: len(normalized(s)))
        start = prefix[:-len(normalized(name))]
        if start and start[-1].isascii() and start[-1].isalnum() and not re.search(
                r"[\s“\"'（(《]" + re.escape(name) + "$", question[:token.end()], re.I):
            return None
        names.append(name)
    return list(dict.fromkeys(names))


def terms(queries):
    words = set()
    for query in queries:
        for word in re.findall(r"[\u3400-\u9fff]+|[a-z][a-z0-9]+", _GENERIC.sub(" ", query.casefold())):
            if word.isascii():
                if len(word) >= 4 and word not in {"with", "what", "this", "from", "about", "that", "were"}:
                    words.add(word)
            else:
                for width in (2, 3, 4):
                    words.update(word[i:i+width] for i in range(len(word)-width+1))
    return words


def candidate(row, fields):
    return dict(document_id=str(row["document_id"]), title=row.get("title") or row["name"],
                filename=row.get("filename") or row["name"], fields=fields,
                description=(row.get("description") or "")[:240], keywords=(row.get("keywords") or [])[:12])


def rank_documents(rows, queries):
    words = terms(queries)
    if not words:
        return ()
    ranked = []
    for row in rows:
        fields, score = [], 0
        for field, weight in (("title", 4), ("ai_title", 3), ("filename", 3), ("keywords", 3), ("description", 1)):
            value = row.get(field)
            if not value or (field == "ai_title" and value == row.get("title")):
                continue
            value = normalized(" ".join(value) if isinstance(value, list) else value)
            hits = sum(min(len(word)-1, 4) for word in words if word in value)
            if hits >= (2 if field == "description" else 1):
                score += weight * min(hits, 24)
                fields.append(field)
        if score >= 4:
            ranked.append((-score, str(row["document_id"]), candidate(row, fields)))
    return tuple(item for _, _, item in sorted(ranked)[:5])
