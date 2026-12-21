"""Independent C evidence fixtures, including adversarial adjacent tables."""


def tr(*values, header=False):
    tag = "th" if header else "td"
    return "<tr>" + "".join(f"<{tag}>{x}</{tag}>" for x in values) + "</tr>"


def table(*rows):
    return "<table>" + "".join(rows) + "</table>"


HEADER = tr("项目", "2025", "2024", header=True)
FIRST = table(HEADER, tr("库存", "31001", "31002"))
BARE = table(tr("存货[7]", "(54321)", "42"))
REPEAT = table(HEADER, tr("应收款", "32109", "32888"))
BASE = "# 星河公司\n\n## 合并资产负债表\n\n表7 合并资产负债表\n\n报告期：2025年度\n\n人民币 单位：万元\n\n" + FIRST
NOTE = "注[7]：包含备件。\n\n来源：审计报告"


def follow(label, body=BARE, base=BASE):
    return base + "\n\n" + label + "\n\n" + body


BAND = (
    '<tr><th rowspan="2">类别</th><th rowspan="2">项目</th><th colspan="2">合并</th><th rowspan="2">同比（%）</th></tr>'
    + tr("2025年", "2024年", header=True)
)
GROUP = (
    '<tr><td rowspan="2">流动资产</td><th scope="row">货币资金[1]</th><td>12,345.00</td><td>(10222)</td><td>+2.50%</td></tr>'
    + tr("其他应收款", "900.30", "—", "-0.02%")
)
REPORT = (
    "# 星河公司\n\n## 合并资产负债表\n\n人民币 单位：万元\n\n<table><thead>"
    + BAND
    + "</thead><tbody>"
    + GROUP
    + "</tbody><tfoot>"
    + tr("合计", "", "13245.30", "10222", "")
    + "</tfoot></table>\n\n注[1]：包含定存。\n\n来源：合并年报"
)
IMAGES = table(
    tr("产品", "图片", "金额", header=True),
    '<tr><td>甲型</td><td rowspan="2"><img src="a.png" alt="外观"></td><td>871</td></tr>',
    tr("乙型", "872"),
    tr("丙型", "![外观](b.png) ![外观](c.png)", "873"),
    tr("丁型", "[详情](https://example.invalid)", "含税 874 ![](d.png)"),
)
LONG = table(
    tr("指标", "说明", "本期", header=True),
    tr("试验", "<p>" + "产品信息。" * 490 + "</p><p>段落二。</p>", "45123"),
    tr("结束", "已复核", "45124"),
)
WIDE = table(tr("项目", "本期", "上期", "环比", header=True), tr("甲", "说明" * 330, "备注" * 330, "解释" * 330))
CASES = {
    "band": REPORT,
    "mixed": "# 华星\n\n## 母公司利润表\n\n美元 单位：百万元\n\n|指标|本期|上期|同比|环比|\n|---|---|---|---|---|\n|收入|588.09|410.53|+43.25%|2.6百分点|\n|毛利率（%）|23.1|22.1|1百分点|—|\n|成本|人民币 48万元|115千元||-|",
    "quarter": "股东权益变动表\n\n报告期：2025年第二季度\n\n港币 单位：亿元\n\n"
    + table(tr("项目", "期初", "期末", "本期（千元）", header=True), tr("资本", "280.00", "301.20", "7550")),
    "half": "母公司现金流量表\n\n报告期：2024年上半年\n\n人民币 单位：元\n\n"
    + table(tr("项目", "现金净额", header=True), tr("投资活动", "(12.030)")),
    "scope": "# 晨光\n\n## 合并利润表\n\n人民币 单位：万元\n\n"
    + FIRST
    + "\n\n## 母公司利润表\n\n美元 单位：元\n\n"
    + table(HEADER, tr("库存", "66001", "66002")),
    "caption": table("<caption>表3 销售额（港币千元）</caption>", tr("项目", "2025", header=True), tr("商品", "001.20")),
    "empty": table(tr("项目", "本期", "上期", header=True), tr("回购", "", "—"), tr("合计", "0", "(待查)")),
    "plain": table(tr("山西", "99"), tr("安徽", "98")),
    "broken": table('<tr><td rowspan="7">金额</td><td>67</td></tr>'),
    "uneven": "|项目|本期|\n|---|---|\n|产品|8|9|",
    "nested": table(tr("名称", table(tr("子项", "8")))),
    "images": IMAGES,
    "pipe_image": "|产品|图|单价|\n|---|---|---|\n|红色|![](e.png)|899|",
    "paragraph": table(
        tr("项目", "说明", header=True), tr("技术", "<p>文字<br>换行</p>\n<p><a href='abc'>合同</a> &amp; 原文</p>")
    ),
    "long": LONG,
    "wide": WIDE,
    "groups": table(BAND, *[GROUP.replace("12,345.00", str(88000 + i)) for i in range(25)]),
    "numbered": follow("表7（续）") + "\n\n" + NOTE,
    "repeat": follow("continued", REPEAT),
    "chain": follow("表7（续）") + "\n\n表7（续）\n\n" + table(tr("最后项目", "77101", "88")),
    "same_unit": follow("表7（续）\n\n人民币 单位：万元"),
    "layout": follow("续表（第2页）"),
    "layout_repeat": BASE + "\n\n" + REPEAT,
    "wrong_width": follow("表7（续）", table(tr("项目", "99321"))),
    "wrong_id": follow("表9（续）"),
    "wrong_columns": follow("表7（续）", table(tr("项目", "2024", "2025", header=True), tr("库存", "901", "902"))),
    "wrong_unit": follow("表7（续）\n\n人民币 单位：亿元"),
    "wrong_currency": follow("表7（续）\n\n港币 单位：万元"),
    "wrong_scope": follow("## 母公司资产负债表\n\n表7（续）"),
    "wrong_page": follow("表7（续）"),
    "changed_width": follow("表7（续）"),
    "unrelated": BASE + "\n\n" + REPEAT,
    "gap": follow("另表说明，以下是独立数据。\n\n表7（续）"),
    "source": follow("表7（续）", base=BASE + "\n\n来源：公司公报"),
    "wrong_period": follow("表7（续）\n\n报告期：2024年度"),
    "repeated_in_table": table(HEADER, tr("销售", "11021", "11022"), HEADER, tr("服务", "11023", "11024")),
    "merged_value": table(HEADER, '<tr><td>待分配</td><td colspan="2">12033</td></tr>'),
    "cell_period": table(HEADER, tr("营业额", "2023年：4.20万元", "8.10")),
    "change": follow("表7（续）", table('<tr><td>归属</td><td colspan="2">975.00</td></tr>')),
    "insufficient": follow("续表（第2页）"),
}


# Layout offsets are aligned against each independent source.
def layout_for(key):
    if key not in {"layout", "layout_repeat", "wrong_page", "changed_width"}:
        return None
    doc = CASES[key]
    start = doc.index("<table>")
    second = doc.index("<table>", start + 1)
    blocks = [
        dict(id="p1", type="table", page=1, bbox=[80, 320, 920, 950], start=start, end=start + len(FIRST)),
        dict(
            id="p2",
            type="table",
            page=4 if key == "wrong_page" else 2,
            bbox=[80, 30, 650 if key == "changed_width" else 920, 400],
            start=second,
            end=len(doc),
        ),
    ]
    return dict(source="content_list", warnings=[], blocks=blocks)


# key, literal, logical row and column, row path, column path, period, currency, unit.
# None means the field must stay unknown. Empty strings skip that dimension.
ORIGINAL = [
    ("md", "28", 2, 2, "净利", "2025", "2025", None, "万元"),
    ("md", "7259", 262, 2, "业务259", "2025", "2025", None, "万元"),
    ("html", "10000", 3, 2, "科目0", "合并/2025", "2025", None, "百万元"),
    ("html", "8094", 97, 3, "科目94", "合并/2024", "2024", None, "百万元"),
    ("finance", "10000", 3, 2, "科目0", "合并/2025", "2025", "人民币", "万元"),
    ("finance", "10051", 54, 2, "科目51", "合并/2025", "2025", "人民币", "万元"),
    ("finance", "(6881)", 2, 2, "净利润[8]", "2025", "2025", "美元", "百万元"),
    ("finance", "-4%", 2, 4, "净利润[8]", "同比", None, None, "%"),
    ("finance", "990012", 2, 2, "2025", "经营现金流", "2025", "人民币", "元"),
]
SECTION = [
    ("finance_extra", "8902", 2, 2, "收入", "2025", "2025", "人民币", "万元"),
    ("finance_extra", "9306", 2, 2, "收入", "2024", "2024", "美元", "百万元"),
]
COMPLEX = [
    ("band", "12,345.00", 3, 3, "流动资产/货币资金[1]", "合并/2025年", "2025年", "人民币", "万元"),
    ("band", "(10222)", 3, 4, "流动资产/货币资金[1]", "合并/2024年", "2024年", "人民币", "万元"),
    ("band", "900.30", 4, 3, "流动资产/其他应收款", "合并/2025年", "2025年", "人民币", "万元"),
    ("band", "-0.02%", 4, 5, "流动资产/其他应收款", "同比（%）", None, None, "%"),
    ("mixed", "588.09", 2, 2, "收入", "本期", "本期", "美元", "百万元"),
    ("mixed", "410.53", 2, 3, "收入", "上期", "上期", "美元", "百万元"),
    ("mixed", "2.6百分点", 2, 5, "收入", "环比", None, None, "百分点"),
    ("mixed", "23.1", 3, 2, "毛利率（%）", "本期", "本期", None, "%"),
    ("mixed", "人民币 48万元", 4, 2, "成本", "本期", "本期", "人民币", "万元"),
    ("mixed", "115千元", 4, 3, "成本", "上期", "上期", "美元", "千元"),
    ("quarter", "280.00", 2, 2, "资本", "期初", "期初", "港币", "亿元"),
    ("quarter", "301.20", 2, 3, "资本", "期末", "期末", "港币", "亿元"),
    ("quarter", "7550", 2, 4, "资本", "本期（千元）", "本期", "港币", "千元"),
    ("half", "(12.030)", 2, 2, "投资活动", "现金净额", "2024年上半年", "人民币", "元"),
    ("scope", "31001", 2, 2, "库存", "2025", "2025", "人民币", "万元"),
    ("scope", "66001", 2, 2, "库存", "2025", "2025", "美元", "元"),
    ("caption", "001.20", 2, 2, "商品", "2025", "2025", "港币", "千元"),
    ("images", "872", 3, 3, "乙型", "金额", None, None, None),
    ("pipe_image", "899", 2, 3, "红色", "单价", None, None, None),
    ("long", "45123", 2, 3, "试验", "本期", "本期", None, None),
    ("groups", "88024", 51, 3, "流动资产/货币资金[1]", "合并/2025年", "2025年", None, None),
    ("cell_period", "2023年：4.20万元", 2, 2, "营业额", "2025", "2023年", None, "万元"),
    ("repeat", "32109", 2, 2, "应收款", "2025", "2025", "人民币", "万元"),
    ("numbered", "(54321)", 1, 2, "存货[7]", "2025", "2025", "人民币", "万元"),
    ("layout", "(54321)", 1, 2, "存货[7]", "2025", "2025", "人民币", "万元"),
    ("layout_repeat", "32109", 2, 2, "应收款", "2025", "2025", "人民币", "万元"),
    ("chain", "77101", 1, 2, "最后项目", "2025", "2025", "人民币", "万元"),
    ("same_unit", "(54321)", 1, 2, "存货[7]", "2025", "2025", "人民币", "万元"),
    ("source", "(54321)", 1, 2, "存货[7]", "2025", "2025", "人民币", "万元"),
]

LINKS = {"source": 1, "numbered": 1, "repeat": 1, "chain": 2, "same_unit": 1, "layout": 1, "layout_repeat": 1}
NEGATIVE = (
    "change",
    "wrong_period",
    "scope",
    "wrong_width",
    "wrong_id",
    "wrong_columns",
    "wrong_unit",
    "wrong_currency",
    "wrong_scope",
    "wrong_page",
    "changed_width",
    "unrelated",
    "gap",
    "insufficient",
)
