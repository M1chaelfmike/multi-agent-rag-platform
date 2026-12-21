"""Independent multimodal cases. Positions are measured on the unchanged Markdown prefix."""
from app.services.chunking.captions import enhance

A = "![](a.png)"
B = "![](b.png)"
C = "![](c.png)"
TABLE = "<table><tr><th>项目</th><th>金额</th></tr><tr><td>收入</td><td>42</td></tr></table>"
CHART = "<details><summary>chart</summary>Q3=931</details>"
CASES_D = {
    "inline": "如果![](image.png)则分红。",
    "attributes": '条件![开关](image.png "开关标志")满足。\n\n检查<img alt="电源" title="主板" src="image.png">状态。',
    "after": A + "\n\nFigure 1. Growth\n\nAs shown in Figure 1, costs rose.",
    "before": "见图 2。\n\n图 2 收入变化\n\n" + A,
    "figcaption": '<figure><img src="x.png" alt="曲线"><figcaption>FIGURE 2 Revenue</figcaption><p>Sales rose.</p><p>Costs fell.</p></figure>',
    "figure_group": '<figure><img src="a.png"><img src="b.png"><figcaption>Figure 5. Comparison</figcaption></figure>\n\nAs shown in Figure 5, A grew.',
    "shared": A + "\n\n" + B + "\n\n图表 4 两图共享图注\n\n如图表 4 所示，差异明显。",
    "panels": A
    + "\nFig. 3(a) North\n"
    + B
    + "\nFig. 3(b) South\n"
    + C
    + "\nFig. 3(c) West\n\nFigure 3. Markets\n\n根据图 3(a) 判断，见图3（b）。",
    "part_titles": A + "\n(a) 原料\n" + B + "\n(b) 产品\n\n图1 产线\n\n如图1所示。",
    "panel_alt": "![(a)](a.png)\n![(b)](b.png)\n\nFigure 6. Results\n\nWe compare Fig. 6(b).",
    "compound": A + "\n\nFigure 8. (a) Left (b) Right\n\nSee Figure 8.",
    "independent": A + "\n\nFigure 4a Product\n\n" + B + "\n\nFigure 5. Test\n\nSee Figure 4a.",
    "adjacent": A + "\n\n" + B,
    "weak_group": A + "\n\n" + B + "\n\nFigure 2. A plot",
    "conflicted": "![Figure 8](a.png)\n\nFigure 7. Another result",
    "repeat_asset": "# 甲\n\n" + A + "\n\n图1 风险\n\n见图1。\n\n# 乙\n\n" + A + "\n\n图1 趋势\n\n如图1所示。",
    "ambiguous": "# 研究\n\n" + A + "\n\n图1 结果甲\n\n正文。\n\n" + B + "\n\n图1 结果乙\n\n见图1。",
    "repeat_sub": "# East\n\n"
    + A
    + "\n\nFig. 3(a) East\n\nSee Fig. 3(a).\n\n# West\n\n"
    + B
    + "\n\n图3（a） 西\n\n根据图3（a）判断。",
    "range": "Figure 2–4\n\n"
    + A
    + "\n\nFigure 2. First\n\n正文。\n\n"
    + B
    + "\n\nFigure 3. Second\n\n正文。\n\n"
    + C
    + "\n\nFigure 4. Third\n\nFigures 3 and 4 show costs.",
    "appendix": "详见 Figure A.1。\n\n# Appendix A\n\n" + A + "\n\nFigure A.1 Detail",
    "far": "# 风险\n\n如图 1 所示，趋势向上。\n\n" + "完全独立的解释。" * 580 + "\n\n" + A + "\n\n图1 分布\n\n根据图1测算。\n\n见图 1。",
    "pages": "如图 1 所示，工艺连续。\n\n" + A + "\n\n图1 工艺图",
    "page_group": "![(a)](a.png)\n\n![(b)](b.png)\n\nFigure 2. Samples",
    "bad_pages": A + "\n\n图1 远页标题",
    "no_layout": A + "\n\n第3页\n\n图1 另一页",
    "plain": "这是普通正文。\n\n" + A + "\n\n可能相关的段落。\n\n也可能完全无关。",
    "quoted": A + "\n\n> **图片解读：** 成本为98万元\n\n图1 成本",
    "verified": A + "\n\n图1 投资额\n\n作者给出的原始金额为42元。",
    "authored": A + "\n\n" + CHART + "\n\n作者附录。",
    "chart": A + "\n\n" + CHART + "\n\n图7 业绩",
    "chain": "若收入\n\n" + A + "\n\n图1 增长\n\n" + TABLE + "\n\n注：万元\n\n则分红。",
    "table_ref": A
    + "\n\n图2 设置\n\n表1 产品价格\n\n人民币 单位：元\n\n|产品|型号|外观|价格|说明|\n|---|---|---|---|---|\n|甲型|X1|![](b.png) ![](c.png)|871|见图2|",
    "rowspan": '<table><tr><th>产品</th><th>外观</th><th>价格</th></tr><tr><td>甲</td><td rowspan="2"><img src="a.png"></td><td>871</td></tr><tr><td>乙</td><td>872</td></tr></table>',
    "toc_code": "# List of Figures\n\nFigure 1 Sales ... 2\nFigure 2 Cost ... 3\n\n# 说明\n\n~~~text\n见图1。\nFigure 3. Fake\n![](fake.png)\n~~~\n\nFigure skating is a sport.\n\n"
    + A
    + "\n\nFigure 1. Sales",
    "unresolved": "根据图 9(a) 判断。\n\nFigure 10–1000000",
    "bare": A + "\n\nFigure 1",
    "table_boundary": A + "\n\n" + TABLE + "\n\n图3 表后说明",
    "panels_only": A
    + "\n\nFigure 1(a) West\n\n"
    + B
    + "\n\nFigure 1(b) East\n\n"
    + C
    + "\n\nFigure 1(c) North",
    "reference_verb": A + "\n\n图1 显示了变化。\n\n独立说明。",
    "from_table": "|产品|图示|\n|---|---|\n|X|见图1|\n\n" + A + "\n\n图1 外观",
    "same_column": "# 附图\n\n" + A + "\n\n图 2 原料\n\n说明一。\n\n说明二。",
    "list_noise": "# 图目录\n\n图 4 销售 ... 5\n图 5 总结 ... 9\n\n# 结论\n\nIntroduction to Figure photography.\n\n$见图4$\n\n# References\n\n[1] See Figure 5.",
    "url": "如果![按钮](https://files.invalid/pic.png?sig=do-not-copy)则通过。",
    "duplicate_group": "![(a)](a.png)\n![(a)](b.png)\n\nFigure 1. Compare",
}
DESCRIPTIONS = {
    "verified": {"a.png": "可能有 9988 万元，见图 9。"},
    "chart": {"a.png": "估计为 8888 美元"},
    "chain": {"a.png": "趋势可能上升 55%"},
    "table_ref": {"b.png": "红色 901 元", "c.png": "红色 902 元"},
    "rowspan": {"a.png": "同款 9999 元"},
}
PAGES = {"pages": [1, 2, 2], "page_group": [1, 2, 2], "bad_pages": [1, 4]}


def inputs_for(name):
    doc = CASES_D[name]
    report = None
    if name in PAGES:
        blocks = []
        cursor = 0
        for i, (text, page) in enumerate(zip(doc.split("\n\n"), PAGES[name], strict=True)):
            blocks.append(
                dict(
                    id="block" + str(i),
                    type="image" if text.startswith("!") else "text",
                    page=page,
                    bbox=[100, 100, 800, 400],
                    start=cursor,
                    end=cursor + len(text),
                    raw_start=cursor,
                    raw_end=cursor + len(text),
                    before=i,
                )
            )
            cursor += len(text) + 2
        report = dict(source="content_list", version="test", blocks=blocks, warnings=[])
    if name == "chart":
        report = dict(
            source="content_list",
            version="test",
            warnings=[],
            blocks=[
                dict(
                    type="chart",
                    page=1,
                    bbox=[20, 30, 800, 500],
                    id="chart",
                    start=0,
                    end=len(doc),
                    raw_start=0,
                    raw_end=len(doc),
                    before=0,
                )
            ],
        )
    md, manifest = enhance(doc, DESCRIPTIONS[name]) if name in DESCRIPTIONS else (doc, None)
    return md, dict(manifest=manifest, mineru_layout=report)


# Caption text -> one-based occurrence indices. The order of raw URLs is not a business identity.
CAPTIONS = {
    "panels_only": {"Figure 1(a) West": [1], "Figure 1(b) East": [2], "Figure 1(c) North": [3]},
    "from_table": {"图1 外观": [1]},
    "same_column": {"图 2 原料": [1]},
    "after": {"Figure 1. Growth": [1]},
    "before": {"图 2 收入变化": [1]},
    "figcaption": {"FIGURE 2 Revenue": [1]},
    "figure_group": {"Figure 5. Comparison": [1, 2]},
    "shared": {"图表 4 两图共享图注": [1, 2]},
    "panels": {
        "Fig. 3(a) North": [1],
        "Fig. 3(b) South": [2],
        "Fig. 3(c) West": [3],
        "Figure 3. Markets": [1, 2, 3],
    },
    "part_titles": {"(a) 原料": [1], "(b) 产品": [2], "图1 产线": [1, 2]},
    "panel_alt": {"Figure 6. Results": [1, 2]},
    "compound": {"Figure 8. (a) Left (b) Right": [1]},
    "independent": {"Figure 4a Product": [1], "Figure 5. Test": [2]},
    "repeat_asset": {"图1 风险": [1], "图1 趋势": [2]},
    "ambiguous": {"图1 结果甲": [1], "图1 结果乙": [2]},
    "repeat_sub": {"Fig. 3(a) East": [1], "图3（a） 西": [2]},
    "range": {"Figure 2. First": [1], "Figure 3. Second": [2], "Figure 4. Third": [3]},
    "appendix": {"Figure A.1 Detail": [1]},
    "far": {"图1 分布": [1]},
    "pages": {"图1 工艺图": [1]},
    "page_group": {"Figure 2. Samples": [1, 2]},
    "quoted": {"图1 成本": [1]},
    "verified": {"图1 投资额": [1]},
    "chart": {"图7 业绩": [1]},
    "chain": {"图1 增长": [1]},
    "table_ref": {"图2 设置": [1]},
    "toc_code": {"Figure 1. Sales": [1]},
    "bare": {"Figure 1": [1]},
}
TARGETS = {
    "from_table": ["图1 外观"],
    "after": ["Figure 1. Growth"],
    "before": ["图 2 收入变化"],
    "figure_group": ["Figure 5. Comparison"],
    "shared": ["图表 4 两图共享图注"],
    "panels": ["Fig. 3(a) North", "Fig. 3(b) South"],
    "part_titles": ["图1 产线"],
    "panel_alt": ["Figure 6. Results"],
    "compound": ["Figure 8. (a) Left (b) Right"],
    "independent": ["Figure 4a Product"],
    "repeat_asset": ["图1 风险", "图1 趋势"],
    "repeat_sub": ["Fig. 3(a) East", "图3（a） 西"],
    "range": [
        "Figure 2. First",
        "Figure 3. Second",
        "Figure 4. Third",
        "Figure 3. Second",
        "Figure 4. Third",
    ],
    "appendix": ["Figure A.1 Detail"],
    "far": ["图1 分布"] * 3,
    "pages": ["图1 工艺图"],
    "table_ref": ["图2 设置"],
}

# Existing cases are labelled separately; legacy, unverified quotes stay in the source.
OLD_CAPTIONS = {
    "pre": {"图3 前置": [1]},
    "chain": {"图1 趋势": [1]},
    "multi": {"图4 共享图注": [1, 2]},
    "figure": {"图5 说明": [2]},
    "vlmlong": {"图7 业绩": [1]},
    "finance": {"图8 现金流": [1]},
    "media": {"图7 结果": [1]},
}
OLD_IMAGES = {
    "inimg": 2,
    "incap": 1,
    "mdcap": 1,
    "chain": 1,
    "derived": 1,
    "pre": 1,
    "multi": 2,
    "figure": 3,
    "inline": 1,
    "page": 1,
    "vlmlong": 1,
    "finance": 1,
    "media": 3,
    "images": 4,
    "pipe_image": 1,
}
IMAGE_COUNTS = {
    "attributes": 2,
    "figure_group": 2,
    "shared": 2,
    "panels": 3,
    "part_titles": 2,
    "panel_alt": 2,
    "independent": 2,
    "adjacent": 2,
    "weak_group": 2,
    "repeat_asset": 2,
    "ambiguous": 2,
    "repeat_sub": 2,
    "range": 3,
    "page_group": 2,
    "table_ref": 3,
    "unresolved": 0,
    "panels_only": 3,
    "list_noise": 0,
    "duplicate_group": 2,
}
LOGICAL = {
    "inimg": [(2, 1), (3, 1)],
    "incap": [(2, 2)],
    "images": [(2, 2), (4, 2), (4, 2), (5, 3)],
    "pipe_image": [(2, 2)],
    "table_ref": [(2, 3), (2, 3)],
    "rowspan": [(2, 2)],
}
