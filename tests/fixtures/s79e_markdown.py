"""Adversarial source windows for Native E. No external assets are dereferenced."""
from app.services.chunking.captions import enhance

ASSET = "https://example.invalid/" + "A1b2" * 1900 + ".png"
IMAGE = "![](" + ASSET + ")"
CELL = "风险说明。(X) 继续核查，金额保持原样。" * 200
CHART = "![](chart.png)\n\n<details><summary>chart</summary>" + ("Q3=3189;" * 1600) + "</details>\n\n图7 业绩"
CASES_E = {
    "exact": "中" * 1024,
    "one_over": "中" * 1025,
    "ocr": "数据O0l1扫描" * 1300,
    "digits": "1234567890" * 580,
    "term": "polyoxymethylene" * 1250,
    "special": "※§#@™Ⅵ￥～®©" * 420,
    "unicode": "👩🏽‍⚕️e\u0301🚀中文" * 530,
    "english": "A chemical measurement followed the protocol. " * 580,
    "phrase": "基金利率，复核 US GAAP；支付金额，核对记录；" * 440,
    "url": "下载 " + ASSET + " 后继续。",
    "link": "请[阅读原文](" + ASSET + ")再核实。",
    "image": "如果" + IMAGE + "则分红。",
    "html_image": '<img src="' + ASSET + '" alt="流量" title="设备">',
    "attributes": "![" + "外观" * 1450 + '](a.png "' + "标题" * 1200 + '")\n\n图2 商品',
    "graphic": "![](a.png)\n\n![](b.png)\n\n图1 两图共享图注 " + "进一步解释。" * 700 + "\n\n见图1。" * 45,
    "vlm": "![](a.png)\n\n图1 报价\n\n原始金额为871元。",
    "chart": CHART,
    "table_vlm": "|产品|图片|价格|\n|---|---|---|\n|X|![](a.png)|871|",
    "image_cell": "|产品|配图|价格|\n|---|---|---|\n|X|" + IMAGE + "|871|",
    "cell": "表1 合并利润表\n\n币种：人民币 单位：万元\n\n|项目|说明|2025年|\n|---|---|---|\n|成本|" + CELL + "|3281.29|\n\n来源：审计报告",
    "headers": "|项目|" + "超长核心列名" * 1000 + "|\n|---|---|\n|成本|882|",
    "row_groups": "<table><tr><th>项目</th><th>明细</th><th>2025年</th></tr>"
    + "".join(
        f'<tr><td rowspan="2">类别{i}</td><td>成本</td><td>{18000+i}</td></tr>'
        f"<tr><td>收入</td><td>{19000+i}</td></tr>"
        for i in range(90)
    )
    + "</table>",
    "title": "# " + "测量值" * 950 + "\n\n" + "内容" * 780,
    "fence": "~~~python\n" + "print('复核')\n" * 620 + "~~~",
    "code_line": "~~~text\nlong_var='" + "AbC012" * 1300 + "'\n~~~",
    "formula": "$$\n" + "\\sum_{i=0}^n x_i + y_i \\\\\n" * 330 + "$$",
    "math": "$$" + "a_{i}+b_{j}+" * 800 + "z$$",
    "items": "# 清单\n\n" + "".join(f"{i}. 按步骤检查位置和灯光\n" for i in range(400)),
    "references": "# References\n\n" + "".join(f"[{i}] Zhang et al. Methods. 2025.\n" for i in range(350)),
    "law": "第一条 " + "甲方义务" * 750 + "\n\n第二条 " + "乙方义务" * 750,
    "chapters": "# 第一章\n\n" + "甲" * 1800 + "\n\n# 第二章\n\n" + "乙" * 1800,
    "recheck": "# " + "甲" * 76 + "\n\n" + "中" * 1000,
    "invalid": "Author\x00body",
}


def inputs_e(key):
    md = CASES_E[key]
    if key in ("vlm", "table_vlm"):
        value = "观察 9201 万元，需核验。\n" * 700
        md, manifest = enhance(md, {"a.png": value})
        return md, dict(manifest=manifest)
    if key == "chart":
        return md, dict(
            mineru_layout=dict(
                source="content_list",
                version="test",
                warnings=[],
                blocks=[
                    dict(
                        id="chart",
                        type="chart",
                        page=1,
                        start=0,
                        end=len(md),
                        raw_start=0,
                        raw_end=len(md),
                        before=0,
                        bbox=[0, 0, 900, 800],
                    )
                ],
            )
        )
    return md, {}
