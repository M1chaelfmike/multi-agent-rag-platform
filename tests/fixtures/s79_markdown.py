"""Original 30 synthetic S7.9 review inputs, including malformed pre-enhanced examples."""
I = "![](a.png)"
J = "![趋势](b.png)"
U = "![](/api/v1/assets/documents/" + "a" * 32 + "/" + "b" * 32 + "/images/" + "c" * 64 + ".png)"
V = "> **图片解读：** 曲线下降"
L = "> **Image description:** New peak."
D = "<details><summary>bar</summary>Q3=931</details>"
H = "<table><tr><td>收入</td><td>42</td></tr></table>"
M = "|指标|2025|\n|---|---|\n|净利|28|"


def join(*args):
    return "\n\n".join(args)


def tb(rows):
    return "<table>" + "".join("<tr>" + row + "</tr>" for row in rows) + "</table>"


def cells(*xs):
    return "".join("<td>" + str(x) + "</td>" for x in xs)


def nested(n):
    return tb(
        ['<th rowspan="2">项目</th><th colspan="2">合并</th>', "<th>2025</th><th>2024</th>"]
        + [cells(f"科目{i}", 10000 + i, 8000 + i) for i in range(n)]
    )


F = {}
F["toc"] = join(
    "# 目录",
    "第一章 简介 ...... 1\n  1.1 目的 ... 2\n[第二章 风险](#risk) ... 3",
    "# 第一章 简介",
    "## 1.1 目的",
    "介绍。",
    "# 第二章 风险",
    "限额。",
)
F["tocH"] = join(
    "# 目录",
    "## 1 概览",
    "### 1.1 概况",
    "## 2 风险",
    "页眉 XYZ 第1页",
    "# 1 概览",
    "# 1.1 概况",
    "业务。",
    "页脚 XYZ",
    "页眉 XYZ 第2页",
    "# 1.1 概况",
    "续文。",
)
F["path"] = join("# 甲公司", "### 合并报表", "表内数据。", "## 附注", "见下。", "## 空节")
F["numbers"] = join("# 1 概述", "文。", "# 1.1 指标", "数。", "# 1.1.1 来源", "解释。", "第一章 无井号\n二、说明\n内容。")
F["long"] = join("# 产品规范", "正文。", "## 硬度", "硬度试验应符合标准。" * 540)
F["longtitle"] = join("# " + "长标题" * 36, "参数。" * 680)
F["md"] = join("表1 营收（万元）", M + "\n" + "\n".join(f"|业务{i}|{7000+i}|" for i in range(260)), "注：含税。来源：年报")
F["html"] = join("表2 单位：百万元", nested(95), "表2 收支统计", "注：审计。", "来源：乙公司")
F["nohead"] = tb([cells("甲地", "东区"), cells("乙地", "西区")] + [cells("地区" + str(i), "北区") for i in range(68)])
F["cell"] = tb([cells("项目", "注释"), cells("A", "长单元格" * 900), cells("B", "结束")])
F["inimg"] = tb(
    [
        cells("图", "金额"),
        cells('<img alt="单位" src="a.png">文字<br>\n<small>美元</small>', 23),
        cells("前" + J + "后", 37),
    ]
)
F["incap"] = tb([cells("项目", "说明"), cells("利润", U + "\n\n" + V + "余文")])
F["mdcap"] = "|图|值|\n|---|---|\n|" + U + "\n\n" + L + "|871|"
F["chain"] = join("若收入", I, V, "图1 趋势", H, "注：万元", "则分红。")
F["derived"] = join(U, L, D, "Figure 2. Profit", "解释一。", "解释二。")
F["pre"] = join("图3 前置", I, "说明一。", "说明二。")
F["multi"] = join(I, J, "图4 共享图注", "后文。")
F["figure"] = join(
    "开头" + I + "句末。",
    '<figure><img src="z.png" alt="横轴"><figcaption>图5 说明</figcaption></figure>',
    '<img src="b.png">',
)
F["inline"] = join("如果" + U + "\n\n" + V + "则停止。", "如果" + H + "则继续。")
F["page"] = join("左栏开头，", "右栏误入。", J, "---", "第12页", "图6 跨页图注", "左栏续句。")
F["vlmlong"] = join(I, V + "趋势持续下降。" * 380, "图7 业绩")
F["finance"] = join(
    "# 星河公司2025年度报告",
    "经审计。",
    "## 合并资产负债表",
    "人民币 单位：万元",
    nested(52),
    "续表（第2页）",
    tb([cells("存货[7]", "(54321)", "42")]),
    "注[7]：包含备件。来源：审计报告。",
    "## 母公司利润表",
    "美元 单位：百万元",
    "|指标|2025|2024|同比|环比|\n|---|---|---|---|---|\n|净利润[8]|(6881)|320|-4%|+1%|",
    "注[8]：重述。",
    "## 合并现金流量表",
    "人民币 元",
    tb([cells("年度", "经营现金流"), cells(2025, 990012)]),
    "期末余额为2亿元。",
    J,
    V,
    "图8 现金流",
    "投资增加。",
)
F["paper"] = join(
    "# Study",
    "## Method",
    "We use $x$ and " + r"\(y\) in 第3步。",
    "$$E=mc^2$$",
    "## References",
    "\n".join(f"[{i}] A. Smith. Algorithms. 2025." for i in range(65)),
)
F["manual"] = join(
    "安装手册\n====",
    "1. 插入USB\n   - A\n     - B\n2. 重启系统。",
    "\n".join(f"{i}. 操作 Step {i} 按下按钮后等待。" for i in range(128)),
)
F["law"] = join(
    "# 管理条例", "\n".join("第%d条 应当履行相应义务。" % i for i in range(180)), "## 合同", "甲方依照第八条承担责任。\n8.1 违约金5%。"
)
F["code"] = join(
    "~~~python\n" + "".join(f"print({i}) # test\n" for i in range(145)) + "~~~", "$$" + "x_{i}+y" * 480 + "$$"
)
F["ocr"] = "错別宇 lO0.OO 混合? #章 节\n" * 123
F["plain"] = "汉字流无标点" * 860
F["short"] = "好"
F["noise"] = "🧩" * 900
