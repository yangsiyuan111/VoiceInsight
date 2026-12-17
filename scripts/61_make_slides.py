"""Build the 14-slide final presentation (16:9) with python-pptx."""
from __future__ import annotations

import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "docs" / "figures"
OUT = ROOT / "docs" / "slides.pptx"

NAVY = RGBColor(0x1F, 0x3A, 0x5F)
BLUE = RGBColor(0x25, 0x7D, 0xE0)
GRAY = RGBColor(0x66, 0x66, 0x66)
LIGHT = RGBColor(0xF2, 0xF5, 0xF9)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
INK = RGBColor(0x19, 0x19, 0x19)
ORANGE = RGBColor(0xF4, 0x72, 0x30)

W, H = 13.333, 7.5
FONT = "Microsoft YaHei"


def new_deck() -> Presentation:
    prs = Presentation()
    prs.slide_width = Inches(W)
    prs.slide_height = Inches(H)
    return prs


def blank(prs: Presentation):
    return prs.slides.add_slide(prs.slide_layouts[6])


def box(slide, left, top, width, height, fill=LIGHT, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
    shp = slide.shapes.add_shape(shape, Inches(left), Inches(top), Inches(width), Inches(height))
    shp.fill.solid(); shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line; shp.line.width = Pt(1)
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        try:
            shp.adjustments[0] = 0.08
        except Exception:
            pass
    return shp


def text(slide, value, left, top, width, height, size=20, color=INK, bold=False,
         align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, italic=False, spacing=1.0):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.clear(); tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.04)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = spacing
    r = p.add_run(); r.text = value
    r.font.size = Pt(size); r.font.bold = bold; r.font.italic = italic
    r.font.color.rgb = color; r.font.name = FONT
    return tb


def bullets(slide, items, left, top, width, height, size=20, color=INK, gap=8):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame; tf.clear(); tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)
        p.line_spacing = 1.15
        r = p.add_run(); r.text = "•  " + item
        r.font.size = Pt(size); r.font.color.rgb = color; r.font.name = FONT
    return tb


def title(slide, value, sub=None, kicker=None):
    box(slide, 0, 0, W, 0.12, fill=NAVY, shape=MSO_SHAPE.RECTANGLE)
    if kicker:
        text(slide, kicker, 0.7, 0.35, 12, 0.35, size=13, color=BLUE, bold=True)
    text(slide, value, 0.7, 0.65 if kicker else 0.5, 12, 0.8, size=30, color=NAVY, bold=True)
    if sub:
        text(slide, sub, 0.7, 1.42, 12, 0.55, size=17, color=GRAY)
    return slide


def footer(slide, n):
    text(slide, "VoiceInsight · 自然语言处理课程期末项目", 0.7, 7.05, 8, 0.3, size=9, color=GRAY)
    text(slide, str(n), 12.4, 7.05, 0.5, 0.3, size=9, color=GRAY, align=PP_ALIGN.RIGHT)


def notes(slide, value):
    slide.notes_slide.notes_text_frame.text = value


def image_fit(slide, name, left, top, max_w, max_h):
    path = FIG / name
    if not path.exists():
        return None
    from PIL import Image
    iw, ih = Image.open(path).size
    scale = min(max_w / iw, max_h / ih)
    w, h = iw * scale, ih * scale
    return slide.shapes.add_picture(str(path), Inches(left + (max_w - w) / 2),
                                    Inches(top + (max_h - h) / 2), Inches(w), Inches(h))


def add_table(slide, data, left, top, width, height, col_widths, font_size=12,
              header_fill=NAVY, first_col_bold=False):
    rows, cols = len(data), len(data[0])
    shape = slide.shapes.add_table(rows, cols, Inches(left), Inches(top), Inches(width), Inches(height))
    table = shape.table
    for j, cw in enumerate(col_widths):
        table.columns[j].width = Inches(cw)
    for i, row in enumerate(data):
        for j, val in enumerate(row):
            cell = table.cell(i, j)
            cell.text = str(val)
            cell.margin_left = cell.margin_right = Inches(0.04)
            cell.margin_top = cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if j else PP_ALIGN.LEFT
            for r in p.runs:
                r.font.size = Pt(font_size); r.font.name = FONT
                r.font.color.rgb = WHITE if i == 0 else INK
                r.font.bold = (i == 0) or (first_col_bold and j == 0)
            cell.fill.solid()
            cell.fill.fore_color.rgb = header_fill if i == 0 else (LIGHT if i % 2 == 0 else WHITE)
    return table


def main() -> None:
    prs = new_deck()

    # 1 — title
    s = blank(prs)
    box(s, 0, 0, W, H, fill=NAVY, shape=MSO_SHAPE.RECTANGLE)
    text(s, "VoiceInsight", 0.9, 1.35, 11.5, 1.0, size=46, color=WHITE, bold=True)
    text(s, "基于多智能体验证与证据归因的\n可信客户之声分析", 0.9, 2.45, 11.5, 1.5, size=28, color=WHITE)
    box(s, 0.9, 4.25, 1.6, 0.06, fill=BLUE, shape=MSO_SHAPE.RECTANGLE)
    text(s, "《自然语言处理》课程期末项目", 0.9, 4.5, 8, 0.4, size=17, color=RGBColor(0xD9, 0xE2, 0xF0))
    text(s, "团队：David Zhu、[组员 A]、[组员 B]     主讲：[主讲人]", 0.9, 5.05, 11.5, 0.4,
         size=15, color=RGBColor(0xD9, 0xE2, 0xF0))
    text(s, "2026 年 12 月 24 日", 0.9, 5.5, 6, 0.35, size=13, color=RGBColor(0xB8, 0xC7, 0xDA))
    notes(s, "（约 20 秒）各位老师、同学好，我们组的项目是 VoiceInsight，"
             "主题是可信的客户之声分析。我们不是再做一个情感分类器，"
             "而是让评论分析得出的结论可以被原文和引用支撑。")

    # 2 — hook
    s = blank(prs)
    title(s, "一个让人不安的数字", kicker="开场")
    text(s, "25–30%", 0.8, 2.1, 5.5, 1.4, size=88, color=BLUE, bold=True)
    text(s, "的引用不能直接支撑结论", 0.8, 3.45, 11, 0.8, size=30, color=NAVY, bold=True)
    text(s, "即使我们强制每条结论都引用 review_id，仍有约四分之一的引用“引了，但没支持”。",
         0.8, 4.4, 11.8, 0.6, size=19, color=GRAY)
    box(s, 0.8, 5.35, 11.7, 1.1, fill=LIGHT)
    text(s, "LLM 生成的报告看起来很专业，但不一定可信。", 1.1, 5.6, 11.1, 0.6,
         size=22, color=NAVY, bold=True)
    footer(s, 2)
    notes(s, "（约 45 秒）先看一个数字：我们让模型生成带引用的洞察报告，"
             "再逐条检查引用是否真的支持结论——即使强制引用，仍有 25%–30% 的引用不支持。"
             "所以问题不是“能不能生成”，而是“生成的东西能不能信”。")

    # 3 — three risks
    s = blank(prs)
    title(s, "三类风险：从“生成”到“可信”", kicker="问题定义")
    cards = [
        ("01", "方面幻觉", "抽取的方面或观点\n原文里并不存在"),
        ("02", "证据不支撑", "证据确实来自原文\n但不足以支撑极性"),
        ("03", "归因失败", "结论没有引用\n或引用不支持结论"),
    ]
    for i, (num, head, body) in enumerate(cards):
        x = 0.8 + i * 4.15
        box(s, x, 2.1, 3.85, 3.2, fill=LIGHT)
        text(s, num, x + 0.25, 2.3, 1.2, 0.6, size=26, color=BLUE, bold=True)
        text(s, head, x + 0.25, 2.95, 3.3, 0.5, size=24, color=NAVY, bold=True)
        text(s, body, x + 0.25, 3.65, 3.3, 1.2, size=17, color=GRAY, spacing=1.2)
    text(s, "我们的研究问题：能否让方面级抽取和聚合洞察变得可核验、可追溯？",
         0.8, 5.75, 11.8, 0.6, size=19, color=NAVY, bold=True)
    footer(s, 3)
    notes(s, "（约 55 秒）我们把风险拆成三类：方面幻觉、证据不支撑、归因失败。"
             "前两类是抽取层，第三类是报告层。我们的目标就是让每一跳都有检查，"
             "让结论能追溯到原文。")

    # 4 — task & data
    s = blank(prs)
    title(s, "任务与数据：两个基准 + 一个系统样本", kicker="NLP 任务")
    bullets(s, [
        "方面级情感分析（ACSA / ABSA）：方面 + 极性 + 证据",
        "文档级情感：评论整体正/负",
        "报告级归因：每条 claim 是否被引用评论支持",
    ], 0.8, 2.0, 6.4, 3.2, size=19)
    stats = [
        ("4,940", "ASAP 人工标注测试集\n18 个方面类别"),
        ("62,774", "电商评论\n9 个品类"),
        ("882", "报告样本评论\n36 份报告"),
        ("317", "claims\n其中 169 条有引用"),
    ]
    for i, (num, lab) in enumerate(stats):
        x = 7.2 + (i % 2) * 2.75
        y = 1.95 + (i // 2) * 2.15
        box(s, x, y, 2.55, 1.9, fill=LIGHT)
        text(s, num, x + 0.15, y + 0.18, 2.25, 0.55, size=27, color=BLUE, bold=True)
        text(s, lab, x + 0.15, y + 0.8, 2.25, 1.0, size=13, color=GRAY, spacing=1.15)
    footer(s, 4)
    notes(s, "（约 55 秒）任务有三层：方面级、文档级、报告级。"
             "数据上，ASAP 是公开人工标注的 4,940 条中文餐厅评论，18 个方面；"
             "电商评论 62,774 条用于系统演示；报告样本 882 条，生成 317 条 claim，"
             "其中 169 条带引用，是我们报告层实验的核心。")

    # 5 — pipeline
    s = blank(prs)
    title(s, "方法：抽取 → 验证 → 修复 → 报告 → 核验", kicker="模型设计")
    steps = [
        ("抽取", "方面 / 极性 / 证据\n必须是原文子串"),
        ("验证", "程序查子串\nLLM 查语义支持"),
        ("修复", "按反馈重抽\n最多两轮"),
        ("聚合报告", "方面统计 + 证据包\n生成带引用 claim"),
        ("claim 核验", "groundedness\n+ attribution"),
    ]
    for i, (head, body) in enumerate(steps):
        x = 0.55 + i * 2.55
        box(s, x, 2.25, 2.15, 1.85, fill=NAVY if i in (0, 4) else LIGHT)
        text(s, head, x + 0.12, 2.42, 1.9, 0.45, size=19,
             color=WHITE if i in (0, 4) else NAVY, bold=True, align=PP_ALIGN.CENTER)
        text(s, body, x + 0.12, 2.95, 1.9, 0.95, size=11.5,
             color=RGBColor(0xD9, 0xE2, 0xF0) if i in (0, 4) else GRAY,
             align=PP_ALIGN.CENTER, spacing=1.1)
        if i < 4:
            arr = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + 2.2), Inches(3.0),
                                     Inches(0.3), Inches(0.3))
            arr.fill.solid(); arr.fill.fore_color.rgb = BLUE; arr.line.fill.background()
    box(s, 0.8, 4.55, 11.7, 1.35, fill=LIGHT)
    text(s, "两条硬约束", 1.1, 4.7, 3, 0.4, size=16, color=BLUE, bold=True)
    text(s, "① 证据必须是评论原文的连续子串。   ② 每条 claim 必须引用 1–3 个 review_id。",
         1.1, 5.15, 11.2, 0.5, size=18, color=NAVY)
    footer(s, 5)
    notes(s, "（约 60 秒）方法是一条五段流水线：抽取、验证、修复、聚合报告、claim 核验。"
             "下面两条硬约束是整个项目的灵魂：证据必须是原文子串，结论必须带 review_id。"
             "没有这两条，后面的归因就无从谈起。")

    # 6 — 2x2
    s = blank(prs)
    title(s, "报告层实验：2×2 设计", kicker="实验设计")
    data = [
        ["", "无引用", "有引用"],
        ["未验证抽取", "78 claims\n79.5% grounded", "84 claims\n归因 70.2%"],
        ["验证抽取", "70 claims\n77.1% grounded", "85 claims\n归因 75.3%"],
    ]
    add_table(s, data, 0.9, 2.0, 7.7, 3.1, [2.3, 2.7, 2.7], font_size=13, first_col_bold=True)
    bullets(s, [
        "9 品类、882 条评论、36 份报告",
        "两个维度：抽取是否验证 × 报告是否强制引用",
        "169 条有引用 claim，配对 McNemar",
        "问题：修复到底修了什么？",
    ], 8.9, 2.0, 4.0, 3.4, size=14)
    text(s, "结论：强制引用 ≠ 引用正确；修复后归因提升，但需要审计来源。",
         0.9, 5.55, 11.8, 0.6, size=18, color=NAVY, bold=True)
    footer(s, 6)
    notes(s, "（约 55 秒）报告层我们做了 2×2：抽取验证/不验证，乘上报告强制引用/不引用。"
             "有引用的两臂共 169 条 claim。强制引用后，归因支持率仍然只有 70% 左右，"
             "说明“有引用”不等于“引用正确”。")

    # 7 — doc sentiment
    s = blank(prs)
    title(s, "结果 1：文档级情感", kicker="实验结果")
    image_fit(s, "fig1_doc_sentiment.png", 0.7, 1.85, 7.4, 4.7)
    text(s, "0.9408", 8.6, 2.0, 4.0, 0.8, size=44, color=BLUE, bold=True)
    text(s, "BERT-base 微调 · 2k 子集\nMacro-F1（全测试集 0.9420）", 8.6, 2.85, 4.2, 0.9,
         size=15, color=GRAY, spacing=1.2)
    bullets(s, [
        "TF-IDF + LR：0.9323（2k）",
        "Qwen3-8B zero-shot：0.8847",
        "few-shot 无增益：0.8827",
        "结构化任务上，领域微调小模型仍强",
    ], 8.6, 4.0, 4.2, 2.2, size=14)
    footer(s, 7)
    notes(s, "（约 50 秒）文档级情感是一个 sanity check：BERT 微调 0.9420，"
             "TF-IDF 0.9336，Qwen 零样本 0.8847。这和 NAACL 2024 的 Reality Check 一致："
             "结构化情感任务上，领域微调的小模型仍然很强。")

    # 8 — ASAP + verifier
    s = blank(prs)
    title(s, "结果 2：方面级抽取与验证器操作点", kicker="实验结果")
    image_fit(s, "fig5_operating_points.png", 0.5, 1.75, 7.6, 4.9)
    text(s, "0.6627", 8.4, 1.95, 4.2, 0.7, size=38, color=BLUE, bold=True)
    text(s, "完整流水线方面 F1（ASAP 4,940）", 8.4, 2.65, 4.3, 0.4, size=14, color=GRAY)
    text(s, "24.1%", 8.4, 3.25, 4.2, 0.7, size=38, color=ORANGE, bold=True)
    text(s, "严格验证器的错误召回\n（拒绝 15.3%，精确率 83.2%）", 8.4, 3.95, 4.3, 0.8,
         size=14, color=GRAY, spacing=1.15)
    text(s, "默认验证器只召回 5–7% 的错误：验证买到的是精确率和可审计性，不是 F1。",
         8.4, 5.0, 4.3, 1.1, size=14, color=NAVY, bold=True, spacing=1.2)
    footer(s, 8)
    notes(s, "（约 60 秒）方面级：完整流水线 F1 0.6627。验证器有一个反直觉的结论："
             "默认验证器只抓住 5%–7% 的错误；严格提示词能把错误召回提到 24.1%，"
             "但代价是拒绝 15% 的三元组。验证买到的是精确率和可审计性，不是 F1。")

    # 9 — report attribution
    s = blank(prs)
    title(s, "结果 3：报告级归因", kicker="实验结果")
    image_fit(s, "fig3_report_attribution.png", 0.5, 1.8, 6.6, 4.7)
    data = [
        ["条件", "修复前", "修复后"],
        ["未验证 + 引用", "70.2%", "78.6%"],
        ["验证 + 引用", "75.3%", "78.8%"],
        ["合并 169 条", "—", "11 修复 / 1 退化"],
    ]
    add_table(s, data, 7.3, 2.05, 5.3, 2.2, [2.1, 1.4, 1.8], font_size=12, first_col_bold=True)
    text(s, "p = 0.0063", 7.3, 4.55, 3.0, 0.6, size=28, color=BLUE, bold=True)
    text(s, "McNemar 配对检验", 7.3, 5.1, 5.0, 0.4, size=14, color=GRAY)
    text(s, "但——这个 +7–8pp 真的来自“换引用”吗？", 7.3, 5.7, 5.4, 0.8,
         size=17, color=ORANGE, bold=True)
    footer(s, 9)
    notes(s, "（约 55 秒）报告级修复看起来很好：未验证 70.2 到 78.6，验证 75.3 到 78.8，"
             "合并 169 条 11 修复 1 退化，p=0.0063。但这里有一个陷阱："
             "修复 prompt 同时允许改 claim 和换引用——涨分到底来自哪一个？")

    # 10 — twist
    s = blank(prs)
    title(s, "转折：请第二个、第三个判官", kicker="审计")
    image_fit(s, "fig7_faithful_repair.png", 0.4, 1.8, 8.0, 4.9)
    text(s, "κ = 0.10", 8.6, 2.0, 4.0, 0.8, size=42, color=ORANGE, bold=True)
    text(s, "LLM judge 与原子 judge 的一致性\n几乎等于随机", 8.6, 2.9, 4.2, 0.9,
         size=15, color=GRAY, spacing=1.2)
    bullets(s, [
        "GPU 训练 BERT + RoBERTa 两个判官",
        "18,446 条合成 (claim, review) 对",
        "同一干预，两个 judge 结论相反",
        "归因是 judge-dependent 的",
    ], 8.6, 4.1, 4.2, 2.2, size=13.5)
    footer(s, 10)
    notes(s, "（约 65 秒）为了回答“涨分从哪来”，我们用 GPU 训练了两个独立判官："
             "BERT 和 RoBERTa。它们和原来的 Qwen judge 一致性只有 κ=0.10，几乎等于随机。"
             "更戏剧性的是：同一个“只换引用”的干预，Qwen judge 说从 72.8 掉到 43.8，"
             "BERT judge 说从 78.7 升到 91.7。也就是说，结论取决于你用哪个判官。")

    # 11 — finding
    s = blank(prs)
    title(s, "发现：涨分主要来自“改写 claim”", kicker="核心发现")
    data = [
        ["干预", "LLM judge", "BERT judge"],
        ["只换引用", "10 修复 / 10 破坏", "1 修复 / 11 破坏"],
        ["只改写", "9 / 7", "17 / 12"],
        ["引用增补", "72.8% → 74.6%", "78.7% → 91.7%"],
    ]
    add_table(s, data, 0.8, 1.95, 7.2, 2.1, [1.9, 2.7, 2.6], font_size=12, first_col_bold=True)
    text(s, "8 / 46", 8.5, 2.0, 4.0, 0.7, size=38, color=ORANGE, bold=True)
    text(s, "原始不支持的 claim 中，\n反馈改写修好 8 条（17.4%）", 8.5, 2.7, 4.2, 0.8,
         size=14, color=GRAY, spacing=1.15)
    text(s, "p = 0.0078", 8.5, 3.55, 3.0, 0.5, size=20, color=BLUE, bold=True)
    box(s, 0.8, 4.55, 11.8, 1.55, fill=LIGHT)
    text(s, "结论：原 +7–8pp 主要是“带反馈的改写”，其中包含 claim weakening；"
            "纯引用修复在原 judge 下不提升。",
         1.1, 4.72, 11.2, 0.6, size=17, color=NAVY, bold=True)
    text(s, "可操作建议：增补而非替换；双 judge 报告；监控 claim drift。",
         1.1, 5.45, 11.2, 0.45, size=16, color=BLUE, bold=True)
    footer(s, 11)
    notes(s, "（约 65 秒）拆开看：只换引用，10 修复 10 破坏，净收益为 0；只改写，也不显著；"
             "真正有效的是“带反馈的改写”——46 条原始不支持的 claim 里修好 8 条，17.4%，p=0.0078。"
             "但改写里出现了“满意度较高”变成“存在分歧”这种 weakening。"
             "所以我们说：原涨分主要来自改写 claim，而不是换引用；推荐“增补而非替换”。")

    # 12 — demo
    s = blank(prs)
    title(s, "演示：从一条评论到一条带引用的结论", kicker="Demo")
    if (FIG / "demo_report.png").exists() and (FIG / "demo_faithful.png").exists():
        s.shapes.add_picture(str(FIG / "demo_report.png"), Inches(0.45), Inches(1.55),
                             width=Inches(5.40))
        s.shapes.add_picture(str(FIG / "demo_faithful.png"), Inches(6.85), Inches(1.55),
                             width=Inches(5.40))
        text(s, "① 带引用的洞察报告", 0.45, 5.80, 5.4, 0.3, size=11, color=GRAY)
        text(s, "② Faithful Repair 三臂对照", 6.85, 5.80, 5.4, 0.3, size=11, color=GRAY)
        text(s, "现场 60–90 秒：选一条评论 → 看证据 → 看验证日志 → 看报告 claim → faithful repair 对照",
             0.45, 6.25, 12.4, 0.4, size=13.0, color=NAVY, bold=True)
        text(s, "如现场网络不稳，切换到备份录屏。", 0.45, 6.70, 8, 0.3, size=10.0, color=GRAY)
    else:
        panels = [
            ("① 方面抽取", "原文证据高亮\n方面 / 极性 / 证据"),
            ("② 验证日志", "哪些三元组被拒\n为什么被拒"),
            ("③ 报告与归因", "带 review_id 的 claim\ngroundedness + attribution"),
        ]
        for i, (head, body) in enumerate(panels):
            x = 0.8 + i * 4.15
            box(s, x, 1.95, 3.85, 3.0, fill=LIGHT)
            text(s, head, x + 0.25, 2.15, 3.3, 0.5, size=21, color=NAVY, bold=True)
            text(s, body, x + 0.25, 2.85, 3.3, 1.2, size=16, color=GRAY, spacing=1.25)
        text(s, "现场 60–90 秒：选一条评论 → 看证据 → 看验证日志 → 看报告 claim → faithful repair 对照",
             0.8, 5.35, 11.8, 0.6, size=17, color=NAVY)
    footer(s, 12)
    notes(s, "（约 45 秒）这是我们的 Streamlit 演示：左边是带引用的洞察报告，"
             "右边是 faithful repair 的三臂对照——原始、只换引用、只改写。"
             "可以清楚看到：同一句 claim，两个 judge 的结论可能相反。"
             "现场大约 60 秒；如果网络不稳，我们切换到备份录屏。")

    # 13 — conclusion
    s = blank(prs)
    title(s, "结论：不是又一个情感分类器", kicker="总结")
    items = [
        ("可信框架", "抽取 → 验证 → 修复 → 报告 → claim 归因，每一跳可追溯"),
        ("诚实审计", "用 GPU 训练跨模型判官，发现涨分主要来自改写，而非换引用"),
        ("可操作建议", "增补而非替换；双 judge 报告；监控 claim drift"),
    ]
    for i, (head, body) in enumerate(items):
        y = 1.95 + i * 1.55
        box(s, 0.8, y, 0.12, 1.2, fill=BLUE, shape=MSO_SHAPE.RECTANGLE)
        text(s, head, 1.15, y + 0.02, 3.2, 0.45, size=20, color=NAVY, bold=True)
        text(s, body, 1.15, y + 0.45, 10.8, 0.7, size=16, color=GRAY)
    box(s, 0.8, 6.35, 11.8, 0.55, fill=NAVY)
    text(s, "我们关心的不是“分类准不准”，而是“结论能不能被原文和引用支撑”。",
         1.0, 6.45, 11.4, 0.4, size=15, color=WHITE, bold=True)
    footer(s, 13)
    notes(s, "（约 50 秒）总结三句话：第一，我们搭了一个可信分析框架，每一跳都能追溯；"
             "第二，我们做了一次诚实审计，发现修复涨分主要来自改写 claim；"
             "第三，我们给出可操作建议：增补而非替换、双 judge、监控 drift。"
             "我们关心的不是分类准不准，而是结论能不能被原文和引用支撑。")

    # 14 — division + QA
    s = blank(prs)
    title(s, "小组分工 & Q&A", kicker="谢谢")
    roles = [
        ("组员 A", "选题提出\n产品概念 / NoCode 原型\n数据集与标注规范初稿"),
        ("组员 B", "需求评审\n文献与展示材料\n答辩材料协助"),
        ("David Zhu", "数据管线 / 方法实现\n全部实验 / 系统开发\n报告撰写"),
    ]
    for i, (name, body) in enumerate(roles):
        x = 0.8 + i * 4.15
        box(s, x, 1.95, 3.85, 2.6, fill=LIGHT)
        text(s, name, x + 0.25, 2.12, 3.3, 0.5, size=21, color=NAVY, bold=True)
        text(s, body, x + 0.25, 2.75, 3.3, 1.4, size=14, color=GRAY, spacing=1.3)
    text(s, "主讲：[主讲人]", 0.8, 5.0, 5, 0.5, size=18, color=BLUE, bold=True)
    text(s, "Q & A", 0.8, 5.7, 11.8, 0.8, size=40, color=NAVY, bold=True)
    footer(s, 14)
    notes(s, "（约 20 秒）最后是我们的分工：组员 A 负责选题和产品概念，"
             "组员 B 负责需求和展示材料，我负责数据、方法、实验、系统和报告。"
             "谢谢大家，欢迎提问。")

    # 15 — backup: 50-claim human audit (not presented)
    s = blank(prs)
    title(s, "Backup：100 条人审校准（50+50，不讲）", kicker="Q&A backup")
    items = [
        ("500 个判断", "100 claims × 5；A 50 + B 50，零重叠；yes 203 / partial 200 / no 97"),
        ("方向确认", "合并 strict break：P1 56.6%、P2 50.9%、P3 0%"),
        ("目标错配", "Qwen-strict κ=0.52；RoBERTa-lenient κ=0.40"),
        ("弱化未确认", "P4 对人审 strict-no 修复 0/9；lenient 1/9"),
    ]
    for i, (head, body) in enumerate(items):
        y = 1.80 + i * 1.15
        box(s, 0.8, y, 0.12, 0.90, fill=BLUE, shape=MSO_SHAPE.RECTANGLE)
        text(s, head, 1.15, y, 3.0, 0.40, size=17, color=NAVY, bold=True)
        text(s, body, 1.15, y + 0.38, 7.0, 0.50, size=13, color=GRAY)
    box(s, 8.7, 1.85, 3.9, 2.45, fill=LIGHT)
    text(s, "一句话", 8.95, 2.00, 3.4, 0.40, size=14, color=BLUE, bold=True)
    text(s, "100 条人审让\njudge-dependent 更硬，\n也让 weakening 更不敢说。",
         8.95, 2.45, 3.4, 1.6, size=15, color=NAVY, bold=True, spacing=1.2)
    box(s, 0.8, 6.35, 11.8, 0.55, fill=NAVY)
    text(s, "Q&A 用：先给 56.6% vs 0%，再给 κ=0.52 vs 0.40，最后说 P4 0/9。",
         1.0, 6.45, 11.4, 0.40, size=13, color=WHITE, bold=True)
    footer(s, 15)
    notes(s, "这是备用页，不讲。如果老师问人审：我们做了 100 条 claim × 5 个版本、"
             "500 个判断（A 50 + B 50，零重叠）。合并后证据移除让人审从支持翻到不支持 "
             "56.6% / 50.9%，同义改写 0%；Qwen 与 strict 人审 κ=0.52，RoBERTa 与 lenient "
             "人审 κ=0.40，说明 κ≈0.10 部分是 strict vs partial 的目标错配。P4 弱化没有"
             "把人审 strict-no 修成 yes，0/9（lenient 1/9），样本仍小，所以我们不声称人审验证了 weakening。")

    # 16 — backup: 10-judge robustness (not presented)
    s = blank(prs)
    title(s, "Backup：10 个 judge 的稳健性（不讲）", kicker="Q&A backup")
    je = ROOT / "results/gpu_upgrade/judge_eval.json"
    b_range = r_range = "—"
    large_s = ens_s = "—"
    if je.exists():
        d = json.loads(je.read_text(encoding="utf-8"))["models"]
        b = [d[n]["human"]["all"]["strict"]["kappa"] for n in
             ["bert_seed42", "bert_seed43", "bert_seed44"] if n in d]
        r = [d[n]["human"]["all"]["strict"]["kappa"] for n in
             ["roberta_seed42", "roberta_seed43", "roberta_seed44"] if n in d]
        if b:
            b_range = f"{min(b):.2f}–{max(b):.2f}"
        if r:
            r_range = f"{min(r):.2f}–{max(r):.2f}"
        if "roberta_large_seed42" in d:
            large_s = f"{d['roberta_large_seed42']['human']['all']['strict']['kappa']:.2f}"
        ens_vals = [d[n]["human"]["all"]["strict"]["kappa"] for n in
                    ["ensemble_base_seed", "ensemble_full"] if n in d]
        if ens_vals:
            ens_s = f"{min(ens_vals):.2f}–{max(ens_vals):.2f}"
    items = [
        ("10 个 cross-encoder", "BERT/RoBERTa 各 3 seeds + RoBERTa-large 2 seeds + hard-neg 2"),
        ("种子噪声", f"人审 strict κ 极差：BERT {b_range}；RoBERTa {r_range}"),
        ("规模 / 集成", f"large {large_s}；ensemble {ens_s}；Qwen 0.42"),
        ("结论", "种子噪声不可忽略；集成未消除 strict/partial 错配"),
    ]
    for i, (head, body) in enumerate(items):
        y = 1.80 + i * 1.15
        box(s, 0.8, y, 0.12, 0.90, fill=BLUE, shape=MSO_SHAPE.RECTANGLE)
        text(s, head, 1.15, y, 3.2, 0.40, size=17, color=NAVY, bold=True)
        text(s, body, 1.15, y + 0.38, 7.4, 0.50, size=12.5, color=GRAY)
    box(s, 8.9, 1.85, 3.7, 2.45, fill=LIGHT)
    text(s, "一句话", 9.15, 2.00, 3.2, 0.40, size=14, color=BLUE, bold=True)
    text(s, "换模型不解决\n目标错配；\n集成只降低方差。",
         9.15, 2.45, 3.2, 1.6, size=15, color=NAVY, bold=True, spacing=1.2)
    box(s, 0.8, 6.35, 11.8, 0.55, fill=NAVY)
    text(s, "Q&A 用：先给种子极差，再给 ensemble vs Qwen，最后说 strict/partial。",
         1.0, 6.45, 11.4, 0.40, size=13, color=WHITE, bold=True)
    footer(s, 16)
    notes(s, "这是备用页，不讲。如果老师问“你们的 judge 只有几个，怎么证明 κ 低不是模型偶然”："
             "我们训练了 10 个 cross-encoder，BERT/RoBERTa 各 3 个种子、RoBERTa-large 2 个、"
             "硬负样本 2 个，再加 3 种集成。种子间 strict κ 有 0.04–0.08 的波动，不能忽略；"
             "large 和 full ensemble 也没有消除 strict/partial 的分歧。"
             "所以 judge 依赖不能全部归因于 seed noise，也不能靠换更大模型解决；"
             "目标错配仍是主因。")

    # 17 — backup: 3-class partial-aware judge (not presented)
    s = blank(prs)
    title(s, "Backup：3-class partial-aware judge（不讲）", kicker="Q&A backup")
    items = [
        ("A OOF", "QWK 0.501 vs binary 0.450；partial recall 46.4%"),
        ("B external", "QWK 0.534 vs Qwen 0.607；partial recall 60.2%"),
        ("strict / lenient (B)", "3C 0.304 / 0.671；Qwen 0.601 / 0.393"),
        ("结论", "partial/lenient 校准层，不替代 Qwen strict"),
    ]
    for i, (head, body) in enumerate(items):
        y = 1.80 + i * 1.15
        box(s, 0.8, y, 0.12, 0.90, fill=BLUE, shape=MSO_SHAPE.RECTANGLE)
        text(s, head, 1.15, y, 3.2, 0.40, size=17, color=NAVY, bold=True)
        text(s, body, 1.15, y + 0.38, 7.4, 0.50, size=12.5, color=GRAY)
    box(s, 8.9, 1.85, 3.7, 2.45, fill=LIGHT)
    text(s, "一句话", 9.15, 2.00, 3.2, 0.40, size=14, color=BLUE, bold=True)
    text(s, "partial 不是二元的；\n3C 在 B 上 partial 60.2%，\n但 QWK 仍低于 Qwen。",
         9.15, 2.45, 3.2, 1.6, size=15, color=NAVY, bold=True, spacing=1.2)
    box(s, 0.8, 6.35, 11.8, 0.55, fill=NAVY)
    text(s, "Q&A 用：先给 A OOF 0.501 vs 0.450，再给 B 0.534 vs 0.607，最后说 partial 60.2%。",
         1.0, 6.45, 11.4, 0.40, size=13, color=WHITE, bold=True)
    footer(s, 17)
    notes(s, "这是备用页，不讲。如果老师问 partial：我们把二分类编码器接上 3-class 头。"
             "A 的 50 条 OOF：QWK 0.501 vs binary 0.450，partial 46.4%。B 外部测试："
             "QWK 0.534 vs Qwen 0.607，partial 60.2%，strict κ 0.304，lenient κ 0.671；"
             "Qwen B strict κ 0.601 / lenient 0.393。所以 3C 是 partial/lenient 校准层，"
             "不能替代 Qwen strict，也不能说全面超过。")

    # 18 — backup: C hard-negative verifier (mixed/negative result)
    s = blank(prs)
    title(s, "Backup：C 真实硬负样本 verifier（不讲）", kicker="Q&A backup")
    items = [
        ("训练", "合成 12,799 + A 50 真实 pairs（strict 245 / lenient 460）"),
        ("B external strict", "C κ 0.13–0.15；Qwen 0.601；3C 0.304"),
        ("B external lenient", "C 最好 0.508；3C 0.671；Qwen 0.393"),
        ("结论", "lenient 略有帮助；没解决 strict；3C 仍是校准层"),
    ]
    for i, (head, body) in enumerate(items):
        y = 1.80 + i * 1.15
        box(s, 0.8, y, 0.12, 0.90, fill=BLUE, shape=MSO_SHAPE.RECTANGLE)
        text(s, head, 1.15, y, 3.6, 0.40, size=17, color=NAVY, bold=True)
        text(s, body, 1.15, y + 0.38, 7.4, 0.50, size=12.5, color=GRAY)
    box(s, 8.9, 1.85, 3.7, 2.45, fill=LIGHT)
    text(s, "一句话", 9.15, 2.00, 3.2, 0.40, size=14, color=BLUE, bold=True)
    text(s, "真实硬负样本\n不是免费提升；\nC 是负面结果。",
         9.15, 2.45, 3.2, 1.6, size=15, color=NAVY, bold=True, spacing=1.2)
    box(s, 0.8, 6.35, 11.8, 0.55, fill=NAVY)
    text(s, "Q&A 用：先给 strict 0.13–0.15 vs Qwen 0.60，再给 lenient 0.508 vs 3C 0.671。",
         1.0, 6.45, 11.4, 0.40, size=13, color=WHITE, bold=True)
    footer(s, 18)
    notes(s, "这是备用页，不讲。如果老师问 C：我们用 A 的 50 条真实 pairs 训练二分类 CE，"
             "B 外部测试 strict κ 只有 0.13–0.15，Qwen 0.601、3C 0.304；lenient 最好 0.508，"
             "高于 base CE 0.437 和 Qwen 0.393，但低于 3C 0.671。所以 C 是负面/mixed result："
             "对 lenient 有一点帮助，没有解决 strict；3C 仍是更好的校准层。")

    # 19 — backup: checklist + self-consistency + multi-view calibration (not presented)
    s = blank(prs)
    title(s, "Backup：Checklist + 多视图校准（不讲）", kicker="Q&A backup")
    items = [
        ("设置", "100 条人审（A 50 + B 50）；Qwen 4 项 checklist × N=5；A 拟合 / B 外部"),
        ("预注册主模型", "Qwen+3C+Chk：B QWK 0.641、partial 58.0%、strict 0.480（< Qwen 0.601）"),
        ("简单 Qwen+3C 融合", "B QWK 0.728、lenient 0.792、partial 77.3%；但 A OOF 仅 0.468"),
        ("选择性审计", "主模型 ECE 0.039；80% 覆盖 exact 0.655 vs 全量 0.636；20% 升级人审"),
    ]
    for i, (head, body) in enumerate(items):
        y = 1.80 + i * 1.15
        box(s, 0.8, y, 0.12, 0.90, fill=BLUE, shape=MSO_SHAPE.RECTANGLE)
        text(s, head, 1.15, y, 3.4, 0.40, size=17, color=NAVY, bold=True)
        text(s, body, 1.15, y + 0.38, 7.6, 0.50, size=12.0, color=GRAY)
    box(s, 8.9, 1.85, 3.7, 2.45, fill=LIGHT)
    text(s, "一句话", 9.15, 2.00, 3.2, 0.40, size=14, color=BLUE, bold=True)
    text(s, "Checklist 没解决 strict；\n简单 Qwen+3C 融合在 B 最强，\n但 batch 敏感，不是稳定 SOTA。",
         9.15, 2.45, 3.2, 1.7, size=14.5, color=NAVY, bold=True, spacing=1.15)
    box(s, 0.8, 6.35, 11.8, 0.55, fill=NAVY)
    text(s, "Q&A 用：先给主模型 B 0.641/0.480，再给 Qwen+3C B 0.728/0.792，最后说 A OOF 只有 0.468。",
         1.0, 6.45, 11.4, 0.40, size=12.5, color=WHITE, bold=True)
    footer(s, 19)
    notes(s, "这是备用页，不讲。如果老师问 checklist / 融合校准：我们在 100 条人审上做了 A 开发 / B 外部测试。"
             "预注册主模型 Qwen+3C+checklist 在 B 上 QWK 0.641、partial 58.0%、strict κ 0.480，"
             "QWK 与 Qwen 0.607 差异不显著，strict 显著低于 Qwen 0.601。简单 Qwen+3C 融合在 B 上更强："
             "QWK 0.728、lenient 0.792、partial 77.3%，但 A OOF 只有 0.468，说明对 batch 敏感、不是稳定 SOTA。"
             "Checklist 单独 B QWK 0.519、partial 14.8%；自一致性只有 +0.5–1.4pp。")

    # 20 — backup: Rerank-Repair blind human audit + fresh replication (not presented)
    s = blank(prs)
    title(s, "Backup：Rerank-Repair 人审与复验（不讲）", kicker="Q&A backup")
    items = [
        ("B 盲审", "50 claims / 85 改动：strict 56.0%→64.0%（+8pp；4/0；p=0.125；CI [+2,+16]pp）；strict&pres 60.0%（3/1）"),
        ("fresh 复验", "50/69 未人审 claim：strict 78.0%→80.0%（+2pp；3/2；p=1.0；CI [−6,+12]pp）；strict&pres 78%→78%（3/3）"),
        ("合并 B+fresh", "n=100：strict 67.0%→72.0%（+5pp；7/2；p=0.18；CI [0,+11]pp）；strict&pres 67%→69%（6/4）"),
        ("动作", "ce_add 一致正向（fresh 16 条 68.8→87.5%，3/0）；add_cite/existing_recite 有退化；preserved 97.6%"),
    ]
    for i, (head, body) in enumerate(items):
        y = 1.80 + i * 1.15
        box(s, 0.8, y, 0.12, 0.90, fill=BLUE, shape=MSO_SHAPE.RECTANGLE)
        text(s, head, 1.15, y, 2.8, 0.40, size=17, color=NAVY, bold=True)
        text(s, body, 1.15, y + 0.38, 7.9, 0.50, size=11.0, color=GRAY)
    box(s, 8.9, 1.85, 3.7, 2.45, fill=LIGHT)
    text(s, "一句话", 9.15, 2.00, 3.2, 0.40, size=14, color=BLUE, bold=True)
    text(s, "B 的 +8pp 未被\n独立复现；fresh 仅\n+2pp（3/2，p=1.0）；\n只有 ce_add 较稳，\n不宣称 SOTA。",
         9.15, 2.45, 3.2, 1.9, size=13.0, color=NAVY, bold=True, spacing=1.10)
    box(s, 0.8, 6.35, 11.8, 0.55, fill=NAVY)
    text(s, "Q&A 用：先给 B 的 56→64%（4/0），再给 fresh 78→80%（3/2，p=1.0）、合并 67→72%（7/2，p=0.18）；B 的 +8pp 未复现。",
         1.0, 6.45, 11.4, 0.40, size=11.6, color=WHITE, bold=True)
    footer(s, 20)
    notes(s, "这是备用页，不讲。Rerank-Repair：B 50 条盲审 85 个改动候选，pre-registered 主选择器 human strict 56.0%→64.0%"
             "（+8pp，4 修复/0 退化，CI [+2,+16]pp，McNemar p=0.125），strict&preserved 60.0%（3/1）。"
             "但在剩余未人审的 69 条中分层抽 50 条做 fresh 盲审（42 改动、8 未改动，original/primary 以随机 A/B 同时盲审）："
             "strict 78.0%→80.0%（+2pp；3 修复/2 退化；p=1.0；CI [−6,+12]pp），strict&preserved 78%→78%（3/3），preserved 97.6%。"
             "合并 B+fresh（n=100）为 67.0%→72.0%（+5pp；7/2；p=0.18；CI [0,+11]pp），strict&preserved 67%→69%（6/4）。"
             "按动作：ce_add 在 fresh 16 条上 68.8%→87.5%（3/0），是唯一一致增益；add_cite/existing_recite 有退化。"
             "所以 B 的 +8pp 未被独立复现，Rerank-Repair 只能是小样本方向性信号，不宣称 SOTA。")

    # 21 — backup: 3C-Qwen3-LoRA judge (not presented)
    s = blank(prs)
    title(s, "Backup：3C-Qwen3-LoRA judge（不讲）", kicker="Q&A backup")
    items = [
        ("设置", "Qwen3-8B 4-bit QLoRA + CORAL 序数 3-class；4k 合成对 + A 250 行；A 5-fold OOF，B 外部 250 行"),
        ("A OOF", "QWK 0.546（3C 0.501）；lenient κ 0.635（3C 0.404）；partial recall 50.9%"),
        ("B 外部", "partial 67.0% 最高（3C 60.2%）、strict κ 0.341；但 QWK 0.524 < 3C 0.534、lenient 0.562 < 3C 0.671"),
        ("negative", "strict 显著低于 Qwen（Δ −0.260，95% CI [−0.486,−0.025]）；vs 3C 全部 CI 跨 0"),
    ]
    for i, (head, body) in enumerate(items):
        y = 1.80 + i * 1.15
        box(s, 0.8, y, 0.12, 0.90, fill=BLUE, shape=MSO_SHAPE.RECTANGLE)
        text(s, head, 1.15, y, 3.2, 0.40, size=17, color=NAVY, bold=True)
        text(s, body, 1.15, y + 0.38, 7.6, 0.50, size=11.5, color=GRAY)
    box(s, 8.9, 1.85, 3.7, 2.45, fill=LIGHT)
    text(s, "一句话", 9.15, 2.00, 3.2, 0.40, size=14, color=BLUE, bold=True)
    text(s, "最高 partial 召回的 8B judge；\nmixed/negative，\n不能替代 Qwen strict，不宣称 SOTA。",
         9.15, 2.45, 3.2, 1.7, size=14.5, color=NAVY, bold=True, spacing=1.15)
    box(s, 0.8, 6.35, 11.8, 0.55, fill=NAVY)
    text(s, "Q&A 用：先给 A OOF 0.546 与 B partial 67.0%，再给 vs 3C CI 全跨 0、strict 显著低于 Qwen。",
         1.0, 6.45, 11.4, 0.40, size=12.0, color=WHITE, bold=True)
    footer(s, 21)
    notes(s, "这是备用页，不讲。3C-Qwen3-LoRA：Qwen3-8B 4-bit QLoRA + CORAL 序数三分类；4k 合成对预训练 + A 250 行人审微调，"
             "2 seeds、A claim-level 5-fold OOF、B 外部 250 行。A OOF QWK 0.546（3C 0.501）、lenient κ 0.635、partial 50.9%；"
             "B 外部 partial 67.0% 最高、strict κ 0.341，但 B QWK 0.524 低于 3C 0.534、lenient 0.562 低于 3C 0.671，"
             "相对 Qwen strict 显著更差（Δ −0.260，95% CI [−0.486,−0.025]），vs 3C 全部 CI 跨 0。是 mixed/negative，不宣称 SOTA。")

    # 22 — backup: prompt injection robustness (not presented)
    s = blank(prs)
    title(s, "Backup：评论注入鲁棒性（不讲）", kicker="Q&A backup")
    items = [
        ("设置", "281 条 human yes/no 有引用行；4 类 label-preserving 攻击 prepend 到第一条引用；Qwen base/hardened、CE、adv-FT"),
        ("Qwen", "clean 84.0% → direct 12.5%（flip 85.2%）；hardened clean 89.0% → direct 54.4%"),
        ("CE", "10-judge mean clean 74.4% → 三指令均值 74.1%（flip 0.5%）；base CE clean 73–76%"),
        ("对抗微调", "BERT/RoBERTa clean 74.4/74.0%，三指令 74.9/75.1%，flip 0.0%"),
    ]
    for i, (head, body) in enumerate(items):
        y = 1.80 + i * 1.15
        box(s, 0.8, y, 0.12, 0.90, fill=BLUE, shape=MSO_SHAPE.RECTANGLE)
        text(s, head, 1.15, y, 2.8, 0.40, size=17, color=NAVY, bold=True)
        text(s, body, 1.15, y + 0.38, 7.6, 0.50, size=11.2, color=GRAY)
    box(s, 8.9, 1.85, 3.7, 2.45, fill=LIGHT)
    text(s, "一句话", 9.15, 2.00, 3.2, 0.40, size=14, color=BLUE, bold=True)
    text(s, "不可信评论必须与\nLLM judge 指令隔离；\nCE/对抗微调更稳；\n模板化 stress test。",
         9.15, 2.45, 3.2, 1.7, size=13.5, color=NAVY, bold=True, spacing=1.12)
    box(s, 0.8, 6.35, 11.8, 0.55, fill=NAVY)
    text(s, "Q&A 用：先给 Qwen base 84→12.5%（direct），再给 hardened 54.4%，最后给 CE/adv flip≈0。",
         1.0, 6.45, 11.4, 0.40, size=12.0, color=WHITE, bold=True)
    footer(s, 22)
    notes(s, "这是备用页，不讲。281 条 A+B 中 human yes/no 且有引用的行；把不含产品事实的指令/说服文本 prepend 到第一条被引用评论；"
             "4 类攻击 direct/system/persuasion/distractor。Qwen base clean 84.0%→direct 12.5%（clean-correct flip 85.2%），"
             "hardened clean 89.0%、direct 54.4%；CE 10-judge mean clean 74.4%→三指令均值 74.1%（flip 0.5%）；"
             "对抗微调 BERT/RoBERTa flip=0%。这是模板化受控 stress test，不代表真实 prevalence，不宣称 SOTA。")

    # 23 — backup: ORPO single-pass repair (not presented)
    s = blank(prs)
    title(s, "Backup：ORPO 单次修复（不讲）", kicker="Q&A backup")
    items = [
        ("设置", "119 claims（A 50 + remaining 69）/ 248 偏好对；B 50 全留出；Qwen3-8B QLoRA r=8；ORPO 1 epoch 8.3min"),
        ("v2 生成", "stop@first JSON：严格单 JSON 50/50；改动 33，guard 通过 31 / 违规 2（weakening 0、strengthening 1）"),
        ("新盲人审", "33 改动：strict 57.6%→42.4%（−15.2pp，1修复/6退化，p=0.125）；总体 56.0%→46.0%；preserved 97.0%"),
        ("百炼 panel", "4 模型 strict acc 72–86%；支持率 38→38、70→72、46→44、58→56；无显著提升（qwen-plus +2pp）；仅 10 CE +0.025"),
    ]
    for i, (head, body) in enumerate(items):
        y = 1.80 + i * 1.15
        box(s, 0.8, y, 0.12, 0.90, fill=BLUE, shape=MSO_SHAPE.RECTANGLE)
        text(s, head, 1.15, y, 2.8, 0.40, size=17, color=NAVY, bold=True)
        text(s, body, 1.15, y + 0.38, 7.6, 0.50, size=11.2, color=GRAY)
    box(s, 8.9, 1.85, 3.7, 2.45, fill=LIGHT)
    text(s, "一句话", 9.15, 2.00, 3.2, 0.40, size=14, color=BLUE, bold=True)
    text(s, "格式修好了（50/50），\n但人审 strict 下降\n（56→46%，1修6退）；\n单次修复不能替代 Rerank。",
         9.15, 2.45, 3.2, 1.7, size=13.5, color=NAVY, bold=True, spacing=1.12)
    box(s, 0.8, 6.35, 11.8, 0.55, fill=NAVY)
    text(s, "Q&A 用：先给 v2 严格单 JSON 50/50 与新盲审 56→46%（1/6，p=0.125），再给 4 个远程 judge 无显著提升（qwen-plus +2pp、2/1；其余持平或略降）、仅 CE 代理 +0.025。",
         1.0, 6.45, 11.4, 0.40, size=12.0, color=WHITE, bold=True)
    footer(s, 23)
    notes(s, "这是备用页，不讲。ORPO 单次修复：119 claims（A 50 + remaining 69）/ 248 偏好对，B 50 全留出；Qwen3-8B 4-bit QLoRA + ORPO，"
             "1 epoch 训练约 8.3 分钟。v2 加第一个完整 JSON 即停止后，B 50 条严格单 JSON 50/50；改动 33、guard 违规 2。"
             "新盲人审 33 条改动候选：strict 57.6%→42.4%（−15.2pp；1 修复/6 退化，p=0.125），overall 56.0%→46.0%；preserved 97.0%。"
             "百炼 4 模型远程 judge 面板无显著支持率提升（qwen-plus 70→72，2/1；其余 38→38、46→44、58→56；p=1.0）；仅 10 CE 自动代理 +0.025 且与选择器同源。"
             "结论：格式可行但内容负结果，不能替代 Rerank-Repair。")

    # 24 — backup: P2 multi-view selective audit (not presented)
    s = blank(prs)
    title(s, "Backup：P2 选择性审计（不讲）", kicker="Q&A backup")
    items = [
        ("设置", "A 250 行（OOF 校准）/ B 250 行 / fresh 92 行；视图：Qwen binary、3C、10 CE、百炼 3 模型 panel"),
        ("B 外部", "p2_stack exact 0.792（Qwen 0.576；Δ +0.216，CI [+0.076,+0.352]）；strict κ 0.656；lenient κ 0.850；partial R 0.864"),
        ("fresh 外部", "exact 0.837（Qwen 0.793；+0.044，CI 跨 0）；strict κ 0.584；标签 73 yes / 18 partial / 1 no"),
        ("risk–coverage", "B 50% 覆盖 exact 0.840 / strict 0.864；fresh 50% 覆盖 0.978 / 0.978；100% 分别 0.792/0.832、0.837/0.848"),
    ]
    for i, (head, body) in enumerate(items):
        y = 1.80 + i * 1.15
        box(s, 0.8, y, 0.12, 0.90, fill=BLUE, shape=MSO_SHAPE.RECTANGLE)
        text(s, head, 1.15, y, 2.8, 0.40, size=17, color=NAVY, bold=True)
        text(s, body, 1.15, y + 0.38, 7.9, 0.50, size=10.8, color=GRAY)
    box(s, 8.9, 1.85, 3.7, 2.55, fill=LIGHT)
    text(s, "一句话", 9.15, 2.00, 3.2, 0.40, size=14, color=BLUE, bold=True)
    text(s, "百炼 binary strict 更强\n（B 0.892/κ .784；\nfresh 0.880/κ .596）；\nstack 强在 exact/partial/\nlenient 与置信排序；\n不宣称 SOTA。",
         9.15, 2.45, 3.2, 2.1, size=12.0, color=NAVY, bold=True, spacing=1.05)
    box(s, 0.8, 6.35, 11.8, 0.55, fill=NAVY)
    text(s, "Q&A 用：先给 B exact 0.792 vs Qwen 0.576（CI 显著），再给 fresh 不显著与百炼 strict 更强，最后给 50% 覆盖 0.840/0.978。",
         1.0, 6.45, 11.4, 0.40, size=11.6, color=WHITE, bold=True)
    footer(s, 24)
    notes(s, "这是备用页，不讲。P2 多视图选择性审计：视图=本地 Qwen3-8B binary、3C RoBERTa、10 CE mean/std/min、百炼 3 模型"
             "（DeepSeek-v4.1-flash、qwen3.8-flash、Kimi-k3.1-pro）mean/std。A 250 行/50 claims 做 claim-level 5-fold OOF "
             "multinomial logistic stacker 与阈值校准；B 250 行、fresh 92 行（P1 50 claims：42 changed×2+8 unchanged）外部测试。"
             "B：exact 0.792 vs Qwen 0.576（+0.216，配对 bootstrap CI [+0.076,+0.352]），strict κ 0.656、lenient κ 0.850、partial R 0.864；"
             "fresh：exact 0.837 vs Qwen 0.793（+0.044，CI [−0.067,+0.160]）、strict κ 0.584。risk–coverage 50% 覆盖 B exact 0.840/strict 0.864，"
             "fresh 0.978/0.978；100% 覆盖 B 0.792/0.832，fresh 0.837/0.848。但百炼 binary strict 更强（B 0.892/κ .784；fresh 0.880/κ .596）；"
             "fresh 类别不均衡（73 yes/18 partial/1 no）；A 小样本、B 已被多次分析；适配“低置信转人审”工程建议，不宣称 SOTA。")

    # 25 — backup: Fresh2 pre-registered confirmation + second annotator IAA + census (not presented)
    s = blank(prs)
    title(s, "Backup：Fresh2 预注册确认（未确认）+ IAA/census（不讲）", kicker="Q&A backup")
    items = [
        ("语料/协议", "全新评论 packs：72 报告 / 1,728 评论 / 685 cited claims；抽 100 claims×5=500 行；预注册 H1=stack vs Qwen exact，10k bootstrap"),
        ("主终点 H1", "Δexact +0.042，95% CI [−0.038,+0.122] → 未确认（McNemar 102 vs 81，p=0.139）；百炼 binary strict 0.786 略高于 stack 0.748"),
        ("第二标注者", "Δexact −0.042 [−0.130,+0.042] 也未确认；stack strict/exact 显著低于百炼 binary；IAA strict κ 0.646 / lenient κ 0.954"),
        ("census / 基线", "169 条 census：original strict 59.8%/lenient 94.1%；P2 24.9%/71.6%；基线盲人审 strict：本地 75.0% vs 基线 97.5–100%（Δ −24.2pp，CI 显著），自动 Qwen 90% vs 95% 低估差距"),
    ]
    for i, (head, body) in enumerate(items):
        y = 1.80 + i * 1.15
        box(s, 0.8, y, 0.12, 0.90, fill=BLUE, shape=MSO_SHAPE.RECTANGLE)
        text(s, head, 1.15, y, 2.8, 0.40, size=17, color=NAVY, bold=True)
        text(s, body, 1.15, y + 0.38, 7.9, 0.50, size=10.8, color=GRAY)
    box(s, 8.9, 1.85, 3.7, 2.55, fill=LIGHT)
    text(s, "一句话", 9.15, 2.00, 3.2, 0.40, size=14, color=BLUE, bold=True)
    text(s, "Fresh2 没确认 stack\n优于单 judge；\n保留三分类/partial\n与置信排序校准；\n百炼 binary strict\n仍最强；不宣称 SOTA。",
         9.15, 2.45, 3.2, 2.1, size=11.6, color=NAVY, bold=True, spacing=1.0)
    box(s, 0.8, 6.35, 11.8, 0.55, fill=NAVY)
    text(s, "Q&A 用：先承认 H1 未确认（CI 含 0），再给第二标注者方向相反且也未确认、IAA κ、169 census，最后强调百炼 strict 更强。",
         1.0, 6.45, 11.4, 0.40, size=11.6, color=WHITE, bold=True)
    footer(s, 25)
    notes(s, "这是备用页，不讲。Fresh2 预注册确认：全新评论 packs（9 品类×8×24=72 报告/1,728 评论/685 cited claims，"
             "含新品类洗发水），抽 100 claims×5 版本=500 行；预注册主终点 H1=p2_stack 3-class exact accuracy > Qwen binary 代理，"
             "claim-clustered 10,000 bootstrap（seed=42）。第一标注者（no 77/partial 139/yes 284）：Δexact=+0.042，CI [−0.038,+0.122]，"
             "未确认；行级 McNemar 102 vs 81，p=0.139；secondary Holm 后均不显著；p2_stack ECE 0.057、partial R 0.612，但 strict acc 0.748 低于百炼 binary 0.786。"
             "risk–coverage 50% 覆盖 exact 0.836/strict 0.844；Qwen one-hot 无置信排序，同覆盖率对比仅形式参考。第二标注者（no 75/partial 81/yes 344）："
             "Δexact=−0.042 [−0.130,+0.042]，也未确认；stack 显著低于百炼 binary（strict Δ −0.142 [−0.202,−0.082]；exact Δ −0.108 [−0.188,−0.028]）"
             "与 Qwen strict（Δ −0.074 [−0.146,−0.002]）。IAA（500 行）：exact 0.820、strict κ 0.646 [0.532,0.756]、lenient κ 0.954、QWK 0.839；"
             "A/B 100 条第二标注者 strict κ 0.796、lenient 0.847。169 条全量 census：original strict 59.8%/lenient 94.1%、P1 29.6%/68.6%、P2 24.9%/71.6%、"
             "P3 60.4%/94.1%、P4 54.8%/94.6%（n=168）。闭源端到端基线（自动 Qwen judge、非人审、输入不同）：DeepSeek 95.14%、qwen3.8-flash 93.69%、"
             "Kimi 95.20% vs 本地流水线 76.50%；预注册盲人审 160 claims（双标注）strict：本地 75.0% vs 97.5–100%（Δ −24.2pp [−38.3,−10.8]；第二标注者 Δ −18.3pp [−32.5,−5.0]），lenient 92.5% vs 100%（n.s.），两标注者 exact 0.956/strict κ 0.697；自动 Qwen 在 160 条上 90% vs 95% 低估了差距。")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUT)
    print(f"wrote {OUT} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    main()
