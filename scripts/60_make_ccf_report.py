"""Build a CCF-style single-column report from docs/REPORT_DRAFT.md.

A4, 2.5 cm margins, 10.5 pt body, Songti/Times New Roman, numbered sections,
table/figure captions, header/footer, numbered bibliography, appendix figures,
and a course-requirement mapping table.
"""
from __future__ import annotations

import re
from pathlib import Path

import markdown
from bs4 import BeautifulSoup, NavigableString, Tag
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
MD = ROOT / "docs" / "REPORT_DRAFT.md"
BIB = ROOT / "docs" / "references.bib"
OUT = ROOT / "docs" / "report_ccf.docx"
FIG_DIR = ROOT / "docs" / "figures"

BODY_PT = 10.5
ABSTRACT_PT = 9.5
TABLE_PT = 9
HEADER_TEXT = "自然语言处理课程期末项目"
TITLE = "VoiceInsight：基于多智能体验证与证据归因的可信客户之声分析"
AUTHORS = "David Zhu，组员 A，组员 B"
AFFIL = "对外经济贸易大学 信息学院"

EN_ABSTRACT = (
    "Large language models can generate fluent Voice-of-Customer (VoC) insight reports, "
    "but their claims often lack verifiable support. This paper studies trustworthy VoC "
    "analytics on Chinese e-commerce reviews. We build an extractor-verifier-repair "
    "pipeline with exact evidence-substring constraints, and a report layer that requires "
    "every claim to cite review IDs and verifies claim-level groundedness and attribution. "
    "On the ASAP benchmark (4,940 human-annotated reviews, 18 aspect categories), a "
    "fine-tuned BERT-base reaches 0.9420 macro-F1 on document-level sentiment, and the "
    "full pipeline reaches 0.6627 aspect F1. On 882 e-commerce reviews and 317 claims, "
    "claim repair improves attribution from 70.2% to 78.6% (p=0.0156) and from 75.3% to "
    "78.8% (p=0.375); pooled 169 cited claims show 11 fixes and 1 regression (p=0.0063). "
    "A causal decomposition with GPU-trained BERT/RoBERTa cross-model judges shows that "
    "the apparent gain mainly comes from feedback-driven claim rewriting rather than "
    "citation replacement; the two judges agree at only kappa ~ 0.10. A 100-claim human "
    "audit (50+50, 500 judgments) further shows that Qwen aligns better with strict human labels "
    "(kappa=0.519) while RoBERTa aligns better with lenient labels (kappa=0.399), so part "
    "of the disagreement is a strict-vs-partial target mismatch; weakening-based repair "
    "does not turn human strict-no claims into yes (0/9; lenient 1/9). To test whether "
    "the disagreement is seed noise or model capacity, we train ten cross-encoders "
    "(three BERT seeds, three RoBERTa seeds, two RoBERTa-large, two hard-negative) and "
    "three ensembles. Seed variance is non-negligible (BERT strict kappa range "
    "0.250-0.332), and the best ensemble reaches strict kappa 0.294 / lenient 0.370, "
    "on the first 50-claim audit still below Qwen's strict 0.423 but above its lenient 0.290, "
    "confirming the strict-vs-partial target mismatch. A 3-class partial-aware judge trained with "
    "claim-level cross-validation reaches QWK 0.501 (vs. 0.450 for the best binary "
    "judge) and partial recall 46.4%, with strict kappa 0.395 and lenient kappa 0.404, "
    "offering a calibration path for partial judgments. On the held-out second 50 claims "
    "it reaches QWK 0.534, partial recall 60.2%, strict kappa 0.304 and lenient kappa 0.671, "
    "while Qwen reaches QWK 0.607 and strict kappa 0.601, so it is a calibration layer rather "
    "than a replacement. A binary hard-negative verifier trained on A's real pairs reaches strict kappa 0.127-0.152 and lenient kappa 0.508 on B, below 3C and Qwen strict, so real hard negatives are not a free lunch. A checklist/self-consistency + multi-view calibration experiment on the 100-claim audit (A development, B external) gives a mixed result: the pre-registered Qwen+3C+checklist stack reaches B QWK 0.641, partial recall 58.0% and strict kappa 0.480 (not significantly better than Qwen's QWK 0.607 and significantly worse than Qwen's strict 0.601), while a simpler Qwen+3C late fusion reaches B QWK 0.728, lenient kappa 0.792 and partial recall 77.3% but only A OOF QWK 0.468, indicating batch sensitivity rather than a robust SOTA result; checklist alone reaches B QWK 0.519 and partial recall 14.8%, and N=5 self-consistency adds only 0.5-1.4pp. A Rerank-Repair pilot generates 1,081 scored candidate repairs from 1,352 Qwen calls, reranks them with ten cross-encoders, a 3-class judge, and Qwen under drift guards, and blind-audits 85 changed candidates on audit B; the pre-registered selector raises human strict support from 56.0% to 64.0% (+8.0pp; 4 fixes, 0 regressions; McNemar p=0.125; claim bootstrap CI [+2.0,+16.0]pp) and strict-yes-and-preserved from 56.0% to 60.0% (3/1; p=0.625), while single-shot reaches 52.0% (1/3) and CE-only 56.0% (3/3); this is a small same-claim pilot, not a SOTA claim. In a fresh replication on 50 of the 69 remaining claims (42 changed; original and primary audited as blind A/B pairs), strict support moves from 78.0% to 80.0% (+2.0pp; 3 fixes, 2 breaks; McNemar p=1.0; CI [-6.0,+12.0]pp) and strict-and-preserved from 78.0% to 78.0% (3/3), while pooling B+fresh (n=100) gives 67.0%->72.0% (+5.0pp; 7 fixes, 2 breaks; p=0.18; CI [0.0,+11.0]pp) and strict-and-preserved 67%->69% (6/4); the B +8pp gain is therefore not independently replicated, and only ce_add is consistently positive. "
    "We further run three GPU experiments (Section 7.12). A 4-bit QLoRA ordinal partial-aware Qwen3-8B judge "
    "(3C-Qwen3-LoRA; 4k synthetic pairs + 250 A rows; 5-fold claim-level OOF; B external) reaches A OOF QWK 0.546 "
    "vs. 0.501 for 3C RoBERTa and the highest B partial recall 67.0% (vs. 60.2%), but its B QWK 0.524 does not exceed "
    "3C's 0.534 and its strict kappa 0.341 is significantly below Qwen's 0.601 (Delta -0.260, 95% CI [-0.486,-0.025]); "
    "it is a mixed/negative result. On 281 human-audited yes/no rows, label-preserving review-borne prompt injection "
    "drops Qwen's clean accuracy from 84.0% to 12.5% under direct attacks (85.2% clean-correct flip); a hardened "
    "evidence-isolation prompt improves clean accuracy to 89.0% but direct-attack accuracy is still 54.4%, whereas ten "
    "cross-encoder judges average 74.4% clean and 74.1% under three instruction attacks (0.5% flip) and adversarially "
    "fine-tuned BERT/RoBERTa achieve 0% flip. Finally, a QLoRA+ORPO single-pass repair policy trained on 248 preference "
    "pairs from 119 claims (B held out); with stopping at the first complete JSON it produces strict single JSON for "
    "50/50 B claims and changes 33 claims (2 drift-guard violations). A new blind audit of the 33 changed outputs shows "
    "human strict support dropping from 56.0% to 46.0% (-10.0pp; 1 fix, 6 breaks; McNemar p=0.125), with strict-yes-and-"
    "preserved also 46.0% (changed-output preservation 97.0%); a four-model Bailian judge panel (DeepSeek-v4.1-flash, "
    "qwen-plus, Kimi-k3.1-pro, qwen3.8-flash) also finds no significant support-rate gain (qwen-plus +2pp, 2 gains/1 loss; all paired p=1.0). Only the 10-CE automatic proxy is "
    "slightly positive (+0.025), and it shares the selector's source; the single-pass ORPO policy is therefore a "
    "negative result and does not supersede Rerank-Repair. In a P2 multi-view selective audit (local Qwen, 3C RoBERTa, 10 CE mean, and a three-model Bailian panel), a stacker calibrated on A (250 rows) reaches on B exact accuracy 0.792 vs. 0.576 for Qwen (+0.216; 95% CI [+0.076,+0.352]), strict kappa 0.656, lenient kappa 0.850 and partial recall 0.864, and on 92 fresh rows exact accuracy 0.837 vs. 0.793 (+0.044; CI [-0.067,+0.160]) and strict kappa 0.584; at 50% coverage risk-coverage exact accuracy is 0.840 (B) and 0.978 (fresh). However, the Bailian binary view alone has higher strict accuracy (B 0.892/kappa 0.784; fresh 0.880/kappa 0.596), and the fresh gain is not significant and is class-imbalanced, so this is an escalation/selective-audit signal rather than a SOTA result. We therefore recommend a "
    "two-judge protocol, citation augmentation instead of replacement, and claim-drift "
    "monitoring. We further pre-registered an independent Fresh2 confirmation corpus built from never-used reviews "
    "(72 reports / 1,728 reviews / 685 cited claims; 100 claims x 5 versions = 500 rows) with two blind annotators. "
    "The primary endpoint was not confirmed: p2_stack vs. Qwen exact accuracy Delta=+0.042 (95% CI [-0.038,+0.122]); "
    "under the second annotator Delta=-0.042 [-0.130,+0.042] and the stacker's strict/exact scores were significantly "
    "below the Bailian binary judge and Qwen strict. Inter-annotator agreement was strict kappa 0.646 / lenient kappa 0.954 "
    "on Fresh2 (A/B 100-claim second annotator strict kappa 0.796 / lenient kappa 0.847). A full 169-claim census gives original strict/lenient "
    "support of 59.8%/94.1% (P1 29.6%/68.6%, P2 24.9%/71.6%). Under the same automatic Qwen judge, a direct closed-model "
    "baseline reached 93.7-95.2% support vs. 76.5% for the local pipeline (non-human, different inputs, unpaired claims). A pre-registered blind human audit of 160 matched claims (40 packs x 4 sources; two annotators) confirmed the gap: human strict support was 75.0% for the local pipeline vs. 97.5-100% for the baselines (delta -24.2pp, 95% CI [-38.3,-10.8]; second annotator delta -18.3pp [-32.5,-5.0]), while lenient support was 92.5% vs. 100% (n.s.) and inter-annotator exact agreement was 0.956 (strict kappa 0.697)."
)
EN_KEYWORDS = ("Trustworthy VoC; Aspect-based sentiment analysis; Claim attribution; "
               "Evidence grounding; Large language models")


def set_cn_font(run, size: float, bold: bool = False, italic: bool = False,
                mono: bool = False, color: RGBColor | None = None):
    run.font.name = "Consolas" if mono else "Times New Roman"
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:eastAsia"), "宋体")
    rfonts.set(qn("w:ascii"), "Times New Roman")
    rfonts.set(qn("w:hAnsi"), "Times New Roman")
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    if color is not None:
        run.font.color.rgb = color


def shade(cell, fill: str):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tcPr.append(shd)


def add_inline(p, node, size=BODY_PT, bold=False):
    if isinstance(node, NavigableString):
        text = str(node)
        if text.strip() or text == " ":
            run = p.add_run(text)
            set_cn_font(run, size, bold=bold)
        return
    if not isinstance(node, Tag):
        return
    name = node.name.lower()
    if name in ("strong", "b"):
        for c in node.children:
            add_inline(p, c, size, bold=True)
    elif name in ("em", "i"):
        for c in node.children:
            run = None
            text = c.get_text() if isinstance(c, Tag) else str(c)
            run = p.add_run(text)
            set_cn_font(run, size, bold=bold, italic=True)
    elif name == "code":
        run = p.add_run(node.get_text())
        set_cn_font(run, size - 0.5, bold=bold, mono=True)
    elif name == "a":
        run = p.add_run(node.get_text())
        set_cn_font(run, size, bold=bold)
    elif name == "br":
        p.add_run().add_break()
    else:
        for c in node.children:
            add_inline(p, c, size, bold)


def body_p(doc, node, indent=True, size=BODY_PT, align=WD_ALIGN_PARAGRAPH.JUSTIFY):
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.2
    p.paragraph_format.space_after = Pt(3)
    if indent:
        p.paragraph_format.first_line_indent = Cm(0.74)
    text = node.get_text(strip=True)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT if text.endswith("：") or len(text) < 45 else align
    add_inline(p, node, size=size)
    return p


def heading(doc, text, level=1):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(12 if level == 1 else 8)
    p.paragraph_format.space_after = Pt(4)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run = p.add_run(text)
    size = 14 if level == 1 else (12 if level == 2 else 11)
    set_cn_font(run, size, bold=True)
    return p


def caption(doc, text, size=9):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(3)
    run = p.add_run(text)
    set_cn_font(run, size, bold=True)
    return p


def add_table(doc, html_table: Tag, num: int, section: str, cap_text: str | None = None):
    clean = re.sub(r"^\d+(\.\d+)*\s*", "", section).strip()
    cap = caption(doc, cap_text or f"表 {num}  {clean}")
    cap.paragraph_format.keep_with_next = True
    rows = []
    for tr in html_table.find_all("tr"):
        cells = tr.find_all(["th", "td"])
        if cells:
            rows.append(cells)
    if not rows:
        return
    ncol = max(len(r) for r in rows)
    table = doc.add_table(rows=len(rows), cols=ncol)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    for i, cells in enumerate(rows):
        for j in range(ncol):
            cell = table.cell(i, j)
            cell.text = ""
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(0)
            if j < len(cells):
                add_inline(p, cells[j], size=TABLE_PT, bold=(i == 0))
            if i == 0:
                shade(cell, "E7E7E7")
    for row in table.rows[:-1]:
        for cell in row.cells:
            for p in cell.paragraphs:
                p.paragraph_format.keep_with_next = True
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def add_page_number(paragraph):
    run = paragraph.add_run()
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE")
    r = OxmlElement("w:r")
    t = OxmlElement("w:t")
    t.text = "1"
    r.append(t)
    fld.append(r)
    paragraph._p.append(fld)


def parse_bib() -> list[str]:
    if not BIB.exists():
        return []
    text = BIB.read_text(encoding="utf-8")
    entries = re.findall(r"@\w+\{([^,]+),(.*?)\n\}", text, re.S)
    out = []
    for _, body in entries:
        def field(name):
            m = re.search(rf"{name}\s*=\s*[\{{\"](.+?)[\}}\"],", body, re.S)
            return re.sub(r"[{}]", "", m.group(1)).strip() if m else ""
        title = field("title")
        author = field("author")
        year = field("year")
        venue = field("booktitle") or field("journal") or field("publisher")
        if not title:
            continue
        author = "；".join(a.strip() for a in author.split(" and ") if a.strip())
        item = f"{author}. {title}."
        if venue:
            item += f" {venue},"
        item += f" {year}."
        out.append(re.sub(r"\s+", " ", item))
    return out


def add_list(doc, node: Tag, ordered: bool = False, indent: float = 0.0):
    items = node.find_all("li", recursive=False)
    for idx, li in enumerate(items, 1):
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(0.74 + indent)
        p.paragraph_format.first_line_indent = Cm(-0.74) if ordered else Cm(-0.40)
        p.paragraph_format.line_spacing = 1.2
        p.paragraph_format.space_after = Pt(2)
        run = p.add_run(f"{idx}. " if ordered else "•  ")
        set_cn_font(run, BODY_PT)
        for c in li.children:
            if isinstance(c, Tag) and c.name in ("ul", "ol"):
                continue
            add_inline(p, c, size=BODY_PT)
        for sub in li.find_all(["ul", "ol"], recursive=False):
            add_list(doc, sub, ordered=(sub.name == "ol"), indent=indent + 0.6)


def main() -> None:
    md_text = MD.read_text(encoding="utf-8")
    # Insert a blank line before a list block when the previous line is not a list.
    raw = md_text.splitlines()
    fixed = []
    item_re = re.compile(r"^\s*([-*]|\d+\.)\s+")
    for line in raw:
        # Normalise 1-3 space indentation of nested list items to 4 spaces.
        line = re.sub(r"^( {1,3})([-*]|\d+\.)\s+", lambda m: "    " + m.group(2) + " ", line)
        if item_re.match(line):
            prev = fixed[-1] if fixed else ""
            if prev.strip() and not item_re.match(prev):
                fixed.append("")
        fixed.append(line)
    md_text = "\n".join(fixed)
    html = markdown.markdown(md_text, extensions=["tables", "fenced_code", "sane_lists"])
    soup = BeautifulSoup(html, "html.parser")

    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.top_margin = sec.bottom_margin = Cm(2.5)
    sec.left_margin = sec.right_margin = Cm(2.5)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(BODY_PT)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    normal.paragraph_format.line_spacing = 1.2
    normal.paragraph_format.space_after = Pt(0)

    # Header / footer
    hp = sec.header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    hr = hp.add_run(HEADER_TEXT)
    set_cn_font(hr, 9, color=RGBColor(0x66, 0x66, 0x66))
    fp = sec.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = fp.add_run("第 ")
    set_cn_font(r, 9, color=RGBColor(0x66, 0x66, 0x66))
    add_page_number(fp)
    r = fp.add_run(" 页")
    set_cn_font(r, 9, color=RGBColor(0x66, 0x66, 0x66))

    # Title / authors
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(6)
    run = p.add_run(TITLE)
    set_cn_font(run, 18, bold=True)
    for txt, size in [(AUTHORS, 10.5), (AFFIL, 9)]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(2)
        run = p.add_run(txt)
        set_cn_font(run, size)

    table_no = 0
    section = "方法"
    in_abstract = False
    skip_first_h1 = True
    pending_caption = None

    for child in soup.children:
        if not isinstance(child, Tag):
            continue
        name = child.name.lower()
        if name == "h1":
            if skip_first_h1:
                skip_first_h1 = False
                continue
            heading(doc, child.get_text(strip=True), 1)
        elif name == "h2":
            text = child.get_text(strip=True)
            section = text
            in_abstract = text == "摘要"
            if in_abstract:
                heading(doc, "摘要", 1)
            else:
                heading(doc, text, 1)
        elif name == "h3":
            text = child.get_text(strip=True)
            section = text
            heading(doc, text, 2)
        elif name == "h4":
            heading(doc, child.get_text(strip=True), 3)
        elif name == "p":
            txt = child.get_text(strip=True)
            if not txt:
                continue
            if in_abstract:
                body_p(doc, child, indent=False, size=ABSTRACT_PT)
                if txt.startswith("关键词"):
                    # English abstract after Chinese keywords
                    heading(doc, "Abstract", 2)
                    p = doc.add_paragraph()
                    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                    p.paragraph_format.line_spacing = 1.2
                    run = p.add_run(EN_ABSTRACT)
                    set_cn_font(run, ABSTRACT_PT)
                    p = doc.add_paragraph()
                    p.paragraph_format.space_before = Pt(3)
                    run = p.add_run("Keywords: ")
                    set_cn_font(run, ABSTRACT_PT, bold=True)
                    run = p.add_run(EN_KEYWORDS)
                    set_cn_font(run, ABSTRACT_PT)
            else:
                # A bold paragraph starting with "表 " is a table caption; hold it
                # until the next table so the table gets a specific caption instead
                # of the generic section heading.
                strong = child.find("strong")
                if strong and txt.startswith("表 ") and len(txt) < 120:
                    pending_caption = txt
                    continue
                body_p(doc, child)
        elif name in ("ul", "ol"):
            add_list(doc, child, ordered=(name == "ol"))
        elif name == "blockquote":
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run("《自然语言处理》课程期末工程项目报告")
            set_cn_font(run, 9, italic=True, color=RGBColor(0x66, 0x66, 0x66))
        elif name == "table":
            table_no += 1
            add_table(doc, child, table_no, section, pending_caption)
            pending_caption = None
        elif name == "pre":
            p = doc.add_paragraph()
            run = p.add_run(child.get_text())
            set_cn_font(run, 8.5, mono=True)
        elif name == "hr":
            doc.add_page_break()

    # References
    doc.add_page_break()
    heading(doc, "参考文献", 1)
    refs = parse_bib()
    for i, ref in enumerate(refs, 1):
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(0.74)
        p.paragraph_format.first_line_indent = Cm(-0.74)
        p.paragraph_format.line_spacing = 1.1
        p.paragraph_format.space_after = Pt(1)
        run = p.add_run(f"[{i}] {ref}")
        set_cn_font(run, 9)

    # Appendix: figures
    doc.add_page_break()
    heading(doc, "附录 D 图表", 1)
    figs = [
        ("fig1_doc_sentiment.png", "图 1 文档级情感分类"),
        ("fig2_asap_per_aspect_f1.png", "图 2 ASAP 各方面 F1"),
        ("fig3_report_attribution.png", "图 3 引用支持率修复前后"),
        ("fig4_polarity_confusion.png", "图 4 极性混淆矩阵"),
        ("fig5_operating_points.png", "图 5 验证器操作点"),
        ("fig7_faithful_repair.png", "图 7 claim 修复的因果分解"),
        ("fig_gpu_judge_robustness.png", "图 8 GPU judge 稳健性：人审一致性与 CRA 敏感性"),
        ("fig_checklist_stack.png", "图 9 Checklist / 多视图校准：B 外部 judge 对比与选择性审计"),
    ]
    for idx, (fname, cap) in enumerate(figs):
        path = FIG_DIR / fname
        if not path.exists():
            continue
        if idx > 0 and idx % 2 == 0:
            doc.add_page_break()
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run().add_picture(str(path), width=Cm(15.5))
        caption(doc, cap, size=9)

    # Appendix: course requirement mapping
    doc.add_page_break()
    heading(doc, "附录 E 课程要求对照", 1)
    mapping = [
        ["课程要求", "对应位置"],
        ["NLP 任务", "第 3 节问题定义；第 5 节方法"],
        ["问题定义", "第 1 节引言；第 3 节"],
        ["数据集选择与处理", "第 4 节"],
        ["模型设计与实现", "第 5 节"],
        ["实验结果", "第 7 节"],
        ["LLM / agents", "第 5 节流水线；第 7.4 节跨模型判官"],
        ["团队分工", "第 10 节"],
    ]
    table = doc.add_table(rows=len(mapping), cols=2)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(mapping):
        for j, val in enumerate(row):
            cell = table.cell(i, j)
            cell.text = ""
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            run = p.add_run(val)
            set_cn_font(run, 9.5, bold=(i == 0))
            if i == 0:
                shade(cell, "E7E7E7")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT)
    print(f"wrote {OUT}; tables={table_no}; refs={len(refs)}")


if __name__ == "__main__":
    main()
