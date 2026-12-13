"""Render docs/REPORT_DRAFT.md to a styled HTML file (for docx/pdf export)."""
from __future__ import annotations

import base64
import sys
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]
md_text = (ROOT / "docs" / "REPORT_DRAFT.md").read_text(encoding="utf-8")
body = markdown.markdown(md_text, extensions=["tables", "fenced_code", "toc", "sane_lists"])
body = body.replace("<table>", '<table border="1" cellspacing="0" cellpadding="3">')

figs = ""
for name, title in [("fig1_doc_sentiment.png", "图 1 文档级情感分类"),
                    ("fig2_asap_per_aspect_f1.png", "图 2 ASAP 各方面 F1"),
                    ("fig3_report_attribution.png", "图 3 引用支持率修复前后"),
                    ("fig4_polarity_confusion.png", "图 4 极性混淆矩阵"),
                    ("fig5_operating_points.png", "图 5 验证器操作点"),
                    ("fig7_faithful_repair.png", "图 7 claim 修复的因果分解")]:
    p = ROOT / "docs" / "figures" / name
    if p.exists():
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        figs += (f'<figure><img src="data:image/png;base64,{b64}" '
                 f'style="width:90%"><figcaption>{title}</figcaption></figure>')

css = """
@page { size: A4; margin: 2.2cm 2.0cm; }
body { font-family: "Noto Serif CJK SC", "SimSun", serif; font-size: 11pt; line-height: 1.75; color:#111; }
h1 { font-size: 18pt; text-align:center; margin: 0 0 6pt 0; }
h2 { font-size: 14pt; margin: 16pt 0 6pt 0; border-bottom: 1px solid #ccc; padding-bottom: 2pt; }
h3 { font-size: 12pt; margin: 12pt 0 4pt 0; page-break-after: avoid; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0; font-size: 8pt; table-layout: fixed; page-break-inside: avoid; }
th, td { border: 1px solid #999; padding: 2pt 3pt; word-wrap: break-word; overflow-wrap: anywhere; }
th { background:#eee; }
thead { display: table-header-group; }
code, pre { font-family: Consolas, monospace; font-size: 9pt; background:#f6f6f6; }
pre { padding: 6pt; border:1px solid #ddd; white-space:pre-wrap; }
figure { text-align:center; margin: 10pt 0; page-break-inside: avoid; }
figcaption { font-size: 9.5pt; color:#444; }
"""

html = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>VoiceInsight 期末报告</title>
<style>{css}</style></head><body>
{body}
<h2>附录 D：图表</h2>
{figs}
</body></html>"""
out = ROOT / "docs" / "report.html"
out.write_text(html, encoding="utf-8")
print("wrote", out, len(html), "chars")
