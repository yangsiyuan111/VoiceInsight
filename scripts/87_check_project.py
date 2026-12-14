"""Quick post-build consistency check for the GPU-upgraded deliverables."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT_MD = ROOT / "docs/REPORT_DRAFT.md"
REPORT_PDF = ROOT / "docs/report_ccf.pdf"
SLIDES = ROOT / "docs/slides.pptx"
FIG = ROOT / "docs/figures/fig_gpu_judge_robustness.png"
FIG2 = ROOT / "docs/figures/fig_checklist_stack.png"
NUMBERS = ROOT / "docs/NUMBERS.md"
QA = ROOT / "docs/QA_CHEATSHEET.md"
EVAL = ROOT / "results/gpu_upgrade/judge_eval.json"


def main() -> None:
    md = REPORT_MD.read_text(encoding="utf-8")
    placeholders = re.findall(r"\{\{[^}]+\}\}", md)
    print("report placeholders left:", placeholders)
    print("has 7.6:", "### 7.6 Judge 稳健性" in md)
    print("has table 9:", "**表 9 Judge 稳健性" in md)
    print("has figure 8 ref:", "图 8" in md)
    print("numbers 4c:", "## 4c." in NUMBERS.read_text(encoding="utf-8"))
    print("numbers 4d:", "## 4d." in NUMBERS.read_text(encoding="utf-8"))
    print("numbers 4e:", "## 4e." in NUMBERS.read_text(encoding="utf-8"))
    print("numbers 4f:", "## 4f." in NUMBERS.read_text(encoding="utf-8"))
    print("numbers 4g:", "## 4g." in NUMBERS.read_text(encoding="utf-8"))
    print("numbers 4h:", "## 4h." in NUMBERS.read_text(encoding="utf-8"))
    print("QA 19:", "（19 题）" in QA.read_text(encoding="utf-8"))
    print("has 7.7:", "### 7.7 部分感知" in md)
    print("has table 10:", "**表 10 部分感知" in md)
    print("has 7.8:", "### 7.8 第二批人审" in md)
    print("has table 11:", "**表 11 人审支持率" in md)
    print("has 7.9:", "### 7.9 C" in md)
    print("has table 13:", "**表 13 C" in md)
    print("has 7.10 checklist:", "### 7.10 Checklist" in md)
    print("has table 14:", "**表 14 Checklist" in md)
    print("has table 15:", "**表 15 Checklist" in md)
    print("per-version json:", (ROOT / "results/gpu_upgrade/checklist_stack/checklist_stack_per_version.json").exists())
    print("per-version doc:", (ROOT / "research/gpu_upgrade/docs/CHECKLIST_STACK_PER_VERSION.md").exists())
    print("has 7.11 rerank:", "### 7.11 Rerank-Repair" in md)
    print("has table 16:", "**表 16 Rerank-Repair" in md)
    print("rerank audit json:", (ROOT / "results/gpu_upgrade/rerank_repair/rerank_audit_results.json").exists())
    print("rerank audit doc:", (ROOT / "research/gpu_upgrade/docs/RERANK_REPAIR_AUDIT.md").exists())
    print("has 7.12 error:", "### 7.12 错误分析" in md)
    print("has 7.13 cost:", "### 7.13 成本" in md)
    print("figure exists:", FIG.exists(), "checklist fig:", FIG2.exists())
    if EVAL.exists():
        d = json.loads(EVAL.read_text(encoding="utf-8"))["models"]
        print("models evaluated:", len([k for k in d if not k.startswith("ensemble")]))
        print("ensembles:", [k for k in d if k.startswith("ensemble")])
    try:
        import fitz
        print("report pages:", fitz.open(REPORT_PDF).page_count)
    except Exception as e:  # noqa: BLE001
        print("report pages: error", e)
    try:
        from pptx import Presentation
        print("slides:", len(Presentation(SLIDES).slides))
    except Exception as e:  # noqa: BLE001
        print("slides: error", e)


if __name__ == "__main__":
    main()
