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
    print("has 7.13 selective audit:", "### 7.13 多视图选择性审计" in md)
    print("has table 20:", "**表 20 多视图选择性审计" in md)
    print("has table 21:", "**表 21 p2_stack" in md)
    print("has 7.14 error:", "### 7.14 错误分析" in md)
    print("has 7.15 cost:", "### 7.15 成本" in md)
    print("has 7.12 deep experiments:", "### 7.12 三个 GPU 深度实验" in md)
    print("has table 17:", "**表 17 3C-Qwen3-LoRA" in md)
    print("has table 18:", "**表 18 评论注入" in md)
    print("has table 19:", "**表 19 ORPO" in md)
    print("numbers 4i:", "## 4i." in NUMBERS.read_text(encoding="utf-8"))
    print("numbers 4j:", "## 4j." in NUMBERS.read_text(encoding="utf-8"))
    print("numbers 4k:", "## 4k." in NUMBERS.read_text(encoding="utf-8"))
    print("numbers 4m:", "## 4m." in NUMBERS.read_text(encoding="utf-8"))
    print("QA 23:", "（23 题）" in QA.read_text(encoding="utf-8"))
    print("lora judge json:", (ROOT / "results/gpu_upgrade/lora_judge/lora_judge_eval.json").exists())
    print("injection json:", (ROOT / "results/gpu_upgrade/injection_robust/injection_analysis.json").exists())
    print("orpo json:", (ROOT / "results/gpu_upgrade/dpo_repair/orpo_analysis.json").exists())
    print("lora doc:", (ROOT / "research/gpu_upgrade/docs/LORA_JUDGE.md").exists())
    print("injection doc:", (ROOT / "research/gpu_upgrade/docs/INJECTION_ROBUST.md").exists())
    print("orpo doc:", (ROOT / "research/gpu_upgrade/docs/ORPO_REPAIR.md").exists())
    print("figure exists:", FIG.exists(), "checklist fig:", FIG2.exists())
    worklog = ROOT / "docs/PROJECT_WORKLOG.md"
    deliverables = ROOT / "docs/FINAL_DELIVERABLES.md"
    log = ROOT / "docs/EXPERIMENT_LOG.md"
    print("worklog exists:", worklog.exists(), "has ledger:", "## 4. 实验总账" in worklog.read_text(encoding="utf-8") if worklog.exists() else False)
    print("deliverables current:", "34 页" in deliverables.read_text(encoding="utf-8") and "24 页" in deliverables.read_text(encoding="utf-8"))
    print("experiment log 12-15:", "## 2026-12-15" in log.read_text(encoding="utf-8"))
    print("numbers updated:", "最后更新：2026-12-17" in NUMBERS.read_text(encoding="utf-8"))
    text_files = list((ROOT / "docs").glob("*.md")) + [ROOT / "README.md"]
    stale = [str(p.relative_to(ROOT)) for p in text_files if "67.1" in p.read_text(encoding="utf-8")]
    print("stale 67.1 in docs:", stale)
    orpo_doc = (ROOT / "research/gpu_upgrade/docs/ORPO_REPAIR.md").read_text(encoding="utf-8")
    print("orpo v2 audit json:", (ROOT / "results/gpu_upgrade/dpo_repair/orpo_audit_results.json").exists())
    print("orpo v2 bailian json:", (ROOT / "results/gpu_upgrade/dpo_repair/orpo_bailian_panel.json").exists())
    print("orpo v2 analysis:", (ROOT / "results/gpu_upgrade/dpo_repair/orpo_v2_analysis.json").exists())
    print("orpo doc v2:", "v2：约束单 JSON 解码" in orpo_doc)
    print("report orpo v2:", "56.0% 降到 46.0%" in md and "百炼独立 judge 面板" in md)
    stale_orpo = []
    for p in text_files:
        t = p.read_text(encoding="utf-8")
        if any(x in t for x in ["没有对 ORPO 新生成", "无新输出人审", "未做新的人审"]):
            stale_orpo.append(str(p.relative_to(ROOT)))
    print("stale ORPO no-audit statements:", stale_orpo)
    fresh_json = ROOT / "results/gpu_upgrade/rerank_repair/fresh_audit_results.json"
    fresh_doc = ROOT / "research/gpu_upgrade/docs/RERANK_REPAIR_FRESH_AUDIT.md"
    print("fresh audit json:", fresh_json.exists(), "doc:", fresh_doc.exists())
    print("report fresh replication:", "新鲜 claim 复验" in md and "39/50 = 78.0%" in md and "40/50 = 80.0%" in md)
    stale_rerank = [str(p.relative_to(ROOT)) for p in text_files
                    if "未在新随机 claim 上复验" in p.read_text(encoding="utf-8")]
    print("stale Rerank no-replication statements:", stale_rerank)
    p2_eval = ROOT / "results/gpu_upgrade/selective_audit/p2_selective_audit_eval.json"
    p2_doc = ROOT / "research/gpu_upgrade/docs/SELECTIVE_AUDIT.md"
    print("p2 eval json:", p2_eval.exists(), "doc:", p2_doc.exists())
    print("report p2:", "### 7.13 多视图选择性审计" in md and "风险–覆盖" in md and "0.792" in md)
    # 2026-12-16: pre-registration, blind audit packages V2, Fresh2 corpus, verification harness
    print("prereg fresh2:", (ROOT / "docs/PREREGISTRATION_FRESH2.md").exists())
    print("audit packages v2 doc:", (ROOT / "docs/AUDIT_PACKAGES_V2.md").exists())
    f2_stats = ROOT / "results/fresh2/fresh2_claims_stats.json"
    if f2_stats.exists():
        s = json.loads(f2_stats.read_text(encoding="utf-8"))
        print("fresh2 corpus: sampled=", s.get("n_sampled"), "claims_all=", s.get("n_claims_all"),
              "p3_valid=", s.get("p3_valid"), "p4_valid=", s.get("p4_valid"))
    print("fresh2 eval json (after labels):", (ROOT / "results/fresh2/fresh2_eval.json").exists())
    print("scripts 136-146:", all((ROOT / f"scripts/{i}_").exists() or bool(list((ROOT / "scripts").glob(f"{i}_*.py")))
                                   for i in range(136, 147)))
    print("tests:", (ROOT / "tests/test_metrics.py").exists(),
          "ci:", (ROOT / ".github/workflows/smoke.yml").exists(),
          "verify script:", (ROOT / "scripts/145_verify_headline_numbers.py").exists())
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
