"""Public reproducibility check: verify headline numbers from committed result JSONs.

No raw reviews / model weights are needed: every number below is recomputable
from small aggregated JSON files in this repository.  Pair this with
docs/NUMBERS.md (canonical numbers).

Run:
  python scripts/145_verify_headline_numbers.py
Exit code 0 iff every check matches the expected rounded value.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# (file, json_path, expected)
# Floats are compared after rounding to 4 decimals; ints/bools exactly.
CHECKS: list[tuple[str, list, object]] = [
    # --- 1. document-level sentiment ---
    ("results/exp_bert.json", ["test", "macro_f1"], 0.9420),
    ("results/exp_tfidf.json", ["test", "macro_f1"], 0.9336),
    ("results/exp_llm_zero_shot.json", ["macro_f1"], 0.8847),
    ("results/exp_llm_few_shot.json", ["macro_f1"], 0.8827),
    # --- 2. ASAP aspect-level ---
    ("results/eval_absa_asap_full.json", ["aspect", "f1"], 0.6627),
    ("results/eval_absa_asap_full.json", ["polarity_accuracy_on_matched"], 0.6960),
    ("results/eval_absa_asap_full.json", ["triple", "loose_f1"], 0.4612),
    ("results/eval_absa_asap_single_pass.json", ["aspect", "f1"], 0.6648),
    ("results/repair_yield.json", ["initial_triples"], 23150),
    ("results/repair_yield.json", ["final_triples"], 22775),
    ("results/repair_yield.json", ["net_correct_change"], -27),
    # --- 3. report 2x2 / claim repair ---
    ("results/faithfulness_eval.json", ["summary", "unverified_cited", "attribution_support_rate"], 0.7024),
    ("results/faithfulness_eval.json", ["summary", "verified_cited", "attribution_support_rate"], 0.7529),
    ("results/report_repair_unverified_cited.json",
     ["summary", "after", "__total__", "attribution_rate"], 0.7857),
    ("results/report_repair_eval.json", ["summary", "after", "__total__", "attribution_rate"], 0.7882),
    # --- 4. faithful repair causal decomposition ---
    ("results/faithful_repair_bert.json", ["stats", "llm", "original", "rate"], 0.7278),
    ("results/faithful_repair_bert.json", ["stats", "llm", "ce_recite", "rate"], 0.4379),
    ("results/faithful_repair_bert.json", ["stats", "ce", "original", "rate"], 0.7870),
    ("results/faithful_repair_bert.json", ["stats", "ce", "ce_recite", "rate"], 0.9172),
    ("results/faithful_repair_bert.json", ["stats", "agreement", "original"], 0.1026),
    ("results/citation_set_repair.json", ["stats", "llm", "ce_add", "rate"], 0.7456),
    # --- 4b. human audit A ---
    ("research/cra_pilot/results/human_audit_results.json",
     ["judge_vs_human", "all", "qwen", "strict", "kappa"], 0.4227),
    ("research/cra_pilot/results/human_audit_results.json",
     ["judge_vs_human", "all", "roberta", "lenient", "kappa"], 0.3643),
    ("research/cra_pilot/results/human_audit_results.json", ["p4_fix", "human_strict", "rate"], 0.0),
    # --- 4e. merged A+B audit ---
    ("results/gpu_upgrade/audit_b_results.json",
     ["merged", "judge_vs_human", "all", "qwen", "strict", "kappa"], 0.5189),
    ("results/gpu_upgrade/audit_b_results.json",
     ["merged", "judge_vs_human", "all", "roberta", "lenient", "kappa"], 0.3992),
    # --- 4c/4d. judge robustness & 3C ---
    ("results/gpu_upgrade/judge_eval.json",
     ["models", "ensemble_full", "human", "all", "strict", "kappa"], 0.2675),
    ("results/gpu_upgrade/judge_eval.json",
     ["models", "bert_seed42", "human", "all", "strict", "kappa"], 0.3056),
    ("results/gpu_upgrade/partial_judge.json", ["results", "full_roberta", "qwk"], 0.5007),
    ("results/gpu_upgrade/partial_judge.json", ["results", "full_roberta", "partial_recall"], 0.4643),
    ("results/gpu_upgrade/partial_judge_external_b.json", ["metrics", "qwk"], 0.5342),
    ("results/gpu_upgrade/partial_judge_external_b.json", ["metrics", "partial_recall"], 0.6023),
    ("results/gpu_upgrade/partial_judge_external_b.json", ["metrics", "strict", "kappa"], 0.3040),
    # --- 4f. hard-negative verifier C ---
    ("results/gpu_upgrade/c_hardneg_eval.json", ["models", "c_strict_bert", "strict", "kappa"], 0.1267),
    ("results/gpu_upgrade/c_hardneg_eval.json", ["models", "c_lenient_roberta", "lenient", "kappa"], 0.5075),
    # --- 4g. Rerank-Repair audit B ---
    ("results/gpu_upgrade/rerank_repair/rerank_audit_results.json",
     ["selector_metrics", "original", "strict_support", "rate"], 0.56),
    ("results/gpu_upgrade/rerank_repair/rerank_audit_results.json",
     ["selector_metrics", "primary_rerank", "strict_support", "rate"], 0.64),
    ("results/gpu_upgrade/rerank_repair/rerank_audit_results.json",
     ["paired_vs_original", "primary_rerank", "strict", "fixed"], 4),
    ("results/gpu_upgrade/rerank_repair/rerank_audit_results.json",
     ["paired_vs_original", "primary_rerank", "strict", "broken"], 0),
    ("results/gpu_upgrade/rerank_repair/rerank_audit_results.json",
     ["paired_vs_original", "primary_rerank", "strict", "p_exact"], 0.125),
    # --- 4l. fresh Rerank replication ---
    ("results/gpu_upgrade/rerank_repair/fresh_audit_results.json",
     ["overall", "delta_strict_pp"], 2.0),
    ("results/gpu_upgrade/rerank_repair/fresh_audit_results.json", ["overall", "strict_fix"], 3),
    ("results/gpu_upgrade/rerank_repair/fresh_audit_results.json", ["overall", "strict_broken"], 2),
    ("results/gpu_upgrade/rerank_repair/fresh_audit_results.json", ["overall", "mcnemar_p"], 1.0),
    ("results/gpu_upgrade/rerank_repair/fresh_audit_results.json",
     ["combined_B_plus_fresh", "delta_strict_pp"], 5.0),
    ("results/gpu_upgrade/rerank_repair/fresh_audit_results.json",
     ["combined_B_plus_fresh", "mcnemar_p"], 0.1797),
    ("results/gpu_upgrade/rerank_repair/fresh_audit_results.json",
     ["by_action_changed", "ce_add", "original_strict"], 11),
    ("results/gpu_upgrade/rerank_repair/fresh_audit_results.json",
     ["by_action_changed", "ce_add", "primary_strict"], 14),
    # --- 4h/4i. LoRA judge & injection ---
    ("results/gpu_upgrade/lora_judge/lora_judge_eval.json", ["A_oof_metrics", "qwk"], 0.5461),
    ("results/gpu_upgrade/lora_judge/lora_judge_eval.json", ["B_external_metrics", "qwk"], 0.5236),
    ("results/gpu_upgrade/lora_judge/lora_judge_eval.json",
     ["B_external_metrics", "strict", "kappa"], 0.3410),
    ("results/gpu_upgrade/lora_judge/lora_judge_eval.json",
     ["B_external_metrics", "partial_recall"], 0.6705),
    ("results/gpu_upgrade/injection_robust/injection_analysis.json", ["summary", 0, "clean_acc"], 0.8399),
    ("results/gpu_upgrade/injection_robust/injection_analysis.json", ["summary", 0, "direct_acc"], 0.1246),
    ("results/gpu_upgrade/injection_robust/injection_analysis.json", ["summary", 1, "clean_acc"], 0.8897),
    ("results/gpu_upgrade/injection_robust/injection_analysis.json", ["summary", 1, "direct_acc"], 0.5445),
    ("results/gpu_upgrade/injection_robust/injection_analysis.json", ["summary", 4, "clean_acc"], 0.7438),
    ("results/gpu_upgrade/injection_robust/injection_analysis.json", ["summary", 4, "direct_acc"], 0.7331),
    # --- 4k. ORPO v2 ---
    ("results/gpu_upgrade/dpo_repair/orpo_v2_analysis.json",
     ["human_audit", "overall", "original_strict_rate"], 0.56),
    ("results/gpu_upgrade/dpo_repair/orpo_v2_analysis.json",
     ["human_audit", "overall", "orpo_strict_rate"], 0.46),
    ("results/gpu_upgrade/dpo_repair/orpo_v2_analysis.json",
     ["human_audit", "overall", "delta_strict_pp"], -10.0),
    ("results/gpu_upgrade/dpo_repair/orpo_v2_analysis.json",
     ["human_audit", "changed_only", "delta_strict_pp"], -15.2),
    ("results/gpu_upgrade/dpo_repair/orpo_v2_analysis.json",
     ["bailian_panel", "qwen-plus", "original_supported_rate"], 0.70),
    ("results/gpu_upgrade/dpo_repair/orpo_v2_analysis.json",
     ["bailian_panel", "qwen-plus", "generated_supported_rate"], 0.72),
    ("results/gpu_upgrade/dpo_repair/orpo_v2_analysis.json",
     ["bailian_panel", "deepseek-v4.1-flash-1214", "generated_supported_rate"], 0.38),
    # --- 4m. P2 multi-view selective audit ---
    ("results/gpu_upgrade/selective_audit/p2_selective_audit_eval.json",
     ["metrics", "B", "p2_stack", "exact_accuracy"], 0.792),
    ("results/gpu_upgrade/selective_audit/p2_selective_audit_eval.json",
     ["metrics", "B", "p2_stack", "strict_kappa"], 0.6565),
    ("results/gpu_upgrade/selective_audit/p2_selective_audit_eval.json",
     ["metrics", "B", "p2_stack", "lenient_kappa"], 0.8498),
    ("results/gpu_upgrade/selective_audit/p2_selective_audit_eval.json",
     ["metrics", "B", "qwen_binary", "exact_accuracy"], 0.576),
    ("results/gpu_upgrade/selective_audit/p2_selective_audit_eval.json",
     ["metrics", "B", "bailian_binary", "strict_acc"], 0.892),
    ("results/gpu_upgrade/selective_audit/p2_selective_audit_eval.json",
     ["metrics", "fresh", "p2_stack", "exact_accuracy"], 0.837),
    ("results/gpu_upgrade/selective_audit/p2_selective_audit_eval.json",
     ["metrics", "fresh", "p2_stack", "strict_kappa"], 0.5842),
    ("results/gpu_upgrade/selective_audit/p2_selective_audit_eval.json",
     ["paired_vs_qwen", "B", "p2_stack", "delta_exact_acc", "point"], 0.216),
    ("results/gpu_upgrade/selective_audit/p2_selective_audit_eval.json",
     ["paired_vs_qwen", "B", "p2_stack", "delta_exact_acc", "ci95", 0], 0.076),
    ("results/gpu_upgrade/selective_audit/p2_selective_audit_eval.json",
     ["paired_vs_qwen", "B", "p2_stack", "delta_exact_acc", "ci95", 1], 0.352),
    ("results/gpu_upgrade/selective_audit/p2_selective_audit_eval.json",
     ["paired_vs_qwen", "fresh", "p2_stack", "delta_exact_acc", "point"], 0.0435),
    ("results/gpu_upgrade/selective_audit/p2_selective_audit_eval.json",
     ["paired_vs_qwen", "fresh", "p2_stack", "delta_exact_acc", "ci95", 0], -0.0667),
    ("results/gpu_upgrade/selective_audit/p2_selective_audit_eval.json",
     ["paired_vs_qwen", "fresh", "p2_stack", "delta_exact_acc", "ci95", 1], 0.1596),
    ("results/gpu_upgrade/selective_audit/p2_selective_audit_eval.json",
     ["risk_coverage", "B", "p2_stack", "curve", 0, "exact_accuracy"], 0.84),
    ("results/gpu_upgrade/selective_audit/p2_selective_audit_eval.json",
     ["risk_coverage", "fresh", "p2_stack", "curve", 0, "exact_accuracy"], 0.9783),
]

def get_path(obj, path):
    cur = obj
    for key in path:
        cur = cur[key]
    return cur


def compare(val, expected):
    if isinstance(expected, bool):
        return bool(val) == expected, bool(val)
    if isinstance(expected, int):
        return int(round(float(val))) == expected, int(round(float(val)))
    got = round(float(val), 4)
    return abs(got - expected) < 1e-9, got


def main() -> int:
    fails = 0
    for rel, path, expected in CHECKS:
        p = ROOT / rel
        if not p.exists():
            print(f"FAIL missing file: {rel}")
            fails += 1
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            val = get_path(data, path)
            ok, shown = compare(val, expected)
        except Exception as exc:  # noqa: BLE001
            print(f"FAIL {rel} {'.'.join(map(str, path))}: {exc}")
            fails += 1
            continue
        status = "PASS" if ok else "FAIL"
        if not ok:
            fails += 1
        print(f"{status} {rel} :: {'.'.join(map(str, path))} = {shown} (expected {expected})")

    # Optional Fresh2 checks are added once results/fresh2/fresh2_eval.json exists.
    f2 = ROOT / "results/fresh2/fresh2_eval.json"
    if f2.exists():
        try:
            d = json.loads(f2.read_text(encoding="utf-8"))
            h1 = d["H1_primary"]["delta_exact_acc"]
            print(f"INFO fresh2 H1 point={h1['point']} ci={h1['ci95']} "
                  f"significant={d['H1_primary']['significant_ci_excludes_zero']}")
        except Exception as exc:  # noqa: BLE001
            print(f"INFO fresh2 eval present but unreadable: {exc}")

    print(f"\n{len(CHECKS) - fails}/{len(CHECKS)} checks passed; failures={fails}")
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
