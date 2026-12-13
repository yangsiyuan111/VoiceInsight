"""Compile all result JSONs into docs/RESULTS.md tables."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DOCS, RESULTS

CONFIGS = ["single_pass", "verify_only", "evidence_only", "full"]
CONFIG_ZH = {"single_pass": "单次抽取（无验证）", "verify_only": "抽取+验证（不修复）",
             "evidence_only": "仅证据子串检查+修复", "full": "抽取+验证+修复（完整）"}


def load(name: str):
    p = RESULTS / name
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def fmt(x, nd=4):
    return "-" if x is None else f"{x:.{nd}f}"


def main() -> None:
    lines = ["# 实验结果汇总（自动生成）", ""]

    lines += ["## 1. 文档级情感分类（冻结测试集）", "",
              "| 方法 | 评测集 | Accuracy | Macro-F1 | 说明 |", "|---|---|---|---|---|"]
    tf = load("exp_tfidf.json")
    if tf:
        lines.append(f"| TF-IDF 字符 n-gram + LR | test 9,403 | {fmt(tf['test']['accuracy'])} | "
                     f"**{fmt(tf['test']['macro_f1'])}** | CPU，秒级 |")
        lines.append(f"| TF-IDF 同上 | 2k 子集 | {fmt(tf['test_llm_2000']['accuracy'])} | "
                     f"{fmt(tf['test_llm_2000']['macro_f1'])} | 与 LLM 同集对比 |")
    for f, name in [("exp_llm_zero_shot.json", "Qwen3-8B zero-shot"),
                    ("exp_llm_few_shot.json", "Qwen3-8B few-shot (k=6)")]:
        d = load(f)
        if d:
            lines.append(f"| {name} | 2k 子集 | {fmt(d['accuracy'])} | {fmt(d['macro_f1'])} | "
                         f"本地 vLLM，invalid={d.get('invalid_rate', 0):.3f} |")
    b = load("exp_bert.json")
    if b:
        lines.append(f"| BERT-base-chinese 微调 | test 9,403 | {fmt(b['test']['accuracy'])} | "
                     f"{fmt(b['test']['macro_f1'])} | CPU，{b.get('train_sample')} 条训练样本 |")
        lines.append(f"| BERT 同上 | 2k 子集 | {fmt(b['test_llm_2000']['accuracy'])} | "
                     f"{fmt(b['test_llm_2000']['macro_f1'])} | 同上 |")
    else:
        lines.append("| BERT-base-chinese 微调 | — | — | 训练中 | CPU 训练，完成后补入 |")

    lines += ["", "## 2. 方面级抽取（ASAP test, n=4,940，人工标注）", "",
              "| 配置 | 方面 P | 方面 R | 方面 F1 | 极性准确率 | 三元组宽松 F1 | 证据合法率 |",
              "|---|---|---|---|---|---|---|"]
    for cfg in CONFIGS:
        d = load(f"eval_absa_asap_{cfg}.json")
        if not d:
            lines.append(f"| {CONFIG_ZH[cfg]} | 运行中 | | | | | |")
            continue
        lines.append(f"| {CONFIG_ZH[cfg]} | {fmt(d['aspect']['precision'])} | "
                     f"{fmt(d['aspect']['recall'])} | **{fmt(d['aspect']['f1'])}** | "
                     f"{fmt(d['polarity_accuracy_on_matched'])} | {fmt(d['triple']['loose_f1'])} | "
                     f"{fmt(d['evidence_substring_validity_rate'])} |")

    lines += ["", "## 3. 报告忠实性（电商 5 品类 × 100 条）", ""]
    fa = load("faithfulness_eval.json")
    if fa:
        lines += ["| 条件 | claims | Grounded rate | Citation rate | 引用 id 合法率 | Attribution 支持率 |",
                  "|---|---|---|---|---|---|"]
        for cond, s in fa["summary"].items():
            lines.append(f"| {cond} | {s['n_claims']} | {fmt(s['grounded_rate'])} | "
                         f"{fmt(s['citation_rate'])} | {fmt(s['citation_id_valid_rate'])} | "
                         f"{fmt(s['attribution_support_rate'])} |")
    else:
        lines.append("（尚未生成）")

    repair_files = [("verified_cited", "report_repair_eval.json"),
                    ("unverified_cited", "report_repair_unverified_cited.json")]
    for cond, fname in repair_files:
        rr = load(fname)
        if not rr:
            continue
        lines += ["", f"### claim 级核验 + 修复（{cond} 报告）", "",
                  "| 阶段 | claims | Grounded rate | Attribution 支持率 |", "|---|---|---|---|"]
        for phase in ("before", "after"):
            t = rr["summary"][phase]["__total__"]
            lines.append(f"| {phase} | {t['n']} | {fmt(t['grounded_rate'])} | "
                         f"{fmt(t['attribution_rate'])} |")
        fixed = worsened = 0
        for rep in rr["details"]:
            for c in rep["claims"]:
                a0 = c.get("before", {}).get("attribution", False)
                a1 = c.get("after", {}).get("attribution")
                if a1 is None:
                    a1 = a0
                if (not a0) and a1:
                    fixed += 1
                elif a0 and (not a1):
                    worsened += 1
        lines.append(f"\nMcNemar 配对：修复 {fixed} 条，退化 {worsened} 条。")

    lines += ["", "## 4. 计算环境", "",
              "- GPU：NVIDIA RTX 4090 24GB（与实验室 vLLM 服务共享，Qwen3-8B）",
              "- CPU：14 vCPU，54GB RAM",
              "- 模型：Qwen3-8B（vLLM 0.11，max-model-len 8192，关闭 thinking）",
              "- 说明：所有 LLM 推理均走本地 vLLM，无外部 API 调用与费用", ""]

    (DOCS / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
