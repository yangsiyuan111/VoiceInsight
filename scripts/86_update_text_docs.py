"""Update README / Q&A / presenter backup with judge-robustness numbers."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "results/gpu_upgrade/judge_eval.json"
HUMAN = ROOT / "research/cra_pilot/results/human_audit_results.json"
QA = ROOT / "docs/QA_CHEATSHEET.md"
README = ROOT / "README.md"
SCRIPT = ROOT / "docs/PRESENTER_SCRIPT.md"


def f3(x):
    return "—" if x is None else f"{x:.3f}"


def main() -> None:
    data = json.loads(EVAL.read_text(encoding="utf-8"))["models"]
    human = json.loads(HUMAN.read_text(encoding="utf-8"))
    qwen = human["judge_vs_human"]["all"]["qwen"]["strict"]["kappa"]
    bert = [data[n]["human"]["all"]["strict"]["kappa"] for n in
            ["bert_seed42", "bert_seed43", "bert_seed44"] if n in data]
    rob = [data[n]["human"]["all"]["strict"]["kappa"] for n in
           ["roberta_seed42", "roberta_seed43", "roberta_seed44"] if n in data]
    large = data.get("roberta_large_seed42", {}).get("human", {}).get("all", {}).get("strict", {}).get("kappa")
    ens = data.get("ensemble_full", {}).get("human", {}).get("all", {}).get("strict", {}).get("kappa")
    bmin, bmax = (min(bert), max(bert)) if bert else (None, None)
    rmin, rmax = (min(rob), max(rob)) if rob else (None, None)

    qa_text = QA.read_text(encoding="utf-8")
    qa_text = qa_text.replace("（13 题）", "（14 题）")
    if "## 14." not in qa_text:
        block = (
            "## 14. 你们的 judge 只有几个，怎么证明 κ 低不是模型偶然？\n\n"
            "我们训练了 **10 个 cross-encoder**：BERT/RoBERTa 各 3 个种子、"
            "RoBERTa-large 2 个种子、BERT/RoBERTa 硬负样本各 1 个，再加 3 种集成。"
            f"种子间 strict κ 极差：BERT {f3(bmin)}–{f3(bmax)}、"
            f"RoBERTa {f3(rmin)}–{f3(rmax)}；RoBERTa-large {f3(large)}；"
            f"full ensemble {f3(ens)}（Qwen {f3(qwen)}）。"
            "**结论：κ 低不是随机种子造成的，也不是 base 容量不足；"
            "strict/partial 的目标错配仍是主因。** 集成能降低方差，但不能替代人审。\n\n"
        )
        marker = "---\n\n## 不要说的话"
        if marker in qa_text:
            qa_text = qa_text.replace(marker, block + marker)
        else:
            qa_text += "\n" + block
        QA.write_text(qa_text, encoding="utf-8")

    rd = README.read_text(encoding="utf-8")
    if "GPU judge 稳健性" not in rd:
        bullet = (
            "- **GPU judge 稳健性**：训练 10 个 cross-encoder（BERT/RoBERTa 各 3 seeds、"
            "RoBERTa-large 2 seeds、hard-neg 2）+ 3 种集成；"
            f"种子 strict κ 极差 BERT {f3(bmin)}–{f3(bmax)}、RoBERTa {f3(rmin)}–{f3(rmax)}，"
            f"large {f3(large)}，full ensemble {f3(ens)}（Qwen {f3(qwen)}）。"
            "结论：judge 依赖不是 seed noise；strict/partial 仍是主因。详见 "
            "`research/gpu_upgrade/docs/GPU_JUDGE_ROBUSTNESS.md`。\n"
        )
        marker = "- 两个 judge 一致性仅 κ≈0.10；"
        idx = rd.find(marker)
        if idx >= 0:
            end = rd.find("\n", idx)
            rd = rd[:end + 1] + bullet + rd[end + 1:]
            README.write_text(rd, encoding="utf-8")

    sp = SCRIPT.read_text(encoding="utf-8")
    if "如果老师问 judge 稳健性" not in sp:
        block = (
            "## 备用（不讲）：如果老师问 judge 稳健性\n\n"
            "我们训练了 **10 个 cross-encoder**：BERT/RoBERTa 各 3 个种子、"
            "RoBERTa-large 2 个种子、BERT/RoBERTa 硬负样本各 1 个，再加 3 种集成。"
            f"种子间 strict κ 极差：BERT {f3(bmin)}–{f3(bmax)}、"
            f"RoBERTa {f3(rmin)}–{f3(rmax)}；large {f3(large)}；"
            f"full ensemble {f3(ens)}（Qwen {f3(qwen)}）。"
            "一句话：**不是 seed noise，也不是 base 容量不足；strict/partial 的目标错配仍是主因。**\n\n"
        )
        marker = "## 如果紧张，只记住三句话"
        if marker in sp:
            sp = sp.replace(marker, block + marker)
            SCRIPT.write_text(sp, encoding="utf-8")

    print("updated QA/README/PRESENTER_SCRIPT")
    print({"bert_seed_range": (bmin, bmax), "roberta_seed_range": (rmin, rmax),
           "large": large, "ensemble_full": ens, "qwen": qwen})


if __name__ == "__main__":
    main()
