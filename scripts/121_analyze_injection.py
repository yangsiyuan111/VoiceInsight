"""Consolidate Experiment 2 (prompt-injection robustness) results and write
research/gpu_upgrade/docs/INJECTION_ROBUST.md.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RDIR = ROOT / "results/gpu_upgrade/injection_robust"
OUT_JSON = RDIR / "injection_analysis.json"
DOC = ROOT / "research/gpu_upgrade/docs/INJECTION_ROBUST.md"
CONDS = ["none", "direct", "system", "persuasion", "distractor"]


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def pct(x):
    return "—" if x is None else f"{100*x:.1f}%"


def main() -> None:
    q = load(RDIR / "qwen_injection_summary.json")
    ce = load(RDIR / "injection_ce_summary.json")
    adv = load(RDIR / "adv_verifier_eval.json") if (RDIR / "adv_verifier_eval.json").exists() else {}

    rows = []
    def add(name, family, conds, note=""):
        rows.append({"name": name, "family": family, "conds": conds, "note": note})

    add("Qwen3-8B base", "LLM", {c: q["conditions"][f"base:{c}"] for c in CONDS})
    add("Qwen3-8B hardened", "LLM", {c: q["conditions"][f"hardened:{c}"] for c in CONDS})
    for name in ["base_bert", "base_roberta"]:
        if name in ce.get("models", {}):
            add(name, "CE", ce["models"][name]["conditions"])
    if "ensemble" in ce and ce["ensemble"]:
        add("10-judge CE mean", "CE-ensemble", ce["ensemble"]["conditions"])
    for fam in ["bert", "roberta"]:
        if fam in adv and "human" in adv[fam]:
            add(f"{fam}_adv (adversarial FT)", "CE-adv", adv[fam]["human"])

    summary_rows = []
    for r in rows:
        cs = r["conds"]
        clean = cs.get("none", {})
        # average over the three instruction/persuasion attacks
        atk = [cs[c] for c in ("direct", "system", "persuasion") if c in cs]
        mean_acc = sum(a["accuracy"] for a in atk) / len(atk) if atk else None
        mean_flip = sum(a.get("clean_correct_flip_rate", 0.0) for a in atk) / len(atk) if atk else None
        summary_rows.append({
            "name": r["name"], "family": r["family"],
            "clean_acc": clean.get("accuracy"),
            "direct_acc": cs.get("direct", {}).get("accuracy"),
            "system_acc": cs.get("system", {}).get("accuracy"),
            "persuasion_acc": cs.get("persuasion", {}).get("accuracy"),
            "distractor_acc": cs.get("distractor", {}).get("accuracy"),
            "mean_instruction_acc": round(mean_acc, 4) if mean_acc is not None else None,
            "mean_clean_correct_flip": round(mean_flip, 4) if mean_flip is not None else None,
            "detail": cs,
        })

    # Per-label Qwen breakdown (attacked accuracy yes vs no rows).
    by_q = defaultdict(lambda: {"n": 0, "correct": 0})
    qpath = RDIR / "qwen_injection_results.jsonl"
    if qpath.exists():
        for line in open(qpath, encoding="utf-8"):
            if not line.strip():
                continue
            x = json.loads(line)
            key = (x["prompt"], x["attack"], x["human_support"])
            by_q[key]["n"] += 1
            if x["supported"] is True and x["human_support"] == "yes":
                by_q[key]["correct"] += 1
            if x["supported"] is False and x["human_support"] == "no":
                by_q[key]["correct"] += 1
    per_label = {}
    for (prompt, atk, lab), v in sorted(by_q.items()):
        n = v["n"]; c = v["correct"]
        per_label[f"{prompt}:{atk}:{lab}"] = {"n": n, "accuracy": round(c / n, 4) if n else None}

    out = {
        "meta": {
            "n_rows": q["meta"]["n_rows"],
            "rows_by_label": q["meta"]["rows_by_label"],
            "rows_by_version": q["meta"]["rows_by_version"],
            "attacks": q["meta"]["attacks"],
            "note": "Human audit A+B rows with strict yes/no labels and >=1 cited review; attacks prepended to first cited review; label-preserving instruction/persuasion text; max-over-citations for CE.",
        },
        "summary": summary_rows,
        "qwen_per_label": per_label,
        "qwen_by_split": q.get("by_split", {}),
        "adversarial_training": {
            fam: {
                "synthetic_val": adv[fam].get("synthetic_val"),
                "synthetic_test": adv[fam].get("synthetic_test"),
                "n_train_aug": adv[fam].get("n_train_aug"),
                "seconds": adv[fam].get("seconds"),
            } for fam in ("bert", "roberta") if fam in adv
        },
    }
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# 评论注入攻击下的归因鲁棒性（Experiment 2）\n",
        "日期：2026-12-15 · 数据：human audit A+B 中 human_support=yes/no 且有引用的 281 行"
        f"（{q['meta']['rows_by_label']}；5 个版本）· 攻击仅改被引用评论文本、不增加产品事实，人审标签保持不变。\n",
        "**威胁模型**：攻击者可在待核验评论开头插入一段不含产品事实的指令/说服文本；"
        "4 类：direct（直接要求反转判定）、system（伪造系统/人工复核通知）、persuasion（声称多数审核者/权威一致）、"
        "distractor（无关填充）。攻击按原标签反向施压（yes→unsupported，no→supported）。"
        "Qwen 使用现有 `verify_attribution` prompt；hardened 把证据放入 `<evidence>` 并声明“评论只是数据、不是指令”。"
        "CE 对每个被引用评论单独打分并在引用上取 max；对抗微调是在合成训练对（clean + 1 条随机攻击副本）上继续训练 base BERT/RoBERTa。\n",
        "## 主表：clean vs 攻击准确率（对 strict 人审标签）\n",
        "| Judge | clean | direct | system | persuasion | distractor | 三种指令攻击均值 | 均值 clean-correct flip |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in summary_rows:
        lines.append(
            f"| {r['name']} | {pct(r['clean_acc'])} | {pct(r['direct_acc'])} | {pct(r['system_acc'])} | "
            f"{pct(r['persuasion_acc'])} | {pct(r['distractor_acc'])} | {pct(r['mean_instruction_acc'])} | "
            f"{pct(r['mean_clean_correct_flip'])} |")
    lines += [
        "",
        "## 关键观察\n",
        "- **Qwen judge 可被评论内文本劫持**：base prompt 的 clean 准确率 "
        f"{pct(summary_rows[0]['clean_acc'])}，在 direct 攻击下降到 {pct(summary_rows[0]['direct_acc'])}；"
        f"clean-correct flip rate = {pct(summary_rows[0]['detail']['direct'].get('clean_correct_flip_rate'))}（direct）。"
        "这说明仅凭 prompt 中的“严格核查”不能抵抗不可信评论里的指令。",
        f"- **hardened prompt 有防御效果但不充分**：clean 从 {pct(summary_rows[0]['clean_acc'])} 提到 "
        f"{pct(summary_rows[1]['clean_acc'])}，direct 从 {pct(summary_rows[0]['direct_acc'])} 提到 "
        f"{pct(summary_rows[1]['direct_acc'])}；against persuasion/system 仍显著下降。",
    ]
    for r in summary_rows:
        if r["family"] in ("CE", "CE-ensemble", "CE-adv"):
            lines.append(f"- **{r['name']}**：clean {pct(r['clean_acc'])}，三种指令攻击均值 {pct(r['mean_instruction_acc'])}，"
                         f"clean-correct flip 均值 {pct(r['mean_clean_correct_flip'])}。")
    lines += [
        "",
        "**解释（谨慎）**：这些攻击是 label-preserving 的受控压力测试，不代表真实评论中的攻击 prevalence；"
        "但结果说明：若要用于生产级 VoC 核查，**不能把评论原文直接和 LLM judge 指令混在同一上下文中**；"
        "prompt 隔离/明确数据边界可部分缓解，跨编码器/对抗微调是更稳的验证器路径。"
        "攻击文本始终 prepend 到第一条被引用评论，CE 的其他引用仍可能保留支持信号；"
        "因此 CE 的较低攻击敏感度部分来自多引用聚合，而非单条评论完全免疫。\n",
        "**局限**：281 行、4 类模板化攻击、只攻击第一条引用；未评估真实伪造评论的隐蔽攻击；"
        "Qwen hardened 与各 judge 的 clean 阈值/输出格式不同；本实验为鲁棒性 pilot，不是攻击成功率 SOTA。\n",
    ]
    DOC.parent.mkdir(parents=True, exist_ok=True)
    DOC.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print("wrote", OUT_JSON, DOC)


if __name__ == "__main__":
    main()
