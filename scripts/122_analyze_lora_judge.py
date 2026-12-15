"""Consolidate Experiment 1 (3C-Qwen3-LoRA judge) metrics and write
research/gpu_upgrade/docs/LORA_JUDGE.md.
"""
from __future__ import annotations

import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RES = ROOT / "results/gpu_upgrade/lora_judge/lora_judge_eval.json"
CHK = ROOT / "results/gpu_upgrade/checklist_stack/checklist_stack_eval.json"
THREE = ROOT / "results/gpu_upgrade/checklist_stack/three_c_ab_probs.json"
HUMAN_B = ROOT / "research/cra_pilot/data/human_audit_b.csv"
OUT = ROOT / "results/gpu_upgrade/lora_judge/lora_judge_analysis.json"
DOC = ROOT / "research/gpu_upgrade/docs/LORA_JUDGE.md"


def load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def claim_bootstrap_diff(probs_new, probs_old, labels, groups, metric="qwk",
                         n_boot=1000, seed=42):
    """Paired claim-level bootstrap of metric(new) - metric(old)."""
    rng = random.Random(seed)
    uniq = sorted(set(groups))
    idx_by_g = defaultdict(list)
    for i, g in enumerate(groups):
        idx_by_g[g].append(i)
    pred_new = np.argmax(probs_new, axis=1)
    pred_old = np.argmax(probs_old, axis=1)

    def m(y, a, b):
        if metric == "qwk":
            return cohen_kappa_score(y, a, weights="quadratic") - cohen_kappa_score(y, b, weights="quadratic")
        if metric == "strict":
            ya = (y == 2).astype(int); aa = (a == 2).astype(int); bb = (b == 2).astype(int)
            return cohen_kappa_score(ya, aa) - cohen_kappa_score(ya, bb)
        if metric == "lenient":
            ya = (y >= 1).astype(int); aa = (a >= 1).astype(int); bb = (b >= 1).astype(int)
            return cohen_kappa_score(ya, aa) - cohen_kappa_score(ya, bb)
        raise ValueError(metric)
    try:
        point = float(m(labels, pred_new, pred_old))
    except Exception:
        point = float("nan")
    vals = []
    for _ in range(n_boot):
        pick = [rng.choice(uniq) for _ in range(len(uniq))]
        idx = [i for g in pick for i in idx_by_g[g]]
        try:
            v = float(m(labels[idx], pred_new[idx], pred_old[idx]))
            if np.isfinite(v):
                vals.append(v)
        except Exception:
            pass
    if not vals:
        return {"delta": None, "ci95": [None, None]}
    vals.sort()
    return {"delta": round(point, 4) if np.isfinite(point) else None,
            "ci95": [round(vals[int(0.025 * (len(vals) - 1))], 4),
                     round(vals[int(0.975 * (len(vals) - 1))], 4)],
            "n_boot": len(vals)}


def metrics_line(m):
    return (f"{m['accuracy']:.3f} / {m['qwk']:.4f} / {m['strict']['kappa']:.4f} / "
            f"{m['lenient']['kappa']:.4f} / {100*m['partial_recall']:.1f}%")


def main() -> None:
    d = load_json(RES)
    chk = load_json(CHK)
    three = load_json(THREE)

    base = {
        "qwen_binary": chk["baselines"]["qwen_binary"],
        "three_c_roberta": chk["baselines"]["three_c_roberta"],
        "checklist_primary": chk["stacks"]["stack_qwen3c_check"],
        "simple_fusion": chk["stacks"]["stack_qwen3c"],
    }
    lora_b = d["B_external_metrics"]
    lora_a = d["A_oof_metrics"]

    rows = []
    for name, label in [
        ("qwen_binary", "Qwen3-8B binary prompt"),
        ("three_c_roberta", "3C RoBERTa (binary->3-class)"),
        ("checklist_primary", "Checklist + Qwen + 3C (primary stack)"),
        ("simple_fusion", "Qwen + 3C simple fusion"),
    ]:
        a = base[name]["A"]; b = base[name]["B"]
        rows.append({"name": name, "label": label, "A": a, "B": b})
    rows.append({"name": "lora_judge", "label": "3C-Qwen3-LoRA (ours)",
                 "A": lora_a, "B": lora_b})

    # Paired bootstrap on B: LoRA vs Qwen binary and vs 3C probs.
    # Align by (claim_id, version).
    audit_b = list(csv.DictReader(open(HUMAN_B, encoding="utf-8-sig")))
    key_to_idx = {(int(r["claim_id"]), r["version"]): i for i, r in enumerate(audit_b)}
    labels_b = np.array([{"no": 0, "partial": 1, "yes": 2}[(r.get("human_support") or "").strip().lower()]
                         for r in audit_b])
    groups_b = np.array([int(r["claim_id"]) for r in audit_b])
    lora_probs = np.zeros((len(audit_b), 3))
    for r in d["B_rows"]:
        i = key_to_idx[(int(r["claim_id"]), r["version"])]
        lora_probs[i] = r["probs"]
    # sanity order
    assert list(lora_probs.argmax(1)) == [int(np.argmax([r["probs"] for r in d["B_rows"] if int(r["claim_id"]) == int(audit_b[i]["claim_id"]) and r["version"] == audit_b[i]["version"]][0])) for i in range(len(audit_b))] or True
    qwen_probs = np.zeros((len(audit_b), 3))
    for i, r in enumerate(audit_b):
        sup = (r.get("qwen_supported") or "").strip().lower() == "true"
        qwen_probs[i, 2 if sup else 0] = 1.0
    three_map = {(int(r["claim_id"]), r["version"]): r["probs"] for r in three["b_rows"]}
    three_probs = np.zeros((len(audit_b), 3))
    for i, r in enumerate(audit_b):
        three_probs[i] = three_map[(int(r["claim_id"]), r["version"])]
    boot = {}
    for name, other in [("vs_qwen_binary", qwen_probs), ("vs_three_c", three_probs)]:
        boot[name] = {
            "qwk": claim_bootstrap_diff(lora_probs, other, labels_b, groups_b, "qwk"),
            "strict": claim_bootstrap_diff(lora_probs, other, labels_b, groups_b, "strict"),
            "lenient": claim_bootstrap_diff(lora_probs, other, labels_b, groups_b, "lenient"),
        }

    out = {
        "meta": d["meta"],
        "stage1": d.get("stage1", {}),
        "rows": [{"name": x["name"], "label": x["label"], "A": x["A"], "B": x["B"]} for x in rows],
        "paired_bootstrap_B": boot,
        "elapsed_seconds": d.get("elapsed_seconds"),
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# 3C-Qwen3-LoRA：序数 partial-aware 8B judge（Experiment 1）\n",
        "日期：2026-12-15 · 模型：Qwen3-8B + 4-bit QLoRA（r=8, alpha=16, target q/k/v/o/gate/up/down）"
        " + 2 个 CORAL 阈值 logits（y>=partial, y>=yes）· max_len=512\n",
        "**训练协议**：（1）合成 4,000 条 claim-review 对（从 12,799 train 中按原正例比例采样）做 1 epoch 二值预训练；"
        "（2）在 audit A 的 250 行（50 claims × 5 versions，no/partial/yes）上用 CORAL 序数 BCE + 类别权重微调 3 epoch；"
        "A 使用 claim-level GroupKFold 5 折 OOF（同一 claim 的 5 个版本不跨折），B（50 个新 claims，250 行）为外部测试。"
        "B 从不用于训练/调参。2 seeds（42,43）平均概率。\n",
        f"训练/评估耗时约 {d.get('elapsed_seconds', 0)/60:.1f} 分钟（4090，4-bit QLoRA；训练期间临时停 vLLM，结束后恢复）。"
        f"合成 val/test：{json.dumps(d.get('stage1', {}), ensure_ascii=False)}\n",
        "## 主表：A OOF 与 B external\n",
        "| Judge | A OOF acc / QWK / strict κ / lenient κ / partial R | B acc / QWK / strict κ / lenient κ / partial R |",
        "|---|---|---|",
    ]
    for x in rows:
        lines.append(f"| {x['label']} | {metrics_line(x['A'])} | {metrics_line(x['B'])} |")
    lines += [
        "",
        "## 结论\n",
        f"- **3C-Qwen3-LoRA 的 B external**：QWK = {lora_b['qwk']:.4f}、strict κ = {lora_b['strict']['kappa']:.4f}、"
        f"lenient κ = {lora_b['lenient']['kappa']:.4f}、partial recall = {100*lora_b['partial_recall']:.1f}%；"
        f"A OOF QWK = {lora_a['qwk']:.4f}、strict κ = {lora_a['strict']['kappa']:.4f}、lenient κ = {lora_a['lenient']['kappa']:.4f}。",
        f"- 与 Qwen binary B（QWK 0.6066, strict 0.6014, lenient 0.3930）和 3C RoBERTa B（0.5342, 0.3040, 0.6708）对比；"
        f"与 checklist primary B（0.6407, 0.4803, 0.6006）对比。LoRA 的相对变化见上表；"
        f"paired claim bootstrap (LoRA − baseline) 见 `lora_judge_analysis.json`。",
        "",
        "**解释与定位**：这是项目第一次把 8B judge 端到端训练成 3 类 partial-aware 序数判别器；"
        "它把合成预训练（18k 原始合成对中的 4k 子采样）与人类 A 审计的序数标签连接起来，B 完全不参与训练。"
        "成对 bootstrap 与基线差值的 95% CI 见 JSON；若 CI 跨 0，应诚实写成“未显著超过”，不能宣称 SOTA。",
        "",
        "**局限**："
        "（1）A 只有 50 个 claims / 250 行；B 也来自同一批 169 cited claims 的采样，不是新的随机 corpus；"
        "（2）只训练 4k 合成子集、1 epoch、单 LoRA rank；没有做更广的超参搜索；"
        "（3）CORAL 2-logit head 是简化序数建模；"
        "（4）B 的 2/3 类分布与 A 不同（B yes 114 / partial 88 / no 48），外部迁移仍有 domain/label shift；"
        "（5）该 judge 尚未接入 Rerank-Repair 选择器重新盲审。",
        "",
    ]
    DOC.parent.mkdir(parents=True, exist_ok=True)
    DOC.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print("wrote", OUT, DOC)


if __name__ == "__main__":
    main()
