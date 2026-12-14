"""Per-version diagnostic for the checklist / multi-view calibration experiment.

Question: on audit B (external), are the gains of the Qwen+3C late-fusion and the
pre-registered checklist stack concentrated on the easier P1_remove rows or on
the hard P2_replace / P4_weaken rows?  This script only re-uses existing labels
and probabilities; no new human labels and no new model training.

Outputs:
  results/gpu_upgrade/checklist_stack/checklist_stack_per_version.json
  research/gpu_upgrade/docs/CHECKLIST_STACK_PER_VERSION.md
"""
from __future__ import annotations

import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SD = ROOT / "results/gpu_upgrade/checklist_stack"
OUT_JSON = SD / "checklist_stack_per_version.json"
OUT_DOC = ROOT / "research/gpu_upgrade/docs/CHECKLIST_STACK_PER_VERSION.md"

spec = importlib.util.spec_from_file_location("m99", ROOT / "scripts/99_analyze_checklist_stack.py")
m99 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m99)

VERSIONS = ["original", "P1_remove", "P2_replace", "P3_paraphrase", "P4_weaken"]
MODELS = [
    ("qwen_binary", "Qwen bin."),
    ("three_c_roberta", "3C RoBERTa"),
    ("checklist_rule", "Chk rule"),
    ("stack_qwen3c", "Qwen+3C"),
    ("stack_qwen3c_check", "Q+3C+Chk（主）"),
    ("stack_qwen3c_check_verdict", "Q+3C+Chk verdict"),
]


def metrics_for_rows(probs: np.ndarray, labels: np.ndarray) -> dict:
    pred = np.argmax(probs, axis=1)
    strict_ok = ((pred == 2) == (labels == 2))
    lenient_ok = ((pred >= 1) == (labels >= 1))
    out = {
        "n": int(len(labels)),
        "accuracy": round(float(np.mean(pred == labels)), 4),
        "strict_agreement": round(float(np.mean(strict_ok)), 4),
        "lenient_agreement": round(float(np.mean(lenient_ok)), 4),
        "pred_counts": {str(k): int(v) for k, v in zip(*np.unique(pred, return_counts=True))},
    }
    if len(set(labels.tolist())) > 1 and len(set(pred.tolist())) > 1:
        out["qwk"] = round(float(cohen_kappa_score(labels, pred, weights="quadratic")), 4)
    else:
        out["qwk"] = None
    return out


def fix_break(pred_new: np.ndarray, pred_old: np.ndarray, labels: np.ndarray) -> dict:
    new_ok = pred_new == labels
    old_ok = pred_old == labels
    fix = int(np.sum(new_ok & ~old_ok))
    brk = int(np.sum(~new_ok & old_ok))
    n_same = int(np.sum(new_ok & old_ok))
    return {"fix": fix, "break": brk, "net": fix - brk,
            "both_correct": n_same, "both_wrong": int(np.sum(~new_ok & ~old_ok))}


def paired_bootstrap_delta(probs_new: np.ndarray, probs_old: np.ndarray,
                           labels: np.ndarray, groups: np.ndarray,
                           n_boot: int = 600, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    unique = np.unique(groups)
    pn, po = np.argmax(probs_new, axis=1), np.argmax(probs_old, axis=1)
    vals = {k: [] for k in ["accuracy", "strict_agreement", "lenient_agreement"]}
    for _ in range(n_boot):
        pick = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([np.where(groups == g)[0] for g in pick])
        y = labels[idx]
        a, b = pn[idx], po[idx]
        vals["accuracy"].append(float(np.mean(a == y) - np.mean(b == y)))
        vals["strict_agreement"].append(
            float(np.mean((a == 2) == (y == 2)) - np.mean((b == 2) == (y == 2))))
        vals["lenient_agreement"].append(
            float(np.mean((a >= 1) == (y >= 1)) - np.mean((b >= 1) == (y >= 1))))
    out = {}
    full_new = metrics_for_rows(probs_new, labels)
    full_old = metrics_for_rows(probs_old, labels)
    for k, v in vals.items():
        out[k] = {
            "delta": round(full_new[k] - full_old[k], 4),
            "ci95": [round(float(np.percentile(v, 2.5)), 4),
                     round(float(np.percentile(v, 97.5)), 4)],
            "n_boot": n_boot,
        }
    return out


def main() -> None:
    a = m99.build_base_rows(m99.HUMAN_A)
    b = m99.build_base_rows(m99.HUMAN_B)
    three = json.loads(m99.THREE_C.read_text(encoding="utf-8"))
    chk_a = json.loads(m99.CHECK_A.read_text(encoding="utf-8"))["rows"]
    chk_b = json.loads(m99.CHECK_B.read_text(encoding="utf-8"))["rows"]
    m99.attach_features(a, three["a_rows"], chk_a)
    m99.attach_features(b, three["b_rows"], chk_b)

    ya = np.array([r["label"] for r in a])
    yb = np.array([r["label"] for r in b])
    ga = np.array([r["claim_id"] for r in a])
    gb = np.array([r["claim_id"] for r in b])

    probs = {}
    probs["qwen_binary"] = m99.make_probs(b, "qwen")
    probs["three_c_roberta"] = m99.make_probs(b, "three")
    probs["checklist_rule"] = m99.make_probs(b, "chk_rule")
    for name, kind, C in [
        ("stack_qwen3c", "qwen3c", 1.0),
        ("stack_qwen3c_check", "qwen3c_check", 1.0),
        ("stack_qwen3c_check_verdict", "qwen3c_check_verdict", 1.0),
    ]:
        _, pb = m99.fit_predict_stacker(a, b, kind, C=C)
        probs[name] = pb

    result = {"meta": {
        "note": "B external (50 claims / 250 rows); per-version diagnostic; models re-fit on A exactly as in script 99.",
        "versions": VERSIONS,
        "B_label_dist": {str(k): int(v) for k, v in Counter(yb.tolist()).items()},
    }, "B": {"by_version": {}}}

    for ver in VERSIONS:
        idx = np.array([i for i, r in enumerate(b) if r["version"] == ver])
        labels = yb[idx]
        groups = gb[idx]
        entry = {
            "n": int(len(idx)),
            "n_claims": int(len(set(groups.tolist()))),
            "n_cited_zero": int(sum(1 for i in idx if b[i]["n_cited"] == 0)),
            "human_label_dist": {str(k): int(v) for k, v in Counter(labels.tolist()).items()},
            "models": {},
            "fix_break_vs_qwen": {},
            "fix_break_vs_three": {},
            "delta_vs_qwen": {},
            "delta_vs_three": {},
            "delta_primary_vs_qwen": {},
        }
        for name, _ in MODELS:
            entry["models"][name] = metrics_for_rows(probs[name][idx], labels)
        pred_q = np.argmax(probs["qwen_binary"][idx], axis=1)
        pred_t = np.argmax(probs["three_c_roberta"][idx], axis=1)
        for name in ["stack_qwen3c", "stack_qwen3c_check",
                     "stack_qwen3c_check_verdict", "checklist_rule"]:
            pred = np.argmax(probs[name][idx], axis=1)
            entry["fix_break_vs_qwen"][name] = fix_break(pred, pred_q, labels)
            entry["fix_break_vs_three"][name] = fix_break(pred, pred_t, labels)
        for name in ["stack_qwen3c", "stack_qwen3c_check",
                     "stack_qwen3c_check_verdict"]:
            entry["delta_vs_qwen"][name] = paired_bootstrap_delta(
                probs[name][idx], probs["qwen_binary"][idx], labels, groups)
            entry["delta_vs_three"][name] = paired_bootstrap_delta(
                probs[name][idx], probs["three_c_roberta"][idx], labels, groups)
        result["B"]["by_version"][ver] = entry

    # Aggregate: P1 vs non-P1 vs hard wording (P3/P4)
    def aggregate(mask_versions: list[str], label: str) -> dict:
        idx = np.array([i for i, r in enumerate(b) if r["version"] in mask_versions])
        labels = yb[idx]
        out = {"label": label, "n": int(len(idx)),
               "human_label_dist": {str(k): int(v) for k, v in Counter(labels.tolist()).items()},
               "models": {}}
        for name, _ in MODELS:
            out["models"][name] = metrics_for_rows(probs[name][idx], labels)
        for name in ["stack_qwen3c", "stack_qwen3c_check",
                     "stack_qwen3c_check_verdict"]:
            out[f"delta_{name}_vs_qwen"] = paired_bootstrap_delta(
                probs[name][idx], probs["qwen_binary"][idx], labels, gb[idx])
            out[f"delta_{name}_vs_three"] = paired_bootstrap_delta(
                probs[name][idx], probs["three_c_roberta"][idx], labels, gb[idx])
        return out

    result["B"]["aggregates"] = {
        "P1_remove": aggregate(["P1_remove"], "P1_remove"),
        "non_P1": aggregate(["original", "P2_replace", "P3_paraphrase", "P4_weaken"], "non-P1"),
        "hard_P2_P4": aggregate(["P2_replace", "P4_weaken"], "P2+P4"),
        "original_P3": aggregate(["original", "P3_paraphrase"], "original+P3"),
    }
    OUT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    # Markdown table.
    lines = [
        "# Checklist / 融合校准：按扰动版本拆解（B external，n=50/version）\n",
        "B = 50 个新 claim（A 未参与该批人工标签）；每版本 50 行；模型在 A 上拟合、B 一次外部测试。"
        "这里只看 B，不改变预注册主模型结论。\n",
        "## 各版本精确三分类 accuracy（Qwen 二分类无 partial，因此 3-class acc 会低估 Qwen）\n",
        "| 版本 | n(无引用) | 人审 no/partial/yes | " + " | ".join(x[1] for x in MODELS) + " |",
        "|---|---|---|---|---|---|---|---|",
    ]

    def dist_str(d):
        return f"{d.get('0',0)}/{d.get('1',0)}/{d.get('2',0)}"

    for ver in VERSIONS:
        e = result["B"]["by_version"][ver]
        vals = " | ".join(f"{e['models'][name]['accuracy']:.3f}" for name, _ in MODELS)
        lines.append(f"| {ver} | {e['n_cited_zero']} | {dist_str(e['human_label_dist'])} | {vals} |")
    lines += ["", "## 各版本 strict / lenient agreement 与固定/破坏（vs Qwen）\n",
              "| 版本 | 模型 | exact acc | strict agree | lenient agree | fix vs Qwen | break vs Qwen | net |",
              "|---|---|---|---|---|---|---|---|"]
    for ver in VERSIONS:
        e = result["B"]["by_version"][ver]
        for name in ["qwen_binary", "three_c_roberta", "stack_qwen3c", "stack_qwen3c_check"]:
            m = e["models"][name]
            fb = e["fix_break_vs_qwen"].get(name)
            if fb is None:
                fb_cols = "— | — | —"
            else:
                fb_cols = f"{fb['fix']} | {fb['break']} | {fb['net']:+d}"
            lines.append(
                f"| {ver} | {name} | {m['accuracy']:.3f} | {m['strict_agreement']:.3f} | "
                f"{m['lenient_agreement']:.3f} | {fb_cols} |")
    lines += ["", "## 聚合：P1 vs 非 P1\n",
              "| 子集 | n | Qwen exact | 3C exact | Qwen+3C exact | Q+3C+Chk exact | Qwen strict | Qwen+3C strict | Qwen+3C Δexact vs Qwen |",
              "|---|---|---|---|---|---|---|---|---|"]
    for key in ["P1_remove", "non_P1", "hard_P2_P4", "original_P3"]:
        ag = result["B"]["aggregates"][key]["models"]
        d = result["B"]["aggregates"][key]
        delta = d["delta_stack_qwen3c_vs_qwen"]["accuracy"]
        lines.append(
            f"| {key} | {d['n']} | {ag['qwen_binary']['accuracy']:.3f} | "
            f"{ag['three_c_roberta']['accuracy']:.3f} | {ag['stack_qwen3c']['accuracy']:.3f} | "
            f"{ag['stack_qwen3c_check']['accuracy']:.3f} | "
            f"{ag['qwen_binary']['strict_agreement']:.3f} | "
            f"{ag['stack_qwen3c']['strict_agreement']:.3f} | "
            f"{delta['delta']:+.3f} [{delta['ci95'][0]:+.3f}, {delta['ci95'][1]:+.3f}] |")
    lines += ["", "完整数字、固定/破坏计数与 claim-level paired bootstrap CI 见 JSON。"]
    OUT_DOC.parent.mkdir(parents=True, exist_ok=True)
    OUT_DOC.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Print concise summary.
    for ver in VERSIONS:
        e = result["B"]["by_version"][ver]
        print(f"\n== {ver} n_cited0={e['n_cited_zero']} human={e['human_label_dist']}")
        for name, _ in MODELS:
            m = e["models"][name]
            print(f"  {name:28s} acc={m['accuracy']:.3f} strict={m['strict_agreement']:.3f} "
                  f"lenient={m['lenient_agreement']:.3f} qwk={m['qwk']}")
        fb = e["fix_break_vs_qwen"]
        print("  stack_qwen3c fix/break vs Qwen:", fb["stack_qwen3c"])
        print("  primary fix/break vs Qwen:", fb["stack_qwen3c_check"])
    print("\n== aggregates")
    for key in ["P1_remove", "non_P1", "hard_P2_P4", "original_P3"]:
        d = result["B"]["aggregates"][key]
        print(key, {k: round(v["accuracy"], 3) for k, v in d["models"].items()},
              "dqwen3c_acc", d["delta_stack_qwen3c_vs_qwen"]["accuracy"],
              "dq3c_acc", d["delta_stack_qwen3c_vs_three"]["accuracy"],
              "dqwen3c_strict", d["delta_stack_qwen3c_vs_qwen"]["strict_agreement"],
              "dq3c_strict", d["delta_stack_qwen3c_vs_three"]["strict_agreement"])
    print("wrote", OUT_JSON, OUT_DOC)


if __name__ == "__main__":
    main()
