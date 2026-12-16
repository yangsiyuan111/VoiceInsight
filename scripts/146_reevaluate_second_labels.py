"""Sensitivity re-evaluation of P2 stacker on audit B using second-annotator labels.

Given a blind second-annotator export for `second_ab` / `second_ab_50`, map its
anonymous slots -> versions via audit_key.json, and compare on the overlap
subset of B rows (external test):
  - P2 stacker / Qwen / 3C / CE10 / Bailian binary metrics with original labels
    vs with second-annotator labels (same fitted stacker, no retraining);
  - paired stack-improvement over Qwen under both label sets;
  - label agreement (exact / strict kappa) on the overlap.

The stacker is still fitted on A with the original labels only; this is a
label-sensitivity check, not a new model.

Run on the server:
  python scripts/146_reevaluate_second_labels.py \
    --package-dir research/cra_pilot/data/audit_packages/second_ab \
    --labels /path/to/second_ab_human_audit.csv \
    --out results/gpu_upgrade/selective_audit/second_annotator_eval.json
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location("p2", ROOT / "scripts/135_analyze_selective_audit.py")
p2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(p2)

ROWS = ROOT / "results/gpu_upgrade/selective_audit/raw/p2_rows.jsonl"
BAIL = ROOT / "results/gpu_upgrade/selective_audit/p2_bailian_scores.jsonl"
DEFAULT_OUT = ROOT / "results/gpu_upgrade/selective_audit/second_annotator_eval.json"
LABELS = {"no": 0, "partial": 1, "yes": 2}
VIEWS = ["qwen_binary", "three_c_roberta", "ce10_binary", "bailian_binary", "p2_stack"]


def load_jsonl(path: Path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def load_csv(path: Path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def norm(x):
    s = (str(x or "")).strip().lower()
    return s if s in LABELS else ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--package-dir", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--n-boot", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    key = json.loads((Path(args.package_dir) / "audit_key.json").read_text(encoding="utf-8"))
    key_by_claim = {int(c["claim_id"]): c for c in key["claims"]}
    second = {}
    for r in load_csv(Path(args.labels)):
        ck = key_by_claim.get(int(r["claim_id"]))
        if not ck:
            continue
        slot = (r.get("slot") or "").strip()
        ver = "original" if slot == "original" else ck.get("slots", {}).get(slot)
        s = norm(r.get("human_support"))
        if ver and s:
            second[(int(r["claim_id"]), ver)] = s
    print("second labels:", len(second), "claims:", len({k[0] for k in second}), flush=True)

    rows = load_jsonl(ROWS)
    bail = {r["row_id"]: r["predictions"] for r in load_jsonl(BAIL)}
    models = sorted({m for d in bail.values() for m in d})
    for r in rows:
        vals = [1.0 if bail[r["row_id"]][m] else 0.0 for m in models]
        r["bailian_mean"] = round(float(np.mean(vals)), 4)
        r["bailian_std"] = round(float(np.std(vals)), 4)

    a = [r for r in rows if r["split"] == "A"]
    b = [r for r in rows if r["split"] == "B"]
    ya = np.array([r["label"] for r in a])
    ce_th, ce_f1 = p2.calibrate_threshold(np.array([r["ce_mean"] for r in a]), ya == 2)
    bl_th, bl_f1 = p2.calibrate_threshold(np.array([r["bailian_mean"] for r in a]), ya == 2)

    oof_a, stack_preds, clf = p2.fit_stack(a, {"B": b})
    probs_stack = stack_preds["B"][0]
    probs = {
        "qwen_binary": np.asarray([p2.onehot_cls(2 if r["qwen_supported"] else 0) for r in b], dtype=float),
        "three_c_roberta": np.asarray([r["three_probs"] for r in b], dtype=float),
        "ce10_binary": np.asarray([p2.onehot_cls(2 if r["ce_mean"] >= ce_th else 0) for r in b], dtype=float),
        "bailian_binary": np.asarray([p2.onehot_cls(2 if r["bailian_mean"] >= bl_th else 0) for r in b], dtype=float),
        "p2_stack": probs_stack,
    }

    # Overlap rows on B where second label exists.
    idx = []
    for i, r in enumerate(b):
        s = second.get((int(r["claim_id"]), r["version"]))
        if s:
            idx.append((i, s))
    if not idx:
        raise SystemExit("no overlapping B rows with second labels")
    ii = [i for i, _ in idx]
    y_orig = np.array([b[i]["label"] for i in ii])
    y_second = np.array([LABELS[s] for _, s in idx])
    groups = np.array([b[i]["claim_id"] for i in ii])

    # label agreement on overlap
    def kappa(y1, y2):
        k = p2.cohen_kappa_score(y1, y2) if len(set(y1.tolist()) | set(y2.tolist())) > 1 else None
        return None if k is None else round(float(k), 4)

    def bin_kappa(y1, y2):
        return kappa((y1 == 2).astype(int), (y2 == 2).astype(int))

    agree = {
        "n_rows": len(ii), "n_claims": len(set(groups.tolist())),
        "exact_agreement": round(float(np.mean(y_orig == y_second)), 4),
        "strict_kappa": bin_kappa(y_orig, y_second),
        "qwk_3class": kappa(y_orig, y_second),
        "label_counts_original": {k: int(v) for k, v in Counter(y_orig.tolist()).items()},
        "label_counts_second": {k: int(v) for k, v in Counter(y_second.tolist()).items()},
    }

    def subset_probs(name):
        return probs[name][ii]

    res = {
        "meta": {
            "package": key.get("name"), "labels_file": str(args.labels),
            "protocol": "P2 stacker fitted on A (original labels) only; evaluated on the overlap subset "
                        "of audit B rows under original vs second-annotator labels. No retraining/tuning.",
            "n_boot": args.n_boot, "seed": args.seed,
            "thresholds": {"ce10_binary": {"threshold": ce_th, "A_strict_f1": ce_f1},
                           "bailian_binary": {"threshold": bl_th, "A_strict_f1": bl_f1}},
        },
        "overlap": agree,
        "metrics_original_labels": {},
        "metrics_second_labels": {},
        "paired_stack_minus_qwen_original": {},
        "paired_stack_minus_qwen_second": {},
    }
    for v in VIEWS:
        res["metrics_original_labels"][v] = p2.metrics_block(subset_probs(v), y_orig)
        res["metrics_second_labels"][v] = p2.metrics_block(subset_probs(v), y_second)
    res["paired_stack_minus_qwen_original"] = p2.paired_bootstrap(
        subset_probs("p2_stack"), subset_probs("qwen_binary"), y_orig, groups,
        n_boot=args.n_boot, seed=args.seed)
    res["paired_stack_minus_qwen_second"] = p2.paired_bootstrap(
        subset_probs("p2_stack"), subset_probs("qwen_binary"), y_second, groups,
        n_boot=args.n_boot, seed=args.seed)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
