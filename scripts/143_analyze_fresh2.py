"""Fresh2 pre-registered confirmation analysis (see docs/PREREGISTRATION_FRESH2.md).

Primary endpoint H1:
  On Fresh2 human-audited rows, p2_stack 3-class exact accuracy > Qwen binary
  proxy exact accuracy; claim-clustered paired bootstrap (10,000 resamples,
  seed 42), 95% CI excluding 0.

Secondary (Holm across 3 McNemar tests; risk-coverage reported with CIs):
  - p2_stack vs Qwen strict accuracy
  - p2_stack vs strongest single judge (Bailian binary) strict accuracy
  - p2_stack vs Bailian binary exact accuracy

Inputs (server):
  results/fresh2/raw/p2_fresh2_rows.jsonl        (scripts/141)
  results/fresh2/fresh2_bailian_scores.jsonl     (scripts/142)
  <labels CSV> + <audit_key.json>                (scripts/136 export)
  results/gpu_upgrade/selective_audit/raw/p2_rows.jsonl  (A rows for refit)
  results/gpu_upgrade/selective_audit/p2_bailian_scores.jsonl (A Bailian)

Outputs:
  results/fresh2/fresh2_eval.json
  research/fresh2/docs/FRESH2_CONFIRMATION.md

Run only once after labels are complete:
  python scripts/143_analyze_fresh2.py --labels fresh2_primary_human_audit.csv \
      --key research/fresh2/audit_packages/fresh2_primary/audit_key.json
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Reuse the exact P2 feature/metric implementations (no retraining/protocol drift).
_spec = importlib.util.spec_from_file_location("p2", ROOT / "scripts/135_analyze_selective_audit.py")
p2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(p2)

OUT_DIR = ROOT / "results/fresh2"
FRESH_ROWS = OUT_DIR / "raw/p2_fresh2_rows.jsonl"
FRESH_BAIL = OUT_DIR / "fresh2_bailian_scores.jsonl"
A_ROWS = ROOT / "results/gpu_upgrade/selective_audit/raw/p2_rows.jsonl"
A_BAIL = ROOT / "results/gpu_upgrade/selective_audit/p2_bailian_scores.jsonl"
OUT_JSON = OUT_DIR / "fresh2_eval.json"
OUT_DOC = ROOT / "research/fresh2/docs/FRESH2_CONFIRMATION.md"
COVERAGES = [0.5, 0.6, 0.8, 1.0]
LABELS = {"no": 0, "partial": 1, "yes": 2}
VIEWS = ["qwen_binary", "three_c_roberta", "ce10_binary", "bailian_binary", "p2_stack"]


def load_jsonl(path: Path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def load_csv(path: Path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


_SUPPORT_MAP = {
    "yes": "yes", "partial": "partial", "no": "no",
    "支持": "yes", "部分支持": "partial", "不支持": "no",
}
_PRESERVE_MAP = {"yes": "yes", "no": "no", "保持": "yes", "改变了": "no"}


def norm_support(x) -> str:
    s = (str(x or "")).strip()
    s = _SUPPORT_MAP.get(s, s.lower())
    return s if s in LABELS else ""


def norm_preserved(x) -> str:
    s = (str(x or "")).strip()
    s = _PRESERVE_MAP.get(s, s.lower())
    return s if s in ("yes", "no") else ""


def attach_bailian(rows: list[dict], bail_path: Path, models: list[str], split_note: str) -> list[str]:
    bail = {r["row_id"]: r["predictions"] for r in load_jsonl(bail_path)}
    missing = []
    for r in rows:
        preds = bail.get(r["row_id"], {})
        if any(m not in preds for m in models):
            missing.append(r["row_id"])
            continue
        vals = [1.0 if preds[m] else 0.0 for m in models]
        r["bailian_mean"] = round(float(np.mean(vals)), 4)
        r["bailian_std"] = round(float(np.std(vals)), 4)
        r["bailian_all_yes"] = float(all(vals))
        r["bailian_any_yes"] = float(any(vals))
    if missing:
        raise SystemExit(f"{split_note}: {len(missing)} rows missing Bailian predictions, e.g. {missing[:5]}")
    return models


def load_fresh2_labels(labels_csv: Path, key_path: Path) -> tuple[dict, dict, dict]:
    """Map anonymous slots -> versions via audit_key.json.

    Returns (support_by_key, preserved_by_key, needs_preserved_by_key) where
    key = (claim_id:int, version:str).
    """
    key = json.loads(key_path.read_text(encoding="utf-8"))
    claims_key = {int(c["claim_id"]): c for c in key["claims"]}
    support, preserved, needs = {}, {}, {}
    for r in load_csv(labels_csv):
        cid = int(r["claim_id"])
        slot = (r.get("slot") or "").strip()
        ck = claims_key.get(cid)
        if not ck:
            continue
        if slot == "original":
            ver = "original"
        else:
            ver = ck.get("slots", {}).get(slot)
            if not ver:
                continue
        s = norm_support(r.get("human_support"))
        if s:
            support[(cid, ver)] = s
        p = norm_preserved(r.get("human_preserved"))
        if p:
            preserved[(cid, ver)] = p
        if slot != "original":
            needs[(cid, ver)] = bool(ck.get("needs_preserved", {}).get(slot, False))
    return support, preserved, needs


def mcnemar_exact(y_true, pred_a, pred_b) -> dict:
    y_true = list(y_true); pred_a = list(pred_a); pred_b = list(pred_b)
    a_only = sum(1 for y, a, b in zip(y_true, pred_a, pred_b) if a == y and b != y)
    b_only = sum(1 for y, a, b in zip(y_true, pred_a, pred_b) if a != y and b == y)
    n = a_only + b_only
    p = float(binomtest(min(a_only, b_only), n, 0.5).pvalue) if n > 0 else 1.0
    return {"a_correct_b_wrong": a_only, "b_correct_a_wrong": b_only,
            "n_discordant": n, "p_value": round(p, 6)}


def holm(tests: dict[str, float]) -> dict:
    items = sorted(tests.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running = {}, 0.0
    for i, (k, pval) in enumerate(items):
        adj = min(1.0, max(running, (m - i) * pval))
        running = adj
        out[k] = {"p_raw": round(pval, 6), "p_holm": round(adj, 6)}
    return out


def kappa_bin(y_true, pred) -> float | None:
    n = len(y_true)
    if n == 0:
        return None
    po = sum(1 for a, b in zip(y_true, pred) if bool(a) == bool(b)) / n
    pt = sum(bool(a) for a in y_true) / n
    pp = sum(bool(b) for b in pred) / n
    pe = pt * pp + (1 - pt) * (1 - pp)
    return (po - pe) / (1 - pe) if pe < 1 else None


def paired_kappa_bootstrap(pred_a, pred_b, y_strict, groups, n_boot=10000, seed=42) -> dict:
    """Claim-clustered paired bootstrap for delta strict accuracy / kappa."""
    groups = np.asarray(groups)
    uniq = sorted(set(groups.tolist()))
    by_g = defaultdict(list)
    for i, g in enumerate(groups):
        by_g[int(g)].append(i)
    rng = random.Random(seed)

    def stats(idx):
        ya = [y_strict[i] for i in idx]
        pa = [pred_a[i] for i in idx]
        pb = [pred_b[i] for i in idx]
        da = sum(bool(a) == bool(y) for a, y in zip(pa, ya)) / len(idx) - \
            sum(bool(b) == bool(y) for b, y in zip(pb, ya)) / len(idx)
        ka = kappa_bin(ya, pa); kb = kappa_bin(ya, pb)
        dk = (ka - kb) if ka is not None and kb is not None else None
        return da, dk

    point = stats(list(range(len(y_strict))))
    da_vals, dk_vals = [], []
    for _ in range(n_boot):
        pick = [rng.choice(uniq) for _ in range(len(uniq))]
        idx = [i for g in pick for i in by_g[g]]
        da, dk = stats(idx)
        da_vals.append(da)
        if dk is not None:
            dk_vals.append(dk)

    def ci(vals):
        if not vals:
            return None
        v = sorted(vals)
        return [round(v[int(0.025 * (len(v) - 1))], 4), round(v[int(0.975 * (len(v) - 1))], 4)]
    return {"delta_strict_acc": {"point": round(point[0], 4), "ci95": ci(da_vals)},
            "delta_strict_kappa": {"point": round(point[1], 4) if point[1] is not None else None,
                                   "ci95": ci(dk_vals)},
            "n_boot_valid": len(da_vals)}


def rc_point(probs, labels, cov):
    conf = probs.max(axis=1)
    order = np.argsort(-conf, kind="stable")
    k = max(1, int(math.ceil(cov * len(labels))))
    idx = order[:k]
    pred = np.argmax(probs[idx], axis=1)
    y = labels[idx]
    return (float(np.mean(pred == y)), float(np.mean((pred == 2) == (y == 2))), int(k))


def paired_rc_bootstrap(probs_a, probs_b, labels, groups, coverages=COVERAGES,
                        n_boot=2000, seed=42) -> dict:
    """Delta exact / strict accuracy (a - b) at fixed coverage, claim-clustered."""
    groups = np.asarray(groups)
    uniq = sorted(set(groups.tolist()))
    by_g = defaultdict(list)
    for i, g in enumerate(groups):
        by_g[int(g)].append(i)
    rng = random.Random(seed)
    point = {cov: rc_point(probs_a, labels, cov) for cov in coverages}
    vals = {cov: {"exact": [], "strict": []} for cov in coverages}
    n = len(labels)
    for _ in range(n_boot):
        pick = [rng.choice(uniq) for _ in range(len(uniq))]
        idx = [i for g in pick for i in by_g[g]]
        pa, pb, y = probs_a[idx], probs_b[idx], labels[idx]
        for cov in coverages:
            ea, sa, _ = rc_point(pa, y, cov)
            eb, sb, _ = rc_point(pb, y, cov)
            vals[cov]["exact"].append(ea - eb)
            vals[cov]["strict"].append(sa - sb)
    out = {}
    for cov in coverages:
        def ci(v):
            v = sorted(v)
            return [round(v[int(0.025 * (len(v) - 1))], 4), round(v[int(0.975 * (len(v) - 1))], 4)]
        out[str(cov)] = {
            "n_auto": point[cov][2],
            "delta_exact_point": round(rc_point(probs_a, labels, cov)[0] - rc_point(probs_b, labels, cov)[0], 4),
            "delta_exact_ci95": ci(vals[cov]["exact"]),
            "delta_strict_point": round(rc_point(probs_a, labels, cov)[1] - rc_point(probs_b, labels, cov)[1], 4),
            "delta_strict_ci95": ci(vals[cov]["strict"]),
            "n_boot": n_boot,
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-json", default=str(OUT_JSON))
    ap.add_argument("--out-doc", default=str(OUT_DOC))
    ap.add_argument("--tag", default="primary")
    args = ap.parse_args()

    support, preserved, needs = load_fresh2_labels(Path(args.labels), Path(args.key))
    print(f"labels loaded: support={len(support)} preserved={len(preserved)}", flush=True)

    # --- A development rows (exact same features/protocol as scripts/135) ---
    a_rows_all = load_jsonl(A_ROWS)
    bail_a = load_jsonl(A_BAIL)
    models = sorted({m for r in bail_a for m in r["predictions"]})
    a_rows = [r for r in a_rows_all if r["split"] == "A"]
    attach_bailian(a_rows, A_BAIL, models, "A")
    for r in a_rows:
        assert r["human_support"] in LABELS and int(r["label"]) == LABELS[r["human_support"]]

    # --- Fresh2 rows + human labels + Bailian ---
    rows_all = load_jsonl(FRESH_ROWS)
    attach_bailian(rows_all, FRESH_BAIL, models, "fresh2")
    rows, unlabeled = [], 0
    for r in rows_all:
        key = (int(r["claim_id"]), r["version"])
        s = support.get(key)
        if not s:
            unlabeled += 1
            continue
        r = dict(r)
        r["human_support"] = s
        r["label"] = LABELS[s]
        r["human_preserved"] = preserved.get(key, "")
        r["needs_preserved"] = bool(needs.get(key, False))
        rows.append(r)
    print(f"fresh2 rows total={len(rows_all)} labeled={len(rows)} unlabeled={unlabeled}", flush=True)
    if not rows:
        raise SystemExit("no labeled Fresh2 rows found")

    y = np.array([r["label"] for r in rows])
    groups = np.array([r["claim_id"] for r in rows])
    a_labels = np.array([r["label"] for r in a_rows])
    a_groups = np.array([r["claim_id"] for r in a_rows])

    # Thresholds calibrated on A only (same as scripts/135).
    ce_th, ce_f1 = p2.calibrate_threshold(np.array([r["ce_mean"] for r in a_rows]), a_labels == 2)
    bl_th, bl_f1 = p2.calibrate_threshold(np.array([r["bailian_mean"] for r in a_rows]), a_labels == 2)

    # Fit the P2 stack on A only, predict Fresh2.
    oof_a, stack_preds, clf = p2.fit_stack(a_rows, {"fresh2": rows})
    probs_map = {
        "qwen_binary": np.asarray([p2.onehot_cls(2 if r["qwen_supported"] else 0) for r in rows], dtype=float),
        "three_c_roberta": np.asarray([r["three_probs"] for r in rows], dtype=float),
        "ce10_binary": np.asarray([p2.onehot_cls(2 if r["ce_mean"] >= ce_th else 0) for r in rows], dtype=float),
        "bailian_binary": np.asarray([p2.onehot_cls(2 if r["bailian_mean"] >= bl_th else 0) for r in rows], dtype=float),
        "p2_stack": stack_preds["fresh2"][0],
    }
    pred_map = {v: np.argmax(probs_map[v], axis=1) for v in VIEWS}
    metrics = {v: p2.metrics_block(probs_map[v], y) for v in VIEWS}

    # H1 primary: paired claim-cluster bootstrap, exact accuracy difference.
    h1 = p2.paired_bootstrap(probs_map["p2_stack"], probs_map["qwen_binary"], y, groups,
                             n_boot=args.n_boot, seed=args.seed)
    h1_ci = h1["delta_exact_acc"]["ci95"]
    h1_significant = bool(h1_ci[0] is not None and h1_ci[0] > 0)

    def strict_pred(v):
        return pred_map[v] == 2

    def exact_pred(v):
        return pred_map[v]

    # Secondary comparisons (point + cluster bootstrap).
    sec = {
        "stack_vs_qwen_strict": p2.paired_bootstrap(probs_map["p2_stack"], probs_map["qwen_binary"], y, groups,
                                                     n_boot=args.n_boot, seed=args.seed),
        "stack_vs_bailian_strict": p2.paired_bootstrap(probs_map["p2_stack"], probs_map["bailian_binary"], y, groups,
                                                       n_boot=args.n_boot, seed=args.seed),
        "stack_vs_bailian_exact": p2.paired_bootstrap(probs_map["p2_stack"], probs_map["bailian_binary"], y, groups,
                                                      n_boot=args.n_boot, seed=args.seed),
    }
    # Strict kappa delta vs Bailian binary (secondary pre-registered).
    y_strict = (y == 2)
    kappa_delta = paired_kappa_bootstrap(strict_pred("p2_stack"), strict_pred("bailian_binary"),
                                         y_strict, groups, n_boot=args.n_boot, seed=args.seed)

    # Secondary McNemar family (Holm).  mcnemar_exact compares label predictions to y_true.
    mcn = {
        "stack_vs_qwen_strict": mcnemar_exact(y_strict.tolist(), strict_pred("p2_stack").tolist(),
                                               strict_pred("qwen_binary").tolist()),
        "stack_vs_bailian_strict": mcnemar_exact(y_strict.tolist(), strict_pred("p2_stack").tolist(),
                                                  strict_pred("bailian_binary").tolist()),
        "stack_vs_bailian_exact": mcnemar_exact(y.tolist(), exact_pred("p2_stack").tolist(),
                                                 exact_pred("bailian_binary").tolist()),
    }
    holm_res = holm({k: v["p_value"] for k, v in mcn.items()})

    # Risk-coverage: p2_stack vs Qwen (pre-registered descriptive secondary).
    rc = {}
    for v in ["p2_stack", "qwen_binary", "bailian_binary"]:
        rc[v] = {
            "curve": p2.risk_coverage(probs_map[v], y, coverages=COVERAGES),
            "bootstrap_exact_acc_ci": p2.bootstrap_rc(probs_map[v], y, groups, coverages=COVERAGES,
                                                      n_boot=1000, seed=42),
        }
    rc_paired = paired_rc_bootstrap(probs_map["p2_stack"], probs_map["qwen_binary"], y, groups,
                                    coverages=COVERAGES, n_boot=2000, seed=42)

    # Preserved / strict-and-preserved (human labels, descriptive).
    pres_rows = [r for r in rows if r.get("human_preserved") in ("yes", "no")]
    if pres_rows:
        n_p = len(pres_rows)
        p_yes = sum(1 for r in pres_rows if r["human_preserved"] == "yes")
        def spred(r):
            # prediction for the corresponding row
            for i, rr in enumerate(rows):
                if rr is r:
                    return int(pred_map["p2_stack"][i])
            return 0
        strict_pres = sum(1 for r in pres_rows
                          if spred(r) == 2 and r["human_support"] == "yes" and r["human_preserved"] == "yes")
        preserved_block = {
            "n": n_p, "preserved_yes": p_yes, "preserved_rate": round(p_yes / n_p, 4),
            "human_strict_and_preserved": sum(1 for r in pres_rows
                                              if r["human_support"] == "yes" and r["human_preserved"] == "yes"),
            "stack_strict_and_preserved": strict_pres,
        }
    else:
        preserved_block = {"n": 0}

    # Per-version breakdown.
    per_version = {}
    for ver in ["original", "P1_remove", "P2_replace", "P3_paraphrase", "P4_weaken"]:
        idx = [i for i, r in enumerate(rows) if r["version"] == ver]
        if not idx:
            continue
        yy = y[idx]
        per_version[ver] = {
            "n": len(idx),
            "human_counts": {k: int(v) for k, v in Counter(rows[i]["human_support"] for i in idx).items()},
            "qwen_exact": round(float(np.mean(pred_map["qwen_binary"][idx] == yy)), 4),
            "stack_exact": round(float(np.mean(pred_map["p2_stack"][idx] == yy)), 4),
            "stack_strict_acc": round(float(np.mean((pred_map["p2_stack"][idx] == 2) == (yy == 2))), 4),
            "bailian_strict_acc": round(float(np.mean((pred_map["bailian_binary"][idx] == 2) == (yy == 2))), 4),
        }

    result = {
        "meta": {
            "protocol": "Pre-registered Fresh2 confirmation (docs/PREREGISTRATION_FRESH2.md). "
                        "p2_stack refit on A (250 rows) only; thresholds calibrated on A only; "
                        "labels from blind human annotator export (primary run or second-annotator sensitivity run); "
                        "secondary Holm family = 3 McNemar tests; Qwen binary is one-hot (no confidence ranking).",
            "labels_file": str(args.labels), "key_file": str(args.key),
            "n_rows_total": len(rows_all), "n_rows_labeled": len(rows), "n_rows_unlabeled": unlabeled,
            "n_claims_labeled": len(set(groups.tolist())),
            "label_counts": {k: int(v) for k, v in sorted(Counter(y.tolist()).items())},
            "bailian_models": models,
            "thresholds": {"ce10_binary": {"threshold": ce_th, "A_strict_f1": ce_f1},
                           "bailian_binary": {"threshold": bl_th, "A_strict_f1": bl_f1}},
            "bootstrap": {"H1_n_boot": args.n_boot, "seed": args.seed,
                          "H1_unit": "claim-clustered", "risk_coverage_n_boot": 2000},
            "h3_ce_add": "not run in this analysis (not pre-registered as confirmatory); report as future work",
        },
        "H1_primary": {
            "hypothesis": "p2_stack exact acc > Qwen binary proxy exact acc",
            "delta_exact_acc": h1["delta_exact_acc"],
            "delta_strict_agreement": h1["delta_strict_agreement"],
            "significant_ci_excludes_zero": h1_significant,
            "mcnemar_exact": mcnemar_exact(y.tolist(), exact_pred("p2_stack").tolist(),
                                           exact_pred("qwen_binary").tolist()),
        },
        "metrics": metrics,
        "secondary": {
            "paired_bootstrap": sec,
            "strict_kappa_delta_vs_bailian": kappa_delta,
            "mcnemar_holm": holm_res,
        },
        "risk_coverage": rc,
        "risk_coverage_paired_stack_minus_qwen": rc_paired,
        "preserved": preserved_block,
        "per_version": per_version,
        "stack_coef": {
            "features": ["qwen_sup", "has_cited", "three_no", "three_partial", "three_yes",
                         "ce_mean", "ce_std", "ce_min", "bailian_mean", "bailian_std"],
            "classes": [str(x) for x in clf.named_steps["logisticregression"].classes_],
            "coef": clf.named_steps["logisticregression"].coef_.round(4).tolist(),
        },
    }
    result["meta"]["label_tag"] = args.tag
    out_json = Path(args.out_json); out_doc = Path(args.out_doc)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------------- Markdown doc ----------------
    def fmt(x):
        return "—" if x is None else f"{x:.3f}" if isinstance(x, float) else str(x)

    iaa_line = ""
    iaa_path = ROOT / "results/fresh2/iaa/agreement_report.json"
    if iaa_path.exists():
        iaa_d = json.loads(iaa_path.read_text(encoding="utf-8"))
        o = iaa_d["overall"]
        iaa_line = (
            f"- 标注者间一致性（独立第二标注者，n={iaa_d['n_support_pairs']}）：exact {o['exact_agreement']:.3f}、"
            f"strict κ {o['strict_kappa']:.4f}、lenient κ {o['lenient_kappa']:.4f}、QWK {o['qwk_3class']:.4f}；"
            f"preserved κ {iaa_d['preserved']['kappa']:.4f}。第二标注者标签的敏感性结果见 "
            f"`FRESH2_CONFIRMATION_SECOND.md`；**主判定仍使用第一标注者（预注册口径）**。"
        )
    lines = [
        f"# Fresh2 独立确认：预注册分析结果（{args.tag}）",
        "",
        "日期：2026-12-16 · 预注册：`docs/PREREGISTRATION_FRESH2.md` · 数据：Fresh2（全新评论 packs）",
        "",
        f"**样本**：{len(rows_all)} 行自动评分中 {len(rows)} 行有人审标签（{len(set(groups.tolist()))} claims；"
        f"label counts {result['meta']['label_counts']}；未标注 {unlabeled} 行）。",
        f"**p2_stack**：仅在 A（250 行）上重新拟合（与 P2 完全相同的特征/模型/阈值；CE 阈值 {ce_th}，Bailian 阈值 {bl_th}）。",
        "",
        "## 1. 主终点 H1（预注册）",
        "",
        f"- Δ exact accuracy（p2_stack − Qwen binary 代理）= **{h1['delta_exact_acc']['point']:.4f}**，"
        f"claim-clustered 95% CI **[{h1['delta_exact_acc']['ci95'][0]:.4f}, {h1['delta_exact_acc']['ci95'][1]:.4f}]**，"
        f"n_boot={args.n_boot}，seed={args.seed}。",
        f"- **H1 判定：{'成立（CI 不含 0）' if h1_significant else '未确认（CI 含 0）'}**。",
        f"- 辅助 McNemar（行级 exact）：p={result['H1_primary']['mcnemar_exact']['p_value']}。",
        iaa_line,
        "",
        "## 2. 各视图指标（Fresh2，有人审标签的行）",
        "",
        "| 视图 | exact acc | macro-F1 | QWK | strict κ | strict acc | lenient κ | partial R | ECE |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for v in VIEWS:
        m = metrics[v]
        lines.append(f"| {v} | {m['exact_accuracy']:.3f} | {m['macro_f1']:.3f} | {m['qwk']:.3f} | "
                     f"{fmt(m['strict_kappa'])} | {m['strict_acc']:.3f} | {fmt(m['lenient_kappa'])} | "
                     f"{fmt(m['partial_recall'])} | {m['ece']:.3f} |")
    lines += [
        "",
        "## 3. 次要终点（预注册 family：3 个 McNemar，Holm 校正）",
        "",
        "| 比较 | 要点估计 / CI | McNemar p（raw → Holm） |",
        "|---|---|---|",
        f"| stack vs Qwen（strict 正确） | Δstrict acc {sec['stack_vs_qwen_strict']['delta_strict_agreement']['point']:+.4f} "
        f"[{sec['stack_vs_qwen_strict']['delta_strict_agreement']['ci95'][0]:+.4f}, {sec['stack_vs_qwen_strict']['delta_strict_agreement']['ci95'][1]:+.4f}] | "
        f"{holm_res['stack_vs_qwen_strict']['p_raw']} → {holm_res['stack_vs_qwen_strict']['p_holm']} |",
        f"| stack vs Bailian binary（strict 正确） | Δstrict acc {sec['stack_vs_bailian_strict']['delta_strict_agreement']['point']:+.4f} "
        f"[{sec['stack_vs_bailian_strict']['delta_strict_agreement']['ci95'][0]:+.4f}, {sec['stack_vs_bailian_strict']['delta_strict_agreement']['ci95'][1]:+.4f}]；"
        f"Δstrict κ {fmt(kappa_delta['delta_strict_kappa']['point'])} "
        f"[{fmt(kappa_delta['delta_strict_kappa']['ci95'][0] if kappa_delta['delta_strict_kappa']['ci95'] else None)}, "
        f"{fmt(kappa_delta['delta_strict_kappa']['ci95'][1] if kappa_delta['delta_strict_kappa']['ci95'] else None)}] | "
        f"{holm_res['stack_vs_bailian_strict']['p_raw']} → {holm_res['stack_vs_bailian_strict']['p_holm']} |",
        f"| stack vs Bailian binary（exact 正确） | Δexact acc {sec['stack_vs_bailian_exact']['delta_exact_acc']['point']:+.4f} "
        f"[{sec['stack_vs_bailian_exact']['delta_exact_acc']['ci95'][0]:+.4f}, {sec['stack_vs_bailian_exact']['delta_exact_acc']['ci95'][1]:+.4f}] | "
        f"{holm_res['stack_vs_bailian_exact']['p_raw']} → {holm_res['stack_vs_bailian_exact']['p_holm']} |",
        "",
        "## 4. 风险–覆盖（p2_stack；50% / 60% / 80% / 100%）",
        "",
        "> 注意：Qwen binary 输出 one-hot（置信度全为 1，无法排序），“与 Qwen 的 Δexact”按行序取前 k 行，仅为形式参考，",
        "> 不是有效的选择性审计对比；有效的排序来自 p2_stack 自身的后验概率。",
        "",
        "| coverage | n_auto | exact acc | strict agr | lenient agr | exact acc 95% CI | 与 Qwen 的 Δexact（参考；Qwen 无置信排序）[95% CI] |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in rc["p2_stack"]["curve"]:
        cov = row["coverage"]
        ci = rc["p2_stack"]["bootstrap_exact_acc_ci"][str(cov)]["exact_accuracy_ci"]
        pc = rc_paired[str(cov)]
        lines.append(f"| {int(100 * cov)}% | {row['n_auto']} | {row['exact_accuracy']:.3f} | "
                     f"{row['strict_agreement']:.3f} | {row['lenient_agreement']:.3f} | "
                     f"[{ci[0]:.3f}, {ci[1]:.3f}] | {pc['delta_exact_point']:+.4f} "
                     f"[{pc['delta_exact_ci95'][0]:+.4f}, {pc['delta_exact_ci95'][1]:+.4f}] |")
    lines += [
        "",
        "## 5. preserved / 按版本拆分（描述性）",
        "",
        f"- preserved：n={preserved_block.get('n', 0)}；human preserved rate={fmt(preserved_block.get('preserved_rate'))}；"
        f"human strict & preserved={preserved_block.get('human_strict_and_preserved', '—')}；"
        f"stack strict & preserved={preserved_block.get('stack_strict_and_preserved', '—')}。",
        "",
        "| 版本 | n | Qwen exact | p2_stack exact | p2_stack strict acc | Bailian strict acc |",
        "|---|---|---|---|---|---|",
    ]
    for ver, d in per_version.items():
        lines.append(f"| {ver} | {d['n']} | {d['qwen_exact']:.3f} | {d['stack_exact']:.3f} | "
                     f"{d['stack_strict_acc']:.3f} | {d['bailian_strict_acc']:.3f} |")
    lines += [
        "",
        "## 6. 预注册偏差与限制",
        "",
        "- 本分析是一次性确认；H3（`ce_add` 修复）未在此脚本中运行，按预注册标为 future work / 探索性，不进入确认性结论。",
        "- 人审：第一标注者为主分析（预注册口径）；第二独立标注者用于 IAA 与敏感性分析，不替换主分析（Fresh2 strict κ=0.646、lenient κ=0.954；A/B 50 条第二标注者 strict κ=0.810）。",
        "- Fresh2 是同一中文电商评论数据集上的新评论 packs（含新品类洗发水），不是跨域泛化测试；100 claims 仍属小样本。",
        "- 百炼是自动远程 judge 面板，不是人审金标；若某个模型缺失，脚本会直接失败并报告，不做静默丢弃。",
        "- 所有结果（含阴性/不显著）须原样报告；不得只报显著项或事后改主终点。",
        "",
    ]
    out_doc.parent.mkdir(parents=True, exist_ok=True)
    out_doc.write_text("\n".join(lines), encoding="utf-8")
    print("wrote", out_json, out_doc)


if __name__ == "__main__":
    main()
