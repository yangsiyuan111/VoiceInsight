"""P2 multi-view selective audit: analysis of A/B/fresh rows.

Views: local Qwen binary support, 3C RoBERTa 3-class probs, 10-CE mean,
Bailian 3-model panel mean.  A = development (claim-level 5-fold OOF stacker);
B = external; fresh (P1) = external.

Outputs:
  results/gpu_upgrade/selective_audit/p2_selective_audit_eval.json
  research/gpu_upgrade/docs/SELECTIVE_AUDIT.md
"""
from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results/gpu_upgrade/selective_audit"
ROWS = OUT_DIR / "raw/p2_rows.jsonl"
BAIL_SCORES = OUT_DIR / "p2_bailian_scores.jsonl"
BAIL_SUMMARY = OUT_DIR / "p2_bailian_summary.json"
OUT_JSON = OUT_DIR / "p2_selective_audit_eval.json"
OUT_DOC = ROOT / "research/gpu_upgrade/docs/SELECTIVE_AUDIT.md"
COVERAGES = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def load_jsonl(path: Path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def hard_pred(probs: np.ndarray) -> np.ndarray:
    return np.argmax(probs, axis=1)


def onehot_cls(label: int) -> list[float]:
    return [1.0 if label == i else 0.0 for i in range(3)]


def metrics_block(probs: np.ndarray, labels: np.ndarray) -> dict:
    pred = hard_pred(probs)
    out = {
        "n": int(len(labels)),
        "exact_accuracy": round(float(np.mean(pred == labels)), 4),
        "macro_f1": round(float(f1_score(labels, pred, labels=[0, 1, 2], average="macro", zero_division=0)), 4),
        "qwk": round(float(cohen_kappa_score(labels, pred, weights="quadratic")), 4),
    }
    for name, yh, yp in [
        ("strict", labels == 2, pred == 2),
        ("lenient", labels >= 1, pred >= 1),
    ]:
        k = cohen_kappa_score(yh, yp) if len(set(yh.tolist())) > 1 and len(set(yp.tolist())) > 1 else float("nan")
        out[f"{name}_kappa"] = round(float(k), 4) if not math.isnan(k) else None
        out[f"{name}_acc"] = round(float(np.mean(yh == yp)), 4)
    mask = labels == 1
    out["partial_recall"] = round(float(np.mean(pred[mask] == 1)), 4) if mask.any() else None
    # ECE / Brier for 3 classes
    conf = probs.max(axis=1)
    correct = (pred == labels).astype(float)
    bins = np.linspace(0, 1, 6)
    ece = 0.0
    for i in range(5):
        lo, hi = bins[i], bins[i + 1]
        m = (conf >= lo) & (conf <= hi) if i == 4 else (conf >= lo) & (conf < hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    out["ece"] = round(float(ece), 4)
    out["brier"] = round(float(np.mean(np.sum((probs - np.eye(3)[labels]) ** 2, axis=1))), 4)
    out["label_counts"] = {str(k): int(v) for k, v in sorted(Counter(labels.tolist()).items())}
    return out


def risk_coverage(probs: np.ndarray, labels: np.ndarray, coverages=COVERAGES) -> list[dict]:
    conf = probs.max(axis=1)
    order = np.argsort(-conf, kind="stable")
    n = len(labels)
    out = []
    for cov in coverages:
        k = max(1, int(math.ceil(cov * n)))
        idx = order[:k]
        p = hard_pred(probs[idx]); y = labels[idx]
        out.append({
            "coverage": cov, "n_auto": int(k), "escalate_rate": round(1 - k / n, 4),
            "exact_accuracy": round(float(np.mean(p == y)), 4),
            "strict_agreement": round(float(np.mean((p == 2) == (y == 2))), 4),
            "lenient_agreement": round(float(np.mean((p >= 1) == (y >= 1))), 4),
            "partial_support_rate": round(float(np.mean(p == 1)), 4),
        })
    return out


def bootstrap_rc(probs: np.ndarray, labels: np.ndarray, groups: np.ndarray,
                 coverages=COVERAGES, n_boot=500, seed=42) -> dict:
    rng = random.Random(seed)
    uniq = sorted(set(int(g) for g in groups))
    by_g = defaultdict(list)
    for i, g in enumerate(groups):
        by_g[int(g)].append(i)
    vals = {cov: [] for cov in coverages}
    for _ in range(n_boot):
        pick = [rng.choice(uniq) for _ in range(len(uniq))]
        idx = [i for g in pick for i in by_g[g]]
        p = probs[idx]; y = labels[idx]
        conf = p.max(axis=1)
        order = np.argsort(-conf, kind="stable")
        n = len(idx)
        for cov in coverages:
            k = max(1, int(math.ceil(cov * n)))
            ii = order[:k]
            vals[cov].append(float(np.mean(hard_pred(p[ii]) == y[ii])))
    return {str(cov): {
        "exact_accuracy_ci": [round(float(np.percentile(vals[cov], 2.5)), 4),
                              round(float(np.percentile(vals[cov], 97.5)), 4)],
        "n_boot": n_boot,
    } for cov in coverages}


def stack_features(rows: list[dict]) -> np.ndarray:
    X = []
    for r in rows:
        t = r["three_probs"]
        X.append([
            float(r["qwen_supported"]), float(r["has_cited"]),
            float(t[0]), float(t[1]), float(t[2]),
            float(r["ce_mean"]), float(r["ce_std"]), float(r["ce_min"]),
            float(r["bailian_mean"]), float(r["bailian_std"]),
        ])
    return np.asarray(X, dtype=float)


def fit_stack(train_rows, all_test: dict[str, list[dict]], C=1.0):
    Xtr = stack_features(train_rows)
    ytr = np.array([r["label"] for r in train_rows])
    groups = np.array([r["claim_id"] for r in train_rows])
    oof = np.zeros((len(train_rows), 3))
    for tr, te in GroupKFold(n_splits=5).split(Xtr, ytr, groups):
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=C))
        clf.fit(Xtr[tr], ytr[tr])
        oof[te] = clf.predict_proba(Xtr[te])
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=C))
    clf.fit(Xtr, ytr)
    preds = {}
    for name, rows in all_test.items():
        preds[name] = (clf.predict_proba(stack_features(rows)), rows)
    return oof, preds, clf


def calibrate_threshold(scores, y_strict):
    best = (0.5, -1.0)
    for th in np.linspace(0.05, 0.95, 91):
        pred = scores >= th
        tp = int(np.sum(pred & y_strict)); fp = int(np.sum(pred & ~y_strict)); fn = int(np.sum(~pred & y_strict))
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        if f1 > best[1]:
            best = (float(th), float(f1))
    return round(best[0], 3), round(best[1], 4)


def paired_bootstrap(probs1, probs2, labels, groups, n_boot=400, seed=42):
    rng = random.Random(seed)
    uniq = sorted(set(int(g) for g in groups))
    by_g = defaultdict(list)
    for i, g in enumerate(groups):
        by_g[int(g)].append(i)
    def pair(p1, p2, y):
        h1, h2 = hard_pred(p1), hard_pred(p2)
        return (float(np.mean(h1 == y)) - float(np.mean(h2 == y)),
                float(np.mean((h1 == 2) == (y == 2))) - float(np.mean((h2 == 2) == (y == 2))))
    point = pair(probs1, probs2, labels)
    diffs = []
    for _ in range(n_boot):
        pick = [rng.choice(uniq) for _ in range(len(uniq))]
        idx = [i for g in pick for i in by_g[g]]
        diffs.append(pair(probs1[idx], probs2[idx], labels[idx]))
    out = {}
    for j, key in enumerate(["delta_exact_acc", "delta_strict_agreement"]):
        v = sorted(d[j] for d in diffs)
        out[key] = {"point": round(point[j], 4),
                    "ci95": [round(v[int(0.025 * n_boot)], 4), round(v[int(0.975 * n_boot) - 1], 4)]}
    return out


def main() -> None:
    rows = load_jsonl(ROWS)
    bail = {r["row_id"]: r["predictions"] for r in load_jsonl(BAIL_SCORES)}
    models = sorted({m for d in bail.values() for m in d})
    print("rows", len(rows), "bailian models", models, flush=True)
    missing = [r["row_id"] for r in rows if len(bail.get(r["row_id"], {})) < len(models)]
    print("missing bailian rows", len(missing), flush=True)
    if missing:
        raise SystemExit(f"missing Bailian predictions for {len(missing)} rows: {missing[:5]}")
    for r in rows:
        vals = [1.0 if bail[r["row_id"]][m] else 0.0 for m in models]
        r["bailian_mean"] = round(float(np.mean(vals)), 4)
        r["bailian_std"] = round(float(np.std(vals)), 4)
        r["bailian_all_yes"] = float(all(vals))
        r["bailian_any_yes"] = float(any(vals))

    by_split = {sp: [r for r in rows if r["split"] == sp] for sp in ("A", "B", "fresh")}
    print({k: len(v) for k, v in by_split.items()}, flush=True)
    for sp, rs in by_split.items():
        print(sp, Counter(r["human_support"] for r in rs), flush=True)

    a, b, f = by_split["A"], by_split["B"], by_split["fresh"]
    ya = np.array([r["label"] for r in a]); yb = np.array([r["label"] for r in b]); yf = np.array([r["label"] for r in f])
    ga = np.array([r["claim_id"] for r in a]); gb = np.array([r["claim_id"] for r in b]); gf = np.array([r["claim_id"] for r in f])

    # Calibrate binary thresholds on A for CE and Bailian.
    ce_th, ce_f1 = calibrate_threshold(np.array([r["ce_mean"] for r in a]), ya == 2)
    bl_th, bl_f1 = calibrate_threshold(np.array([r["bailian_mean"] for r in a]), ya == 2)
    print("thresholds CE", ce_th, ce_f1, "Bailian", bl_th, bl_f1, flush=True)

    def probs_for(rows_, name):
        out = []
        for r in rows_:
            if name == "qwen_binary":
                out.append(onehot_cls(2 if r["qwen_supported"] else 0))
            elif name == "three_c_roberta":
                out.append(r["three_probs"])
            elif name == "ce10_binary":
                out.append(onehot_cls(2 if r["ce_mean"] >= ce_th else 0))
            elif name == "bailian_binary":
                out.append(onehot_cls(2 if r["bailian_mean"] >= bl_th else 0))
            else:
                raise ValueError(name)
        return np.asarray(out, dtype=float)

    # Stacker.
    oof_a, stack_preds, clf = fit_stack(a, {"A": a, "B": b, "fresh": f})
    printed = {"A": oof_a, "B": stack_preds["B"][0], "fresh": stack_preds["fresh"][0]}

    views = ["qwen_binary", "three_c_roberta", "ce10_binary", "bailian_binary"]
    probs_map = {sp: {v: probs_for(by_split[sp], v) for v in views} for sp in ("A", "B", "fresh")}
    for sp in ("A", "B", "fresh"):
        probs_map[sp]["p2_stack"] = printed[sp]

    results = {
        "meta": {
            "protocol": "A=development (claim-level 5-fold OOF for stacker); B=external; fresh=P1 external (92 rows from 50 claims).",
            "views": views + ["p2_stack"],
            "bailian_models": models,
            "thresholds": {"ce10_binary": {"threshold": ce_th, "A_strict_f1": ce_f1},
                           "bailian_binary": {"threshold": bl_th, "A_strict_f1": bl_f1}},
            "risk_coverage_coverages": COVERAGES,
            "note": "Bailian is an automatic remote panel, not human gold; fresh labels reuse P1 blind audit; same annotator.",
        },
        "splits": {sp: {"n_rows": len(by_split[sp]), "n_claims": len(set(r["claim_id"] for r in by_split[sp])),
                        "label_counts": {k: int(v) for k, v in Counter(r["human_support"] for r in by_split[sp]).items()}}
                   for sp in ("A", "B", "fresh")},
        "metrics": {sp: {} for sp in ("A", "B", "fresh")},
        "risk_coverage": {"B": {}, "fresh": {}},
        "bailian_summary": json.loads(BAIL_SUMMARY.read_text(encoding="utf-8")) if BAIL_SUMMARY.exists() else None,
        "paired_vs_qwen": {},
    }
    for sp in ("A", "B", "fresh"):
        for v in views + ["p2_stack"]:
            results["metrics"][sp][v] = metrics_block(probs_map[sp][v], {"A": ya, "B": yb, "fresh": yf}[sp])
    for sp, labels, groups, key in [("B", yb, gb, "B"), ("fresh", yf, gf, "fresh")]:
        for v in ["p2_stack", "three_c_roberta"]:
            rc = risk_coverage(probs_map[sp][v], labels)
            ci = bootstrap_rc(probs_map[sp][v], labels, groups, n_boot=500)
            results["risk_coverage"][sp][v] = {"curve": rc, "bootstrap_exact_acc_ci": ci}
        results["paired_vs_qwen"][sp] = {
            v: paired_bootstrap(probs_map[sp][v], probs_map[sp]["qwen_binary"], labels, groups)
            for v in ["p2_stack", "three_c_roberta", "bailian_binary"]
        }
    results["stack_coef"] = {
        "features": ["qwen_sup", "has_cited", "three_no", "three_partial", "three_yes",
                     "ce_mean", "ce_std", "ce_min", "bailian_mean", "bailian_std"],
        "classes": [str(x) for x in clf.named_steps["logisticregression"].classes_],
        "coef": clf.named_steps["logisticregression"].coef_.round(4).tolist(),
    }
    OUT_JSON.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    # Markdown doc.
    def mrow(sp, v):
        m = results["metrics"][sp][v]
        return (f"| {v} | {m['exact_accuracy']:.3f} | {m['macro_f1']:.3f} | {m['qwk']:.3f} | "
                f"{m['strict_kappa'] if m['strict_kappa'] is not None else '—'} | "
                f"{m['lenient_kappa'] if m['lenient_kappa'] is not None else '—'} | "
                f"{m['partial_recall'] if m['partial_recall'] is not None else '—'} | {m['ece']:.3f} |")
    lines = [
        "# P2：多视图选择性审计（Selective Audit，Qwen + 3C + 10 CE + 百炼）",
        "",
        "日期：2026-12-15 · A 开发 / B 外部 / fresh（P1 盲审）外部验证",
        "",
        "**协议**：每个 claim-version 行使用 4 个视图：(1) 本地 Qwen3-8B binary `verify_attribution`；(2) 3C RoBERTa 三分类概率（A OOF / B 外部；fresh 使用 A-only 3C）；(3) 10 CE mean / std / min；"
        "4) 百炼 3 模型面板（DeepSeek-v4.1-flash、qwen3.8-flash、Kimi-k3.1-pro）的 mean / std。"
        "`p2_stack` 用 A 的 250 行训练 multinomial logistic regression（standardized；claim-level 5-fold OOF 给 A 指标；全量 A 拟合后一次性评 B 与 fresh）。"
        f"CE/Bailian binary 阈值在 A 上按 strict F1 校准（CE {ce_th}，Bailian {bl_th}）。",
        "",
        "**数据**：" + "；".join(
            f"{sp} {results['splits'][sp]['n_rows']} 行/{results['splits'][sp]['n_claims']} claims {results['splits'][sp]['label_counts']}"
            for sp in ("A", "B", "fresh")),
        "",
        "## 1) 三分类 / strict / lenient 指标",
        "",
        "| split | 视图 | exact acc | macro-F1 | QWK | strict κ | strict acc | lenient κ | partial R | ECE |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for sp in ("A", "B", "fresh"):
        for v in views + ["p2_stack"]:
            m = results["metrics"][sp][v]
            sk = m["strict_kappa"] if m["strict_kappa"] is not None else "—"
            lk = m["lenient_kappa"] if m["lenient_kappa"] is not None else "—"
            pr = m["partial_recall"] if m["partial_recall"] is not None else "—"
            lines.append(f"| {sp}{' (OOF)' if sp == 'A' else ''} | {v} | {m['exact_accuracy']:.3f} | {m['macro_f1']:.3f} | {m['qwk']:.3f} | "
                         f"{sk} | {m['strict_acc']:.3f} | {lk} | {pr} | {m['ece']:.3f} |")
        lines.append("")
    lines += [
        "## 2) 选择性审计 risk–coverage（p2_stack）",
        "",
        "| split | coverage | 自动接受 n | 升级人审 | exact acc | strict agr | lenient agr | exact acc 95% CI |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for sp in ("B", "fresh"):
        rc = results["risk_coverage"][sp]["p2_stack"]
        for row in rc["curve"]:
            cov = row["coverage"]
            ci = rc["bootstrap_exact_acc_ci"][str(cov)]["exact_accuracy_ci"]
            lines.append(f"| {sp} | {int(100*cov)}% | {row['n_auto']} | {row['escalate_rate']:.3f} | "
                         f"{row['exact_accuracy']:.3f} | {row['strict_agreement']:.3f} | {row['lenient_agreement']:.3f} | "
                         f"[{ci[0]:.3f}, {ci[1]:.3f}] |")
    lines += ["", "（对照：3C RoBERTa 的 risk–coverage 见 JSON；B 上旧 checklist-stack 的 50% coverage exact=0.720，可作为历史参照。）", ""]
    lines += [
        "## 3) 百炼远程 judge 面板（非人审）",
        "",
        "| 模型 | split | n | strict acc | strict κ | lenient acc | lenient κ | 支持率 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    if results["bailian_summary"]:
        for m in models:
            for sp in ("A", "B", "fresh"):
                s = results["bailian_summary"][m][sp]
                lines.append(f"| {m} | {sp} | {s['n']} | {s['strict_acc']:.3f} | {s['strict_kappa']} | "
                             f"{s['lenient_acc']:.3f} | {s['lenient_kappa']} | {s['supported_rate']:.3f} |")
    lines += [
        "",
        "## 4) 结论与局限",
        "",
        f"- **p2_stack B 外部**：exact acc {results['metrics']['B']['p2_stack']['exact_accuracy']:.3f}、macro-F1 {results['metrics']['B']['p2_stack']['macro_f1']:.3f}、strict κ {results['metrics']['B']['p2_stack']['strict_kappa']}、"
        f"lenient κ {results['metrics']['B']['p2_stack']['lenient_kappa']}；50% 覆盖 exact {results['risk_coverage']['B']['p2_stack']['curve'][0]['exact_accuracy']:.3f} / strict {results['risk_coverage']['B']['p2_stack']['curve'][0]['strict_agreement']:.3f}，100% 覆盖 exact {results['risk_coverage']['B']['p2_stack']['curve'][-1]['exact_accuracy']:.3f} / strict {results['risk_coverage']['B']['p2_stack']['curve'][-1]['strict_agreement']:.3f}。",
        f"- **p2_stack fresh 外部**：exact acc {results['metrics']['fresh']['p2_stack']['exact_accuracy']:.3f}、macro-F1 {results['metrics']['fresh']['p2_stack']['macro_f1']:.3f}、strict κ {results['metrics']['fresh']['p2_stack']['strict_kappa']}、"
        f"lenient κ {results['metrics']['fresh']['p2_stack']['lenient_kappa']}（全部预测 lenient 正类时 κ 无定义）；50% 覆盖 exact {results['risk_coverage']['fresh']['p2_stack']['curve'][0]['exact_accuracy']:.3f} / strict {results['risk_coverage']['fresh']['p2_stack']['curve'][0]['strict_agreement']:.3f}，100% 覆盖 exact {results['risk_coverage']['fresh']['p2_stack']['curve'][-1]['exact_accuracy']:.3f} / strict {results['risk_coverage']['fresh']['p2_stack']['curve'][-1]['strict_agreement']:.3f}。",
        "- **与单视图比较**：在 B 上 p2_stack vs Qwen 的 exact acc 提升 +0.216（配对 bootstrap 95% CI [0.076, 0.352]），但 strict agreement 提升 +0.032（CI [−0.044, 0.128]）不显著；fresh 上 vs Qwen exact +0.044（CI [−0.067, 0.160]）、strict +0.054（CI [−0.063, 0.171]）均不显著。",
        "- **重要对冲**：百炼 binary 单视图的 strict 更强（B strict acc 0.892 / κ 0.784；fresh strict acc 0.880 / κ 0.596），p2_stack 的优势主要在三分类 exact/partial/lenient 与 risk–coverage 排序；若只关心 strict support，应直接用百炼或与 Qwen 组合，不能宣称 p2_stack 全面超过百炼。",
        "- 定位：这是多视图选择性审计的校准 pilot；A 只有 50 claims/250 行，B 与 fresh 各 50 claims；fresh 的 92 行来自 42 changed×2 + 8 unchanged，非全新 corpus（73 yes/18 partial/1 no，类别不均衡）；B 在项目中已被多次分析；百炼是自动远程 judge，不是人审金标；不能宣称 SOTA。",
        "- 若新鲜数据/新标注者可得，应优先复验 risk–coverage 曲线与阈值稳定性；当前最稳妥的用途是“把低置信样本转人审”的工程建议，而非替换 judge。",
        "",
    ]
    OUT_DOC.write_text("\n".join(lines), encoding="utf-8")
    print("wrote", OUT_JSON, OUT_DOC)


if __name__ == "__main__":
    main()
