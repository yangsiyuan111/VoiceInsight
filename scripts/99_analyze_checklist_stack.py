"""Analyze the checklist + self-consistency + multi-view calibration experiment.

Inputs (server-side):
  research/cra_pilot/data/human_audit.csv        (A, 50 claims / 250 rows)
  research/cra_pilot/data/human_audit_b.csv      (B, 50 claims / 250 rows)
  research/cra_pilot/results/judge_scores.jsonl  (Qwen / BERT / RoBERTa binary judges)
  results/gpu_upgrade/checklist_stack/three_c_ab_probs.json (3C RoBERTa A OOF / B external)
  results/gpu_upgrade/checklist_stack/checklist_qwen_{A,B}_rows.json (new checklist judge)

Outputs:
  results/gpu_upgrade/checklist_stack/checklist_stack_eval.json
  research/gpu_upgrade/docs/CHECKLIST_STACK.md

Evaluation protocol (pre-registered):
  * A = development set: claim-level 5-fold OOF for all stackers.
  * B = external test set: touched once; no prompt / hyperparameter selection on B.
  * Primary endpoints on B: QWK, partial recall, strict kappa, lenient kappa.
  * Secondary: accuracy, macro-F1, ECE/Brier, selective risk-coverage.
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("pj", ROOT / "scripts/88_train_partial_judge.py")
pj = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pj)

STACK_DIR = ROOT / "results/gpu_upgrade/checklist_stack"
OUT_JSON = STACK_DIR / "checklist_stack_eval.json"
OUT_DOC = ROOT / "research/gpu_upgrade/docs/CHECKLIST_STACK.md"

HUMAN_A = ROOT / "research/cra_pilot/data/human_audit.csv"
HUMAN_B = ROOT / "research/cra_pilot/data/human_audit_b.csv"
JUDGE_SCORES = ROOT / "research/cra_pilot/results/judge_scores.jsonl"
THREE_C = STACK_DIR / "three_c_ab_probs.json"
CHECK_A = STACK_DIR / "checklist_qwen_A_rows.json"
CHECK_B = STACK_DIR / "checklist_qwen_B_rows.json"
SAMP_A = STACK_DIR / "checklist_qwen_A_samples.jsonl"
SAMP_B = STACK_DIR / "checklist_qwen_B_samples.jsonl"

VERSIONS = ["original", "P1_remove", "P2_replace", "P3_paraphrase", "P4_weaken"]
COVERAGES = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def load_csv(path: Path) -> list[dict]:
    return pj.load_csv(path)


def build_base_rows(csv_path: Path) -> list[dict]:
    claims = {c["claim_id"]: c for c in pj.load_jsonl(pj.CLAIMS)}
    scores = {(int(r["claim_id"]), r["version"]): r
              for r in load_jsonl(JUDGE_SCORES)}
    rows = []
    for r in load_csv(csv_path):
        cid = int(r["claim_id"])
        ver = r["version"]
        cited = [x for x in (r.get("cited_ids") or "").split("|") if x]
        js = scores[(cid, ver)]["judges"]
        rows.append({
            "claim_id": cid, "version": ver, "claim": r["claim"],
            "label": pj.LABELS[(r.get("human_support") or "").strip().lower()],
            "human": (r.get("human_support") or "").strip().lower(),
            "n_cited": len(cited),
            "qwen_sup": 1.0 if js.get("qwen", {}).get("supported") else 0.0,
            "bert_sup": 1.0 if js.get("bert", {}).get("supported") else 0.0,
            "roberta_sup": 1.0 if js.get("roberta", {}).get("supported") else 0.0,
            "bert_score": float(js.get("bert", {}).get("score", 0.0)),
            "roberta_score": float(js.get("roberta", {}).get("score", 0.0)),
            "bert_mean": float(js.get("bert", {}).get("mean_score", 0.0)),
            "roberta_mean": float(js.get("roberta", {}).get("mean_score", 0.0)),
        })
    return rows


def attach_features(rows: list[dict], three_path: list[dict], check_path: list[dict]) -> None:
    three = {(int(x["claim_id"]), x["version"]): x["probs"] for x in three_path}
    chk = {(int(x["claim_id"]), x["version"]): x for x in check_path}
    for r in rows:
        key = (r["claim_id"], r["version"])
        assert key in three, key
        assert key in chk, key
        r["three"] = [float(x) for x in three[key]]
        c = chk[key]
        r["chk_rule"] = [float(x) for x in c["rule_probs"]]
        r["chk_verdict"] = [float(x) for x in c["verdict_probs"]]
        r["check_rates"] = c.get("check_rates", {})
        r["n_valid_samples"] = c.get("n_valid", 0)
        r["n_samples"] = c.get("n_samples", 0)
        r["mean_consistent"] = c.get("mean_consistent")
        r["has_cited"] = 1.0 if r["n_cited"] > 0 else 0.0


def onehot(label: int) -> list[float]:
    return [1.0 if label == i else 0.0 for i in range(3)]


def make_probs(rows: list[dict], kind: str) -> np.ndarray:
    out = []
    for r in rows:
        if kind == "qwen":
            h = 2 if r["qwen_sup"] > 0.5 else 0
            out.append(onehot(h))
        elif kind == "bert":
            h = 2 if r["bert_sup"] > 0.5 else 0
            out.append(onehot(h))
        elif kind == "roberta":
            h = 2 if r["roberta_sup"] > 0.5 else 0
            out.append(onehot(h))
        elif kind == "three":
            out.append(r["three"])
        elif kind == "chk_rule":
            out.append(r["chk_rule"])
        elif kind == "chk_verdict":
            out.append(r["chk_verdict"])
        else:
            raise ValueError(kind)
    return np.asarray(out, dtype=float)


def hard_pred(probs: np.ndarray) -> np.ndarray:
    return np.argmax(probs, axis=1)


def ece_brier(probs: np.ndarray, labels: np.ndarray, n_bins: int = 5) -> dict:
    pred = hard_pred(probs)
    conf = probs.max(axis=1)
    correct = (pred == labels).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            m = (conf >= lo) & (conf <= hi)
        else:
            m = (conf >= lo) & (conf < hi)
        if m.any():
            ece += (m.mean()) * abs(correct[m].mean() - conf[m].mean())
    brier = float(np.mean(np.sum((probs - np.eye(3)[labels]) ** 2, axis=1)))
    return {"ece": round(float(ece), 4), "brier": round(brier, 4),
            "n_bins": n_bins}


def risk_coverage(probs: np.ndarray, labels: np.ndarray,
                  coverages: list[float]) -> list[dict]:
    conf = probs.max(axis=1)
    order = np.argsort(-conf, kind="stable")
    n = len(labels)
    out = []
    for cov in coverages:
        k = max(1, int(math.ceil(cov * n)))
        idx = order[:k]
        p = hard_pred(probs[idx])
        y = labels[idx]
        out.append({
            "coverage": cov, "n_auto": int(k), "escalate_rate": round(1 - k / n, 4),
            "exact_accuracy": round(float(np.mean(p == y)), 4),
            "strict_agreement": round(float(np.mean((p == 2) == (y == 2))), 4),
            "lenient_agreement": round(float(np.mean((p >= 1) == (y >= 1))), 4),
            "partial_support_rate": round(float(np.mean(p == 1)), 4),
        })
    return out


def bootstrap_rc(probs: np.ndarray, labels: np.ndarray, groups: np.ndarray,
                 coverages: list[float], n_boot: int = 500, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    unique = np.unique(groups)
    vals = {cov: [] for cov in coverages}
    for _ in range(n_boot):
        pick = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([np.where(groups == g)[0] for g in pick])
        p_all = probs[idx]
        y_all = labels[idx]
        conf = p_all.max(axis=1)
        order = np.argsort(-conf, kind="stable")
        n = len(idx)
        for cov in coverages:
            k = max(1, int(math.ceil(cov * n)))
            ii = order[:k]
            vals[cov].append(float(np.mean(hard_pred(p_all[ii]) == y_all[ii])))
    out = {}
    for cov in coverages:
        v = vals[cov]
        out[str(cov)] = {
            "exact_accuracy_ci": [round(float(np.percentile(v, 2.5)), 4),
                                  round(float(np.percentile(v, 97.5)), 4)],
            "n_boot": n_boot,
        }
    return out


def features(rows: list[dict], kind: str) -> np.ndarray:
    feats = []
    for r in rows:
        base = [r["qwen_sup"], r["has_cited"]]
        three = r["three"]
        chk = r["chk_rule"]
        chkv = r["chk_verdict"]
        rates = [r["check_rates"].get(k, 0.0) for k in
                 ["aspect_ok", "polarity_ok", "strength_ok", "scope_ok"]]
        if kind == "qwen3c":
            v = base + three
        elif kind == "qwen3c_check":
            v = base + three + chk
        elif kind == "qwen3c_check_rates":
            v = base + three + chk + rates
        elif kind == "qwen3c_check_verdict":
            v = base + three + chkv
        elif kind == "three_check":
            v = [r["has_cited"]] + three + chk
        elif kind == "three_rates":
            v = [r["has_cited"]] + three + rates
        elif kind == "all":
            v = base + three + chk + [r["bert_score"], r["roberta_score"]]
        elif kind == "all_verdict":
            v = base + three + chkv + [r["bert_score"], r["roberta_score"]]
        else:
            raise ValueError(kind)
        feats.append(v)
    return np.asarray(feats, dtype=float)


def fit_predict_stacker(train_rows: list[dict], test_rows: list[dict], kind: str,
                        C: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    Xtr = features(train_rows, kind)
    ytr = np.array([r["label"] for r in train_rows])
    groups = np.array([r["claim_id"] for r in train_rows])
    gkf = GroupKFold(n_splits=5)
    oof = np.zeros((len(train_rows), 3))
    for tr, te in gkf.split(Xtr, ytr, groups):
        clf = LogisticRegression(max_iter=5000, C=C)
        clf.fit(Xtr[tr], ytr[tr])
        oof[te] = clf.predict_proba(Xtr[te])
    clf = LogisticRegression(max_iter=5000, C=C)
    clf.fit(Xtr, ytr)
    Xte = features(test_rows, kind)
    return oof, clf.predict_proba(Xte)


def metrics_block(probs: np.ndarray, labels: np.ndarray, groups: np.ndarray) -> dict:
    m = pj.metrics(probs, labels)
    m["bootstrap"] = pj.bootstrap(probs, labels, groups)
    m["calibration"] = ece_brier(probs, labels)
    return m


def _metrics_for_pair(probs: np.ndarray, labels: np.ndarray) -> dict:
    pred = hard_pred(probs)
    out = {
        "accuracy": float(np.mean(pred == labels)),
        "qwk": float(cohen_kappa_score(labels, pred, weights="quadratic")),
    }
    for mode, yh in [("strict", labels == 2), ("lenient", labels >= 1)]:
        yp = pred == 2 if mode == "strict" else pred >= 1
        out[mode] = (float(cohen_kappa_score(yh, yp))
                     if len(set(yh.tolist())) > 1 and len(set(yp.tolist())) > 1
                     else None)
    return out


def paired_bootstrap(probs1: np.ndarray, probs2: np.ndarray, labels: np.ndarray,
                     groups: np.ndarray, n_boot: int = 400, seed: int = 42) -> dict:
    """Claim-level paired bootstrap for delta = model1 - model2."""
    rng = np.random.default_rng(seed)
    unique = np.unique(groups)
    deltas = {k: [] for k in ["accuracy", "qwk", "strict", "lenient"]}
    full1 = _metrics_for_pair(probs1, labels)
    full2 = _metrics_for_pair(probs2, labels)
    for _ in range(n_boot):
        pick = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([np.where(groups == g)[0] for g in pick])
        m1 = _metrics_for_pair(probs1[idx], labels[idx])
        m2 = _metrics_for_pair(probs2[idx], labels[idx])
        for k in deltas:
            if m1[k] is not None and m2[k] is not None:
                deltas[k].append(m1[k] - m2[k])
    out = {}
    for k, v in deltas.items():
        out[k] = {
            "delta_point": round(full1[k] - full2[k], 4) if full1[k] is not None and full2[k] is not None else None,
            "ci95": [round(float(np.percentile(v, 2.5)), 4),
                     round(float(np.percentile(v, 97.5)), 4)] if v else [None, None],
            "n_boot": len(v),
        }
    return out


def main() -> None:
    a = build_base_rows(HUMAN_A)
    b = build_base_rows(HUMAN_B)
    three = json.loads(THREE_C.read_text(encoding="utf-8"))
    chk_a = json.loads(CHECK_A.read_text(encoding="utf-8"))["rows"]
    chk_b = json.loads(CHECK_B.read_text(encoding="utf-8"))["rows"]
    attach_features(a, three["a_rows"], chk_a)
    attach_features(b, three["b_rows"], chk_b)
    assert len(a) == 250 and len(b) == 250
    assert set((r["claim_id"], r["version"]) for r in a).isdisjoint(
        set((r["claim_id"], r["version"]) for r in b))

    ya = np.array([r["label"] for r in a])
    yb = np.array([r["label"] for r in b])
    ga = np.array([r["claim_id"] for r in a])
    gb = np.array([r["claim_id"] for r in b])
    print("A labels", Counter(ya.tolist()), "B labels", Counter(yb.tolist()), flush=True)

    # Baselines.
    baselines = {}
    prob_maps_a: dict[str, np.ndarray] = {}
    prob_maps_b: dict[str, np.ndarray] = {}
    for name, kind in [("qwen_binary", "qwen"), ("bert_binary", "bert"),
                       ("roberta_binary", "roberta"), ("three_c_roberta", "three"),
                       ("checklist_rule", "chk_rule"), ("checklist_verdict", "chk_verdict")]:
        pa = make_probs(a, kind)
        pb = make_probs(b, kind)
        prob_maps_a[name] = pa
        prob_maps_b[name] = pb
        baselines[name] = {
            "A": metrics_block(pa, ya, ga),
            "B": metrics_block(pb, yb, gb),
        }
        print(f"[baseline] {name}: A QWK={baselines[name]['A']['qwk']} "
              f"B QWK={baselines[name]['B']['qwk']} "
              f"B strict={baselines[name]['B']['strict']['kappa']} "
              f"B lenient={baselines[name]['B']['lenient']['kappa']}", flush=True)

    # Stackers.
    stacks = {}
    for name, kind, C in [
        ("stack_qwen3c", "qwen3c", 1.0),
        ("stack_three_check", "three_check", 1.0),
        ("stack_three_rates", "three_rates", 1.0),
        ("stack_qwen3c_check", "qwen3c_check", 1.0),
        ("stack_qwen3c_check_rates", "qwen3c_check_rates", 1.0),
        ("stack_qwen3c_check_verdict", "qwen3c_check_verdict", 1.0),
        ("stack_all", "all", 0.5),
        ("stack_all_verdict", "all_verdict", 0.5),
    ]:
        oof_a, prob_b = fit_predict_stacker(a, b, kind, C=C)
        prob_maps_a[name] = oof_a
        prob_maps_b[name] = prob_b
        stacks[name] = {
            "kind": kind, "C": C,
            "A": metrics_block(oof_a, ya, ga),
            "B": metrics_block(prob_b, yb, gb),
        }
        print(f"[stack] {name}: A QWK={stacks[name]['A']['qwk']} "
              f"B QWK={stacks[name]['B']['qwk']} "
              f"B strict={stacks[name]['B']['strict']['kappa']} "
              f"B lenient={stacks[name]['B']['lenient']['kappa']}", flush=True)

    # Primary / secondary selection is fixed a priori, NOT selected on B.
    primary = "stack_qwen3c_check"
    prob_b_primary = prob_maps_b[primary]
    rc = {
        "primary_model": primary,
        "B": risk_coverage(prob_b_primary, yb, COVERAGES),
        "B_bootstrap": bootstrap_rc(prob_b_primary, yb, gb, COVERAGES),
        "stack_qwen3c_B": risk_coverage(prob_maps_b["stack_qwen3c"], yb, COVERAGES),
        "stack_qwen3c_B_bootstrap": bootstrap_rc(prob_maps_b["stack_qwen3c"], yb, gb, COVERAGES),
        "stack_qwen3c_check_verdict_B": risk_coverage(
            prob_maps_b["stack_qwen3c_check_verdict"], yb, COVERAGES),
    }
    # Also risk-coverage for baselines (point estimates only).
    rc["baselines_B"] = {
        "three_c_roberta": risk_coverage(prob_maps_b["three_c_roberta"], yb, COVERAGES),
        "checklist_rule": risk_coverage(prob_maps_b["checklist_rule"], yb, COVERAGES),
        "qwen_binary": risk_coverage(prob_maps_b["qwen_binary"], yb, COVERAGES),
    }
    # Paired claim-level bootstrap on B: primary/secondary stacks vs single judges.
    comparisons = {}
    for name1, name2 in [
        ("stack_qwen3c", "qwen_binary"),
        ("stack_qwen3c", "three_c_roberta"),
        ("stack_qwen3c_check", "qwen_binary"),
        ("stack_qwen3c_check", "three_c_roberta"),
        ("stack_qwen3c_check_verdict", "qwen_binary"),
        ("stack_qwen3c_check_verdict", "three_c_roberta"),
    ]:
        comparisons[f"{name1}__vs__{name2}"] = paired_bootstrap(
            prob_maps_b[name1], prob_maps_b[name2], yb, gb)
        print(f"[pair] {name1} vs {name2}:", comparisons[f"{name1}__vs__{name2}"], flush=True)

    # Self-consistency ablation from sample-level parsed outputs.
    def sc_ablation(samples_path: Path, rows: list[dict]) -> dict:
        by_key: dict[tuple[int, str], list[dict]] = {}
        for s in load_jsonl(samples_path):
            by_key.setdefault((int(s["claim_id"]), s["version"]), []).append(s["parsed"])
        single_correct, ens_correct, n = 0.0, 0.0, 0
        by_version_single = Counter()
        by_version_ens = Counter()
        by_version_n = Counter()
        for r in rows:
            key = (r["claim_id"], r["version"])
            pars = [p for p in by_key.get(key, []) if p.get("valid")]
            if not pars:
                continue
            n += 1
            votes = [p["rule_verdict"] for p in pars]
            single_correct += sum(1 for p in pars if pj.LABELS[p["rule_verdict"]] == r["label"]) / len(pars)
            maj = Counter(votes).most_common(1)[0][0]
            ens_correct += int(pj.LABELS[maj] == r["label"])
            by_version_n[r["version"]] += 1
            by_version_single[r["version"]] += sum(1 for p in pars if pj.LABELS[p["rule_verdict"]] == r["label"]) / len(pars)
            by_version_ens[r["version"]] += int(pj.LABELS[maj] == r["label"])
        return {
            "n_rows": n,
            "single_sample_exact_accuracy": round(single_correct / n, 4) if n else None,
            "majority_exact_accuracy": round(ens_correct / n, 4) if n else None,
            "by_version": {
                v: {
                    "n": by_version_n[v],
                    "single": round(by_version_single[v] / by_version_n[v], 4) if by_version_n[v] else None,
                    "majority": round(by_version_ens[v] / by_version_n[v], 4) if by_version_n[v] else None,
                } for v in VERSIONS if by_version_n[v]
            },
        }

    sc = {"A": sc_ablation(SAMP_A, a), "B": sc_ablation(SAMP_B, b)}

    # Rule-vs-verdict consistency summary.
    consistency = {}
    for split_name, rows in [("A", a), ("B", b)]:
        vals = [r["mean_consistent"] for r in rows if r.get("mean_consistent") is not None]
        consistency[split_name] = {
            "n_rows": len(rows),
            "mean_sample_rule_verdict_consistency": round(float(np.mean(vals)), 4) if vals else None,
        }

    # Check item rates (informational).
    check_rates = {}
    for split_name, rows in [("A", a), ("B", b)]:
        check_rates[split_name] = {
            k: round(float(np.mean([r["check_rates"].get(k, 0.0) for r in rows])), 4)
            for k in ["aspect_ok", "polarity_ok", "strength_ok", "scope_ok"]
        }

    payload = {
        "meta": {
            "protocol": "A = development (claim-level 5-fold OOF for stackers); B = external test, touched once; prompt/features/C fixed before B evaluation.",
            "primary_model": primary,
            "primary_endpoints": ["QWK", "partial_recall", "strict_kappa", "lenient_kappa"],
            "n_A_rows": len(a), "n_B_rows": len(b),
            "n_A_claims": len(set(ga.tolist())), "n_B_claims": len(set(gb.tolist())),
            "vectors_available": ["qwen_binary", "bert_binary", "roberta_binary",
                                  "three_c_roberta", "checklist_rule", "checklist_verdict"],
        },
        "baselines": baselines,
        "stacks": stacks,
        "consistency": consistency,
        "check_rates": check_rates,
        "self_consistency_ablation": sc,
        "risk_coverage": rc,
        "paired_bootstrap_B": comparisons,
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Markdown report.
    lines = [
        "# Checklist + 自一致性 + 多视图校准 Judge（A 开发 / B 外部测试）\n",
        "日期：2026-12-14 · A = 50 claims / 250 rows · B = 50 new claims / 250 rows（claim 零重叠）\n",
        "## 方法\n",
        "- 用现有 vLLM Qwen3-8B，对每条 (claim, version) 做 4 项二元 checklist（aspect / polarity / strength / scope），"
        "每行采样 N=5（temperature=0.7），得到 rule 三分类概率；同时记录模型自报 verdict。",
        "- 在 A 上拟合 5-fold claim-level GroupKFold 的 stacking / calibration；B 只做一次外部测试。",
        "- 主模型预注册：`stack_qwen3c_check`（Qwen binary + 3C RoBERTa + checklist rule + has_cited）。\n",
        "## 主结果：A OOF 与 B 外部\n",
        "| 模型 | A QWK | A partial R | A strict κ | A lenient κ | B QWK | B partial R | B strict κ | B lenient κ |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    order = [("qwen_binary", "Qwen binary"), ("bert_binary", "BERT binary"),
             ("roberta_binary", "RoBERTa binary"), ("three_c_roberta", "3C RoBERTa"),
             ("checklist_rule", "Checklist Qwen (rule)"),
             ("checklist_verdict", "Checklist Qwen (verdict)")]
    for key, label in order:
        m = baselines[key]
        lines.append(
            f"| {label} | {m['A']['qwk']} | {m['A']['partial_recall']} | "
            f"{m['A']['strict']['kappa']} | {m['A']['lenient']['kappa']} | "
            f"{m['B']['qwk']} | {m['B']['partial_recall']} | "
            f"{m['B']['strict']['kappa']} | {m['B']['lenient']['kappa']} |")
    for key in ["stack_qwen3c", "stack_three_check", "stack_three_rates",
                "stack_qwen3c_check", "stack_qwen3c_check_rates",
                "stack_qwen3c_check_verdict", "stack_all", "stack_all_verdict"]:
        m = stacks[key]
        label = key + (" *(primary)*" if key == primary else "")
        lines.append(
            f"| {label} | {m['A']['qwk']} | {m['A']['partial_recall']} | "
            f"{m['A']['strict']['kappa']} | {m['A']['lenient']['kappa']} | "
            f"{m['B']['qwk']} | {m['B']['partial_recall']} | "
            f"{m['B']['strict']['kappa']} | {m['B']['lenient']['kappa']} |")
    lines += ["", "完整指标、混淆矩阵、bootstrap CI 与 ECE/Brier 见 JSON。\n",
              "## 自一致性消融（checklist rule）\n",
              f"- A：单次采样 exact acc = {sc['A']['single_sample_exact_accuracy']} → 5 次多数投票 {sc['A']['majority_exact_accuracy']}",
              f"- B：单次采样 exact acc = {sc['B']['single_sample_exact_accuracy']} → 5 次多数投票 {sc['B']['majority_exact_accuracy']}",
              f"- rule 与 model verdict 样本级一致率：A {consistency['A']['mean_sample_rule_verdict_consistency']}，B {consistency['B']['mean_sample_rule_verdict_consistency']}\n",
              "## 选择性审计：主模型 B 风险-覆盖\n",
              "| coverage | 自动接受 n | 升级人审 | exact acc | strict agreement | lenient agreement | exact acc 95% CI (claim bootstrap) |",
              "|---|---|---|---|---|---|---|"]
    for row in rc["B"]:
        cov = row["coverage"]
        ci = rc["B_bootstrap"][str(cov)]["exact_accuracy_ci"]
        lines.append(
            f"| {cov:.0%} | {row['n_auto']} | {row['escalate_rate']:.1%} | "
            f"{row['exact_accuracy']:.3f} | {row['strict_agreement']:.3f} | "
            f"{row['lenient_agreement']:.3f} | {ci} |")
    def fmt_delta(d):
        ci = d["ci95"]
        if d["delta_point"] is None or ci[0] is None:
            return "—"
        return f"{d['delta_point']:+.4f} [{ci[0]:+.3f}, {ci[1]:+.3f}]"

    lines += ["", "## 外部 B 的配对比较（claim-level paired bootstrap，400 次）\n",
              "| 比较（左 − 右） | ΔQWK (95% CI) | Δexact acc (95% CI) | Δstrict κ | Δlenient κ |",
              "|---|---|---|---|---|"]
    for key, comp in comparisons.items():
        lines.append(
            f"| {key.replace('__vs__', ' vs ')} | {fmt_delta(comp['qwk'])} | "
            f"{fmt_delta(comp['accuracy'])} | {fmt_delta(comp['strict'])} | "
            f"{fmt_delta(comp['lenient'])} |")
    lines += ["", "## 风险-覆盖：简单 Qwen+3C 融合（B，非主模型，作为最强消融）\n",
              "| coverage | 自动接受 n | 升级人审 | exact acc | strict agreement | lenient agreement | exact acc 95% CI |",
              "|---|---|---|---|---|---|---|"]
    for row in rc["stack_qwen3c_B"]:
        cov = row["coverage"]
        ci = rc["stack_qwen3c_B_bootstrap"][str(cov)]["exact_accuracy_ci"]
        lines.append(
            f"| {cov:.0%} | {row['n_auto']} | {row['escalate_rate']:.1%} | "
            f"{row['exact_accuracy']:.3f} | {row['strict_agreement']:.3f} | "
            f"{row['lenient_agreement']:.3f} | {ci} |")
    lines += ["", "## 解读（自动生成，需人工复核）\n"]
    pm = stacks[primary]
    lines.append(
        f"- 主模型 `{primary}` 在 B 外部测试：QWK={pm['B']['qwk']}，partial recall={pm['B']['partial_recall']}，"
        f"strict κ={pm['B']['strict']['kappa']}，lenient κ={pm['B']['lenient']['kappa']}。")
    lines.append(
        f"- 对照：Qwen binary B strict κ={baselines['qwen_binary']['B']['strict']['kappa']}；"
        f"3C RoBERTa B QWK={baselines['three_c_roberta']['B']['qwk']}，lenient κ={baselines['three_c_roberta']['B']['lenient']['kappa']}；"
        f"Checklist Qwen (rule) B QWK={baselines['checklist_rule']['B']['qwk']}。")
    sq = stacks["stack_qwen3c"]
    lines.append(
        f"- **简单 Qwen+3C 融合（非主模型）** 在 B 上更强：QWK={sq['B']['qwk']}，"
        f"strict κ={sq['B']['strict']['kappa']}，lenient κ={sq['B']['lenient']['kappa']}，"
        f"partial recall={sq['B']['partial_recall']}；但它在 A OOF 上只有 QWK={sq['A']['qwk']}，"
        "说明这个小样本融合对 batch/标签分布敏感，不能宣称稳定 SOTA。")
    lines.append(
        f"- Checklist Qwen 单独在 B 上偏弱（QWK={baselines['checklist_rule']['B']['qwk']}，"
        f"partial recall={baselines['checklist_rule']['B']['partial_recall']}，ECE="
        f"{baselines['checklist_rule']['B']['calibration']['ece']}）；它的价值主要是作为融合时的稳定化特征，"
        "而不是单独 judge。")
    lines.append(
        f"- 自一致性：A 单次采样 exact acc={sc['A']['single_sample_exact_accuracy']} → 5 次多数 "
        f"{sc['A']['majority_exact_accuracy']}；B {sc['B']['single_sample_exact_accuracy']} → "
        f"{sc['B']['majority_exact_accuracy']}，提升很小。")
    lines += ["", "**局限**：B 只有 50 claims / 250 rows，且是按 Qwen 分层抽取（29 支持 / 21 不支持），不是随机样本；"
              "A 上的 stacker OOF 使用的是已有 3C OOF 特征，严格意义上仍不是完全独立的 meta-CV；"
              "所有结论只针对这批人工审计，不外推到总体。"]
    OUT_DOC.parent.mkdir(parents=True, exist_ok=True)
    OUT_DOC.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", OUT_JSON, OUT_DOC, flush=True)


if __name__ == "__main__":
    main()
