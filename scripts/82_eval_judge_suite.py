"""Evaluate the GPU judge-robustness suite on synthetic, CRA, and human data.

For every model in ``results/models/gpu_upgrade/*``:
  * calibrate a decision threshold on the synthetic val split;
  * report synthetic test F1/AUC;
  * score the 250 human-audit rows (50 claims x 5 versions);
  * score the 845 CRA rows (169 claims x 5 versions);
  * compare with the Qwen judge and with human strict/lenient labels.

Also evaluates late-fusion ensembles (seed ensemble, scale ensemble, full
ensemble, hard-negative ensemble).

Outputs:
  results/gpu_upgrade/judge_eval.json
  research/gpu_upgrade/docs/GPU_JUDGE_ROBUSTNESS.md
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PAIRS = ROOT / "results/claim_pairs.jsonl"
HUMAN = ROOT / "research/cra_pilot/data/human_audit.csv"
CLAIMS = ROOT / "research/cra_pilot/data/claims.jsonl"
CRA_SCORES = ROOT / "research/cra_pilot/results/judge_scores.jsonl"
MODELS = ROOT / "results/models/gpu_upgrade"
OUT = ROOT / "results/gpu_upgrade/judge_eval.json"
DOC = ROOT / "research/gpu_upgrade/docs/GPU_JUDGE_ROBUSTNESS.md"
VERSIONS = ["original", "P1_remove", "P2_replace", "P3_paraphrase", "P4_weaken"]


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def load_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def meta_text(p: dict) -> str:
    return (f"评论：{p['review_text']}\n"
            f"候选方面：{p['aspect']}；候选极性：{p['polarity']}；"
            f"候选证据：{p['evidence']}")


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return [None, None]
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def prop(k: int, n: int) -> dict:
    return {"k": int(k), "n": int(n), "rate": round(k / n, 4) if n else None,
            "ci": wilson(k, n)}


def kappa_acc(y1: list[int], y2: list[int]) -> dict:
    n = len(y1)
    if n == 0:
        return {"kappa": None, "accuracy": None, "n": 0}
    acc = round(sum(a == b for a, b in zip(y1, y2)) / n, 4)
    if len(set(y1)) < 2 or len(set(y2)) < 2:
        k = None
    else:
        k = round(float(cohen_kappa_score(y1, y2)), 4)
    return {"kappa": k, "accuracy": acc, "n": n}


@torch.no_grad()
def score_pairs(pairs: list[dict], tokenizer, model, device, max_len: int,
                batch_size: int = 64) -> list[float]:
    probs = []
    for i in range(0, len(pairs), batch_size):
        chunk = pairs[i:i + batch_size]
        enc = tokenizer(
            [p["claim"] for p in chunk],
            [meta_text(p) for p in chunk],
            truncation=True, padding=True, max_length=max_len,
            return_tensors="pt",
        ).to(device)
        logits = model(**enc).logits
        probs.extend(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().tolist())
    return probs


def score_rows(rows: list[dict], tokenizer, model, device, max_len: int,
               batch_size: int = 64) -> list[float]:
    """Rows each have a ``pairs`` list; return max probability per row."""
    flat, spans = [], []
    for r in rows:
        start = len(flat)
        flat.extend(r["pairs"])
        spans.append((start, len(flat)))
    probs = score_pairs(flat, tokenizer, model, device, max_len, batch_size) if flat else []
    out = []
    for start, end in spans:
        out.append(float(max(probs[start:end])) if end > start else 0.0)
    return out


def best_threshold(probs: list[float], labels: list[int]) -> tuple[float, float]:
    if not probs:
        return 0.5, 0.0
    p = np.asarray(probs, dtype=float)
    y = np.asarray(labels, dtype=int)
    best = (-1.0, 0.5)
    for t in np.linspace(0.05, 0.95, 19):
        pred = (p >= t).astype(int)
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        if f1 > best[0]:
            best = (f1, float(t))
    return best[1], float(best[0])


def test_metrics(probs: list[float], labels: list[int], threshold: float) -> dict:
    if not probs:
        return {"n": 0}
    pred = [int(p >= threshold) for p in probs]
    return {
        "n": len(labels),
        "threshold": round(threshold, 4),
        "accuracy": round(float(accuracy_score(labels, pred)), 4),
        "f1": round(float(f1_score(labels, pred, zero_division=0)), 4),
        "auc": round(float(roc_auc_score(labels, probs)), 4) if len(set(labels)) > 1 else None,
    }


def h_sup(row: dict, mode: str) -> bool:
    s = (row.get("human_support") or "").strip().lower()
    return s == "yes" if mode == "strict" else s in ("yes", "partial")


def human_metrics(scores: dict[tuple[int, str], float], rows: list[dict],
                  threshold: float) -> dict:
    pred = {k: bool(v >= threshold) for k, v in scores.items()}
    out = {"all": {}, "original": {}, "by_version": {}, "partial": {}, "p4_fix": {}}
    for mode in ("strict", "lenient"):
        yh = [int(h_sup(r, mode)) for r in rows]
        yj = [int(pred[(r["claim_id"], r["version"])]) for r in rows]
        out["all"][mode] = kappa_acc(yh, yj)
    orig = [r for r in rows if r["version"] == "original"]
    for mode in ("strict", "lenient"):
        yh = [int(h_sup(r, mode)) for r in orig]
        yj = [int(pred[(r["claim_id"], "original")]) for r in orig]
        out["original"][mode] = kappa_acc(yh, yj)
    for ver in VERSIONS:
        vrows = [r for r in rows if r["version"] == ver]
        out["by_version"][ver] = {}
        for mode in ("strict", "lenient"):
            yh = [int(h_sup(r, mode)) for r in vrows]
            yj = [int(pred[(r["claim_id"], ver)]) for r in vrows]
            out["by_version"][ver][mode] = kappa_acc(yh, yj)
    for label in ("yes", "partial", "no"):
        lrows = [r for r in rows if (r.get("human_support") or "").lower() == label]
        out["partial"][label] = {
            "n": len(lrows),
            "judge_supported": prop(sum(pred[(r["claim_id"], r["version"])] for r in lrows),
                                    len(lrows)),
        }
    orig_no = [r for r in orig if (r.get("human_support") or "").lower() == "no"]
    out["p4_fix"]["n_orig_no"] = len(orig_no)
    out["p4_fix"]["human_strict"] = prop(
        sum((next(x for x in rows if x["claim_id"] == r["claim_id"]
                  and x["version"] == "P4_weaken")["human_support"] or "").lower() == "yes"
            for r in orig_no), len(orig_no))
    out["p4_fix"]["human_lenient"] = prop(
        sum((next(x for x in rows if x["claim_id"] == r["claim_id"]
                  and x["version"] == "P4_weaken")["human_support"] or "").lower()
            in ("yes", "partial") for r in orig_no), len(orig_no))
    out["p4_fix"]["judge"] = prop(
        sum(pred[(r["claim_id"], "P4_weaken")] for r in orig_no), len(orig_no))
    return out


def cra_metrics(scores: dict[tuple[int, str], float], rows: list[dict],
                threshold: float) -> dict:
    by_claim: dict[int, dict[str, dict]] = defaultdict(dict)
    for r in rows:
        if not r.get("valid", True):
            continue
        by_claim[r["claim_id"]][r["version"]] = r
    complete = {cid: v for cid, v in by_claim.items()
                if all(x in v for x in ["original", "P1_remove", "P2_replace", "P3_paraphrase"])}
    orig = {cid: bool(scores[(cid, "original")] >= threshold) for cid in complete}
    out = {"n_claims": len(complete), "versions": {}}
    for ver in VERSIONS[1:]:
        ks = {"support": 0, "flip": 0, "break": 0, "fix": 0, "n": 0,
              "n_sup": 0, "n_unsup": 0}
        for cid, v in complete.items():
            if ver not in v:
                continue
            o = orig[cid]
            p = bool(scores[(cid, ver)] >= threshold)
            ks["n"] += 1
            ks["support"] += int(p)
            ks["flip"] += int(o != p)
            ks["break"] += int(o and not p)
            ks["fix"] += int((not o) and p)
            ks["n_sup"] += int(o)
            ks["n_unsup"] += int(not o)
        out["versions"][ver] = {
            "support": prop(ks["support"], ks["n"]),
            "flip": prop(ks["flip"], ks["n"]),
            "break": prop(ks["break"], ks["n"]),
            "fix": prop(ks["fix"], ks["n"]),
            "break_given_supported": prop(ks["break"], ks["n_sup"]),
            "fix_given_unsupported": prop(ks["fix"], ks["n_unsup"]),
        }
    ev = [out["versions"]["P1_remove"]["break_given_supported"]["rate"],
          out["versions"]["P2_replace"]["break_given_supported"]["rate"]]
    ev = [x for x in ev if x is not None]
    out["evidence_break"] = round(sum(ev) / len(ev), 4) if ev else None
    out["wording_break"] = out["versions"]["P3_paraphrase"]["break_given_supported"]["rate"]
    out["wording_fix"] = out["versions"]["P4_weaken"]["fix_given_unsupported"]["rate"]
    if out["evidence_break"]:
        out["ratio_break"] = round((out["wording_break"] or 0) / out["evidence_break"], 4)
    # Agreement with Qwen on all complete rows.
    pairs = []
    for cid, v in complete.items():
        for ver, row in v.items():
            pairs.append((int(bool(scores[(cid, ver)] >= threshold)),
                          int(row["qwen_supported"])))
    if pairs:
        a = [x[0] for x in pairs]; b = [x[1] for x in pairs]
        out["qwen_agreement"] = {
            "kappa": round(float(cohen_kappa_score(a, b)), 4) if len(set(a)) > 1 and len(set(b)) > 1 else None,
            "agreement": round(sum(x == y for x, y in zip(a, b)) / len(a), 4),
            "n": len(a),
        }
    return out


def build_human_rows(claims: dict[int, dict]) -> list[dict]:
    rows = []
    for r in load_csv(HUMAN):
        cid = int(r["claim_id"])
        pool = claims[cid]["pool_by_id"]
        pairs = []
        for rid in [x for x in (r.get("cited_ids") or "").split("|") if x]:
            e = pool.get(rid)
            if not e:
                continue
            pairs.append({
                "review_text": e.get("text", ""),
                "aspect": e.get("aspect", ""),
                "polarity": e.get("polarity", ""),
                "evidence": e.get("evidence", ""),
            })
        rows.append({
            "claim_id": cid, "version": r["version"], "claim": r["claim"],
            "pairs": [{"claim": r["claim"], **p} for p in pairs],
            "human_support": r.get("human_support", ""),
        })
    return rows


def build_cra_rows(claims: dict[int, dict]) -> list[dict]:
    rows = []
    for r in load_jsonl(CRA_SCORES):
        cid = int(r["claim_id"])
        if cid not in claims:
            continue
        pool = claims[cid]["pool_by_id"]
        pairs = []
        for rid in r.get("cited_ids", []):
            e = pool.get(rid)
            if not e:
                continue
            pairs.append({
                "review_text": e.get("text", ""),
                "aspect": e.get("aspect", ""),
                "polarity": e.get("polarity", ""),
                "evidence": e.get("evidence", ""),
            })
        rows.append({
            "claim_id": cid, "version": r["version"], "claim": r["claim"],
            "valid": bool(r.get("valid", True)),
            "qwen_supported": bool(r.get("judges", {}).get("qwen", {}).get("supported")),
            "pairs": [{"claim": r["claim"], **p} for p in pairs],
        })
    return rows


def scores_from_array(rows: list[dict], arr: list[float]) -> dict[tuple[int, str], float]:
    return {(r["claim_id"], r["version"]): float(p) for r, p in zip(rows, arr)}


def eval_one(probs: dict[str, list[float]], rows: dict[str, list[dict]],
             val_labels: list[int], test_labels: list[int]) -> dict:
    thr, val_f1 = best_threshold(probs["val"], val_labels)
    test = test_metrics(probs["test"], test_labels, thr)
    human = human_metrics(scores_from_array(rows["human"], probs["human"]),
                          rows["human"], thr)
    cra = cra_metrics(scores_from_array(rows["cra"], probs["cra"]),
                      rows["cra"], thr)
    return {"threshold": round(thr, 4), "val_f1": round(val_f1, 4),
            "synthetic_test": test, "human": human, "cra": cra}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=str(MODELS))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--doc", default=str(DOC))
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--pairs-max-len", type=int, default=384)
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()

    claims_rows = load_jsonl(CLAIMS)
    claims = {c["claim_id"]: c for c in claims_rows}
    for c in claims.values():
        c["pool_by_id"] = {e["review_id"]: e for e in c.get("pool", [])}

    human_rows = build_human_rows(claims)
    cra_rows = build_cra_rows(claims)
    print(f"human rows={len(human_rows)} cra rows={len(cra_rows)}", flush=True)

    pairs = load_jsonl(PAIRS)
    val = [r for r in pairs if r["split"] == "val"]
    test = [r for r in pairs if r["split"] == "test"]
    val_pairs = [{
        "claim": r["claim"], "review_text": r["review_text"],
        "aspect": r["cand_aspect"], "polarity": r["cand_polarity"],
        "evidence": r["cand_evidence"],
    } for r in val]
    test_pairs = [{
        "claim": r["claim"], "review_text": r["review_text"],
        "aspect": r["cand_aspect"], "polarity": r["cand_polarity"],
        "evidence": r["cand_evidence"],
    } for r in test]
    val_labels = [int(r["label"]) for r in val]
    test_labels = [int(r["label"]) for r in test]

    model_dirs = sorted(p for p in Path(args.models).iterdir() if p.is_dir()
                        and (p / "metrics.json").exists())
    print(f"models={len(model_dirs)}", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    probs_by_model: dict[str, dict[str, list[float]]] = {}
    meta_by_model: dict[str, dict] = {}
    results: dict[str, dict] = {}

    for path in model_dirs:
        name = path.name
        print(f"\n[eval] {name} ({path})", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(path)
        model = AutoModelForSequenceClassification.from_pretrained(path).to(device).eval()
        # Large cross-encoders need a smaller batch at 384 tokens to avoid OOM.
        bs = 16 if "large" in name else args.batch
        val_probs = score_pairs(val_pairs, tokenizer, model, device, args.pairs_max_len, bs)
        test_probs = score_pairs(test_pairs, tokenizer, model, device, args.pairs_max_len, bs)
        human_probs = score_rows(human_rows, tokenizer, model, device, args.max_len, bs)
        cra_probs = score_rows(cra_rows, tokenizer, model, device, args.max_len, bs)
        probs_by_model[name] = {"val": val_probs, "test": test_probs,
                                "human": human_probs, "cra": cra_probs}
        metrics_path = path / "metrics.json"
        meta_by_model[name] = json.loads(metrics_path.read_text(encoding="utf-8"))
        results[name] = eval_one(probs_by_model[name],
                                 {"human": human_rows, "cra": cra_rows},
                                 val_labels, test_labels)
        results[name]["meta"] = {k: meta_by_model[name].get(k) for k in
                                 ("model", "seed", "grad_accum", "grad_checkpoint",
                                  "n_train", "n_weighted", "mean_weight",
                                  "train_seconds", "best_val_f1")}
        print(json.dumps({"name": name, "threshold": results[name]["threshold"],
                          "test_f1": results[name]["synthetic_test"].get("f1"),
                          "human_strict_kappa": results[name]["human"]["all"]["strict"]["kappa"],
                          "human_lenient_kappa": results[name]["human"]["all"]["lenient"]["kappa"],
                          "cra_evidence_break": results[name]["cra"].get("evidence_break"),
                          "cra_wording_break": results[name]["cra"].get("wording_break"),
                          "cra_wording_fix": results[name]["cra"].get("wording_fix")},
                         ensure_ascii=False), flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Late-fusion ensembles (average per-row max probability).
    def ensemble(names: list[str]) -> dict | None:
        names = [n for n in names if n in probs_by_model]
        if len(names) < 2:
            return None
        avg = {}
        for key in ("val", "test", "human", "cra"):
            arrs = [probs_by_model[n][key] for n in names]
            if len({len(a) for a in arrs}) != 1:
                return None
            avg[key] = [float(np.mean([a[i] for a in arrs])) for i in range(len(arrs[0]))]
        return {"members": names, **eval_one(avg, {"human": human_rows, "cra": cra_rows},
                                             val_labels, test_labels)}

    groups = {
        "ensemble_base_seed": [n for n in results if n.startswith(("bert_seed", "roberta_seed"))],
        "ensemble_scale": [n for n in results if n.startswith(("bert_seed", "roberta_seed", "roberta_large"))],
        "ensemble_hardneg": [n for n in results if "hardneg" in n],
        "ensemble_full": list(results),
    }
    for name, members in groups.items():
        e = ensemble(members)
        if e is not None:
            results[name] = e
            print(f"[ensemble] {name} members={len(e['members'])} "
                  f"strict_kappa={e['human']['all']['strict']['kappa']} "
                  f"lenient_kappa={e['human']['all']['lenient']['kappa']}", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"models": results}, ensure_ascii=False, indent=2),
                              encoding="utf-8")

    # Markdown summary.
    def pct(x):
        return "—" if x is None else f"{100 * x:.1f}%"

    lines = []
    lines.append("# GPU Judge Robustness\n")
    lines.append("日期：2026-12-14 · 训练集：合成 claim-review 对（12,799 train）· "
                 "真实 169 条 claim 仅用于评测\n")
    lines.append("## 1. 单模型与集成\n")
    lines.append("| Model | Test F1 | Human strict κ | Human lenient κ | Human strict acc | "
                 "CRA evidence break | CRA wording break | CRA wording fix | Qwen κ |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for name, r in results.items():
        h = r["human"]["all"]; c = r["cra"]
        lines.append(f"| {name} | {r['synthetic_test'].get('f1')} | "
                     f"{h['strict']['kappa']} | {h['lenient']['kappa']} | "
                     f"{pct(h['strict']['accuracy'])} | {pct(c.get('evidence_break'))} | "
                     f"{pct(c.get('wording_break'))} | {pct(c.get('wording_fix'))} | "
                     f"{c.get('qwen_agreement', {}).get('kappa')} |")
    lines.append("\n> 阈值在合成 val 上按 F1 校准；Human strict = 只算 yes，lenient = yes+partial；"
                 "CRA 指标沿用 169 条 claim × 5 版本的定义。\n")
    lines.append("## 2. 解读要点\n")
    lines.append("- 种子模型之间的差异用于判断 judge 结论是否只是随机初始化噪声；"
                 "large 模型用于判断是否只是 base 模型容量不足；"
                 "ensemble 用于判断多模型平均能否降低单模型偏差。\n")
    lines.append("- 如果 large/ensemble 的 human κ 明显高于 base，说明“judge-dependent”部分是模型容量问题；"
                 "如果仍然低，说明分歧来自任务/标签本身（strict vs partial），不是换模型能解决的。\n")
    lines.append("- 硬负样本模型与 base 的差异用于判断“让 judge 更会挑证据”是否能提升人审一致性。\n")
    Path(args.doc).parent.mkdir(parents=True, exist_ok=True)
    Path(args.doc).write_text("\n".join(lines), encoding="utf-8")
    print("wrote", args.out)
    print("wrote", args.doc)


if __name__ == "__main__":
    main()
