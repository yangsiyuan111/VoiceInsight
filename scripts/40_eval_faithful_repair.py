"""Evaluate faithful claim repair: re-cite vs rewrite, with two judges.

Arms per claim:
  original   : original claim + original citations
  llm_recite : claim fixed, Qwen re-selects citations from the evidence pool
  ce_recite  : claim fixed, cross-encoder picks the best pool citation
  rewrite    : citations fixed, Qwen rewrites the claim

Judges: Qwen LLM judge + BERT/RoBERTa cross-encoder trained on synthetic reports.
Metrics: set-level attribution (Wilson CI), per-citation precision (CE),
McNemar vs original, rewrite claim drift, judge agreement (Cohen's kappa).

Run on CPU while vLLM is up:
    CUDA_VISIBLE_DEVICES="" python scripts/40_eval_faithful_repair.py \
      --model results/models/claim_verifier_bert
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import cohen_kappa_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import RESULTS
from src.eval.metrics import mcnemar_test
from src.llm.client import LLMClient
from src.report.aggregate import aggregate_category
from src.report.generate import verify_attribution

SOURCE_FILES = {
    "unverified": RESULTS / "absa_ecommerce_single_pass.jsonl",
    "verified": RESULTS / "absa_ecommerce_full.jsonl",
}
ASPECT_KEYWORDS = {
    "quality": ["质量", "做工", "耐用", "材质", "品质", "结实", "破损", "坏了", "功能"],
    "price": ["价格", "价钱", "贵", "便宜", "性价比", "划算", "值", "优惠", "折扣"],
    "logistics": ["物流", "快递", "发货", "送货", "配送", "包装", "到货", "运输"],
    "service": ["客服", "服务", "售后", "态度", "退货", "换货", "退款"],
    "appearance": ["外观", "颜值", "设计", "颜色", "好看", "漂亮", "款式"],
    "authenticity": ["正品", "真伪", "假货", "假冒", "盗版", "山寨"],
    "experience": ["体验", "使用", "好用", "易用", "口感", "效果", "舒服", "满意"],
    "OTHER": ["赠品", "尺码", "大小", "配件"],
}
ARMS = ["original", "llm_recite", "ce_recite", "rewrite"]


def load_jsonl(path: Path) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return None, None
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, center - half), min(1.0, center + half)


def meta_text(text: str, aspect: str, polarity: str, evidence: str) -> str:
    return (f"评论：{text}\n候选方面：{aspect}；候选极性：{polarity}；"
            f"候选证据：{evidence}")


@torch.no_grad()
def score_rows(rows: list[dict], tokenizer, model, device, max_len: int,
               batch_size: int = 64) -> list[float]:
    probs = []
    for i in range(0, len(rows), batch_size):
        chunk = rows[i:i + batch_size]
        a = [r["claim"] for r in chunk]
        b = [meta_text(r["review_text"], r["cand_aspect"], r["cand_polarity"],
                       r["cand_evidence"]) for r in chunk]
        enc = tokenizer(a, b, truncation=True, padding=True, max_length=max_len,
                        return_tensors="pt").to(device)
        logits = model(**enc).logits
        probs.extend(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().tolist())
    return probs


def aspect_set(claim: str) -> set[str]:
    return {a for a, kws in ASPECT_KEYWORDS.items() if any(k in claim for k in kws)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--interventions", default=str(RESULTS / "faithful_interventions.json"))
    ap.add_argument("--model", default=str(RESULTS / "models/claim_verifier_bert"))
    ap.add_argument("--pairs", default=str(RESULTS / "claim_pairs.jsonl"))
    ap.add_argument("--threshold", type=float, default=-1.0)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--calib-n", type=int, default=500)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=str(RESULTS / "faithful_repair.json"))
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model).to(device).eval()
    print(f"judge model={args.model} device={device} max_len={args.max_len}", flush=True)

    # 1) Calibrate the CE judge threshold on synthetic val.
    threshold = args.threshold
    if threshold < 0 and Path(args.pairs).exists():
        val_rows = [r for r in load_jsonl(Path(args.pairs)) if r["split"] == "val"]
        if args.calib_n and len(val_rows) > args.calib_n:
            val_rows = val_rows[: args.calib_n]
        if val_rows:
            probs = np.array(score_rows(val_rows, tokenizer, model, device, args.max_len))
            y = np.array([int(r["label"]) for r in val_rows])
            best = (-1.0, 0.5)
            for t in np.linspace(0.05, 0.95, 19):
                pred = (probs >= t).astype(int)
                tp = int(((pred == 1) & (y == 1)).sum())
                fp = int(((pred == 1) & (y == 0)).sum())
                fn = int(((pred == 0) & (y == 1)).sum())
                f1 = 2 * tp / max(2 * tp + fp + fn, 1)
                if f1 > best[0]:
                    best = (f1, float(t))
            threshold = best[1]
            print(f"calibrated CE threshold={threshold:.2f} val_f1={best[0]:.4f}", flush=True)
    if threshold < 0:
        threshold = 0.5

    # 2) Load interventions and rebuild the evidence pool of each report.
    interventions = json.loads(Path(args.interventions).read_text(encoding="utf-8"))
    results = {k: load_jsonl(p) for k, p in SOURCE_FILES.items()}
    texts = {k: {str(r["review_id"]): r.get("text", "") for r in v}
             for k, v in results.items()}
    agg_cache = {}

    def get_agg(source: str, category: str) -> dict:
        key = (source, category)
        if key not in agg_cache:
            cat_results = [r for r in results[source] if r.get("cat") == category]
            agg_cache[key] = aggregate_category(cat_results, category, max_evidence=24)
        return agg_cache[key]

    # 3) Score every claim x pool candidate once.
    cand_rows, cand_index = [], []
    for j, rec in enumerate(interventions):
        agg = get_agg(rec["source"], rec["category"])
        tmap = texts[rec["source"]]
        for e in agg["evidence"]:
            rid = str(e["review_id"])
            cand_rows.append({
                "claim": rec["claim"], "review_text": tmap.get(rid, ""),
                "cand_aspect": e["aspect"], "cand_polarity": e["polarity"],
                "cand_evidence": e["evidence"],
            })
            cand_index.append((j, rid))
    cand_probs = score_rows(cand_rows, tokenizer, model, device, args.max_len)
    cand_scores: dict[int, dict[str, float]] = {}
    for (j, rid), p in zip(cand_index, cand_probs):
        cand_scores.setdefault(j, {})[rid] = p

    # 4) CE re-cite: top-1 from the pool; score rewrite-arm citations only.
    ce_recite = {}
    rw_rows, rw_index = [], []
    for j, rec in enumerate(interventions):
        cands = sorted(cand_scores.get(j, {}).items(), key=lambda kv: -kv[1])
        ce_recite[j] = {"ids": [cands[0][0]] if cands else [],
                        "top5": [(rid, round(p, 4)) for rid, p in cands[:5]]}
        agg = get_agg(rec["source"], rec["category"])
        tmap = texts[rec["source"]]
        pool = {str(e["review_id"]) for e in agg["evidence"]}
        if not rec.get("rewrite_drop"):
            for rid in rec["review_ids"]:
                if rid in pool:
                    e = next(x for x in agg["evidence"] if str(x["review_id"]) == rid)
                    rw_rows.append({
                        "claim": rec["rewrite_claim"], "review_text": tmap.get(rid, ""),
                        "cand_aspect": e["aspect"], "cand_polarity": e["polarity"],
                        "cand_evidence": e["evidence"],
                    })
                    rw_index.append((j, rid))
    rw_probs = score_rows(rw_rows, tokenizer, model, device, args.max_len)
    rw_scores: dict[int, dict[str, float]] = {}
    for (j, rid), p in zip(rw_index, rw_probs):
        rw_scores.setdefault(j, {})[rid] = p

    # 5) LLM judge all arms in parallel.
    client = LLMClient()
    tasks = []
    for j, rec in enumerate(interventions):
        agg = get_agg(rec["source"], rec["category"])
        tmap = texts[rec["source"]]
        pool = {str(e["review_id"]) for e in agg["evidence"]}
        arms = {
            "original": (rec["claim"], [i for i in rec["review_ids"] if i in tmap]),
            "llm_recite": (rec["claim"], [i for i in rec["llm_recite_ids"]
                                          if i in pool and i in tmap]),
            "ce_recite": (rec["claim"], [i for i in ce_recite[j]["ids"] if i in tmap]),
            "rewrite": (rec["rewrite_claim"],
                        [i for i in rec["review_ids"] if i in tmap]),
        }
        for arm, (claim, ids) in arms.items():
            tasks.append((j, arm, claim, ids))

    def _judge(task):
        j, arm, claim, ids = task
        if not ids:
            return j, arm, False
        return j, arm, bool(verify_attribution(
            client, claim, ids, texts[interventions[j]["source"]]).get("supported"))

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        judged = list(pool.map(_judge, tasks))
    llm_judge: dict[int, dict[str, bool]] = {}
    for j, arm, val in judged:
        llm_judge.setdefault(j, {})[arm] = val

    # 6) CE judge: set-level any-support + per-citation precision.
    out = []
    for j, rec in enumerate(interventions):
        agg = get_agg(rec["source"], rec["category"])
        pool = {str(e["review_id"]) for e in agg["evidence"]}
        arm_ids = {
            "original": [i for i in rec["review_ids"] if i in pool],
            "llm_recite": [i for i in rec["llm_recite_ids"] if i in pool],
            "ce_recite": [i for i in ce_recite[j]["ids"] if i in pool],
            "rewrite": [i for i in rec["review_ids"] if i in pool],
        }
        ce_set, ce_prec, ce_by_id = {}, {}, {}
        for arm in ARMS:
            smap = rw_scores.get(j, {}) if arm == "rewrite" else cand_scores.get(j, {})
            vals = {rid: smap.get(rid, 0.0) for rid in arm_ids[arm]}
            ce_by_id[arm] = {k: round(v, 4) for k, v in vals.items()}
            ce_set[arm] = bool(vals and max(vals.values()) >= threshold)
            ce_prec[arm] = (sum(v >= threshold for v in vals.values()) / len(vals)
                            if vals else 0.0)
        drift = {
            "len_old": len(rec["claim"]), "len_new": len(rec["rewrite_claim"]),
            "len_ratio": len(rec["rewrite_claim"]) / max(len(rec["claim"]), 1),
            "aspect_jaccard": (
                len(aspect_set(rec["claim"]) & aspect_set(rec["rewrite_claim"])) /
                max(len(aspect_set(rec["claim"]) | aspect_set(rec["rewrite_claim"])), 1)),
            "same_text": rec["claim"] == rec["rewrite_claim"],
        }
        out.append({
            **rec,
            "ce_recite_ids": ce_recite[j]["ids"],
            "ce_top5": ce_recite[j]["top5"],
            "judge_llm": llm_judge.get(j, {}),
            "judge_ce": ce_set,
            "ce_scores_by_id": ce_by_id,
            "ce_citation_precision": ce_prec,
            "rewrite_drift": drift,
        })

    # 7) Statistics.
    def rate(arm: str, key: str):
        vals = [r[key].get(arm) for r in out
                if not (arm == "rewrite" and r.get("rewrite_drop"))]
        vals = [v for v in vals if v is not None]
        k = sum(bool(v) for v in vals); n = len(vals)
        lo, hi = wilson(k, n)
        return {"n": n, "supported": k, "rate": (k / n if n else None),
                "wilson": [lo, hi]}

    stats = {
        "n_claims": len(out),
        "ce_threshold": threshold,
        "llm": {arm: rate(arm, "judge_llm") for arm in ARMS},
        "ce": {arm: rate(arm, "judge_ce") for arm in ARMS},
        "ce_citation_precision": {
            arm: float(np.mean([r["ce_citation_precision"][arm] for r in out
                                if not (arm == "rewrite" and r.get("rewrite_drop"))]))
            for arm in ARMS},
        "mcnemar_llm": {}, "mcnemar_ce": {}, "agreement": {},
        "rewrite_drift": {
            "mean_len_ratio": float(np.mean([r["rewrite_drift"]["len_ratio"] for r in out])),
            "mean_aspect_jaccard": float(np.mean([r["rewrite_drift"]["aspect_jaccard"] for r in out])),
            "same_text_rate": float(np.mean([r["rewrite_drift"]["same_text"] for r in out])),
            "n_drop": int(sum(1 for r in out if r.get("rewrite_drop"))),
        },
    }
    for arm in ["llm_recite", "ce_recite", "rewrite"]:
        subset = [r for r in out if not (arm == "rewrite" and r.get("rewrite_drop"))]
        if not subset:
            continue
        y = np.ones(len(subset), dtype=int)
        a = np.array([bool(r["judge_llm"].get("original")) for r in subset], dtype=int)
        b = np.array([bool(r["judge_llm"].get(arm)) for r in subset], dtype=int)
        stats["mcnemar_llm"][arm] = mcnemar_test(y, a, b)
        a2 = np.array([bool(r["judge_ce"].get("original")) for r in subset], dtype=int)
        b2 = np.array([bool(r["judge_ce"].get(arm)) for r in subset], dtype=int)
        stats["mcnemar_ce"][arm] = mcnemar_test(y, a2, b2)
        stats["agreement"][arm] = float(cohen_kappa_score(a2, b2)) if len(subset) > 1 else None
    stats["agreement"]["original"] = float(cohen_kappa_score(
        [bool(r["judge_llm"].get("original")) for r in out],
        [bool(r["judge_ce"].get("original")) for r in out]))

    Path(args.out).write_text(json.dumps({"stats": stats, "details": out},
                                         ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
