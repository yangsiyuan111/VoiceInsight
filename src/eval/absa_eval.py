"""Aspect-level evaluation against a human gold set (supports evidence-free gold)."""
from __future__ import annotations

import re
import unicodedata
from collections import defaultdict

import pandas as pd

_WS = re.compile(r"\s+")


def _norm(s: str) -> str:
    return _WS.sub("", unicodedata.normalize("NFKC", str(s or "")))


def _char_jaccard(a: str, b: str) -> float:
    a, b = set(_norm(a)), set(_norm(b))
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def evidence_match(pred_ev: str, gold_ev: str, threshold: float = 0.5) -> bool:
    p, g = _norm(pred_ev), _norm(gold_ev)
    if not p or not g:
        return False
    if p in g or g in p:
        return True
    return _char_jaccard(p, g) >= threshold


def load_gold(path: str) -> dict[str, list[dict]]:
    df = pd.read_csv(path)
    gold: dict[str, list[dict]] = defaultdict(list)
    if "aspect" in df.columns:
        for _, r in df.iterrows():
            if pd.isna(r.get("aspect")):
                continue
            gold[str(r["review_id"])].append({
                "aspect": str(r["aspect"]).strip(),
                "polarity": str(r["polarity"]).strip(),
                "evidence": str(r.get("evidence", "") or ""),
            })
    else:
        for _, r in df.iterrows():
            rid = str(r["review_id"])
            for k in range(1, 6):
                a = r.get(f"aspect{k}")
                if isinstance(a, str) and a.strip() and a.strip().upper() not in ("NONE", "NA"):
                    gold[rid].append({
                        "aspect": a.strip(),
                        "polarity": str(r.get(f"polarity{k}", "")).strip(),
                        "evidence": str(r.get(f"evidence{k}", "") or ""),
                    })
    return dict(gold)


def load_preds(path: str) -> dict[str, list[dict]]:
    import json
    preds = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            preds[str(r["review_id"])] = r["accepted"]
    return preds


def evaluate(gold: dict, preds: dict, texts: dict | None = None) -> dict:
    common = sorted(set(gold) & set(preds))
    tp = fp = fn = 0
    pol_correct = pol_total = 0
    triple_strict = triple_loose = 0
    evidence_valid = evidence_total = 0
    evidence_scored = False
    per_aspect = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})

    for rid in common:
        g = {t["aspect"]: t for t in gold[rid]}
        p = {}
        for t in preds.get(rid, []):
            p.setdefault(t["aspect"], t)
            if texts is not None and rid in texts:
                evidence_scored = True
                evidence_total += 1
                if _norm(t["evidence"]) and _norm(t["evidence"]) in _norm(texts[rid]):
                    evidence_valid += 1
            else:
                gev = g.get(t["aspect"], {}).get("evidence", "")
                if gev:
                    evidence_scored = True
                    evidence_total += 1
                    if evidence_match(t["evidence"], gev):
                        evidence_valid += 1
        for a in set(g) & set(p):
            tp += 1
            per_aspect[a]["tp"] += 1
            pol_total += 1
            if g[a]["polarity"] == p[a]["polarity"]:
                pol_correct += 1
                triple_loose += 1
                if g[a].get("evidence") and evidence_match(p[a]["evidence"], g[a]["evidence"]):
                    triple_strict += 1
        for a in set(g) - set(p):
            fn += 1
            per_aspect[a]["fn"] += 1
        for a in set(p) - set(g):
            fp += 1
            per_aspect[a]["fp"] += 1

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    loose_p = triple_loose / max(tp + fp, 1)
    loose_r = triple_loose / max(tp + fn, 1)
    return {
        "n_reviews": len(common),
        "n_missing_prediction": len(set(gold) - set(preds)),
        "aspect": {"precision": precision, "recall": recall, "f1": f1,
                   "tp": tp, "fp": fp, "fn": fn},
        "polarity_accuracy_on_matched": pol_correct / max(pol_total, 1),
        "triple": {
            "strict_supported": bool(triple_strict),
            "loose_precision": loose_p, "loose_recall": loose_r,
            "loose_f1": 2 * loose_p * loose_r / max(loose_p + loose_r, 1e-12),
        },
        "evidence_substring_validity_rate": (evidence_valid / evidence_total) if evidence_scored else None,
        "n_evidence_checked": evidence_total,
        "per_aspect": {k: v for k, v in sorted(per_aspect.items())},
    }
