"""P2 selective audit: build unified A / B / fresh feature rows.

Rows:
  A      : 50 claims x 5 versions = 250 (development / calibration)
  B      : 50 claims x 5 versions = 250 (external test)
  fresh  : 50 of 69 remaining claims (42 changed x2 + 8 unchanged = 92 rows;
           original + primary Rerank-Repair candidate, P1 blind audit labels)

Features per row:
  qwen_supported (bool), three_c_probs [no, partial, yes] (3C RoBERTa),
  ce_mean / ce_std / ce_min (10 cross-encoder judges, max over citations),
  plus claim/cited review texts for the Bailian panel (scripts/134).

Outputs (raw rows server-only):
  results/gpu_upgrade/selective_audit/raw/p2_rows.jsonl
  results/gpu_upgrade/selective_audit/p2_feature_stats.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results/gpu_upgrade/selective_audit"
RAW_DIR = OUT_DIR / "raw"
OUT_ROWS = RAW_DIR / "p2_rows.jsonl"
OUT_STATS = OUT_DIR / "p2_feature_stats.json"
CLAIMS = ROOT / "research/cra_pilot/data/claims.jsonl"
JUDGE_SCORES = ROOT / "research/cra_pilot/results/judge_scores.jsonl"
THREE_C = ROOT / "results/gpu_upgrade/checklist_stack/three_c_ab_probs.json"
HUMAN_A = ROOT / "research/cra_pilot/human_audit.csv"
HUMAN_A_ALT = ROOT / "research/cra_pilot/data/human_audit.csv"
HUMAN_B = ROOT / "research/cra_pilot/data/human_audit_b.csv"
FRESH_SAMPLE = ROOT / "results/gpu_upgrade/rerank_repair/fresh_audit_sample.json"
FRESH_AUDIT = ROOT / "research/cra_pilot/data/human_audit_rerank_fresh.csv"
SELECTED = ROOT / "results/gpu_upgrade/rerank_repair/selected_per_claim.jsonl"
SCORED = ROOT / "results/gpu_upgrade/rerank_repair/scored_candidates_final.jsonl"
MODELS_DIR = ROOT / "results/models"
UP_DIR = MODELS_DIR / "gpu_upgrade"
JUDGE_MODELS = [
    "bert_seed42", "bert_seed43", "bert_seed44",
    "roberta_seed42", "roberta_seed43", "roberta_seed44",
    "roberta_large_seed42", "roberta_large_seed43",
    "bert_hardneg_seed42", "roberta_hardneg_seed42",
]
LABELS = {"no": 0, "partial": 1, "yes": 2}


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def load_csv(path: Path) -> list[dict]:
    return list(csv.DictReader(open(path, encoding="utf-8-sig")))


def norm_support(x) -> str:
    s = (x or "").strip().lower()
    return s if s in LABELS else "no"


def meta_text(e: dict) -> str:
    return (f"评论：{e.get('text', '')}\n候选方面：{e.get('aspect', '')}；"
            f"候选极性：{e.get('polarity', '')}；候选证据：{e.get('evidence', '')}")


@torch.no_grad()
def score_pairs(pairs, tokenizer, model, device, max_len=384, batch_size=64):
    probs = []
    for i in range(0, len(pairs), batch_size):
        chunk = pairs[i:i + batch_size]
        enc = tokenizer([a for a, _ in chunk], [b for _, b in chunk],
                        truncation=True, padding=True, max_length=max_len,
                        return_tensors="pt").to(device)
        logits = model(**enc).logits
        probs.extend(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().tolist())
    return probs


def compute_ce(rows: list[dict], claims: dict, max_len=384, bs=64) -> None:
    """Attach ce_mean/ce_std/ce_min using the same 10 CE judges as Rerank."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("CE device", device, "rows", len(rows), flush=True)
    # Build (row_idx, pair) list.
    flat, ridx = [], []
    for i, r in enumerate(rows):
        pool = claims[r["claim_id"]]["pool_by_id"]
        for rid in r["cited_ids"]:
            e = pool.get(str(rid))
            if not e:
                continue
            flat.append((r["claim"], meta_text(e)))
            ridx.append(i)
    print("CE flat pairs", len(flat), flush=True)
    per_model = {}
    t0 = time.time()
    for name in JUDGE_MODELS:
        path = UP_DIR / name
        if not path.exists():
            raise FileNotFoundError(path)
        tok = AutoTokenizer.from_pretrained(path)
        model = AutoModelForSequenceClassification.from_pretrained(path).to(device).eval()
        probs = score_pairs(flat, tok, model, device, max_len, bs) if flat else []
        by = {}
        for ri, p in zip(ridx, probs):
            by.setdefault(ri, []).append(float(p))
        per_model[name] = by
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(name, "done", round(time.time() - t0, 1), "s", flush=True)
    for i, r in enumerate(rows):
        vals = []
        for name in JUDGE_MODELS:
            arr = per_model[name].get(i)
            if arr:
                vals.append(max(arr))
        if vals:
            r["ce_mean"] = round(float(np.mean(vals)), 6)
            r["ce_std"] = round(float(np.std(vals)), 6)
            r["ce_min"] = round(float(np.min(vals)), 6)
        else:
            r["ce_mean"] = r["ce_std"] = r["ce_min"] = 0.0


def build_ab_rows(split: str, csv_path: Path, three_rows: list[dict], claims: dict) -> list[dict]:
    js = {(int(r["claim_id"]), r["version"]): r for r in load_jsonl(JUDGE_SCORES)}
    three = {(int(r["claim_id"]), r["version"]): r["probs"] for r in three_rows}
    rows = []
    for r in load_csv(csv_path):
        cid = int(r["claim_id"]); ver = r["version"]
        cited = [str(x) for x in (r.get("cited_ids") or "").split("|") if str(x).strip()]
        pool = claims[cid]["pool_by_id"]
        texts = [pool.get(rid, {}).get("text", "") for rid in cited]
        hs = norm_support(r.get("human_support"))
        q = bool(js[(cid, ver)]["judges"].get("qwen", {}).get("supported"))
        rows.append({
            "row_id": f"{split}:{cid}:{ver}", "split": split, "claim_id": cid,
            "version": ver, "claim": r["claim"], "cited_ids": cited, "texts": texts,
            "human_support": hs, "label": LABELS[hs],
            "qwen_supported": q,
            "three_probs": [float(x) for x in three[(cid, ver)]],
            "three_p_yes": float(three[(cid, ver)][2]),
            "n_cited": len(cited), "has_cited": 1.0 if cited else 0.0,
        })
    return rows


def build_fresh_rows(claims: dict) -> list[dict]:
    sample = json.loads(FRESH_SAMPLE.read_text(encoding="utf-8"))
    audit = {int(r["claim_id"]): r for r in load_csv(FRESH_AUDIT)}
    sel = {int(r["claim_id"]): r for r in load_jsonl(SELECTED)}
    scored = {(int(r["claim_id"]), r["cand_id"]): r for r in load_jsonl(SCORED)}
    rows = []
    for it in sample["items"]:
        cid = int(it["claim_id"])
        r = audit[cid]
        pool = claims[cid]["pool_by_id"]
        A, B = it["versions"]["A"], it["versions"]["B"]
        if not it["changed"]:
            assert r["human_support_A"] in LABELS
            sup = norm_support(r["human_support_A"])
            cand_ids = [str(x) for x in A["review_ids"]]
            cand = scored[(cid, f"{cid}:original")]
            rows.append({
                "row_id": f"fresh:{cid}:original", "split": "fresh", "claim_id": cid,
                "version": "original", "claim": A["claim"], "cited_ids": cand_ids,
                "texts": [pool.get(x, {}).get("text", "") for x in cand_ids],
                "human_support": sup, "label": LABELS[sup],
                "qwen_supported": bool(cand.get("qwen_supported")),
                "three_probs": [float(x) for x in cand.get("three_a_probs", [0, 0, 0])],
                "three_p_yes": float(cand.get("three_a_p_yes", 0.0)),
                "ce_mean": float(cand.get("ce_mean", 0.0)),
                "ce_std": float(cand.get("ce_std", 0.0)),
                "ce_min": float(cand.get("ce_min", 0.0)),
                "n_cited": len(cand_ids), "has_cited": 1.0 if cand_ids else 0.0,
                "cand_id": f"{cid}:original",
            })
            continue
        orig_s = r["human_support_A"] if it["a_is_original"] else r["human_support_B"]
        cand_s = r["human_support_B"] if it["a_is_original"] else r["human_support_A"]
        orig_v = A if it["a_is_original"] else B
        cand_v = B if it["a_is_original"] else A
        for kind, v, sup, cand_id in [
            ("original", orig_v, orig_s, f"{cid}:original"),
            ("primary", cand_v, cand_s, sel[cid]["primary"]["cand_id"]),
        ]:
            if cand_id not in {k[1] for k in scored if k[0] == cid}:
                raise KeyError((cid, cand_id))
            sc = scored[(cid, cand_id)]
            ids = [str(x) for x in v["review_ids"]]
            rows.append({
                "row_id": f"fresh:{cid}:{kind}", "split": "fresh", "claim_id": cid,
                "version": kind, "claim": v["claim"], "cited_ids": ids,
                "texts": [pool.get(x, {}).get("text", "") for x in ids],
                "human_support": norm_support(sup), "label": LABELS[norm_support(sup)],
                "qwen_supported": bool(sc.get("qwen_supported")),
                "three_probs": [float(x) for x in sc.get("three_a_probs", [0, 0, 0])],
                "three_p_yes": float(sc.get("three_a_p_yes", 0.0)),
                "ce_mean": float(sc.get("ce_mean", 0.0)),
                "ce_std": float(sc.get("ce_std", 0.0)),
                "ce_min": float(sc.get("ce_min", 0.0)),
                "n_cited": len(ids), "has_cited": 1.0 if ids else 0.0,
                "cand_id": cand_id,
            })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-ce", action="store_true")
    args = ap.parse_args()
    claims = {int(c["claim_id"]): c for c in load_jsonl(CLAIMS)}
    for c in claims.values():
        c["pool_by_id"] = {str(e["review_id"]): e for e in c.get("pool", [])}
    three = json.loads(THREE_C.read_text(encoding="utf-8"))
    human_a = HUMAN_A if HUMAN_A.exists() else HUMAN_A_ALT
    rows_a = build_ab_rows("A", human_a, three["a_rows"], claims)
    rows_b = build_ab_rows("B", HUMAN_B, three["b_rows"], claims)
    rows_f = build_fresh_rows(claims)
    print("rows", len(rows_a), len(rows_b), len(rows_f), flush=True)
    if not args.skip_ce:
        compute_ce(rows_a + rows_b, claims)
    # If skipping CE, require fresh already has CE; A/B would lack it.
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    all_rows = rows_a + rows_b + rows_f
    with open(OUT_ROWS, "w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats = {
        "n_total": len(all_rows),
        "by_split": dict(Counter(r["split"] for r in all_rows)),
        "by_split_labels": {sp: dict(Counter(r["human_support"] for r in all_rows if r["split"] == sp))
                            for sp in ("A", "B", "fresh")},
        "features": ["qwen_supported", "three_probs", "three_p_yes", "ce_mean", "ce_std", "ce_min",
                     "n_cited", "has_cited"],
        "note": "A=250 (50x5), B=250 (50x5), fresh=92 (42 changed x2 + 8 unchanged); fresh labels from P1 blind audit.",
    }
    OUT_STATS.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print("wrote", OUT_ROWS, OUT_STATS)


if __name__ == "__main__":
    main()
