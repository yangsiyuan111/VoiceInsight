"""Experiment 3c (GPU): score ORPO-generated B repairs with cross-encoder judges.

Compares original B claims vs DPO/ORPO generated candidates on the same 10
cross-encoder judges + base BERT/RoBERTa.  This is an automatic proxy only;
no new human audit is claimed.

Outputs:
  results/gpu_upgrade/dpo_repair/dpo_auto_scores.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RDIR = ROOT / "results/gpu_upgrade/dpo_repair"
RAW_GEN = RDIR / "raw/dpo_b_generations.jsonl"
CLAIMS = ROOT / "research/cra_pilot/data/claims.jsonl"
OUT = RDIR / "dpo_auto_scores.json"
MODELS_DIR = ROOT / "results/models"
UP_DIR = MODELS_DIR / "gpu_upgrade"
NAMES = ["base_bert", "base_roberta"] + [
    "bert_seed42", "bert_seed43", "bert_seed44",
    "roberta_seed42", "roberta_seed43", "roberta_seed44",
    "roberta_large_seed42", "roberta_large_seed43",
    "bert_hardneg_seed42", "roberta_hardneg_seed42",
]


def path_for(name: str) -> Path:
    if name == "base_bert":
        return MODELS_DIR / "claim_verifier_bert"
    if name == "base_roberta":
        return MODELS_DIR / "claim_verifier_roberta"
    return UP_DIR / name


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def meta_text(e: dict) -> str:
    return (f"评论：{e.get('text', '')}\n候选方面：{e.get('aspect', '')}；"
            f"候选极性：{e.get('polarity', '')}；候选证据：{e.get('evidence', '')}")


@torch.no_grad()
def score_pairs(pairs, tokenizer, model, device, max_len=384, batch_size=64):
    out = []
    for i in range(0, len(pairs), batch_size):
        chunk = pairs[i:i + batch_size]
        enc = tokenizer([a for a, _ in chunk], [b for _, b in chunk],
                        truncation=True, padding=True, max_length=max_len,
                        return_tensors="pt").to(device)
        logits = model(**enc).logits
        out.extend(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().tolist())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gens", default=str(RAW_GEN))
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    gens = load_jsonl(Path(args.gens))
    claims = {int(c["claim_id"]): c for c in load_jsonl(CLAIMS)}
    for c in claims.values():
        c["pool_by_id"] = {str(e["review_id"]): e for e in c.get("pool", [])}
    print("gens", len(gens), flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", device, flush=True)

    # Build rows: original + generated candidate per claim.
    rows = []
    for g in gens:
        cid = int(g["claim_id"])
        c = claims[cid]
        pool = c["pool_by_id"]
        orig_ids = [str(x) for x in c.get("cited_ids", []) if str(x) in pool]
        gen = g["parsed"]
        rows.append({
            "claim_id": cid, "kind": "original",
            "claim": c["claim"], "review_ids": orig_ids, "valid": True,
        })
        if gen.get("valid") and gen.get("review_ids"):
            rows.append({
                "claim_id": cid, "kind": "generated",
                "claim": gen["claim"], "review_ids": [str(x) for x in gen["review_ids"] if str(x) in pool],
                "valid": True,
            })
    # Flatten pair inputs with row index
    flat, idx = [], []
    for ri, r in enumerate(rows):
        c = claims[r["claim_id"]]
        pool = c["pool_by_id"]
        for rid in r["review_ids"]:
            e = pool.get(str(rid))
            if e:
                flat.append((r["claim"], meta_text(e)))
                idx.append(ri)
    print("rows", len(rows), "pairs", len(flat), flush=True)

    scores = {name: [None] * len(rows) for name in NAMES}
    t0 = time.time()
    for name in NAMES:
        p = path_for(name)
        if not p.exists():
            print("skip missing", name, p, flush=True)
            continue
        tok = AutoTokenizer.from_pretrained(p)
        model = AutoModelForSequenceClassification.from_pretrained(p).to(device).eval()
        probs = score_pairs(flat, tok, model, device)
        by = defaultdict(list)
        for ri, pr in zip(idx, probs):
            by[ri].append(float(pr))
        for ri in range(len(rows)):
            scores[name][ri] = max(by[ri]) if by.get(ri) else 0.0
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(name, "done", round(time.time() - t0, 1), "s", flush=True)

    def up_mean(ri):
        vals = [scores[n][ri] for n in NAMES if n not in ("base_bert", "base_roberta")
                and scores[n][ri] is not None]
        return float(np.mean(vals)) if vals else None

    out_rows = []
    for ri, r in enumerate(rows):
        out_rows.append({
            "claim_id": r["claim_id"], "kind": r["kind"],
            "claim": r["claim"], "review_ids": r["review_ids"],
            "scores": {n: round(float(scores[n][ri]), 5) if scores[n][ri] is not None else None
                       for n in NAMES},
            "ten_judge_mean": round(up_mean(ri), 5) if up_mean(ri) is not None else None,
        })
    # Pair original vs generated per claim.
    by_claim = defaultdict(dict)
    for r in out_rows:
        by_claim[r["claim_id"]][r["kind"]] = r
    deltas = []
    for cid, d in by_claim.items():
        if "original" in d and "generated" in d:
            if d["original"]["ten_judge_mean"] is not None and d["generated"]["ten_judge_mean"] is not None:
                deltas.append(d["generated"]["ten_judge_mean"] - d["original"]["ten_judge_mean"])
    summary = {
        "n_generations": len(gens),
        "n_valid_generated": sum(1 for g in gens if g["parsed"].get("valid")),
        "n_pairs": len(flat),
        "n_claims_with_both": len(deltas),
        "ten_judge_mean_original": round(float(np.mean([d["original"]["ten_judge_mean"] for d in by_claim.values() if "original" in d])), 4),
        "ten_judge_mean_generated": round(float(np.mean([d["generated"]["ten_judge_mean"] for d in by_claim.values() if "generated" in d])), 4),
        "delta_mean": round(float(np.mean(deltas)), 4) if deltas else None,
        "n_improved": sum(1 for x in deltas if x > 0),
        "n_worse": sum(1 for x in deltas if x < 0),
        "n_tie": sum(1 for x in deltas if x == 0),
        "note": "Automatic CE proxy only; original vs DPO/ORPO generated claim+ids on B (no new human labels).",
    }
    payload = {"summary": summary, "rows": out_rows}
    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                              encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
