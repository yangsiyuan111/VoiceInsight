"""Mine hard negatives for claim-verifier training.

The existing BERT/RoBERTa cross-encoders are trained on synthetic reports.
Most negatives are easy (a review about a different aspect/polarity).  This
script scores the *training* split with a base verifier and upweights the
negatives the model currently finds most confusing, producing a new pairs
file with a per-example ``weight`` field.

The real 169 report claims are NEVER used here: mining is restricted to
``split == "train"`` rows of ``results/claim_pairs.jsonl``.

Input : results/claim_pairs.jsonl
Output: results/gpu_upgrade/claim_pairs_hardneg.jsonl
        results/gpu_upgrade/hardneg_stats.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def meta_text(r: dict) -> str:
    return (f"评论：{r['review_text']}\n"
            f"候选方面：{r['cand_aspect']}；候选极性：{r['cand_polarity']}；"
            f"候选证据：{r['cand_evidence']}")


@torch.no_grad()
def score_rows(rows: list[dict], tokenizer, model, device, max_len: int,
               batch_size: int = 64) -> list[float]:
    probs = []
    for i in range(0, len(rows), batch_size):
        chunk = rows[i:i + batch_size]
        enc = tokenizer(
            [r["claim"] for r in chunk],
            [meta_text(r) for r in chunk],
            truncation=True, padding=True, max_length=max_len,
            return_tensors="pt",
        ).to(device)
        logits = model(**enc).logits
        probs.extend(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().tolist())
    return probs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default=str(ROOT / "results/claim_pairs.jsonl"))
    ap.add_argument("--model", default=str(ROOT / "results/models/claim_verifier_bert"))
    ap.add_argument("--out", default=str(ROOT / "results/gpu_upgrade/claim_pairs_hardneg.jsonl"))
    ap.add_argument("--stats", default=str(ROOT / "results/gpu_upgrade/hardneg_stats.json"))
    ap.add_argument("--hard-neg-frac", type=float, default=0.20,
                    help="fraction of train negatives to upweight")
    ap.add_argument("--hard-neg-weight", type=float, default=3.0)
    ap.add_argument("--hard-pos-frac", type=float, default=0.0,
                    help="optional fraction of train positives to upweight")
    ap.add_argument("--hard-pos-weight", type=float, default=2.0)
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()

    rows = [json.loads(line) for line in open(args.pairs, encoding="utf-8") if line.strip()]
    train = [r for r in rows if r["split"] == "train"]
    if not train:
        raise SystemExit("no train rows")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model).to(device).eval()
    print(f"model={args.model} device={device} train={len(train)}", flush=True)

    scores = score_rows(train, tokenizer, model, device, args.max_len, args.batch)
    for r, s in zip(train, scores):
        r["base_score"] = round(float(s), 6)

    neg_idx = [i for i, r in enumerate(train) if int(r["label"]) == 0]
    pos_idx = [i for i, r in enumerate(train) if int(r["label"]) == 1]
    neg_scores = np.array([train[i]["base_score"] for i in neg_idx])
    pos_scores = np.array([train[i]["base_score"] for i in pos_idx])
    neg_thr = float(np.quantile(neg_scores, 1.0 - args.hard_neg_frac)) if len(neg_idx) else None
    pos_thr = (float(np.quantile(pos_scores, args.hard_pos_frac))
               if pos_idx and args.hard_pos_frac > 0 else None)

    hard_neg = set()
    if neg_thr is not None:
        hard_neg = {i for i in neg_idx if train[i]["base_score"] >= neg_thr}
    hard_pos = set()
    if pos_thr is not None:
        hard_pos = {i for i in pos_idx if train[i]["base_score"] <= pos_thr}

    for i, r in enumerate(train):
        w = 1.0
        if i in hard_neg:
            w = args.hard_neg_weight
        elif i in hard_pos:
            w = args.hard_pos_weight
        r["weight"] = w
        r["hard_neg"] = i in hard_neg
        r["hard_pos"] = i in hard_pos

    # Keep val/test rows unchanged (weight 1.0); the trainer expects all splits.
    for r in rows:
        if r["split"] != "train":
            r["weight"] = 1.0
            r["hard_neg"] = False
            r["hard_pos"] = False

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    stats = {
        "source_pairs": args.pairs,
        "base_model": args.model,
        "n_train": len(train),
        "n_neg": len(neg_idx),
        "n_pos": len(pos_idx),
        "neg_score_mean": float(neg_scores.mean()) if len(neg_scores) else None,
        "pos_score_mean": float(pos_scores.mean()) if len(pos_scores) else None,
        "hard_neg_frac": args.hard_neg_frac,
        "hard_neg_weight": args.hard_neg_weight,
        "hard_neg_threshold": neg_thr,
        "n_hard_neg": len(hard_neg),
        "hard_pos_frac": args.hard_pos_frac,
        "hard_pos_weight": args.hard_pos_weight,
        "hard_pos_threshold": pos_thr,
        "n_hard_pos": len(hard_pos),
        "n_weighted": len(hard_neg) + len(hard_pos),
    }
    Path(args.stats).parent.mkdir(parents=True, exist_ok=True)
    Path(args.stats).write_text(json.dumps(stats, ensure_ascii=False, indent=2),
                                encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
