"""Evaluate a prediction file on the fixed 500-review ASAP subset."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eval.absa_eval import evaluate, load_gold, load_preds


def main() -> None:
    pred_path = sys.argv[1]
    tag = sys.argv[2]
    sub = pd.read_csv("data/interim/asap_test_500.csv")
    ids = set(sub["review_id"].astype(str))
    texts = dict(zip(sub["review_id"].astype(str), sub["review_text"].astype(str)))
    gold = {rid: v for rid, v in load_gold("data/gold/asap_gold.csv").items() if rid in ids}
    preds = {rid: v for rid, v in load_preds(pred_path).items() if rid in ids}
    m = evaluate(gold, preds, texts=texts)
    m["n_subset"] = len(ids)
    out = f"results/eval_subset500_{tag}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(m, f, ensure_ascii=False, indent=2)
    print(tag, json.dumps({k: m[k] for k in ["n_reviews"]}, ensure_ascii=False),
          "aspect", {k: round(m["aspect"][k], 4) for k in ("precision", "recall", "f1")},
          "polarity", round(m["polarity_accuracy_on_matched"], 4),
          "loose_f1", round(m["triple"]["loose_f1"], 4),
          "evidence", round(m["evidence_substring_validity_rate"], 4) if m["evidence_substring_validity_rate"] is not None else None)


if __name__ == "__main__":
    main()
