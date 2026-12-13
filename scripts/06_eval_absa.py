"""Evaluate ABSA predictions against a human gold set."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import RESULTS
from src.eval.absa_eval import evaluate, load_gold, load_preds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--preds", required=True)
    ap.add_argument("--texts_csv", default="", help="review_id/review_text CSV for evidence substring checks")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    gold = load_gold(args.gold)
    preds = load_preds(args.preds)
    texts = None
    if args.texts_csv:
        df = pd.read_csv(args.texts_csv)
        id_col = "review_id" if "review_id" in df.columns else "id"
        text_col = "review_text" if "review_text" in df.columns else "text"
        texts = {str(r[id_col]): str(r[text_col]) for _, r in df.iterrows()}
    metrics = evaluate(gold, preds, texts=texts)
    out = Path(args.out) if args.out else RESULTS / f"eval_{Path(args.preds).stem}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
