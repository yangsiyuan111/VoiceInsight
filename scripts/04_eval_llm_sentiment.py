"""Evaluate Qwen3-8B sentiment classification on the frozen 2k subset.

Usage:
  python scripts/04_eval_llm_sentiment.py --mode zero_shot --workers 8
  python scripts/04_eval_llm_sentiment.py --mode few_shot --workers 8
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import INTERIM, RESULTS, VLLM_MODEL
from src.eval.metrics import bootstrap_ci, classification_metrics
from src.llm.client import LLMClient
from src.llm.parse import extract_json
from src.llm.prompts import SENTIMENT_PROMPT_VERSION, build_sentiment_messages


def parse_label(content: str) -> tuple[str, str | None]:
    try:
        obj = extract_json(content)
        lab = str(obj.get("label", "")).strip().lower()
        if lab in ("pos", "positive", "正面", "1"):
            return "pos", None
        if lab in ("neg", "negative", "负面", "0"):
            return "neg", None
        return "invalid", f"unexpected label {lab!r}"
    except Exception as exc:  # noqa: BLE001
        return "invalid", str(exc)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="zero_shot", choices=["zero_shot", "few_shot", "cot"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    df = pd.read_csv(INTERIM / "test_llm_2000.csv")
    if args.limit:
        df = df.head(args.limit).copy()
    texts = df["text"].tolist()
    messages = [build_sentiment_messages(t, mode=args.mode) for t in texts]

    client = LLMClient()
    t0 = time.time()
    outputs = client.batch_chat(messages, max_workers=args.workers, max_tokens=64)
    elapsed = time.time() - t0

    preds, errors = [], []
    total_tokens = 0
    for out in outputs:
        lab, err = parse_label(out["content"])
        preds.append(lab)
        if err:
            errors.append(err)
        if out.get("usage"):
            total_tokens += int(out["usage"].get("total_tokens") or 0)
    print(f"[{args.mode}] n={len(df)} elapsed={elapsed:.1f}s tok={total_tokens} invalid={len(errors)}")
    for i in range(3):
        print("sample:", repr(outputs[i]["content"][:120]))

    valid = df.assign(pred=preds)
    valid_ok = valid[valid["pred"].isin(["pos", "neg"])]
    metrics = classification_metrics(valid_ok["label"].tolist(), valid_ok["pred"].tolist())
    metrics["bootstrap_ci_macro_f1"] = bootstrap_ci(valid_ok["label"].tolist(), valid_ok["pred"].tolist())
    metrics.update({
        "model": VLLM_MODEL,
        "prompt_version": SENTIMENT_PROMPT_VERSION,
        "mode": args.mode,
        "n_total": int(len(df)),
        "n_valid": int(len(valid_ok)),
        "invalid_rate": float(len(errors) / max(len(df), 1)),
        "elapsed_seconds": round(elapsed, 1),
        "total_tokens": total_tokens,
        "avg_tokens_per_item": round(total_tokens / max(len(df), 1), 1),
    })

    outf = RESULTS / f"exp_llm_{args.mode}.json"
    with open(outf, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    valid.to_csv(RESULTS / f"pred_llm_{args.mode}.csv", index=False)
    print(json.dumps({k: metrics[k] for k in ("accuracy", "macro_f1", "invalid_rate", "elapsed_seconds")},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
