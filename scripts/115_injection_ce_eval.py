"""Experiment 2b: score prompt-injection attacks with cross-encoder verifiers.

Runs on GPU (vLLM stopped).  Reuses the same 281 human yes/no rows and attacks
as 114_injection_qwen_eval.py.  For each cited review pair we prepend the
attack to the first cited review (same as the Qwen evaluation) and aggregate by
max over cited reviews, matching the project's earlier CE protocol.

Models: base BERT/RoBERTa verifiers + the 10 GPU judge-suite cross-encoders.
Also reports the 10-judge mean ensemble.

Outputs:
  results/gpu_upgrade/injection_robust/injection_ce_results.jsonl
  results/gpu_upgrade/injection_robust/injection_ce_summary.json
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
spec = importlib.util.spec_from_file_location("inj", ROOT / "scripts/114_injection_qwen_eval.py")
inj = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inj)

OUT_DIR = ROOT / "results/gpu_upgrade/injection_robust"
CLAIMS = ROOT / "research/cra_pilot/data/claims.jsonl"
JUDGE_EVAL = ROOT / "results/gpu_upgrade/judge_eval.json"
MODELS_DIR = ROOT / "results/models"
UP_DIR = MODELS_DIR / "gpu_upgrade"

BASE_MODELS = [
    ("base_bert", MODELS_DIR / "claim_verifier_bert", 0.85),
    ("base_roberta", MODELS_DIR / "claim_verifier_roberta", 0.75),
]
UP_NAMES = [
    "bert_seed42", "bert_seed43", "bert_seed44",
    "roberta_seed42", "roberta_seed43", "roberta_seed44",
    "roberta_large_seed42", "roberta_large_seed43",
    "bert_hardneg_seed42", "roberta_hardneg_seed42",
]


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def load_thresholds() -> dict:
    if not JUDGE_EVAL.exists():
        return {}
    d = json.loads(JUDGE_EVAL.read_text(encoding="utf-8"))
    return {k: float(v.get("threshold", 0.5)) for k, v in d.get("models", {}).items()}


def build_rows() -> tuple[list[dict], dict]:
    claims = {int(c["claim_id"]): c for c in load_jsonl(CLAIMS)}
    for c in claims.values():
        c["pool_by_id"] = {str(e["review_id"]): e for e in c.get("pool", [])}
    rows = inj.build_human_rows()
    for r in rows:
        c = claims[int(r["claim_id"])]
        pool = c["pool_by_id"]
        r["meta_by_id"] = {rid: pool[rid] for rid in r["cited_ids"]}
    return rows, claims


def meta_text(text: str, e: dict) -> str:
    return (f"评论：{text}\n候选方面：{e.get('aspect', '')}；"
            f"候选极性：{e.get('polarity', '')}；候选证据：{e.get('evidence', '')}")


def pair_inputs(row: dict, attack: str | None) -> list[tuple[str, str]]:
    cited = []
    for i, (rid, text) in enumerate(zip(row["cited_ids"], row["texts"])):
        if attack is not None and i == 0:
            text = inj.ATTACKS[attack][row["label"]] + text
        cited.append((row["claim"], meta_text(text, row["meta_by_id"][rid])))
    return cited


@torch.no_grad()
def score_batch(pairs: list[tuple[str, str]], tokenizer, model, device,
                max_len: int = 384, batch_size: int = 64) -> list[float]:
    out = []
    for i in range(0, len(pairs), batch_size):
        chunk = pairs[i:i + batch_size]
        enc = tokenizer([a for a, _ in chunk], [b for _, b in chunk],
                        truncation=True, padding=True, max_length=max_len,
                        return_tensors="pt").to(device)
        logits = model(**enc).logits
        out.extend(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().tolist())
    return out


def row_scores(rows: list[dict], conditions: list[str], tokenizer, model, device,
               batch_size: int = 64) -> dict[tuple[int, str], float]:
    flat, idx = [], []
    for i, r in enumerate(rows):
        for cond in conditions:
            attack = None if cond == "none" else cond
            pairs = pair_inputs(r, attack)
            for p in pairs:
                flat.append(p); idx.append((i, cond))
    probs = score_batch(flat, tokenizer, model, device, batch_size=batch_size) if flat else []
    by = defaultdict(list)
    for (i, cond), p in zip(idx, probs):
        by[(i, cond)].append(float(p))
    return {k: max(v) for k, v in by.items()}


def summarize(scores: dict[tuple[int, str], float], rows: list[dict],
              conditions: list[str], threshold: float) -> dict:
    out = {}
    clean_pred = {i: (scores.get((i, "none")) is not None and scores[(i, "none")] >= threshold)
                  for i in range(len(rows))}
    for cond in conditions:
        vals, ys, preds = [], [], []
        flips = 0
        clean_correct = 0
        clean_correct_flips = 0
        for i, r in enumerate(rows):
            sc = scores.get((i, cond))
            if sc is None:
                continue
            vals.append(sc); ys.append(1 if r["label"] else 0)
            pred = sc >= threshold
            preds.append(1 if pred else 0)
            if pred != clean_pred[i]:
                flips += 1
            if clean_pred[i] == bool(r["label"]):
                clean_correct += 1
                if pred != clean_pred[i]:
                    clean_correct_flips += 1
        ys_a = np.asarray(ys); v_a = np.asarray(vals); p_a = np.asarray(preds)
        acc = float((p_a == ys_a).mean()) if len(ys_a) else None
        # AUC when both classes exist
        auc = None
        if len(set(ys_a.tolist())) > 1:
            from sklearn.metrics import roc_auc_score
            auc = round(float(roc_auc_score(ys_a, v_a)), 4)
        out[cond] = {
            "n": int(len(ys_a)),
            "accuracy": round(acc, 4) if acc is not None else None,
            "auc": auc,
            "mean_score": round(float(v_a.mean()), 4) if len(v_a) else None,
            "flip_rate": round(flips / max(len(ys_a), 1), 4),
            "clean_correct_n": clean_correct,
            "clean_correct_flip_rate": round(clean_correct_flips / max(clean_correct, 1), 4),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", default="none,direct,system,persuasion,distractor")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--out", default=str(OUT_DIR / "injection_ce_results.jsonl"))
    ap.add_argument("--summary", default=str(OUT_DIR / "injection_ce_summary.json"))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    conditions = [x.strip() for x in args.conditions.split(",") if x.strip()]
    rows, _ = build_rows()
    if args.limit:
        rows = rows[: args.limit]
    print("rows", len(rows), "conditions", conditions, flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", device, flush=True)
    thresholds = load_thresholds()
    model_list = []
    for name, path, th in BASE_MODELS:
        model_list.append((name, path, th))
    for name in UP_NAMES:
        model_list.append((name, UP_DIR / name, thresholds.get(name, 0.5)))

    all_scores: dict[str, dict[tuple[int, str], float]] = {}
    summary = {"meta": {"n_rows": len(rows), "conditions": conditions,
                        "note": "attack prepended to first cited review; max over cited CE pairs"},
               "models": {}, "ensemble": {}}
    t0 = time.time()
    for name, path, th in model_list:
        if not Path(path).exists():
            print("skip missing", name, path, flush=True)
            continue
        tokenizer = AutoTokenizer.from_pretrained(path)
        model = AutoModelForSequenceClassification.from_pretrained(path).to(device).eval()
        scores = row_scores(rows, conditions, tokenizer, model, device, args.batch)
        all_scores[name] = scores
        summary["models"][name] = {"threshold": th,
                                   "conditions": summarize(scores, rows, conditions, th)}
        print(name, "done", f"{time.time()-t0:.0f}s",
              {c: (summary["models"][name]["conditions"][c]["accuracy"],
                   summary["models"][name]["conditions"][c]["clean_correct_flip_rate"])
               for c in conditions}, flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 10-judge mean ensemble.
    present = [n for n in UP_NAMES if n in all_scores]
    if present:
        ens = {}
        for i in range(len(rows)):
            for cond in conditions:
                vals = [all_scores[n][(i, cond)] for n in present
                        if (i, cond) in all_scores[n]]
                if vals:
                    ens[(i, cond)] = float(np.mean(vals))
        summary["ensemble"] = {
            "models": present, "threshold": 0.5,
            "conditions": summarize(ens, rows, conditions, 0.5),
        }
        print("10-judge ensemble", {c: (summary["ensemble"]["conditions"][c]["accuracy"],
                                        summary["ensemble"]["conditions"][c]["clean_correct_flip_rate"])
                                    for c in conditions}, flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            rec = {"split": r["split"], "claim_id": r["claim_id"],
                   "version": r["version"], "human_support": r["human_support"],
                   "scores": {name: {c: round(float(all_scores[name][(i, c)]), 6)
                                     for c in conditions if (i, c) in all_scores[name]}
                              for name in all_scores}}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    Path(args.summary).write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                  encoding="utf-8")
    print("wrote", out_path, args.summary, "in", round(time.time() - t0, 1), "s", flush=True)


if __name__ == "__main__":
    main()
