"""Score the CRA pilot with three judges.

Versions per claim: original, P1_remove, P2_replace, P3_paraphrase, P4_weaken.
Judges:
  qwen    : existing verify_attribution prompt (vLLM, no thinking)
  bert    : BERT cross-encoder claim verifier (CPU)
  roberta : RoBERTa cross-encoder claim verifier (CPU)

Output: research/cra_pilot/results/judge_scores.jsonl
Run from the repo root on the server:
  CUDA_VISIBLE_DEVICES="" python scripts/71_score_cra_pilot.py --workers 8
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.llm.client import LLMClient
from src.report.generate import verify_attribution

DATA = ROOT / "research/cra_pilot/data"
OUT = ROOT / "research/cra_pilot/results"
MODELS = {
    "bert": (ROOT / "results/models/claim_verifier_bert", 0.85),
    "roberta": (ROOT / "results/models/claim_verifier_roberta", 0.75),
}
VERSION_ORDER = ["original", "P1_remove", "P2_replace", "P3_paraphrase", "P4_weaken"]


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def meta_text(text: str, aspect: str, polarity: str, evidence: str) -> str:
    return (f"评论：{text}\n候选方面：{aspect}；候选极性：{polarity}；"
            f"候选证据：{evidence}")


@torch.no_grad()
def score_pair_batch(pairs: list[dict], tokenizer, model, device, max_len: int = 256,
                     batch_size: int = 32) -> list[float]:
    probs = []
    for i in range(0, len(pairs), batch_size):
        chunk = pairs[i:i + batch_size]
        a = [p["claim"] for p in chunk]
        b = [meta_text(p["review_text"], p["aspect"], p["polarity"], p["evidence"])
             for p in chunk]
        enc = tokenizer(a, b, truncation=True, padding=True, max_length=max_len,
                        return_tensors="pt").to(device)
        logits = model(**enc).logits
        probs.extend(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().tolist())
    return probs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="only first N claims (debug)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=str(OUT / "judge_scores.jsonl"))
    args = ap.parse_args()

    claims = load_jsonl(DATA / "claims.jsonl")
    perturbations = load_jsonl(DATA / "perturbations.jsonl")
    if args.limit:
        keep = {c["claim_id"] for c in claims[: args.limit]}
        claims = [c for c in claims if c["claim_id"] in keep]
        perturbations = [r for r in perturbations if r["claim_id"] in keep]
    claims_by_id = {c["claim_id"]: c for c in claims}
    print(f"claims={len(claims)} perturbations={len(perturbations)}", flush=True)

    # Build one row per (claim, version).
    versions = []
    for c in claims:
        versions.append({
            "claim_id": c["claim_id"], "version": "original",
            "claim": c["claim"], "cited_ids": c["cited_ids"], "valid": True,
        })
    for r in perturbations:
        versions.append({
            "claim_id": r["claim_id"], "version": r["perturbation"],
            "claim": r["perturbed_claim"], "cited_ids": r["perturbed_ids"],
            "valid": bool(r["meta"].get("valid", True)),
        })
    versions.sort(key=lambda x: (x["claim_id"], VERSION_ORDER.index(x["version"])))

    # Text/meta lookup per claim (pool + cited).
    texts_by_claim: dict[int, dict[str, str]] = {}
    meta_by_claim: dict[int, dict[str, dict]] = {}
    for c in claims:
        tmap, mmap = {}, {}
        for e in c["pool"]:
            rid = e["review_id"]
            tmap[rid] = e.get("text", "")
            mmap[rid] = {
                "aspect": e.get("aspect", ""),
                "polarity": e.get("polarity", ""),
                "evidence": e.get("evidence", ""),
                "review_text": e.get("text", ""),
            }
        texts_by_claim[c["claim_id"]] = tmap
        meta_by_claim[c["claim_id"]] = mmap

    # 1) Qwen judge.
    client = LLMClient()
    def qwen_one(v: dict) -> dict:
        texts = texts_by_claim.get(v["claim_id"], {})
        ids = [x for x in v["cited_ids"] if x in texts]
        if not ids:
            return {"supported": False, "score": 0.0,
                    "reason": "no_valid_citation", "n_valid": 0}
        out = verify_attribution(client, v["claim"], ids, texts)
        return {"supported": bool(out.get("supported")), "score": 1.0 if out.get("supported") else 0.0,
                "reason": out.get("reason", ""), "n_valid": out.get("n_valid", len(ids))}

    print(f"qwen judging {len(versions)} versions with {args.workers} workers", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        qwen_results = list(pool.map(qwen_one, versions))

    # 2) CE judges: build all (claim, cited review) pairs once per model.
    device = torch.device("cpu")
    for name, (path, threshold) in MODELS.items():
        print(f"loading {name} from {path}", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(path)
        model = AutoModelForSequenceClassification.from_pretrained(path).to(device).eval()

        pairs, pair_index = [], []
        for vi, v in enumerate(versions):
            mmap = meta_by_claim.get(v["claim_id"], {})
            tmap = texts_by_claim.get(v["claim_id"], {})
            for rid in v["cited_ids"]:
                if rid not in tmap:
                    continue
                m = mmap.get(rid, {"aspect": "", "polarity": "", "evidence": "",
                                   "review_text": tmap[rid]})
                pairs.append({
                    "claim": v["claim"],
                    "review_text": m.get("review_text") or tmap[rid],
                    "aspect": m.get("aspect", ""),
                    "polarity": m.get("polarity", ""),
                    "evidence": m.get("evidence", ""),
                })
                pair_index.append(vi)
        print(f"{name}: {len(pairs)} pairs", flush=True)
        probs = score_pair_batch(pairs, tokenizer, model, device) if pairs else []
        per_row: dict[int, list[float]] = {}
        for vi, p in zip(pair_index, probs):
            per_row.setdefault(vi, []).append(float(p))
        for vi, v in enumerate(versions):
            vals = per_row.get(vi, [])
            mx = max(vals) if vals else 0.0
            mean = sum(vals) / len(vals) if vals else 0.0
            v.setdefault("_ce", {})[name] = {
                "score": mx, "mean_score": mean, "supported": mx >= threshold,
                "threshold": threshold, "n_cited_valid": len(vals),
            }
        del model

    # 3) Merge and write.
    out_rows = []
    for v, q in zip(versions, qwen_results):
        row = {
            "claim_id": v["claim_id"],
            "version": v["version"],
            "claim": v["claim"],
            "cited_ids": v["cited_ids"],
            "valid": v["valid"],
            "judges": {"qwen": q, **v.get("_ce", {})},
        }
        out_rows.append(row)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for row in out_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({
        "rows": len(out_rows),
        "out": str(out_path),
        "qwen_supported": sum(r["judges"]["qwen"]["supported"] for r in out_rows),
        "bert_supported": sum(r["judges"]["bert"]["supported"] for r in out_rows),
        "roberta_supported": sum(r["judges"]["roberta"]["supported"] for r in out_rows),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
