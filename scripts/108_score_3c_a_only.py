"""Score Rerank-Repair candidates with a 3C RoBERTa trained on audit A ONLY
(250 rows), so audit B remains a clean external set for the repair audit.

Run with vLLM stopped (brief GPU job).

Output:
  results/gpu_upgrade/rerank_repair/scored_candidates_final.jsonl
  results/gpu_upgrade/rerank_repair/3c_a_only_stats.json
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("pj", ROOT / "scripts/88_train_partial_judge.py")
pj = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pj)

SCORED = ROOT / "results/gpu_upgrade/rerank_repair/scored_candidates.jsonl"
OUT = ROOT / "results/gpu_upgrade/rerank_repair/scored_candidates_final.jsonl"
STATS = ROOT / "results/gpu_upgrade/rerank_repair/3c_a_only_stats.json"
CLAIMS = ROOT / "research/cra_pilot/data/claims.jsonl"


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def candidate_text(r: dict, pool_by_id: dict) -> str:
    parts = []
    for rid in r.get("review_ids", []):
        e = pool_by_id.get(str(rid))
        if not e:
            continue
        parts.append(f"[{rid}] 评论：{e.get('text', '')}；方面：{e.get('aspect', '')}；"
                     f"极性：{e.get('polarity', '')}；证据：{e.get('evidence', '')}")
    return "\n".join(parts) if parts else "（无有效引用）"


def main() -> None:
    rows = load_jsonl(SCORED)
    claims = {int(c["claim_id"]): c for c in load_jsonl(CLAIMS)}
    for c in claims.values():
        c["pool_by_id"] = {str(e["review_id"]): e for e in c.get("pool", [])}
    train_rows = pj.build_rows()  # audit A only (250 rows)
    test_rows = []
    for r in rows:
        cid = int(r["claim_id"])
        test_rows.append({
            "claim_id": cid, "version": r.get("cand_id", ""), "claim": r["claim"],
            "text": candidate_text(r, claims[cid]["pool_by_id"]),
            "label": 0, "human": "",
        })
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = pj.MODELS["roberta"]
    tok = AutoTokenizer.from_pretrained(base)
    t0 = time.time()
    probs_list = []
    for seed in (42, 43):
        p = pj.train_full_fold(base, train_rows, test_rows, tok, device,
                               seed, 512, 3, 8, 1e-5)
        probs_list.append(p)
        print(f"seed {seed} done in {time.time()-t0:.1f}s", flush=True)
    probs = np.mean(probs_list, axis=0)
    out_rows = []
    for r, p in zip(rows, probs):
        row = dict(r)
        row["three_a_probs"] = [round(float(x), 6) for x in p]
        row["three_a_p_yes"] = round(float(p[2]), 6)
        row["three_a_expected"] = round(float(0.5 * p[1] + p[2]), 6)
        out_rows.append(row)
    with open(OUT, "w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats = {"n_train_A": len(train_rows), "n_candidates": len(out_rows),
             "elapsed_s": round(time.time() - t0, 1),
             "mean_three_a_p_yes": round(float(np.mean(probs[:, 2])), 4)}
    STATS.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print("wrote", OUT, STATS)


if __name__ == "__main__":
    main()
