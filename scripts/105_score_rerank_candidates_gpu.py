"""Rerank-Repair step 2a (GPU; run with vLLM stopped): score candidate repairs
with the 10 cross-encoder judges + a 3-class RoBERTa judge, and add the
deterministic ce_add candidate.

Inputs:
  results/gpu_upgrade/rerank_repair/candidates_qwen.jsonl
  research/cra_pilot/data/claims.jsonl
  human audit A/B for the 3-class scorer (100 claims)

Outputs:
  results/gpu_upgrade/rerank_repair/candidates_with_features.jsonl
  results/gpu_upgrade/rerank_repair/gpu_scoring_stats.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("pj", ROOT / "scripts/88_train_partial_judge.py")
pj = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pj)

CLAIMS = ROOT / "research/cra_pilot/data/claims.jsonl"
RDIR = ROOT / "results/gpu_upgrade/rerank_repair"
IN_CANDS = RDIR / "candidates_qwen.jsonl"
OUT_CANDS = RDIR / "candidates_with_features.jsonl"
OUT_STATS = RDIR / "gpu_scoring_stats.json"
MODELS_DIR = ROOT / "results/models"
UP_DIR = MODELS_DIR / "gpu_upgrade"
JUDGE_MODELS = [
    "bert_seed42", "bert_seed43", "bert_seed44",
    "roberta_seed42", "roberta_seed43", "roberta_seed44",
    "roberta_large_seed42", "roberta_large_seed43",
    "bert_hardneg_seed42", "roberta_hardneg_seed42",
]
BASE_BERT = MODELS_DIR / "claim_verifier_bert"
BASE_ROBERTA = MODELS_DIR / "claim_verifier_roberta"


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def meta_text(claim: str, e: dict) -> str:
    return (f"评论：{e.get('text', '')}\n候选方面：{e.get('aspect', '')}；"
            f"候选极性：{e.get('polarity', '')}；候选证据：{e.get('evidence', '')}")


@torch.no_grad()
def score_pairs(pair_inputs: list[tuple[str, str]], tokenizer, model, device,
                max_len: int, batch_size: int) -> list[float]:
    probs = []
    for i in range(0, len(pair_inputs), batch_size):
        chunk = pair_inputs[i:i + batch_size]
        enc = tokenizer([a for a, _ in chunk], [b for _, b in chunk],
                        truncation=True, padding=True, max_length=max_len,
                        return_tensors="pt").to(device)
        logits = model(**enc).logits
        probs.extend(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().tolist())
    return probs


def build_3c_train_rows() -> list[dict]:
    claims = {c["claim_id"]: c for c in pj.load_jsonl(CLAIMS)}
    for c in claims.values():
        c["pool_by_id"] = {e["review_id"]: e for e in c.get("pool", [])}
    rows = []
    for csv_path in [pj.HUMAN, ROOT / "research/cra_pilot/data/human_audit_b.csv"]:
        for r in pj.load_csv(csv_path):
            cid = int(r["claim_id"])
            pool = claims[cid]["pool_by_id"]
            cited = [x for x in (r.get("cited_ids") or "").split("|") if x]
            parts = []
            for rid in cited:
                e = pool.get(rid)
                if e:
                    parts.append(f"[{rid}] 评论：{e.get('text', '')}；方面：{e.get('aspect', '')}；"
                                 f"极性：{e.get('polarity', '')}；证据：{e.get('evidence', '')}")
            rows.append({
                "claim_id": cid, "version": r["version"], "claim": r["claim"],
                "text": "\n".join(parts) if parts else "（无有效引用）",
                "label": pj.LABELS[(r.get("human_support") or "").strip().lower()],
                "human": r.get("human_support", ""),
            })
    return rows


def candidate_text(cand: dict, pool_by_id: dict) -> str:
    parts = []
    for rid in cand.get("review_ids", []):
        e = pool_by_id.get(str(rid))
        if not e:
            continue
        parts.append(f"[{rid}] 评论：{e.get('text', '')}；方面：{e.get('aspect', '')}；"
                     f"极性：{e.get('polarity', '')}；证据：{e.get('evidence', '')}")
    return "\n".join(parts) if parts else "（无有效引用）"


def norm_key(claim: str, ids: list[str]) -> tuple:
    import re
    return (re.sub(r"\s+", "", claim), tuple(ids))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--skip-3c", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    claims_list = load_jsonl(CLAIMS)
    if args.limit:
        claims_list = claims_list[: args.limit]
    claim_meta = {int(c["claim_id"]): c for c in claims_list}
    for c in claim_meta.values():
        c["pool_by_id"] = {str(e["review_id"]): e for e in c.get("pool", [])}

    raw_cands = load_jsonl(IN_CANDS)
    if args.limit:
        keep_ids = set(claim_meta)
        raw_cands = [r for r in raw_cands if int(r["claim_id"]) in keep_ids]
    valid_cands = [r for r in raw_cands if r.get("valid") and r.get("action") != "abstain"]
    print(f"claims={len(claim_meta)} raw_cands={len(raw_cands)} valid_nonabstain={len(valid_cands)}",
          flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", device, "torch", torch.__version__, flush=True)

    # 1) Score the whole evidence pool with base BERT to define deterministic ce_add.
    pool_pairs = []
    pool_index = []
    for cid, c in claim_meta.items():
        for e in c.get("pool", []):
            pool_pairs.append((c["claim"], meta_text(c["claim"], e)))
            pool_index.append((cid, str(e["review_id"])))
    print(f"pool pairs: {len(pool_pairs)}", flush=True)
    tok = AutoTokenizer.from_pretrained(BASE_BERT)
    model = AutoModelForSequenceClassification.from_pretrained(BASE_BERT).to(device).eval()
    bs = 64
    pool_probs = score_pairs(pool_pairs, tok, model, device, args.max_len, bs) if pool_pairs else []
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    pool_scores: dict[int, dict[str, float]] = {}
    for (cid, rid), p in zip(pool_index, pool_probs):
        pool_scores.setdefault(cid, {})[rid] = float(p)
    print(f"pool scored in {time.time()-t0:.1f}s", flush=True)

    # Add deterministic ce_add candidates.
    existing_keys = set()
    for r in valid_cands:
        existing_keys.add((int(r["claim_id"]), norm_key(r["claim"], [str(x) for x in r["review_ids"]])))
    ce_add_count = 0
    ce_add_rows = []
    for cid, c in claim_meta.items():
        orig_ids = [str(x) for x in c.get("cited_ids", [])]
        if len(orig_ids) >= 3:
            continue
        ranked = sorted(pool_scores.get(cid, {}).items(), key=lambda kv: -kv[1])
        pick = None
        for rid, sc in ranked:
            if rid not in orig_ids:
                pick = rid
                break
        if pick is None:
            continue
        new_ids = orig_ids + [pick]
        key = (cid, norm_key(c["claim"], new_ids))
        if key in existing_keys:
            continue
        existing_keys.add(key)
        ce_add_rows.append({
            "cand_id": f"{cid}:ce_add", "claim_id": cid,
            "category": c.get("category", ""), "source": c.get("source", ""),
            "action_requested": "ce_add", "action": "ce_add", "sample_idx": -1,
            "claim": c["claim"], "review_ids": new_ids,
            "reason": f"original + top-1 BERT pool citation {pick} ({pool_scores[cid][pick]:.3f})",
            "valid": True, "error": "", "dropped_ids": [], "ce_add_score": pool_scores[cid][pick],
        })
        ce_add_count += 1
    # Add existing single-shot repair baselines from the earlier faithful-repair study.
    existing_rows = []
    fr_path = ROOT / "results/faithful_repair_bert.json"
    if fr_path.exists():
        full_claims = load_jsonl(CLAIMS)
        details = json.loads(fr_path.read_text(encoding="utf-8")).get("details", [])
        fr_map = {}
        for i in range(min(len(full_claims), len(details))):
            if details[i].get("claim") == full_claims[i].get("claim"):
                fr_map[int(full_claims[i]["claim_id"])] = details[i]
        for cid, c in claim_meta.items():
            det = fr_map.get(cid)
            if not det:
                continue
            pool = c["pool_by_id"]
            orig_ids = [str(x) for x in c.get("cited_ids", [])]
            rewrite = str(det.get("rewrite_claim", "") or "").strip()
            if rewrite and not det.get("rewrite_drop"):
                key = (cid, norm_key(rewrite, orig_ids))
                if key not in existing_keys:
                    existing_keys.add(key)
                    existing_rows.append({
                        "cand_id": f"{cid}:existing_rewrite", "claim_id": cid,
                        "category": c.get("category", ""), "source": c.get("source", ""),
                        "action_requested": "existing_rewrite", "action": "existing_rewrite",
                        "sample_idx": -1, "claim": rewrite, "review_ids": orig_ids,
                        "reason": "old single-shot rewrite-only (faithful_repair_bert.json)",
                        "valid": True, "error": "", "dropped_ids": [],
                    })
            rec_ids = [str(x) for x in det.get("llm_recite_ids", []) if str(x) in pool]
            rec_ids = list(dict.fromkeys(rec_ids))[:3]
            if rec_ids and sorted(rec_ids) != sorted(orig_ids):
                key = (cid, norm_key(c["claim"], rec_ids))
                if key not in existing_keys:
                    existing_keys.add(key)
                    existing_rows.append({
                        "cand_id": f"{cid}:existing_recite", "claim_id": cid,
                        "category": c.get("category", ""), "source": c.get("source", ""),
                        "action_requested": "existing_recite", "action": "existing_recite",
                        "sample_idx": -1, "claim": c["claim"], "review_ids": rec_ids,
                        "reason": "old LLM re-citation (faithful_repair_bert.json)",
                        "valid": True, "error": "", "dropped_ids": [],
                    })
    print(f"existing baseline candidates added: {len(existing_rows)}", flush=True)
    all_cands = valid_cands + ce_add_rows + existing_rows
    print(f"ce_add candidates added: {ce_add_count}; total candidates: {len(all_cands)}", flush=True)

    # 2) Build flat pair list for all candidates (for the 10 judges).
    flat_pairs = []
    pair_cand_idx = []
    cand_pair_spans = []
    for i, r in enumerate(all_cands):
        cid = int(r["claim_id"])
        pool = claim_meta[cid]["pool_by_id"]
        start = len(flat_pairs)
        for rid in r.get("review_ids", []):
            e = pool.get(str(rid))
            if not e:
                continue
            flat_pairs.append((r["claim"], meta_text(r["claim"], e)))
            pair_cand_idx.append(i)
        cand_pair_spans.append((start, len(flat_pairs)))
    print(f"flat candidate pairs: {len(flat_pairs)}", flush=True)
    assert len(flat_pairs) == len(pair_cand_idx)

    per_model = {}
    for name in JUDGE_MODELS:
        path = UP_DIR / name
        if not (path / "config.json").exists():
            print("missing model", path, flush=True)
            continue
        tok = AutoTokenizer.from_pretrained(path)
        model = AutoModelForSequenceClassification.from_pretrained(path).to(device).eval()
        bs = 16 if "large" in name else args.batch
        t1 = time.time()
        probs = score_pairs(flat_pairs, tok, model, device, args.max_len, bs) if flat_pairs else []
        per_model[name] = probs
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"[ce] {name}: {len(probs)} pairs in {time.time()-t1:.1f}s", flush=True)

    ce_by_cand = []
    for i, r in enumerate(all_cands):
        start, end = cand_pair_spans[i]
        if end <= start:
            ce_by_cand.append({})
            continue
        row = {}
        for name, probs in per_model.items():
            vals = probs[start:end]
            row[name] = {
                "max": round(float(max(vals)), 6),
                "mean": round(float(sum(vals) / len(vals)), 6),
                "min": round(float(min(vals)), 6),
            }
        ce_by_cand.append(row)

    # 3) 3-class RoBERTa judge trained on A+B (500 rows), applied to candidates.
    three_probs = None
    if not args.skip_3c:
        train_rows = build_3c_train_rows()
        if args.limit:
            # for debug only: restrict training to claim_ids in limit? keep all for normal; pilot quick
            pass
        test_rows = []
        for r in all_cands:
            cid = int(r["claim_id"])
            test_rows.append({
                "claim_id": cid, "version": r.get("cand_id", ""), "claim": r["claim"],
                "text": candidate_text(r, claim_meta[cid]["pool_by_id"]),
                "label": 0, "human": "",
            })
        tok = AutoTokenizer.from_pretrained(BASE_ROBERTA)
        t1 = time.time()
        probs_list = []
        for seed in (42, 43):
            p = pj.train_full_fold(BASE_ROBERTA, train_rows, test_rows, tok, device,
                                   seed, 512, 3, 8, 1e-5)
            probs_list.append(p)
            print(f"[3c] seed {seed} done in {time.time()-t1:.1f}s", flush=True)
        three_probs = np.mean(probs_list, axis=0)
        print(f"[3c] scored {len(all_cands)} candidates in {time.time()-t1:.1f}s", flush=True)

    # 4) Assemble rows.
    out_rows = []
    for i, r in enumerate(all_cands):
        ce = ce_by_cand[i]
        maxs = [v["max"] for v in ce.values()]
        mins = [v["min"] for v in ce.values()]
        means = [v["mean"] for v in ce.values()]
        row = dict(r)
        row["ce"] = ce
        row["ce_mean"] = round(float(np.mean(maxs)), 6) if maxs else 0.0
        row["ce_min"] = round(float(np.min(maxs)), 6) if maxs else 0.0
        row["ce_std"] = round(float(np.std(maxs)), 6) if maxs else 0.0
        row["ce_pair_min"] = round(float(np.min(mins)), 6) if mins else 0.0
        row["ce_pair_mean"] = round(float(np.mean(means)), 6) if means else 0.0
        if three_probs is not None:
            row["three_probs"] = [round(float(x), 6) for x in three_probs[i]]
            row["three_p_yes"] = round(float(three_probs[i][2]), 6)
            row["three_expected"] = round(float(0.5 * three_probs[i][1] + three_probs[i][2]), 6)
        out_rows.append(row)

    with open(OUT_CANDS, "w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats = {
        "n_claims": len(claim_meta), "n_raw_candidates": len(raw_cands),
        "n_valid_nonabstain_input": len(valid_cands), "n_ce_add": ce_add_count,
        "n_existing_baselines": len(existing_rows),
        "n_scored_candidates": len(out_rows), "n_flat_pairs": len(flat_pairs),
        "judge_models": list(per_model.keys()),
        "has_3c": three_probs is not None,
        "action_counts": dict(Counter(r.get("action", "") for r in out_rows)),
        "elapsed_s": round(time.time() - t0, 1),
        "meta": {"max_len": args.max_len, "batch": args.batch},
    }
    OUT_STATS.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print("wrote", OUT_CANDS, OUT_STATS)


if __name__ == "__main__":
    main()
