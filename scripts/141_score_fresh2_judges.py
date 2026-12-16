"""Fresh2 confirmation scoring: Qwen binary, 3C RoBERTa probs, 10 CE stats.

Phases (can be run separately so vLLM can stay up for Qwen and be stopped
only for the short GPU feature pass):
  --phase qwen      local Qwen3-8B verify_attribution on every (claim, version) row
  --phase features  3C RoBERTa (trained on A only, seeds 42/43, same as script 108)
                    + 10 cross-encoder features (same as script 133), merged with Qwen
  --phase all       run qwen then features

Inputs (server):
  research/fresh2/data/claims.jsonl
  research/fresh2/data/perturbations.jsonl

Outputs:
  results/fresh2/raw/qwen_scores.jsonl        (server-only intermediate)
  results/fresh2/raw/p2_fresh2_rows.jsonl     (contains cited review texts; server-only)
  results/fresh2/fresh2_feature_stats.json    (counts only; safe to commit)

Run from the repo root on the server:
  python scripts/141_score_fresh2_judges.py --phase qwen --workers 8
  # (brief GPU window: stop vLLM)
  python scripts/141_score_fresh2_judges.py --phase features
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.llm.client import LLMClient
from src.report.generate import verify_attribution

DATA = ROOT / "research/fresh2/data"
OUT_DIR = ROOT / "results/fresh2"
RAW = OUT_DIR / "raw"
OUT_QWEN = RAW / "qwen_scores.jsonl"
OUT_ROWS = RAW / "p2_fresh2_rows.jsonl"
OUT_STATS = OUT_DIR / "fresh2_feature_stats.json"
VERSION_ORDER = ["original", "P1_remove", "P2_replace", "P3_paraphrase", "P4_weaken"]
JUDGE_MODELS = [
    "bert_seed42", "bert_seed43", "bert_seed44",
    "roberta_seed42", "roberta_seed43", "roberta_seed44",
    "roberta_large_seed42", "roberta_large_seed43",
    "bert_hardneg_seed42", "roberta_hardneg_seed42",
]
LABELS = {"no": 0, "partial": 1, "yes": 2}


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def build_versions() -> tuple[list[dict], dict[int, dict]]:
    claims = {int(c["claim_id"]): c for c in load_jsonl(DATA / "claims.jsonl")}
    for c in claims.values():
        c["pool_by_id"] = {str(e["review_id"]): e for e in c.get("pool", [])}
    perts = {(int(r["claim_id"]), r["perturbation"]): r
             for r in load_jsonl(DATA / "perturbations.jsonl")}
    versions = []
    for c in claims.values():
        cid = int(c["claim_id"])
        versions.append({
            "claim_id": cid, "version": "original", "claim": c["claim"],
            "cited_ids": [str(x) for x in c.get("cited_ids", [])], "valid": True,
        })
        for ver in VERSION_ORDER[1:]:
            r = perts.get((cid, ver))
            if not r:
                continue
            if not bool(r.get("meta", {}).get("valid", True)):
                continue
            versions.append({
                "claim_id": cid, "version": ver,
                "claim": r.get("perturbed_claim", c["claim"]),
                "cited_ids": [str(x) for x in r.get("perturbed_ids", [])],
                "valid": True,
            })
    versions.sort(key=lambda x: (x["claim_id"], VERSION_ORDER.index(x["version"])))
    return versions, claims


def phase_qwen(workers: int) -> None:
    versions, claims = build_versions()
    RAW.mkdir(parents=True, exist_ok=True)
    done = {}
    if OUT_QWEN.exists():
        for r in load_jsonl(OUT_QWEN):
            if r.get("supported") is not None:
                done[(int(r["claim_id"]), r["version"])] = r
    todo = [v for v in versions if (v["claim_id"], v["version"]) not in done]
    print(f"qwen: total={len(versions)} cached={len(done)} todo={len(todo)}", flush=True)
    client = LLMClient()

    def one(v: dict) -> dict:
        c = claims[v["claim_id"]]
        texts = {str(e["review_id"]): e.get("text", "") for e in c.get("pool", [])}
        ids = [x for x in v["cited_ids"] if x in texts]
        if not ids:
            return {"claim_id": v["claim_id"], "version": v["version"], "supported": False,
                    "score": 0.0, "reason": "no_valid_citation", "n_valid": 0}
        out = verify_attribution(client, v["claim"], ids, texts)
        return {"claim_id": v["claim_id"], "version": v["version"],
                "supported": bool(out.get("supported")), "score": 1.0 if out.get("supported") else 0.0,
                "reason": out.get("reason", ""), "n_valid": out.get("n_valid", len(ids))}
    if todo:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            res = list(pool.map(one, todo))
        for r in res:
            done[(int(r["claim_id"]), r["version"])] = r
    ordered = [done[(v["claim_id"], v["version"])] for v in versions if (v["claim_id"], v["version"]) in done]
    with open(OUT_QWEN, "w", encoding="utf-8") as f:
        for r in ordered:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n_err = sum(1 for r in ordered if "reason" in r and r["reason"] == "unparseable")
    print(json.dumps({"rows": len(ordered), "qwen_supported": sum(bool(r["supported"]) for r in ordered),
                      "unparseable": n_err}, ensure_ascii=False), flush=True)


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


def ce_meta_text(e: dict) -> str:
    return (f"评论：{e.get('text', '')}\n候选方面：{e.get('aspect', '')}；"
            f"候选极性：{e.get('polarity', '')}；候选证据：{e.get('evidence', '')}")


def three_c_text(c: dict, ids: list[str]) -> str:
    pool = c["pool_by_id"]
    parts = []
    for rid in ids:
        e = pool.get(str(rid))
        if not e:
            continue
        parts.append(f"[{rid}] 评论：{e.get('text', '')}；方面：{e.get('aspect', '')}；"
                     f"极性：{e.get('polarity', '')}；证据：{e.get('evidence', '')}")
    return "\n".join(parts) if parts else "（无有效引用）"


def compute_ce(rows: list[dict], claims: dict, device_name: str = "auto") -> None:
    device = torch.device("cuda" if (device_name == "auto" and torch.cuda.is_available()) else
                          ("cpu" if device_name == "auto" else device_name))
    print("CE device", device, "rows", len(rows), flush=True)
    flat, ridx = [], []
    for i, r in enumerate(rows):
        pool = claims[r["claim_id"]]["pool_by_id"]
        for rid in r["cited_ids"]:
            e = pool.get(str(rid))
            if not e:
                continue
            flat.append((r["claim"], ce_meta_text(e)))
            ridx.append(i)
    print("CE flat pairs", len(flat), flush=True)
    UP_DIR = ROOT / "results/models/gpu_upgrade"
    per_model = {}
    t0 = time.time()
    for name in JUDGE_MODELS:
        path = UP_DIR / name
        if not path.exists():
            raise FileNotFoundError(path)
        tok = AutoTokenizer.from_pretrained(path)
        model = AutoModelForSequenceClassification.from_pretrained(path).to(device).eval()
        probs = score_pairs(flat, tok, model, device) if flat else []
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


def train_full_fold_device(pj, base_path, train_rows, test_rows, tokenizer, device,
                           seed, max_len, epochs, batch, lr):
    """Same optimization loop as scripts/88 train_full_fold, CPU-autocast safe."""
    pj.seed_all(seed)
    model = AutoModelForSequenceClassification.from_pretrained(
        base_path, num_labels=3, ignore_mismatched_sizes=True).to(device)
    train_ds = pj.SetDataset(train_rows, tokenizer, max_len)
    loader = DataLoader(train_ds, batch_size=batch, shuffle=True)
    counts = np.bincount([r["label"] for r in train_rows], minlength=3)
    weights = torch.tensor(
        [len(train_rows) / (3 * max(c, 1)) for c in counts], dtype=torch.float, device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    model.train()
    use_amp = device.type == "cuda"
    for _ in range(epochs):
        for b in loader:
            b = {k: v.to(device) for k, v in b.items()}
            labels = b.pop("labels")
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits = model(**b).logits
                    loss = loss_fn(logits.float(), labels)
            else:
                logits = model(**b).logits
                loss = loss_fn(logits.float(), labels)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    probs = pj.predict(model, test_rows, tokenizer, device, max_len)
    del model
    if use_amp:
        torch.cuda.empty_cache()
    return probs


def compute_3c(rows: list[dict], claims: dict, device_name: str = "auto") -> None:
    spec = importlib.util.spec_from_file_location("pj", ROOT / "scripts/88_train_partial_judge.py")
    pj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pj)
    train_rows = pj.build_rows()  # A only (250 rows)
    test_rows = []
    for r in rows:
        c = claims[r["claim_id"]]
        test_rows.append({
            "claim_id": r["claim_id"], "version": r["version"], "claim": r["claim"],
            "text": three_c_text(c, r["cited_ids"]), "label": 0, "human": "",
        })
    device = torch.device("cuda" if (device_name == "auto" and torch.cuda.is_available()) else
                          ("cpu" if device_name == "auto" else device_name))
    print("3C device", device, "train_rows", len(train_rows), "test_rows", len(test_rows), flush=True)
    base = pj.MODELS["roberta"]
    tok = AutoTokenizer.from_pretrained(base)
    t0 = time.time()
    probs_list = []
    for seed in (42, 43):
        p = train_full_fold_device(pj, base, train_rows, test_rows, tok, device,
                                   seed, 512, 3, 8, 1e-5)
        probs_list.append(p)
        print(f"3C seed {seed} done in {time.time() - t0:.1f}s", flush=True)
    probs = np.mean(probs_list, axis=0)
    for r, p in zip(rows, probs):
        r["three_probs"] = [round(float(x), 6) for x in p]
        r["three_p_yes"] = round(float(p[2]), 6)
    print("3C done", round(time.time() - t0, 1), "s", flush=True)


def phase_features(no_ce: bool = False, no_3c: bool = False, device_name: str = "auto") -> None:
    versions, claims = build_versions()
    qwen = {(int(r["claim_id"]), r["version"]): r for r in load_jsonl(OUT_QWEN)}
    rows = []
    for v in versions:
        c = claims[v["claim_id"]]
        pool = c["pool_by_id"]
        ids = [str(x) for x in v["cited_ids"]]
        q = qwen.get((v["claim_id"], v["version"]))
        if q is None:
            raise SystemExit(f"missing qwen score for {(v['claim_id'], v['version'])}")
        rows.append({
            "row_id": f"fresh2:{v['claim_id']}:{v['version']}",
            "split": "fresh2", "claim_id": int(v["claim_id"]), "version": v["version"],
            "claim": v["claim"], "cited_ids": ids,
            "texts": [pool.get(str(x), {}).get("text", "") for x in ids],
            "human_support": "", "label": -1,
            "qwen_supported": bool(q.get("supported")),
            "three_probs": [0.0, 0.0, 0.0], "three_p_yes": 0.0,
            "ce_mean": 0.0, "ce_std": 0.0, "ce_min": 0.0,
            "n_cited": len(ids), "has_cited": 1.0 if ids else 0.0,
        })
    if not no_ce:
        compute_ce(rows, claims, device_name)
    if not no_3c:
        compute_3c(rows, claims, device_name)
    RAW.mkdir(parents=True, exist_ok=True)
    with open(OUT_ROWS, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats = {
        "n_rows": len(rows),
        "n_claims": len({r["claim_id"] for r in rows}),
        "by_version": dict(Counter(r["version"] for r in rows)),
        "qwen_supported": sum(1 for r in rows if r["qwen_supported"]),
        "qwen_supported_rate": round(sum(1 for r in rows if r["qwen_supported"]) / max(len(rows), 1), 4),
        "ce_mean_avg": round(float(np.mean([r["ce_mean"] for r in rows])), 4),
        "three_p_yes_avg": round(float(np.mean([r["three_p_yes"] for r in rows])), 4),
        "has_ce": not no_ce, "has_3c": not no_3c,
    }
    OUT_STATS.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print("wrote", OUT_ROWS, OUT_STATS)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["qwen", "features", "all"], default="all")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--no-ce", action="store_true")
    ap.add_argument("--no-3c", action="store_true")
    args = ap.parse_args()
    if args.phase in ("qwen", "all"):
        phase_qwen(args.workers)
    if args.phase in ("features", "all"):
        phase_features(args.no_ce, args.no_3c, args.device)


if __name__ == "__main__":
    main()
