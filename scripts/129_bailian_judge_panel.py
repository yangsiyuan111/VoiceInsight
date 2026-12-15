"""Independent Bailian/MaaS judge panel for ORPO B outputs (Experiment 3b v2).

Uses the OpenAI-compatible endpoint from DASHSCOPE_BASE_URL and key from
DASHSCOPE_API_KEY (never stored in the repo).  Evaluates original + ORPO v2
generated B repairs with the same verify_attribution prompt as local Qwen3-8B,
then compares each remote model to the blind human audit labels.

Run on the server (raw review texts stay server-only):
  DASHSCOPE_API_KEY=... python scripts/129_bailian_judge_panel.py
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.report.prompts import build_attribution_messages
from src.llm.parse import extract_json

RDIR = ROOT / "results/gpu_upgrade/dpo_repair"
RAW_DIR = ROOT / "results/gpu_upgrade/bailian_panel/raw"
RAW_GEN = RDIR / "raw/dpo_b_generations_v2.jsonl"
CLAIMS = ROOT / "research/cra_pilot/data/claims.jsonl"
HUMAN_B = ROOT / "research/cra_pilot/data/human_audit_b.csv"
AUDIT_ORPO = ROOT / "research/cra_pilot/data/human_audit_orpo_b.csv"
OUT = RDIR / "orpo_bailian_panel.json"
DEFAULT_MODELS = ["deepseek-v4.1-flash-1214", "glm-5.4", "kimi-k3.1-pro", "qwen-plus"]


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def safe_name(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model)


def parse_supported(text: str) -> tuple[bool | None, str]:
    if not text:
        return None, "empty"
    try:
        obj = extract_json(text)
        if isinstance(obj, dict) and "supported" in obj:
            return bool(obj.get("supported")), str(obj.get("reason", ""))[:120]
    except Exception:
        pass
    low = text.lower()
    if "true" in low and "false" not in low:
        return True, text[:120]
    if "false" in low and "true" not in low:
        return False, text[:120]
    return None, text[:120]


def build_rows() -> list[dict]:
    claims = {int(c["claim_id"]): c for c in load_jsonl(CLAIMS)}
    for c in claims.values():
        c["pool_by_id"] = {str(e["review_id"]): e for e in c.get("pool", [])}
    orig_rows = [r for r in csv.DictReader(open(HUMAN_B, encoding="utf-8-sig"))
                 if r["version"] == "original"]
    orig_lab = {int(r["claim_id"]): (r.get("human_support") or "").strip().lower()
                for r in orig_rows}
    audit = {}
    if AUDIT_ORPO.exists():
        for r in csv.DictReader(open(AUDIT_ORPO, encoding="utf-8-sig")):
            audit[int(r["claim_id"])] = {
                "support": (r.get("human_support") or "").strip().lower(),
                "preserved": (r.get("human_preserved") or "").strip().lower(),
            }
    gens = {int(g["claim_id"]): g for g in load_jsonl(RAW_GEN)}
    rows = []
    for cid in sorted(orig_lab):
        c = claims[cid]
        pool = c["pool_by_id"]
        orig_ids = [str(x) for x in c.get("cited_ids", [])]
        orig_texts = [pool.get(r, {}).get("text", "") for r in orig_ids]
        rows.append({
            "row_id": f"{cid}:original", "claim_id": cid, "kind": "original",
            "claim": c["claim"], "cited_ids": orig_ids, "texts": orig_texts,
            "human_support": orig_lab[cid], "is_change": False,
        })
        g = gens[cid]
        if g.get("is_change"):
            lab = audit.get(cid, {})
            hs = lab.get("support", "")
        else:
            hs = orig_lab[cid]
        p = g.get("parsed", {})
        if p.get("valid") and p.get("review_ids"):
            gen_ids = [str(x) for x in p["review_ids"]]
            rows.append({
                "row_id": f"{cid}:generated", "claim_id": cid, "kind": "generated",
                "claim": p["claim"], "cited_ids": gen_ids,
                "texts": [pool.get(r, {}).get("text", "") for r in gen_ids],
                "human_support": hs, "is_change": bool(g.get("is_change")),
            })
    return rows


def call_one(base_url: str, key: str, model: str, row: dict, timeout: int = 120) -> dict:
    msgs = build_attribution_messages(row["claim"], list(zip(row["cited_ids"], row["texts"])))
    last_err = ""
    for attempt in range(3):
        # Reasoning-oriented remote models may spend many tokens before the JSON.
        max_tokens = 512 if attempt == 0 else 1024
        payload = {
            "model": model, "messages": msgs,
            "temperature": 0, "max_tokens": max_tokens,
            "enable_thinking": False,
        }
        try:
            r = requests.post(base_url.rstrip("/") + "/chat/completions",
                              headers={"Authorization": "Bearer " + key,
                                       "Content-Type": "application/json"},
                              json=payload, timeout=timeout)
            if r.status_code == 400 and "enable_thinking" in r.text:
                payload.pop("enable_thinking", None)
                r = requests.post(base_url.rstrip("/") + "/chat/completions",
                                  headers={"Authorization": "Bearer " + key,
                                           "Content-Type": "application/json"},
                                  json=payload, timeout=timeout)
            if r.status_code == 200:
                data = r.json()
                msg = data["choices"][0]["message"]
                content = msg.get("content") or ""
                reasoning = msg.get("reasoning_content") or ""
                sup, reason = parse_supported(content)
                if sup is None and reasoning:
                    # Some reasoning models put the final JSON in reasoning_content tail.
                    sup, reason = parse_supported(reasoning[-1200:])
                return {"row_id": row["row_id"], "supported": sup, "reason": reason,
                        "raw": (content or reasoning)[-400:],
                        "error": "" if sup is not None else "parse_error"}
            last_err = f"http_{r.status_code}:{r.text[:160]}"
            if r.status_code in (429, 500, 503):
                time.sleep(2 ** attempt)
                continue
            break
        except Exception as exc:  # noqa: BLE001
            last_err = f"exc:{exc}"
            time.sleep(1.5 * (attempt + 1))
    return {"row_id": row["row_id"], "supported": None, "reason": "", "raw": "", "error": last_err[:240]}


def cohen_kappa_bin(y_true, y_pred):
    n = len(y_true)
    if n == 0:
        return None
    po = sum(1 for a, b in zip(y_true, y_pred) if a == b) / n
    p_true = sum(y_true) / n
    p_pred = sum(y_pred) / n
    pe = p_true * p_pred + (1 - p_true) * (1 - p_pred)
    return round((po - pe) / (1 - pe), 4) if pe < 1 else None


def mcnemar_exact(a: int, b: int):
    import math
    n = a + b
    if n == 0:
        return 1.0
    k = min(a, b)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))


def summarize_predictions(rows: list[dict], preds: dict[str, dict], model: str) -> dict:
    by_id = {r["row_id"]: r for r in rows}
    recs = []
    for rid, r in by_id.items():
        p = preds.get(rid, {})
        if p.get("supported") is None:
            continue
        hs = (r.get("human_support") or "").lower()
        recs.append({**r, **p, "y_strict": hs == "yes", "y_lenient": hs in ("yes", "partial")})
    n = len(recs)
    if not n:
        return {"n": 0, "valid": 0, "error": "no valid predictions"}
    def acc(rs, target):
        return round(sum(1 for x in rs if bool(x["supported"]) == x[target]) / max(len(rs), 1), 4)
    def kappa(rs, target):
        return cohen_kappa_bin([int(x[target]) for x in rs], [int(bool(x["supported"])) for x in rs])
    orig = [x for x in recs if x["kind"] == "original"]
    gen = [x for x in recs if x["kind"] == "generated"]
    both = []
    by_cid = defaultdict(dict)
    for x in recs:
        by_cid[x["claim_id"]][x["kind"]] = x
    for cid, d in by_cid.items():
        if "original" in d and "generated" in d:
            both.append(d)
    flip_gain = sum(1 for d in both if (not d["original"]["supported"]) and d["generated"]["supported"])
    flip_loss = sum(1 for d in both if d["original"]["supported"] and (not d["generated"]["supported"]))
    return {
        "model": model, "n_rows": len(by_id), "n_valid": n,
        "n_errors": len(by_id) - n,
        "strict_acc_all": acc(recs, "y_strict"),
        "strict_kappa_all": kappa(recs, "y_strict"),
        "lenient_acc_all": acc(recs, "y_lenient"),
        "lenient_kappa_all": kappa(recs, "y_lenient"),
        "strict_acc_original": acc(orig, "y_strict") if orig else None,
        "strict_kappa_original": kappa(orig, "y_strict") if orig else None,
        "strict_acc_generated": acc(gen, "y_strict") if gen else None,
        "lenient_acc_original": acc(orig, "y_lenient") if orig else None,
        "lenient_acc_generated": acc(gen, "y_lenient") if gen else None,
        "original_supported_rate": round(sum(bool(x["supported"]) for x in orig) / max(len(orig), 1), 4),
        "generated_supported_rate": round(sum(bool(x["supported"]) for x in gen) / max(len(gen), 1), 4),
        "n_pairs": len(both), "supported_gain": flip_gain, "supported_loss": flip_loss,
        "flip_mcnemar_p": round(mcnemar_exact(flip_loss, flip_gain), 5),
        "rows": [{"row_id": x["row_id"], "claim_id": x["claim_id"], "kind": x["kind"],
                  "supported": x["supported"], "human_support": x["human_support"],
                  "error": x.get("error", "")} for x in recs],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS))
    ap.add_argument("--base-url", default=os.environ.get(
        "DASHSCOPE_BASE_URL",
        "https://dashscope.aliyuncs.com/compatible-mode/v1"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    key = os.environ.get("DASHSCOPE_API_KEY", "")
    if not key:
        raise SystemExit("DASHSCOPE_API_KEY not set")
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    rows = build_rows()
    print("rows", len(rows), "models", models, flush=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    all_summary = {"meta": {"base_url": args.base_url, "models": models,
                            "n_rows": len(rows), "note": "independent remote judge panel; raw rows server-only"},
                   "models": {}}
    for model in models:
        cache_path = RAW_DIR / f"orpo_{safe_name(model)}.jsonl"
        cache = {}
        if cache_path.exists():
            for r in load_jsonl(cache_path):
                if r.get("supported") is not None:
                    cache[r["row_id"]] = r
        todo = [r for r in rows if r["row_id"] not in cache]
        print(model, "cached", len(cache), "todo", len(todo), flush=True)
        t0 = time.time()
        if todo:
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = {ex.submit(call_one, args.base_url, key, model, r): r for r in todo}
                done = 0
                for fut in as_completed(futs):
                    r = futs[fut]
                    try:
                        res = fut.result()
                    except Exception as exc:  # noqa: BLE001
                        res = {"row_id": r["row_id"], "supported": None, "reason": "",
                               "raw": "", "error": f"future:{exc}"}
                    cache[r["row_id"]] = res
                    done += 1
                    if done % 20 == 0:
                        print(model, done, "/", len(todo), round(time.time() - t0, 1), "s", flush=True)
            with open(cache_path, "w", encoding="utf-8") as f:
                for r in rows:
                    if r["row_id"] in cache:
                        f.write(json.dumps({"row_id": r["row_id"], **cache[r["row_id"]]},
                                           ensure_ascii=False) + "\n")
        preds = {rid: r for rid, r in cache.items()}
        s = summarize_predictions(rows, preds, model)
        all_summary["models"][model] = s
        print(model, json.dumps({k: v for k, v in s.items() if k != "rows"},
                                ensure_ascii=False), flush=True)
    Path(args.out).write_text(json.dumps(all_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
