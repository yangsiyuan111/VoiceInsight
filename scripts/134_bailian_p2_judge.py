"""P2 selective audit: Bailian independent judge panel on A/B/fresh rows.

Reads results/gpu_upgrade/selective_audit/raw/p2_rows.jsonl and scores each row
(claim + cited review texts) with 3 remote models using the same
verify_attribution prompt.  Raw caches stay server-only; predictions JSONL and
summary are written for the P2 analysis.

Outputs:
  results/gpu_upgrade/selective_audit/p2_bailian_scores.jsonl
  results/gpu_upgrade/selective_audit/p2_bailian_summary.json
  results/gpu_upgrade/bailian_panel/raw/p2_<model>.jsonl  (server-only cache)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.report.prompts import build_attribution_messages
from src.llm.parse import extract_json

OUT_DIR = ROOT / "results/gpu_upgrade/selective_audit"
RAW_ROWS = OUT_DIR / "raw/p2_rows.jsonl"
RAW_DIR = ROOT / "results/gpu_upgrade/bailian_panel/raw"
OUT_SCORES = OUT_DIR / "p2_bailian_scores.jsonl"
OUT_SUMMARY = OUT_DIR / "p2_bailian_summary.json"
DEFAULT_MODELS = ["deepseek-v4.1-flash-1214", "qwen3.8-flash", "kimi-k3.1-pro"]


def load_jsonl(path: Path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def safe_name(m: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", m)


def parse_supported(text: str):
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


def call_one(base_url: str, key: str, model: str, row: dict, timeout: int = 120) -> dict:
    msgs = build_attribution_messages(row["claim"], list(zip(row["cited_ids"], row["texts"])))
    last_err = ""
    for attempt in range(3):
        payload = {
            "model": model, "messages": msgs, "temperature": 0,
            "max_tokens": 512 if attempt == 0 else 1024,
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
    pt = sum(y_true) / n
    pp = sum(y_pred) / n
    pe = pt * pp + (1 - pt) * (1 - pp)
    return round((po - pe) / (1 - pe), 4) if pe < 1 else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS))
    ap.add_argument("--base-url", default=os.environ.get(
        "DASHSCOPE_BASE_URL",
        "https://dashscope.aliyuncs.com/compatible-mode/v1"))
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    key = os.environ.get("DASHSCOPE_API_KEY", "")
    if not key:
        raise SystemExit("DASHSCOPE_API_KEY not set")
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    rows = load_jsonl(RAW_ROWS)
    print("rows", len(rows), "models", models, flush=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_preds = {r["row_id"]: {} for r in rows}
    for model in models:
        cache_path = RAW_DIR / f"p2_{safe_name(model)}.jsonl"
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
                    if done % 100 == 0:
                        print(model, done, "/", len(todo), round(time.time() - t0, 1), "s", flush=True)
            with open(cache_path, "w", encoding="utf-8") as f:
                for r in rows:
                    if r["row_id"] in cache:
                        f.write(json.dumps({"row_id": r["row_id"], **cache[r["row_id"]]},
                                           ensure_ascii=False) + "\n")
        for r in rows:
            c = cache.get(r["row_id"])
            if c and c.get("supported") is not None:
                all_preds[r["row_id"]][model] = bool(c["supported"])
        n_valid = sum(1 for r in rows if r["row_id"] in cache and cache[r["row_id"]].get("supported") is not None)
        print(model, "valid", n_valid, "/", len(rows), flush=True)

    with open(OUT_SCORES, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"row_id": r["row_id"], "predictions": all_preds[r["row_id"]]},
                               ensure_ascii=False) + "\n")

    summary = {m: {} for m in models}
    for m in models:
        for split in ("A", "B", "fresh"):
            sub = [r for r in rows if r["split"] == split and m in all_preds[r["row_id"]]]
            n = len(sub)
            y_strict = [r["human_support"] == "yes" for r in sub]
            y_len = [r["human_support"] in ("yes", "partial") for r in sub]
            p = [all_preds[r["row_id"]][m] for r in sub]
            summary[m][split] = {
                "n": n, "n_rows_total": sum(1 for r in rows if r["split"] == split),
                "strict_acc": round(sum(a == b for a, b in zip(y_strict, p)) / max(n, 1), 4),
                "strict_kappa": cohen_kappa_bin(y_strict, p),
                "lenient_acc": round(sum(a == b for a, b in zip(y_len, p)) / max(n, 1), 4),
                "lenient_kappa": cohen_kappa_bin(y_len, p),
                "supported_rate": round(sum(p) / max(n, 1), 4),
            }
    OUT_SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print("wrote", OUT_SCORES, OUT_SUMMARY)


if __name__ == "__main__":
    main()
