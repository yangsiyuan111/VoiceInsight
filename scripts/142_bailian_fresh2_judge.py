"""Fresh2 confirmation: Bailian independent 3-model judge panel.

Reads results/fresh2/raw/p2_fresh2_rows.jsonl (from scripts/141) and scores
each row with the same verify_attribution prompt and models as the P2 panel
(deepseek-v4.1-flash-1214, qwen3.8-flash, kimi-k3.1-pro).

Outputs:
  results/fresh2/fresh2_bailian_scores.jsonl   row_id -> {model: bool}
  results/fresh2/fresh2_bailian_summary.json   counts only (no raw text)
  results/fresh2/bailian_raw/raw/<model>.jsonl server-only cache

Requires DASHSCOPE_API_KEY in the environment (never stored in the repo).
Optional DASHSCOPE_BASE_URL overrides the default official compatible endpoint.

Run from the repo root on the server:
  DASHSCOPE_API_KEY=... python scripts/142_bailian_fresh2_judge.py --workers 10
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.report.prompts import build_attribution_messages
from src.llm.parse import extract_json

OUT_DIR = ROOT / "results/fresh2"
RAW_ROWS = OUT_DIR / "raw/p2_fresh2_rows.jsonl"
RAW_DIR = OUT_DIR / "bailian_raw/raw"
OUT_SCORES = OUT_DIR / "fresh2_bailian_scores.jsonl"
OUT_SUMMARY = OUT_DIR / "fresh2_bailian_summary.json"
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
    except Exception:  # noqa: BLE001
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
    return {"row_id": row["row_id"], "supported": None, "reason": "", "raw": "",
            "error": last_err[:240]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS))
    ap.add_argument("--base-url", default=os.environ.get(
        "DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"))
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
        cache_path = RAW_DIR / f"fresh2_{safe_name(model)}.jsonl"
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
        n_valid = sum(1 for r in rows if r["row_id"] in cache
                      and cache[r["row_id"]].get("supported") is not None)
        print(model, "valid", n_valid, "/", len(rows), flush=True)

    with open(OUT_SCORES, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"row_id": r["row_id"], "predictions": all_preds[r["row_id"]]},
                               ensure_ascii=False) + "\n")

    summary = {m: {} for m in models}
    for m in models:
        have = [r for r in rows if m in all_preds[r["row_id"]]]
        summary[m] = {
            "n": len(have), "n_rows_total": len(rows),
            "valid_rate": round(len(have) / max(len(rows), 1), 4),
            "supported_rate": round(sum(all_preds[r["row_id"]][m] for r in have) / max(len(have), 1), 4),
        }
    OUT_SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print("wrote", OUT_SCORES, OUT_SUMMARY)


if __name__ == "__main__":
    main()
