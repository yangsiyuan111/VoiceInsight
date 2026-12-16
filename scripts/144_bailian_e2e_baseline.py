"""End-to-end closed-model report baseline on the Fresh2 review packs.

Baselines receive the same 24 raw reviews per pack and the same output schema
as the local pipeline's report stage (claims + 1-3 cited review ids), but without
the extractor / verifier / evidence-aggregation stages.  Claims are then scored
for citation attribution with the same local Qwen3-8B verify_attribution judge
(automatic proxy; NOT human gold).  Token usage is recorded per model.

Inputs (server):
  data/interim/fresh2_reviews.csv
  results/fresh2/fresh2_pack_manifest.json
  results/fresh2/raw/p2_fresh2_rows.jsonl  (optional; pipeline claims for comparison)
  results/fresh2/reports.json              (optional; pipeline claims for comparison)

Outputs:
  results/fresh2/e2e_baseline/baseline_raw/<model>.json    server-only raw generations
  results/fresh2/e2e_baseline/baseline_claims.jsonl       server-only parsed claims (no raw text)
  results/fresh2/e2e_baseline/e2e_baseline_summary.json   safe to commit

Requires DASHSCOPE_API_KEY (and optional DASHSCOPE_BASE_URL) in the environment.
Run on the server:
  python scripts/144_bailian_e2e_baseline.py --workers 8
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.llm.client import LLMClient
from src.llm.parse import extract_json
from src.report.generate import verify_attribution

OUT_DIR = ROOT / "results/fresh2/e2e_baseline"
RAW_DIR = OUT_DIR / "baseline_raw"
REVIEWS = ROOT / "data/interim/fresh2_reviews.csv"
MANIFEST = ROOT / "results/fresh2/fresh2_pack_manifest.json"
PIPELINE_REPORTS = ROOT / "results/fresh2/reports.json"
OUT_CLAIMS = OUT_DIR / "baseline_claims.jsonl"
OUT_SUMMARY = OUT_DIR / "e2e_baseline_summary.json"
DEFAULT_MODELS = ["deepseek-v4.1-flash-1214", "qwen3.8-flash", "kimi-k3.1-pro"]

SYSTEM = "你是一名资深客户体验分析师。你只依据给定的评论写作，不引入任何外部知识或臆测。你只输出 JSON。"


def load_jsonl(path: Path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def safe_name(m: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", m)


def build_messages(pack: dict, by_id: dict) -> list[dict]:
    lines = []
    for rid in pack["review_ids"]:
        r = by_id.get(rid)
        if r is None:
            continue
        text = str(r.get("review_text", ""))[:300].replace("\n", " ")
        lines.append(f"[{rid}] {text}")
    user = (
        f"商品类别：{pack['category']}\n"
        f"参与分析的评论（共 {len(pack['review_ids'])} 条，每条以 [review_id] 开头）：\n"
        + "\n".join(lines) + "\n\n"
        "请生成一份该品类的客户之声洞察，输出 6-10 条 claims。要求：\n"
        "1. 每条 claim 是一个具体、可行动的结论（例如指出主要痛点、优势或需要改进的环节）；\n"
        "2. 必须基于上面的评论，不得编造数据或引入外部知识；\n"
        "3. 不同 claim 不要重复同一个意思；\n"
        "4. 每条 claim 必须附带 1-3 个直接支撑它的评论 id（从上面的 id 中选择，保持原样）；\n"
        '严格输出 JSON：{"claims": [{"claim": "...", "review_ids": ["评论id"]}]}'
    )
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def call_model(base_url: str, key: str, model: str, pack: dict, messages: list[dict],
               timeout: int = 180) -> dict:
    last_err = ""
    for attempt in range(3):
        payload = {"model": model, "messages": messages, "temperature": 0,
                   "max_tokens": 1200 if attempt == 0 else 2000, "enable_thinking": False}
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
                usage = data.get("usage") or {}
                try:
                    obj = extract_json(content)
                    raw_claims = obj.get("claims", []) if isinstance(obj, dict) else []
                except Exception:  # noqa: BLE001
                    raw_claims = []
                pack_ids = set(pack["review_ids"])
                claims, n_invalid = [], 0
                for c in raw_claims:
                    if not isinstance(c, dict) or not str(c.get("claim", "")).strip():
                        continue
                    raw_ids = [str(x) for x in (c.get("review_ids") or [])]
                    valid = [x for x in raw_ids if x in pack_ids]
                    valid_unique = []
                    for x in valid:
                        if x not in valid_unique:
                            valid_unique.append(x)
                    n_invalid += len(set(raw_ids)) - len(valid_unique)
                    claims.append({"claim": str(c["claim"]).strip(), "review_ids": valid_unique,
                                   "raw_review_ids": raw_ids})
                return {"pack_id": pack["pack_id"], "category": pack["category"],
                        "model": model, "claims": claims, "n_invalid_ids": n_invalid,
                        "parse_ok": len(claims) > 0, "usage": usage, "error": "",
                        "raw": content[:4000]}
            last_err = f"http_{r.status_code}:{r.text[:200]}"
            if r.status_code in (429, 500, 503):
                time.sleep(2 ** attempt)
                continue
            break
        except Exception as exc:  # noqa: BLE001
            last_err = f"exc:{exc}"
            time.sleep(1.5 * (attempt + 1))
    return {"pack_id": pack["pack_id"], "category": pack["category"], "model": model,
            "claims": [], "n_invalid_ids": 0, "parse_ok": False, "usage": {},
            "error": last_err[:240], "raw": ""}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS))
    ap.add_argument("--base-url", default=os.environ.get(
        "DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--skip-qwen-score", action="store_true")
    args = ap.parse_args()
    key = os.environ.get("DASHSCOPE_API_KEY", "")
    if not key:
        raise SystemExit("DASHSCOPE_API_KEY not set")
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    df = pd.read_csv(REVIEWS)
    df["review_id"] = df["review_id"].astype(str)
    by_id = {r["review_id"]: r for r in df.to_dict("records")}
    packs = manifest["packs"]
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    jobs = []
    for model in models:
        cache_path = RAW_DIR / f"{safe_name(model)}.json"
        if cache_path.exists():
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            done = {r["pack_id"] for r in cached if r.get("parse_ok")}
        else:
            cached, done = [], set()
        todo = [p for p in packs if p["pack_id"] not in done]
        print(model, "cached", len(done), "todo", len(todo), flush=True)
        if todo:
            t0 = time.time()
            results = list(cached)
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = {ex.submit(call_model, args.base_url, key, model, p,
                                  build_messages(p, by_id)): p for p in todo}
                n = 0
                for fut in as_completed(futs):
                    res = fut.result()
                    results.append(res)
                    n += 1
                    if n % 24 == 0:
                        print(model, n, "/", len(todo), round(time.time() - t0, 1), "s", flush=True)
            order = {p["pack_id"]: i for i, p in enumerate(packs)}
            results.sort(key=lambda r: order.get(r["pack_id"], 9999))
            cache_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        jobs.append(model)

    # Build per-model claim rows and score attribution with the local Qwen judge.
    qwen = LLMClient()
    all_rows = []
    for model in models:
        res = json.loads((RAW_DIR / f"{safe_name(model)}.json").read_text(encoding="utf-8"))
        by_pack = {r["pack_id"]: r for r in res}
        pack_map = {p["pack_id"]: p for p in packs}
        for p in packs:
            r = by_pack.get(p["pack_id"])
            if not r:
                continue
            for j, c in enumerate(r.get("claims", [])):
                if not c.get("review_ids"):
                    continue
                all_rows.append({
                    "row_id": f"e2e:{model}:{p['pack_id']}:{j}",
                    "model": model, "pack_id": p["pack_id"], "category": p["category"],
                    "claim": c["claim"], "review_ids": c["review_ids"],
                    "n_cited": len(c["review_ids"]),
                })

    if not args.skip_qwen_score and all_rows:
        def score(r: dict) -> dict:
            p = {pp["pack_id"]: pp for pp in packs}[r["pack_id"]]
            texts = {rid: str(by_id.get(rid, {}).get("review_text", "")) for rid in p["review_ids"]}
            out = verify_attribution(qwen, r["claim"], r["review_ids"], texts)
            return {"row_id": r["row_id"], "qwen_supported": bool(out.get("supported")),
                    "reason": out.get("reason", "")}
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=6) as ex:
            scores = list(ex.map(score, all_rows))
        for r, s in zip(all_rows, scores):
            r["qwen_supported"] = s["qwen_supported"]
            r["qwen_reason"] = s["reason"]
        print("qwen scored", len(all_rows), "rows in", round(time.time() - t0, 1), "s", flush=True)

    with open(OUT_CLAIMS, "w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Pipeline claims for comparison (verified-cited reports; unscored by judge here unless present).
    pipe_stats = None
    if PIPELINE_REPORTS.exists():
        reps = json.loads(PIPELINE_REPORTS.read_text(encoding="utf-8"))
        pipe_claims = [c for r in reps for c in r.get("claims", []) if c.get("review_ids")]
        pipe_stats = {
            "n_reports": len(reps),
            "n_claims": sum(len(r.get("claims", [])) for r in reps),
            "n_cited_claims": len(pipe_claims),
            "claims_per_report": round(sum(len(r.get("claims", [])) for r in reps) / max(len(reps), 1), 2),
        }

    summary = {"meta": {"models": models, "n_packs": len(packs),
                        "judge": "local Qwen3-8B verify_attribution (automatic proxy, not human gold)",
                        "prompt_note": "same 24 raw reviews per pack + same JSON schema as report stage; no extractor/verifier"},
               "pipeline": pipe_stats, "models": {}}
    for model in models:
        res = json.loads((RAW_DIR / f"{safe_name(model)}.json").read_text(encoding="utf-8"))
        mrows = [r for r in all_rows if r["model"] == model]
        claims_all = sum(len(r.get("claims", [])) for r in res)
        cited_all = sum(1 for r in res for c in r.get("claims", []) if c.get("review_ids"))
        usage = Counter()
        for r in res:
            u = r.get("usage") or {}
            for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
                if isinstance(u.get(k), (int, float)):
                    usage[k] += int(u[k])
        have_q = [r for r in mrows if "qwen_supported" in r]
        summary["models"][model] = {
            "n_packs_parsed": sum(1 for r in res if r.get("parse_ok")),
            "n_packs_total": len(res),
            "n_parse_fail": sum(1 for r in res if not r.get("parse_ok")),
            "n_claims": claims_all,
            "n_cited_claims": cited_all,
            "cited_share": round(cited_all / max(claims_all, 1), 4),
            "claims_per_report": round(claims_all / max(len(res), 1), 2),
            "n_invalid_citation_ids_removed": sum(r.get("n_invalid_ids", 0) for r in res),
            "qwen_supported_rate": round(sum(r["qwen_supported"] for r in have_q) / max(len(have_q), 1), 4)
            if have_q else None,
            "n_qwen_scored": len(have_q),
            "usage_tokens": dict(usage),
            "errors": sum(1 for r in res if r.get("error")),
        }
    OUT_SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("wrote", OUT_CLAIMS, OUT_SUMMARY)


if __name__ == "__main__":
    main()
