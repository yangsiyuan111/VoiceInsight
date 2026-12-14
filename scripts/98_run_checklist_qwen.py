"""Checklist + self-consistency Qwen3-8B judge on the 100-claim human audit.

For each row (claim, version) the judge fills four binary checks (aspect,
polarity, strength, scope) and a 3-class verdict (yes / partial / no).
We sample N responses at temperature > 0 and aggregate into class
probabilities. B is NOT used for prompt or model selection.

Outputs (under results/gpu_upgrade/checklist_stack/):
  {prefix}_{split}_rows.json     per-row aggregated probabilities / check rates
  {prefix}_{split}_samples.jsonl per-sample parsed outputs (no raw review text)
  raw/{prefix}_{split}_raw.jsonl raw model outputs (server-only)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.llm.client import LLMClient
from src.llm.parse import extract_json

OUT_DIR = ROOT / "results/gpu_upgrade/checklist_stack"
spec = importlib.util.spec_from_file_location("pj", ROOT / "scripts/88_train_partial_judge.py")
pj = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pj)

BOOL_KEYS = ["aspect_ok", "polarity_ok", "strength_ok", "scope_ok"]
VERDICTS = ["no", "partial", "yes"]
PROMPT_VERSION = "checklist_qwen_v1"

SYSTEM = ("你是一个严格、保守的证据归因审核员。你只依据给出的引用评论原文做判断，"
          "不引入外部知识。只输出一个 JSON 对象，不要输出 markdown 代码块或额外解释。")

USER_TMPL = """请判断下面的 claim（结论）是否被它引用的评论原文支持。

claim：{claim}

被引用的评论原文：
{review_lines}

判断时允许合理的概括和同义改写，不要因为措辞不同就判为不支持；但不要被 claim 的语气说服，必须看引用原文。
请逐项完成以下四个二元检查（true/false）：
1. aspect_ok：引用评论是否确实涉及 claim 所说的方面/对象？
2. polarity_ok：引用评论对该方面/对象的态度或情感方向是否与 claim 一致？
3. strength_ok：引用评论是否支持 claim 的强度、范围或数量表述（如“多数/部分/主要/较高/普遍/存在”等；若 claim 没有明显量化词，则判断整体语义强度是否被支持）？
4. scope_ok：claim 是否只包含引用评论能直接支持的内容，没有加入评论未提及的信息或过度外推？

然后给出 verdict（三选一）：
- "yes"：四项检查都满足，引用评论整体直接支持 claim；
- "partial"：aspect_ok 和 polarity_ok 成立，但 strength_ok 或 scope_ok 至少一项不满足，或只支持 claim 的一部分；
- "no"：aspect_ok 或 polarity_ok 不成立，或没有有效引用。

如果没有任何有效引用：四项检查均为 false，verdict 为 "no"。

只输出一个 JSON 对象：
{{"aspect_ok": true/false, "polarity_ok": true/false, "strength_ok": true/false, "scope_ok": true/false, "verdict": "yes/partial/no", "reason": "不超过 20 字"}}"""


def build_rows(csv_path: Path) -> list[dict]:
    claims = {c["claim_id"]: c for c in pj.load_jsonl(pj.CLAIMS)}
    for c in claims.values():
        c["pool_by_id"] = {e["review_id"]: e for e in c.get("pool", [])}
    rows = []
    for r in pj.load_csv(csv_path):
        cid = int(r["claim_id"])
        pool = claims[cid]["pool_by_id"]
        cited = [x for x in (r.get("cited_ids") or "").split("|") if x]
        cited_pairs = [(rid, pool[rid].get("text", "")) for rid in cited if rid in pool]
        rows.append({
            "claim_id": cid, "version": r["version"], "claim": r["claim"],
            "cited_ids": cited, "cited_pairs": cited_pairs,
            "label": pj.LABELS[(r.get("human_support") or "").strip().lower()],
            "human": (r.get("human_support") or "").strip().lower(),
            "n_cited": len(cited_pairs),
        })
    return rows


def build_messages(row: dict) -> list[dict]:
    if row["cited_pairs"]:
        review_lines = "\n".join(
            f"[{rid}] {text[:600]}" for rid, text in row["cited_pairs"])
    else:
        review_lines = "（无有效引用）"
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": USER_TMPL.format(
                claim=row["claim"], review_lines=review_lines)}]


def to_bool(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)) and v in (0, 1):
        return bool(v)
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("true", "yes", "1", "是", "正确", "满足"):
            return True
        if s in ("false", "no", "0", "否", "错误", "不满足"):
            return False
    return None


def parse_output(content: str) -> dict:
    obj = None
    try:
        obj = extract_json(content)
    except Exception:
        obj = None
    if not isinstance(obj, dict):
        m = re.search(r"\{.*\}", content, re.S)
        if m:
            try:
                obj = json.loads(m.group(0))
            except Exception:
                obj = None
    if not isinstance(obj, dict):
        return {"valid": False, "error": "unparseable", "raw_head": content[:120]}
    checks = {k: to_bool(obj.get(k)) for k in BOOL_KEYS}
    verdict = str(obj.get("verdict", "")).strip().lower()
    if verdict not in VERDICTS:
        verdict = None
    if any(v is None for v in checks.values()):
        return {"valid": False, "error": "missing_check", "checks": checks,
                "verdict": verdict}
    if verdict is None:
        return {"valid": False, "error": "bad_verdict", "checks": checks}
    if not (checks["aspect_ok"] and checks["polarity_ok"]):
        rule = "no"
    elif checks["strength_ok"] and checks["scope_ok"]:
        rule = "yes"
    else:
        rule = "partial"
    return {
        "valid": True, "checks": checks, "verdict": verdict,
        "rule_verdict": rule, "consistent": verdict == rule,
        "reason": str(obj.get("reason", ""))[:80],
    }


def onehot(label: str) -> list[float]:
    return [1.0 if label == v else 0.0 for v in VERDICTS]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["A", "B", "both"], default="both")
    ap.add_argument("--limit", type=int, default=0, help="limit rows per split (debug)")
    ap.add_argument("--n", type=int, default=5, help="samples per row")
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--prefix", default="checklist_qwen")
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    splits = {}
    if args.split in ("A", "both"):
        splits["A"] = build_rows(pj.HUMAN)
    if args.split in ("B", "both"):
        splits["B"] = build_rows(ROOT / "research/cra_pilot/data/human_audit_b.csv")
    for name in splits:
        if args.limit:
            splits[name] = splits[name][: args.limit]

    client = LLMClient()
    meta = {"prompt_version": PROMPT_VERSION, "n_samples": args.n,
            "temperature": args.temp, "split": args.split,
            "model": client.model, "n_rows": {k: len(v) for k, v in splits.items()}}
    print("META", json.dumps(meta, ensure_ascii=False), flush=True)

    t0 = time.time()
    for name, rows in splits.items():
        tasks = [(i, k) for i in range(len(rows)) for k in range(args.n)]

        def run_one(task):
            i, k = task
            msgs = build_messages(rows[i])
            last_err = None
            for attempt in range(3):
                try:
                    out = client.chat(msgs, temperature=args.temp, max_tokens=220,
                                      enable_thinking=False, use_cache=False, retries=2)
                    parsed = parse_output(out["content"])
                    return {"i": i, "sample_idx": k, "content": out["content"],
                            "parsed": parsed}
                except Exception as exc:  # noqa: BLE001
                    last_err = exc
                    time.sleep(2 ** attempt)
            return {"i": i, "sample_idx": k, "content": "",
                    "parsed": {"valid": False, "error": f"call_failed:{last_err}"}}

        results = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for j, res in enumerate(pool.map(run_one, tasks), 1):
                results.append(res)
                step = max(1, len(tasks) // 10)
                if j % step == 0 or j == len(tasks):
                    print(f"[{name}] {j}/{len(tasks)} done in {time.time()-t0:.1f}s",
                          flush=True)

        samples_path = out_dir / f"{args.prefix}_{name}_samples.jsonl"
        raw_path = raw_dir / f"{args.prefix}_{name}_raw.jsonl"
        with open(samples_path, "w", encoding="utf-8") as fs, \
                open(raw_path, "w", encoding="utf-8") as fr:
            for res in results:
                row = rows[res["i"]]
                fs.write(json.dumps({
                    "claim_id": row["claim_id"], "version": row["version"],
                    "sample_idx": res["sample_idx"], "parsed": res["parsed"],
                }, ensure_ascii=False) + "\n")
                fr.write(json.dumps({
                    "claim_id": row["claim_id"], "version": row["version"],
                    "sample_idx": res["sample_idx"], "raw": res["content"],
                }, ensure_ascii=False) + "\n")

        by_i: dict[int, list[dict]] = {}
        for res in results:
            by_i.setdefault(res["i"], []).append(res["parsed"])
        out_rows = []
        for i, row in enumerate(rows):
            pars = by_i.get(i, [])
            valid = [p for p in pars if p.get("valid")]
            rule_probs = [0.0, 0.0, 0.0]
            verdict_probs = [0.0, 0.0, 0.0]
            check_rates = {k: 0.0 for k in BOOL_KEYS}
            if valid:
                for p in valid:
                    rv = onehot(p["rule_verdict"])
                    vv = onehot(p["verdict"])
                    for j in range(3):
                        rule_probs[j] += rv[j] / len(valid)
                        verdict_probs[j] += vv[j] / len(valid)
                    for k in BOOL_KEYS:
                        check_rates[k] += float(p["checks"][k]) / len(valid)
            out_rows.append({
                "claim_id": row["claim_id"], "version": row["version"],
                "label": row["label"], "human": row["human"],
                "n_cited": row["n_cited"],
                "n_samples": args.n, "n_valid": len(valid),
                "rule_probs": [round(x, 4) for x in rule_probs],
                "verdict_probs": [round(x, 4) for x in verdict_probs],
                "check_rates": {k: round(v, 4) for k, v in check_rates.items()},
                "mean_consistent": round(
                    sum(p["consistent"] for p in valid) / len(valid), 4) if valid else None,
                "reasons": [p.get("reason", "") for p in valid],
            })
        payload = {"meta": meta, "split": name, "rows": out_rows}
        out_path = out_dir / f"{args.prefix}_{name}_rows.json"
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                            encoding="utf-8")
        nvalid = sum(r["n_valid"] for r in out_rows)
        ntot = len(out_rows) * args.n
        rv = Counter()
        vv = Counter()
        for r in out_rows:
            if r["n_valid"]:
                rv[max(range(3), key=lambda j: r["rule_probs"][j])] += 1
                vv[max(range(3), key=lambda j: r["verdict_probs"][j])] += 1
        print(f"[{name}] rows={len(out_rows)} valid_samples={nvalid}/{ntot} "
              f"rule_majority={dict(rv)} verdict_majority={dict(vv)} "
              f"elapsed={time.time()-t0:.1f}s", flush=True)
        print("wrote", out_path, samples_path, raw_path, flush=True)


if __name__ == "__main__":
    main()
