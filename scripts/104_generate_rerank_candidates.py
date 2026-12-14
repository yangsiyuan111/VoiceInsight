"""Rerank-Repair step 1: generate N candidate repairs per cited claim with Qwen3-8B.

For each of the 169 real cited claims we ask Qwen3-8B (vLLM) for candidates under
four prompt templates (add_cite / minimal_edit / evidence_first /
atom_preserving), sampled at temperature=0.8.  The original claim and citations
are always included as a candidate.  No new human labels are used here.

Outputs:
  results/gpu_upgrade/rerank_repair/candidates_qwen.jsonl
  results/gpu_upgrade/rerank_repair/generation_stats.json
  results/gpu_upgrade/rerank_repair/raw/qwen_generation_raw.jsonl  (server-only)
"""
from __future__ import annotations

import argparse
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

CLAIMS = ROOT / "research/cra_pilot/data/claims.jsonl"
JUDGE_SCORES = ROOT / "research/cra_pilot/results/judge_scores.jsonl"
OUT_DIR = ROOT / "results/gpu_upgrade/rerank_repair"
OUT_JSONL = OUT_DIR / "candidates_qwen.jsonl"
OUT_RAW = OUT_DIR / "raw/qwen_generation_raw.jsonl"
OUT_STATS = OUT_DIR / "generation_stats.json"

SYSTEM = (
    "你是严格的、保守的证据归因修复智能体。只依据给定的证据池评论原文；"
    "不引入外部知识；不夸大也不弱化原 claim 的方面、极性和强度。"
    "只输出一个 JSON 对象，不要输出 markdown 代码块或额外解释。"
)

ACTION_INSTRUCTIONS = {
    "add_cite": (
        "保持 claim 文本完全不变；从证据池中选择 1–3 个能直接支持该 claim 的 review_id。"
        "如果证据池里没有任何评论能直接支持它，输出 action='abstain'、claim=''、review_ids=[]。",
        '{"action":"add_cite","claim":"原 claim 原文","review_ids":["id"],"reason":"不超过 20 字"}',
    ),
    "minimal_edit": (
        "对原 claim 做最小必要修改：尽量保留原文措辞、方面、极性与强度/范围；"
        "从证据池选 1–3 个能直接支持修改后 claim 的 review_id。"
        "禁止添加评论未提及的信息；禁止用“部分/一些/可能/存在”等弱化原 claim 的强度来换取支持；"
        "若不能在不弱化原 claim 的前提下修复，输出 action='abstain'。",
        '{"action":"minimal_edit","claim":"修改后的 claim","review_ids":["id"],"reason":"不超过 20 字"}',
    ),
    "evidence_first": (
        "先从证据池选 1–2 条最直接支持的 review_id；再只根据这些评论原文写一个尽量贴近原 claim 的新 claim，"
        "保留原 claim 的方面、极性方向、强度与范围；禁止外推或添加未提及信息；"
        "若证据不足以支持原 claim 的任何部分，输出 action='abstain'。",
        '{"action":"evidence_first","claim":"新 claim","review_ids":["id"],"reason":"不超过 20 字"}',
    ),
    "atom_preserving": (
        "逐项保留原 claim 的原子：(1) 方面/对象；(2) 极性方向；(3) 强度/范围/数量词；"
        "(4) 实体/数字。只能改引用和必要措辞；不得删除或弱化任何原子，也不得新增未支持的原子。"
        "选 1–3 个能支持的 review_id；若做不到，输出 action='abstain'。",
        '{"action":"atom_preserving","claim":"修改后的 claim","review_ids":["id"],"reason":"不超过 20 字"}',
    ),
}
ABSTAIN_SCHEMA = '{"action":"abstain","claim":"","review_ids":[],"reason":"不超过 20 字"}'
ALLOWED_ACTIONS = set(ACTION_INSTRUCTIONS) | {"abstain"}


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def build_prompt(claim_rec: dict, action: str, judge_feedback: str = "",
                 vary: bool = False) -> list[dict]:
    claim = claim_rec["claim"]
    orig_ids = [str(x) for x in claim_rec.get("cited_ids", [])]
    pool = claim_rec.get("pool", [])
    pool_by_id = {str(e["review_id"]): e for e in pool}
    orig_lines = []
    for rid in orig_ids:
        e = pool_by_id.get(rid)
        if e:
            orig_lines.append(f"[{rid}] {str(e.get('text', ''))[:180]}")
        else:
            orig_lines.append(f"[{rid}] （原文未在证据池中找到）")
    orig_block = "\n".join(orig_lines) if orig_lines else "（无原引用）"
    pool_lines = []
    for e in pool:
        rid = str(e["review_id"])
        pool_lines.append(
            f"[{rid}] ({e.get('aspect', '')}/{e.get('polarity', '')}) "
            f"证据：{e.get('evidence', '')}；评论：{str(e.get('text', ''))[:160]}"
        )
    instruction, schema = ACTION_INSTRUCTIONS[action]
    vary_note = ""
    if vary:
        if action == "add_cite":
            vary_note = ("\n这是第 2 个候选：请给出与原引用集合不同的另一种可行选择"
                         "（更换或增加至少一个 review_id；claim 文本仍必须保持原文）；"
                         "若没有其他可行引用，输出 abstain。")
        else:
            vary_note = ("\n这是第 2 个候选：请给出与原 claim 或原引用不同的另一种可行修复"
                         "（至少改写一处措辞，或更换/增加一个引用）；若没有可行修复，输出 abstain。")
    feedback_block = f"原 judge 核查反馈：{judge_feedback}\n" if judge_feedback else ""
    user = (
        f"原 claim：{claim}\n"
        f"原引用 id：{', '.join(orig_ids) if orig_ids else '（无）'}\n"
        f"原引用评论原文：\n{orig_block}\n"
        f"{feedback_block}\n"
        f"证据池（review_id 只能从这里选）：\n" + "\n".join(pool_lines) + "\n\n"
        f"任务：{instruction}{vary_note}\n"
        f"如果选择 abstain，使用：{ABSTAIN_SCHEMA}\n"
        f"否则严格输出 JSON：{schema}"
    )
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def parse_candidate(content: str, requested_action: str, pool_ids: set[str]) -> dict:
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
        return {"valid": False, "error": "unparseable", "action": requested_action,
                "claim": "", "review_ids": [], "reason": ""}
    action = str(obj.get("action", requested_action)).strip().lower()
    claim = str(obj.get("claim", "")).strip()
    raw_ids = obj.get("review_ids", [])
    if isinstance(raw_ids, str):
        raw_ids = [raw_ids]
    if not isinstance(raw_ids, list):
        raw_ids = []
    ids = []
    dropped_ids = []
    for x in raw_ids:
        rid = str(x).strip()
        if not rid:
            continue
        if rid in pool_ids:
            if rid not in ids and len(ids) < 3:
                ids.append(rid)
        else:
            dropped_ids.append(rid)
    reason = str(obj.get("reason", ""))[:80]
    if action not in ALLOWED_ACTIONS:
        return {"valid": False, "error": f"bad_action:{action}", "action": requested_action,
                "claim": claim, "review_ids": ids, "reason": reason,
                "dropped_ids": dropped_ids}
    if action == "abstain":
        return {"valid": True, "action": "abstain", "claim": "", "review_ids": [],
                "reason": reason, "dropped_ids": dropped_ids}
    if not claim:
        return {"valid": False, "error": "empty_claim", "action": action,
                "claim": "", "review_ids": ids, "reason": reason,
                "dropped_ids": dropped_ids}
    if not ids:
        return {"valid": False, "error": "no_valid_ids", "action": action,
                "claim": claim, "review_ids": [], "reason": reason,
                "dropped_ids": dropped_ids}
    return {"valid": True, "action": action, "claim": claim, "review_ids": ids,
            "reason": reason, "dropped_ids": dropped_ids}


def norm_key(claim: str, ids: list[str]) -> tuple:
    return (re.sub(r"\s+", "", claim), tuple(ids))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="only first N claims (pilot)")
    ap.add_argument("--claim-ids", default="", help="optional comma-separated claim_ids for pilot")
    ap.add_argument("--samples-per-action", type=int, default=2)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--actions", default="add_cite,minimal_edit,evidence_first,atom_preserving")
    ap.add_argument("--out-prefix", default="")
    args = ap.parse_args()

    claims = load_jsonl(CLAIMS)
    if args.claim_ids:
        keep = {int(x) for x in args.claim_ids.split(",") if x.strip()}
        claims = [c for c in claims if int(c["claim_id"]) in keep]
    elif args.limit:
        claims = claims[: args.limit]
    orig_scores = {}
    if JUDGE_SCORES.exists():
        for r in load_jsonl(JUDGE_SCORES):
            if r.get("version") == "original":
                jq = r.get("judges", {}).get("qwen", {})
                orig_scores[int(r["claim_id"])] = (
                    "support" if jq.get("supported") else "not_supported",
                    str(jq.get("reason", ""))[:80],
                )
    actions = [x.strip() for x in args.actions.split(",") if x.strip()]
    print(f"claims={len(claims)} actions={actions} samples/action={args.samples_per_action}",
          flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_RAW.parent.mkdir(parents=True, exist_ok=True)
    client = LLMClient()

    tasks = []
    for ci, c in enumerate(claims):
        for action in actions:
            for s in range(args.samples_per_action):
                tasks.append((ci, action, s))

    t0 = time.time()

    def one(task):
        ci, action, s = task
        c = claims[ci]
        sup, reason = orig_scores.get(int(c["claim_id"]), ("unknown", ""))
        fb = (f"Qwen 原判定为 {sup}；理由：{reason}" if reason else "")
        msgs = build_prompt(c, action, judge_feedback=fb, vary=(s > 0))
        last_err = None
        for attempt in range(3):
            try:
                out = client.chat(msgs, temperature=args.temp, max_tokens=240,
                                  enable_thinking=False, use_cache=False, retries=2)
                parsed = parse_candidate(out["content"], action,
                                         {str(e["review_id"]) for e in c.get("pool", [])})
                return {"ci": ci, "action_requested": action, "sample_idx": s,
                        "content": out["content"], "parsed": parsed}
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                time.sleep(min(2 ** attempt, 8))
        return {"ci": ci, "action_requested": action, "sample_idx": s,
                "content": "",
                "parsed": {"valid": False, "error": f"call_failed:{last_err}",
                           "action": action, "claim": "", "review_ids": [], "reason": ""}}

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for j, res in enumerate(pool.map(one, tasks), 1):
            results.append(res)
            step = max(1, len(tasks) // 10)
            if j % step == 0 or j == len(tasks):
                print(f"{j}/{len(tasks)} done in {time.time()-t0:.1f}s", flush=True)

    prefix = args.out_prefix
    out_jsonl = OUT_DIR / f"{prefix}candidates_qwen.jsonl" if prefix else OUT_JSONL
    out_raw = OUT_DIR / f"raw/{prefix}qwen_generation_raw.jsonl" if prefix else OUT_RAW
    out_stats = OUT_DIR / f"{prefix}generation_stats.json" if prefix else OUT_STATS

    # Raw outputs (server-only).
    with open(out_raw, "w", encoding="utf-8") as fr:
        for res in results:
            c = claims[res["ci"]]
            fr.write(json.dumps({
                "claim_id": c["claim_id"], "action_requested": res["action_requested"],
                "sample_idx": res["sample_idx"], "raw": res["content"],
            }, ensure_ascii=False) + "\n")

    # Candidate rows, grouped by claim, always including original first; dedupe exact duplicates.
    candidates = []
    parse_errors = Counter()
    action_counts = Counter()
    requested_counts = Counter()
    dup_count = 0
    abstain_count = 0
    dropped_id_count = 0
    for ci, c in enumerate(claims):
        cid = int(c["claim_id"])
        candidates.append({
            "cand_id": f"{cid}:original", "claim_id": cid, "category": c.get("category", ""),
            "source": c.get("source", ""), "action_requested": "original",
            "action": "original", "sample_idx": -1, "claim": c["claim"],
            "review_ids": [str(x) for x in c.get("cited_ids", [])],
            "reason": "original claim and citations", "valid": True,
            "error": "", "dropped_ids": [],
        })
        seen = {norm_key(c["claim"], [str(x) for x in c.get("cited_ids", [])])}
        for res in [x for x in results if x["ci"] == ci]:
            p = res["parsed"]
            requested_counts[res["action_requested"]] += 1
            action = p.get("action", res["action_requested"])
            action_counts[action] += 1
            if not p.get("valid"):
                parse_errors[p.get("error", "unknown")] += 1
                candidates.append({
                    "cand_id": f"{cid}:{res['action_requested']}:{res['sample_idx']}",
                    "claim_id": cid, "category": c.get("category", ""),
                    "source": c.get("source", ""),
                    "action_requested": res["action_requested"], "action": action,
                    "sample_idx": res["sample_idx"], "claim": p.get("claim", ""),
                    "review_ids": p.get("review_ids", []), "reason": p.get("reason", ""),
                    "valid": False, "error": p.get("error", ""),
                    "dropped_ids": p.get("dropped_ids", []),
                })
                continue
            if p.get("dropped_ids"):
                dropped_id_count += len(p["dropped_ids"])
            if p["action"] == "abstain":
                abstain_count += 1
                candidates.append({
                    "cand_id": f"{cid}:{res['action_requested']}:{res['sample_idx']}",
                    "claim_id": cid, "category": c.get("category", ""),
                    "source": c.get("source", ""),
                    "action_requested": res["action_requested"], "action": "abstain",
                    "sample_idx": res["sample_idx"], "claim": "",
                    "review_ids": [], "reason": p.get("reason", ""),
                    "valid": True, "error": "", "dropped_ids": p.get("dropped_ids", []),
                })
                continue
            key = norm_key(p["claim"], p["review_ids"])
            if key in seen:
                dup_count += 1
                continue
            seen.add(key)
            candidates.append({
                "cand_id": f"{cid}:{res['action_requested']}:{res['sample_idx']}",
                "claim_id": cid, "category": c.get("category", ""),
                "source": c.get("source", ""),
                "action_requested": res["action_requested"], "action": p["action"],
                "sample_idx": res["sample_idx"], "claim": p["claim"],
                "review_ids": p["review_ids"], "reason": p.get("reason", ""),
                "valid": True, "error": "", "dropped_ids": p.get("dropped_ids", []),
            })

    with open(out_jsonl, "w", encoding="utf-8") as f:
        for r in candidates:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    stats = {
        "n_claims": len(claims), "n_calls": len(tasks),
        "n_valid_parse": sum(1 for r in results if r["parsed"].get("valid")),
        "n_parse_fail": sum(1 for r in results if not r["parsed"].get("valid")),
        "parse_errors": dict(parse_errors),
        "action_counts": dict(action_counts),
        "requested_counts": dict(requested_counts),
        "n_abstain": abstain_count,
        "n_candidates_including_invalid": len(candidates),
        "n_candidates_valid": sum(1 for x in candidates if x["valid"]),
        "n_duplicates": dup_count,
        "n_dropped_invalid_ids": dropped_id_count,
        "n_claims_with_candidate": len(set(int(x["claim_id"]) for x in candidates
                                           if x["valid"] and x["action"] != "original")),
        "elapsed_s": round(time.time() - t0, 1),
        "meta": {"temperature": args.temp, "samples_per_action": args.samples_per_action,
                 "actions": actions, "model": client.model},
    }
    out_stats.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print("wrote", out_jsonl, out_stats, out_raw)


if __name__ == "__main__":
    main()
