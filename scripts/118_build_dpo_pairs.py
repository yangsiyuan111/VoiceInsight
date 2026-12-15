"""Experiment 3a: build preference pairs for distilling Rerank-Repair into a
single-pass ORPO repair policy.

Training claims = audit A (50) + remaining (69) = 119; audit B (50) is held out
for evaluation.  For each training claim we run the A-only 3C primary selector
(same conservative min(Qwen, CE, 3C-A) + drift guards as the B blind audit) and
build pairs (chosen = selected repair, rejected = original / lower-ranked or
guard-failing candidates).  Prompts contain raw review text so the pairs stay
server-only; only stats are committed.

Outputs:
  results/gpu_upgrade/dpo_repair/raw/preference_pairs.jsonl   (server-only)
  results/gpu_upgrade/dpo_repair/dpo_data_stats.json
"""
from __future__ import annotations

import csv
import importlib.util
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("s107", ROOT / "scripts/107_select_rerank.py")
s107 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s107)

CLAIMS = ROOT / "research/cra_pilot/data/claims.jsonl"
SCORED = ROOT / "results/gpu_upgrade/rerank_repair/scored_candidates_final.jsonl"
HUMAN_A = ROOT / "research/cra_pilot/data/human_audit.csv"
HUMAN_B = ROOT / "research/cra_pilot/data/human_audit_b.csv"
OUT_DIR = ROOT / "results/gpu_upgrade/dpo_repair"
OUT_RAW = OUT_DIR / "raw/preference_pairs.jsonl"
OUT_STATS = OUT_DIR / "dpo_data_stats.json"

SYSTEM = "你是一个严格的证据归因修复智能体。只依据证据池评论原文；保持原 claim 的方面、极性、强度/范围；只输出 JSON。"


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def claim_ids(path: Path) -> set[int]:
    with open(path, encoding="utf-8-sig") as f:
        return {int(r["claim_id"]) for r in csv.DictReader(f)}


def build_prompt(claim_rec: dict, pool: list[dict], orig_ids: list[str]) -> str:
    pby = {str(e["review_id"]): e for e in pool}
    orig_lines = []
    for rid in orig_ids:
        e = pby.get(str(rid))
        if e:
            orig_lines.append(f"[{rid}] {str(e.get('text', ''))[:180]}")
        else:
            orig_lines.append(f"[{rid}] （原文未在证据池中找到）")
    pool_lines = []
    for e in pool:
        rid = str(e["review_id"])
        pool_lines.append(
            f"[{rid}] ({e.get('aspect', '')}/{e.get('polarity', '')}) "
            f"证据：{e.get('evidence', '')}；评论：{str(e.get('text', ''))[:60]}")
    user = (
        f"原 claim：{claim_rec['claim']}\n"
        f"原引用 id：{', '.join(str(x) for x in orig_ids) if orig_ids else '（无）'}\n"
        f"原引用评论原文：\n" + "\n".join(orig_lines) + "\n\n"
        f"证据池（review_id 只能从这里选）：\n" + "\n".join(pool_lines) + "\n\n"
        "任务：对原 claim 做最小必要修复：保持方面、极性、强度/范围不变；"
        "从证据池选 1-3 个能直接支持修改后 claim 的 review_id；禁止弱化原 claim。"
        "只输出 JSON：{\"claim\":\"修改后的 claim\",\"review_ids\":[\"id\"]}"
    )
    return SYSTEM + "\n\n" + user


def candidate_score(x: dict) -> tuple[float, float, float, float]:
    q = 1.0 if x.get("qwen_supported") else 0.0
    ce = float(x.get("ce_mean", 0.0))
    th = float(x.get("three_a_p_yes", 0.0))
    sc = min(q, ce, th)
    return sc, ce, th, abs(float(x.get("_drift", {}).get("len_ratio", 1.0)) - 1.0)


def choose_primary_a(cs: list[dict]) -> dict:
    orig = next(x for x in cs if x.get("action") == "original")
    guarded = [x for x in cs if x.get("valid") and x.get("action") != "abstain"
               and x.get("_drift", {}).get("guard_pass")]
    if orig not in guarded:
        guarded.append(orig)
    best = None
    for x in guarded:
        sc, ce, th, lr = candidate_score(x)
        is_orig = 1 if x.get("action") == "original" else 0
        key = (sc, is_orig, ce, th, -lr, str(x.get("cand_id", "")))
        if best is None or key > best[0]:
            best = (key, x)
    return best[1]


def serialize_target(x: dict) -> str:
    return json.dumps({"claim": x.get("claim", ""),
                       "review_ids": [str(r) for r in x.get("review_ids", [])]},
                      ensure_ascii=False)


def main() -> None:
    claims = {int(c["claim_id"]): c for c in load_jsonl(CLAIMS)}
    for c in claims.values():
        c["pool_by_id"] = {str(e["review_id"]): e for e in c.get("pool", [])}
    a_ids = claim_ids(HUMAN_A)
    b_ids = claim_ids(HUMAN_B)
    train_ids = sorted(set(claims) - b_ids)  # A + remaining (119)
    assert len(train_ids) == 119 and not (set(train_ids) & b_ids)

    by = defaultdict(list)
    for r in load_jsonl(SCORED):
        by[int(r["claim_id"])].append(r)
    for cid, cs in by.items():
        orig = next(x for x in cs if x.get("action") == "original")
        for x in cs:
            x["_drift"] = s107.drift(orig["claim"], orig["review_ids"],
                                     x.get("claim", ""), x.get("review_ids", []))

    OUT_RAW.parent.mkdir(parents=True, exist_ok=True)
    pairs = []
    action_counts = Counter()
    n_changed = 0
    for cid in train_ids:
        c = claims[cid]
        cs = by[cid]
        orig = next(x for x in cs if x.get("action") == "original")
        sel = choose_primary_a(cs)
        if not s107.is_change(orig, sel):
            continue
        n_changed += 1
        action_counts[sel.get("action", "")] += 1
        ch_sc, ch_ce, ch_th, _ = candidate_score(sel)
        rej = []
        for x in cs:
            if x is sel or not x.get("valid") or x.get("action") == "abstain":
                continue
            sc, ce, th, _ = candidate_score(x)
            if x.get("action") == "original":
                rej.append(x)
            elif (not x.get("_drift", {}).get("guard_pass")) or sc < ch_sc:
                rej.append(x)
        uniq, seen = [], set()
        for x in rej:
            key = (s107.norm(x.get("claim", "")), tuple(sorted(str(i) for i in x.get("review_ids", []))))
            if key in seen:
                continue
            seen.add(key); uniq.append(x)
        # cap at 3 rejects per chosen (original first if present)
        uniq.sort(key=lambda x: 0 if x.get("action") == "original" else 1)
        prompt = build_prompt(c, c.get("pool", []), [str(x) for x in c.get("cited_ids", [])])
        for rj in uniq[:3]:
            pairs.append({
                "claim_id": cid,
                "group": "A" if cid in a_ids else "remaining",
                "action": sel.get("action", ""),
                "chosen_cand_id": sel.get("cand_id"),
                "rejected_cand_id": rj.get("cand_id"),
                "rejected_action": rj.get("action", ""),
                "prompt": prompt,
                "chosen": serialize_target(sel),
                "rejected": serialize_target(rj),
                "chosen_score": round(ch_sc, 4),
                "rejected_score": round(candidate_score(rj)[0], 4),
                "chosen_ce_mean": ch_ce,
                "chosen_three_a_p_yes": ch_th,
            })
    with open(OUT_RAW, "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    stats = {
        "n_train_claims": len(train_ids),
        "n_A": len(a_ids), "n_remaining": len(set(claims) - a_ids - b_ids),
        "n_changed_claims": n_changed,
        "n_pairs": len(pairs),
        "chosen_action_counts": dict(action_counts),
        "rejected_action_counts": dict(Counter(p["rejected_action"] for p in pairs)),
        "group_counts": dict(Counter(p["group"] for p in pairs)),
        "note": "Prompts contain raw review texts and stay server-only; B (50 claims) excluded.",
    }
    OUT_STATS.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
    print("wrote", OUT_RAW, OUT_STATS, flush=True)


if __name__ == "__main__":
    main()
