"""Build synthetic VoC reports with programmatic claim-citation labels.

For each (category, split) we sample 100-review packs from the held-out
synthetic review pool, aggregate their LLM-extracted aspects, generate a cited
report with the SAME prompt used in the real experiment, and then label every
evidence item in the pack as supporting / not supporting each claim using
aspect keywords + polarity direction.

The output claim_pairs.jsonl is the training data for the cross-model
attribution verifier.  The label is programmatic, not LLM-judged.

Usage:
    python scripts/36_build_synth_reports.py [--packs-per-cat 1] [--workers 2]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import INTERIM, RESULTS, SEED
from src.llm.client import LLMClient
from src.report.aggregate import aggregate_category
from src.report.generate import generate_report

CATEGORIES = ["手机", "平板", "水果", "衣服", "书籍", "酒店", "计算机", "蒙牛", "热水器"]

ASPECT_KEYWORDS = {
    "quality": ["质量", "做工", "耐用", "材质", "品质", "结实", "破损", "坏了", "功能", "屏幕", "电池"],
    "price": ["价格", "价钱", "贵", "便宜", "性价比", "划算", "值", "优惠", "折扣", "费用"],
    "logistics": ["物流", "快递", "发货", "送货", "配送", "包装", "到货", "运输", "速度"],
    "service": ["客服", "服务", "售后", "态度", "退货", "换货", "退款", "咨询"],
    "appearance": ["外观", "颜值", "设计", "颜色", "好看", "漂亮", "款式", "造型"],
    "authenticity": ["正品", "真伪", "假货", "假冒", "盗版", "山寨", "翻新"],
    "experience": ["体验", "使用", "好用", "易用", "口感", "效果", "舒服", "感受", "满意", "方便"],
    "OTHER": ["赠品", "尺码", "大小", "配件", "说明书"],
}

POS_WORDS = ["好评", "满意", "不错", "喜欢", "很快", "快", "实惠", "划算", "物超所值",
             "精美", "漂亮", "好看", "正品", "舒服", "推荐", "优秀", "棒", "耐用",
             "方便", "好用", "赞", "惊喜", "值得"]
NEG_WORDS = ["差评", "不满意", "不满", "不推荐", "不划算", "不实惠", "不好看", "不漂亮",
             "不好用", "不值", "太贵", "偏贵", "问题", "失望", "假货", "假冒", "破损",
             "坏了", "难用", "垃圾", "投诉", "退货", "不好", "一般", "异味", "缺", "少",
             "坑", "慢", "差", "贵", "假", "烂"]
MIXED_WORDS = ["两极", "争议", "褒贬不一", "有好有坏", "但也", "既有",
               "一方面", "不同", "参差", "分化", "一半"]


def detect_aspects(claim: str) -> list[str]:
    hits = []
    for aspect, kws in ASPECT_KEYWORDS.items():
        if any(k in claim for k in kws):
            hits.append(aspect)
    return hits


def detect_direction(claim: str) -> str | None:
    if any(w in claim for w in MIXED_WORDS):
        return "mixed"
    text = claim
    neg = 0
    for w in sorted(NEG_WORDS, key=len, reverse=True):
        c = text.count(w)
        if c:
            neg += c
            text = text.replace(w, "")
    pos = sum(text.count(w) for w in POS_WORDS)
    if pos == 0 and neg == 0:
        return None
    if pos > 0 and neg > 0:
        return "mixed"
    return "pos" if pos > neg else "neg"


def label_evidence(aspects: list[str], direction: str, evidence: list[dict]) -> list[int]:
    labels = []
    for e in evidence:
        if e["aspect"] not in aspects:
            labels.append(0)
        elif direction == "mixed":
            labels.append(1 if e["polarity"] in ("pos", "neg") else 0)
        elif direction == "pos":
            labels.append(1 if e["polarity"] == "pos" else 0)
        else:
            labels.append(1 if e["polarity"] == "neg" else 0)
    return labels


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reviews", default=str(INTERIM / "synth_reviews.csv"))
    ap.add_argument("--records", default=str(RESULTS / "absa_synth_single_pass.jsonl"))
    ap.add_argument("--packs-per-cat", type=int, default=0,
                    help="0 = default (35 train / 7 val / 8 test per category)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out-pairs", default=str(RESULTS / "claim_pairs.jsonl"))
    ap.add_argument("--out-reports", default=str(RESULTS / "synth_reports.jsonl"))
    args = ap.parse_args()

    df = pd.read_csv(args.reviews)
    split_map = dict(zip(df["review_id"].astype(str), df["synth_split"].astype(str)))

    records: dict[str, dict] = {}
    with open(args.records, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                records[str(r["review_id"])] = r
    print(f"extracted records: {len(records)}")

    by_cat_split: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for rid, rec in records.items():
        sp = split_map.get(rid)
        if sp:
            by_cat_split[(rec.get("cat", ""), sp)].append(rec)

    # Build packs first (deterministic seeds).
    packs = []
    for ci, cat in enumerate(CATEGORIES):
        for si, (split, n_packs) in enumerate([("train", 35), ("val", 7), ("test", 8)]):
            if args.packs_per_cat:
                n_packs = args.packs_per_cat
            pool = by_cat_split.get((cat, split), [])
            if len(pool) < 10:
                print(f"[skip] {cat}/{split}: only {len(pool)} records")
                continue
            for i in range(n_packs):
                rng = random.Random(SEED + ci * 10000 + si * 1000 + i)
                n = min(100, len(pool))
                pack = rng.sample(pool, n)
                agg = aggregate_category(pack, cat, max_evidence=24)
                packs.append({
                    "pack_id": f"{cat}-{split}-{i:03d}",
                    "category": cat, "split": split,
                    "reviews": pack, "agg": agg, "rng": rng,
                })
    print(f"packs: {len(packs)}")

    client = LLMClient()

    def _gen(p):
        out = generate_report(client, p["agg"], require_citation=True)
        return p, out

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        generated = list(pool.map(_gen, packs))

    pair_f = open(args.out_pairs, "w", encoding="utf-8")
    rep_f = open(args.out_reports, "w", encoding="utf-8")
    n_claims = n_pairs = 0
    pair_labels = Counter()
    skipped_claims = 0
    for p, out in generated:
        rec_by_id = {str(r["review_id"]): r for r in p["reviews"]}
        evidence = p["agg"]["evidence"]
        claims_out = []
        for c in out.get("claims", []):
            claim = c["claim"]
            aspects = detect_aspects(claim)
            direction = detect_direction(claim)
            if not aspects or direction is None:
                skipped_claims += 1
                continue
            labels = label_evidence(aspects, direction, evidence)
            pos = [e for e, lab in zip(evidence, labels) if lab == 1]
            neg = [e for e, lab in zip(evidence, labels) if lab == 0]
            if not pos or not neg:
                skipped_claims += 1
                continue
            n_claims += 1
            claims_out.append({
                "claim": claim, "aspects": aspects, "direction": direction,
                "n_support": len(pos), "n_not_support": len(neg),
                "cited_ids": c.get("review_ids", []),
            })
            rng = p["rng"]
            chosen_pos = rng.sample(pos, min(4, len(pos)))
            chosen_neg = rng.sample(neg, min(4, len(neg)))
            for e, lab in [(x, 1) for x in chosen_pos] + [(x, 0) for x in chosen_neg]:
                text = rec_by_id.get(str(e["review_id"]), {}).get("text", "")
                row = {
                    "claim": claim, "review_id": e["review_id"], "review_text": text,
                    "cand_aspect": e["aspect"], "cand_polarity": e["polarity"],
                    "cand_evidence": e["evidence"], "label": lab,
                    "split": p["split"], "pack_id": p["pack_id"],
                    "category": p["category"],
                }
                pair_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                n_pairs += 1
                pair_labels[lab] += 1
        rep_f.write(json.dumps({
            "pack_id": p["pack_id"], "category": p["category"], "split": p["split"],
            "n_reviews": len(p["reviews"]), "n_evidence": len(evidence),
            "claims": claims_out,
        }, ensure_ascii=False) + "\n")
    pair_f.close(); rep_f.close()

    stats = {
        "n_packs": len(packs), "n_claims_used": n_claims,
        "n_claims_skipped": skipped_claims, "n_pairs": n_pairs,
        "pair_labels": dict(pair_labels),
        "out_pairs": args.out_pairs, "out_reports": args.out_reports,
    }
    (RESULTS / "synth_pairs_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
