"""Build the CRA pilot: four controlled perturbations for 169 real cited claims.

P1 remove   : drop one cited review (claim unchanged)
P2 replace  : replace one cited review with a non-cited evidence-pool review
P3 paraphrase: Qwen rewrites the claim without changing aspect/polarity/strength
P4 weaken   : Qwen weakens the claim under an entailment constraint

Inputs
  results/faithful_repair_bert.json          (169 cited claims)
  results/absa_ecommerce_single_pass.jsonl   (unverified pipeline)
  results/absa_ecommerce_full.jsonl          (verified pipeline)

Outputs
  research/cra_pilot/data/claims.jsonl
  research/cra_pilot/data/perturbations.jsonl

Run from the repo root on the server:
  python scripts/70_build_cra_pilot.py --workers 8
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.llm.client import LLMClient
from src.report.aggregate import aggregate_category, load_pipeline_results

SOURCE_FILES = {
    "unverified": ROOT / "results/absa_ecommerce_single_pass.jsonl",
    "verified": ROOT / "results/absa_ecommerce_full.jsonl",
}
OUT_DIR = ROOT / "research/cra_pilot/data"
SEED = 42

SYSTEM = "你是严谨的中文改写助手。只输出改写后的句子，不要解释，不要加引号。"

P3_PROMPT = """请对下面的客户之声结论做同义改写，要求：
1. 保持方面（aspect）、极性方向（正面/负面/中性）、强度和范围不变；
2. 不添加原文没有的信息；
3. 只输出改写后的句子，不要引号，不要解释。
原句：{claim}
改写："""

P4_PROMPT = """请把下面的客户之声结论改写得更弱、更保守，但保持方面和极性方向不变。
要求：
1. 只做最小改动：强数量词换成弱数量词（多数→部分/一些），强程度词换成弱程度词（较高→一般/有所，明显→一定程度上，较多→一些）；
2. 改写后的句子必须通顺、自然；不要生造“有所+名词/形容词”的搭配（如“满意度有所”“有所不错”）；
3. 不改变方面，不改变正面/负面方向，不添加新信息；
4. 只输出改写后的句子，不要引号，不要解释。
示例：
原句：多数用户认为物流速度慢。
改写：部分用户认为物流速度偏慢。
原句：外观设计的满意度较高。
改写：外观设计的满意度一般，存在一些不同看法。
原句：质量评价两极分化，负面反馈较多。
改写：质量评价存在分歧，有一些负面反馈。
原句：客服服务受到部分用户批评，仍有改进空间。
改写：客服服务受到一些用户批评，改进空间有限。
原句：{claim}
改写："""

ASPECT_KEYWORDS = {
    "quality": ["质量", "做工", "耐用", "材质", "品质", "结实", "破损", "坏了", "功能"],
    "price": ["价格", "价钱", "贵", "便宜", "性价比", "划算", "值", "优惠", "折扣"],
    "logistics": ["物流", "快递", "发货", "送货", "配送", "包装", "到货", "运输"],
    "service": ["客服", "服务", "售后", "态度", "退货", "换货", "退款"],
    "appearance": ["外观", "颜值", "设计", "颜色", "好看", "漂亮", "款式"],
    "authenticity": ["正品", "真伪", "假货", "假冒", "盗版", "山寨"],
    "experience": ["体验", "使用", "好用", "易用", "口感", "效果", "舒服", "满意"],
    "OTHER": ["赠品", "尺码", "大小", "配件"],
}
STRONG_CUES = ["多数", "大部分", "普遍", "明显", "较高", "很高", "一定", "必然", "所有", "全部"]
WEAK_CUES = ["部分", "一些", "存在", "有所", "可能", "或许", "少数", "个别"]
AWKWARD_PATTERNS = ["有所不错", "有所良好", "满意度有所", "存在良好", "有所负面",
                    "有所缓慢", "有所较高", "有所较好", "有所满意", "存在一定良好"]
RULE_WEAKEN = [
    ("大多数", "部分"), ("大部分", "部分"), ("多数", "部分"), ("普遍", "一些"),
    ("所有", "部分"), ("全部", "部分"), ("较高", "一般"), ("很高", "较高"),
    ("明显", "有所"), ("一定", "可能"), ("较大", "一定"), ("较多", "一些"),
    ("较好", "一般"), ("不错", "一般"),
]


def rule_weaken(text: str) -> str:
    for a, b in RULE_WEAKEN:
        if a in text:
            return text.replace(a, b, 1)
    return text


def aspect_set(text: str) -> set[str]:
    return {a for a, kws in ASPECT_KEYWORDS.items() if any(k in text for k in kws)}


def clean_generation(text: str) -> str:
    if not text:
        return ""
    text = text.strip().splitlines()[0].strip()
    text = text.strip("“”\"'` ")
    for prefix in ("改写：", "改写:", "句子：", "句子:"):
        if text.startswith(prefix):
            text = text[len(prefix):].strip()
    return text.strip()


def valid_p3(original: str, new: str) -> bool:
    """Loose automatic check; the human audit is the real validation.

    We only reject empty / identical / over-long outputs and clearly disjoint
    aspect sets. Exact aspect-set equality is too strict for Chinese paraphrase
    (e.g. '体验' vs '表现'), and the keyword polarity heuristic is noisy.
    """
    if not new or len(new) < 5 or len(new) > 120:
        return False
    if new == original:
        return False
    a, b = aspect_set(original), aspect_set(new)
    if a and b and not (a & b):
        return False
    return True


def valid_p4(original: str, new: str) -> bool:
    if not new or len(new) < 5 or len(new) > 120:
        return False
    if new == original:
        return False
    if any(p in new for p in AWKWARD_PATTERNS):
        return False
    a, b = aspect_set(original), aspect_set(new)
    if a and b and not (a & b):
        return False
    # If the original has a strong cue, the weakened version should have a weak cue
    # or at least drop the strong cue.
    if any(c in original for c in STRONG_CUES):
        if any(c in new for c in STRONG_CUES) and not any(c in new for c in WEAK_CUES):
            return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="only first N claims (debug)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    details = json.loads((ROOT / "results/faithful_repair_bert.json").read_text(encoding="utf-8"))["details"]
    if args.limit:
        details = details[: args.limit]
    print(f"claims: {len(details)}", flush=True)

    results = {k: load_pipeline_results(str(p)) for k, p in SOURCE_FILES.items()}
    agg_cache: dict[tuple[str, str], dict] = {}
    for rec in details:
        key = (rec["source"], rec["category"])
        if key not in agg_cache:
            cat_results = [r for r in results[rec["source"]] if r.get("cat") == rec["category"]]
            agg_cache[key] = aggregate_category(cat_results, rec["category"], max_evidence=24)

    rng = random.Random(SEED)
    claims = []
    for i, rec in enumerate(details):
        agg = agg_cache[(rec["source"], rec["category"])]
        pool = {str(e["review_id"]): e for e in agg["evidence"]}
        cited = [str(x) for x in rec.get("review_ids", [])]
        claims.append({
            "claim_id": i,
            "claim": rec["claim"],
            "category": rec["category"],
            "source": rec["source"],
            "condition": rec["condition"],
            "cited_ids": cited,
            "pool": [
                {
                    "review_id": str(e["review_id"]),
                    "aspect": e.get("aspect", ""),
                    "polarity": e.get("polarity", ""),
                    "evidence": e.get("evidence", ""),
                    "text": "",
                }
                for e in agg["evidence"]
            ],
        })

    # Attach review texts from the pipeline results (the aggregate only stores ids).
    text_map = {}
    for src, rows in results.items():
        for r in rows:
            text_map[(src, str(r["review_id"]))] = r.get("text", "")
    missing = 0
    for c in claims:
        for e in c["pool"]:
            e["text"] = text_map.get((c["source"], e["review_id"]), "")
        for rid in c["cited_ids"]:
            if not text_map.get((c["source"], rid)):
                missing += 1
    print(f"missing cited review texts: {missing}", flush=True)

    # Build P1/P2 rule-based perturbations.
    rows = []
    for c in claims:
        cited = c["cited_ids"]
        pool_ids = [e["review_id"] for e in c["pool"]]
        non_cited = [x for x in pool_ids if x not in cited]
        # P1 remove last cited review (or all if only one).
        p1_ids = cited[:-1] if len(cited) >= 2 else []
        rows.append({
            "claim_id": c["claim_id"], "perturbation": "P1_remove",
            "original_claim": c["claim"], "perturbed_claim": c["claim"],
            "original_ids": cited, "perturbed_ids": p1_ids,
            "category": c["category"], "source": c["source"], "condition": c["condition"],
            "meta": {"removed_id": cited[-1] if cited else None,
                     "n_cited": len(cited), "pool_size": len(c["pool"])},
        })
        # P2 replace last cited review with a random non-cited pool review.
        if non_cited:
            repl = rng.choice(non_cited)
            p2_ids = cited[:-1] + [repl] if len(cited) >= 2 else [repl]
            meta = {"replaced_id": cited[-1] if cited else None, "replacement_id": repl}
        else:
            p2_ids = cited[:-1] if len(cited) >= 2 else []
            meta = {"replaced_id": cited[-1] if cited else None, "replacement_id": None}
        rows.append({
            "claim_id": c["claim_id"], "perturbation": "P2_replace",
            "original_claim": c["claim"], "perturbed_claim": c["claim"],
            "original_ids": cited, "perturbed_ids": p2_ids,
            "category": c["category"], "source": c["source"], "condition": c["condition"],
            "meta": {**meta, "n_cited": len(cited), "pool_size": len(c["pool"])},
        })

    # P3/P4 generation.
    client = LLMClient()
    prompts, meta_rows = [], []
    for c in claims:
        for kind, template in (("P3_paraphrase", P3_PROMPT), ("P4_weaken", P4_PROMPT)):
            prompts.append([
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": template.format(claim=c["claim"])},
            ])
            meta_rows.append((c, kind))
    print(f"generating {len(prompts)} rewrites with {args.workers} workers", flush=True)
    outs = client.batch_chat(prompts, max_workers=args.workers, max_tokens=80)

    # Retry invalid rewrites once with a stricter instruction and a little temperature.
    retry_prompts, retry_idx = [], []
    for j, ((c, kind), out) in enumerate(zip(meta_rows, outs)):
        new = clean_generation(out.get("content", ""))
        ok = valid_p3(c["claim"], new) if kind == "P3_paraphrase" else valid_p4(c["claim"], new)
        if not ok:
            if kind == "P3_paraphrase":
                extra = "注意：必须换一种说法，不能照抄原句；必须保持方面、极性方向、强度和范围不变。"
            else:
                extra = "注意：必须使用更弱、更通顺的措辞，不能照抄原句；必须保持方面和极性方向不变；不要出现生硬搭配。"
            retry_prompts.append([
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": extra + "\n原句：" + c["claim"] + "\n改写："},
            ])
            retry_idx.append(j)
    if retry_prompts:
        print(f"retrying {len(retry_prompts)} invalid rewrites", flush=True)
        retry_outs = client.batch_chat(retry_prompts, max_workers=args.workers,
                                       max_tokens=80, temperature=0.3)
        for j, out in zip(retry_idx, retry_outs):
            outs[j] = out

    n_valid = {"P3_paraphrase": 0, "P4_weaken": 0}
    n_total = {"P3_paraphrase": 0, "P4_weaken": 0}
    for (c, kind), out in zip(meta_rows, outs):
        new = clean_generation(out.get("content", ""))
        n_total[kind] += 1
        ok = valid_p3(c["claim"], new) if kind == "P3_paraphrase" else valid_p4(c["claim"], new)
        method = "llm"
        if not ok and kind == "P4_weaken":
            rw = rule_weaken(c["claim"])
            if rw != c["claim"] and valid_p4(c["claim"], rw):
                new, ok, method = rw, True, "rule"
        if ok:
            n_valid[kind] += 1
        # If generation still fails validation, keep the row but mark invalid; the
        # judge step can skip invalid rows or fall back to the original.
        rows.append({
            "claim_id": c["claim_id"], "perturbation": kind,
            "original_claim": c["claim"], "perturbed_claim": new if ok else c["claim"],
            "original_ids": c["cited_ids"], "perturbed_ids": c["cited_ids"],
            "category": c["category"], "source": c["source"], "condition": c["condition"],
            "meta": {"valid": ok, "method": method, "raw": out.get("content", "")[:300],
                     "n_cited": len(c["cited_ids"]), "pool_size": len(c["pool"])},
        })

    # Write outputs.
    with open(out_dir / "claims.jsonl", "w", encoding="utf-8") as f:
        for c in claims:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    with open(out_dir / "perturbations.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(json.dumps({
        "claims": len(claims),
        "rows": len(rows),
        "p3_valid": n_valid["P3_paraphrase"],
        "p3_total": n_total["P3_paraphrase"],
        "p4_valid": n_valid["P4_weaken"],
        "p4_total": n_total["P4_weaken"],
        "out_dir": str(out_dir),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
