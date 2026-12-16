"""Analyze the blind human audit of the closed-model end-to-end baselines.

Pre-registration: docs/PREREGISTRATION_BASELINE_AUDIT.md
Inputs:
  <package-dir>/audit_key.json             slot -> source mapping
  <labels CSV>                             exported from audit_tool.html
  results/fresh2/e2e_baseline/baseline_claims.jsonl   (for automatic Qwen scores)
  results/fresh2/e2e_baseline/pipeline_claims_scored.jsonl

Outputs:
  results/fresh2/e2e_baseline/baseline_audit_results.json
  research/fresh2/docs/BASELINE_AUDIT.md

Run after labels are complete:
  python scripts/149_analyze_baseline_audit.py \
    --package-dir research/fresh2/audit_packages/baseline_primary \
    --labels research/fresh2/data/human_audit_baseline_primary.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results/fresh2/e2e_baseline"
BASELINE = OUT_DIR / "baseline_claims.jsonl"
PIPELINE = OUT_DIR / "pipeline_claims_scored.jsonl"
DEFAULT_OUT_JSON = OUT_DIR / "baseline_audit_results.json"
DEFAULT_OUT_DOC = ROOT / "research/fresh2/docs/BASELINE_AUDIT.md"
SOURCES = ["local_pipeline", "deepseek-v4.1-flash-1214", "qwen3.8-flash", "kimi-k3.1-pro"]
BASELINES = SOURCES[1:]
LABELS = {"no": 0, "partial": 1, "yes": 2}
_MAP = {"yes": "yes", "partial": "partial", "no": "no",
        "支持": "yes", "部分支持": "partial", "不支持": "no"}
QUANT = ["多数", "大部分", "大多数", "普遍", "所有", "全部", "部分", "一些", "较好", "较高", "明显", "往往", "通常", "主要"]


def norm(x) -> str:
    s = (str(x or "")).strip()
    s = _MAP.get(s, s.lower())
    return s if s in LABELS else ""


def load_jsonl(path: Path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def wilson(k: int, n: int) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    z = 1.96; p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def kappa_bin(y1, y2):
    n = len(y1)
    if n == 0:
        return None
    po = sum(1 for a, b in zip(y1, y2) if bool(a) == bool(b)) / n
    pt = sum(bool(a) for a in y1) / n; pp = sum(bool(b) for b in y2) / n
    pe = pt * pp + (1 - pt) * (1 - pp)
    return round((po - pe) / (1 - pe), 4) if pe < 1 else None


def mcnemar_exact(y_true, pred_a, pred_b):
    a_only = sum(1 for y, a, b in zip(y_true, pred_a, pred_b) if bool(a) == bool(y) and bool(b) != bool(y))
    b_only = sum(1 for y, a, b in zip(y_true, pred_a, pred_b) if bool(a) != bool(y) and bool(b) == bool(y))
    n = a_only + b_only
    p = float(binomtest(min(a_only, b_only), n, 0.5).pvalue) if n else 1.0
    return {"a_correct_b_wrong": a_only, "b_correct_a_wrong": b_only, "n_discordant": n, "p_value": round(p, 6)}


def pack_bootstrap(by_pack, pred_key, metric_fn, n_boot=10000, seed=42):
    packs = sorted(by_pack)
    rng = random.Random(seed)
    point = metric_fn(packs, by_pack)
    vals = []
    for _ in range(n_boot):
        pick = [rng.choice(packs) for _ in packs]
        vals.append(metric_fn(pick, by_pack))
    v = sorted(vals)
    lo = v[int(0.025 * (len(v) - 1))]; hi = v[int(0.975 * (len(v) - 1))]
    return {"point": round(point, 4), "ci95": [round(lo, 4), round(hi, 4)], "n_boot": n_boot, "n_packs": len(packs)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--package-dir", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out-json", default=str(DEFAULT_OUT_JSON))
    ap.add_argument("--out-doc", default=str(DEFAULT_OUT_DOC))
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    pkg = Path(args.package_dir)
    key = json.loads((pkg / "audit_key.json").read_text(encoding="utf-8"))
    slot_map = {(p["pack_id"], s): src for p in key["packs"] for s, src in p["slots"].items()}
    cat_map = {p["pack_id"]: p["category"] for p in key["packs"]}

    labels = {}
    with open(args.labels, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            k = (r["pack_id"], (r.get("slot") or "").strip())
            s = norm(r.get("human_support"))
            if s:
                labels[k] = s
    print("label rows:", len(labels), "expected:", len(slot_map), flush=True)

    # automatic Qwen scores lookup by (pack_id, claim)
    auto = {}
    for path in (PIPELINE, BASELINE):
        for r in load_jsonl(path):
            auto[(r["pack_id"], r["claim"])] = bool(r.get("qwen_supported"))

    rows = []
    for p in key["packs"]:
        pid = p["pack_id"]
        for s, src in p["slots"].items():
            lab = labels.get((pid, s))
            if not lab:
                continue
            # recover claim text from labels CSV not needed; we need it for auto lookup -> load via sample CSV? use claim text in export labels file
    # Reload labels with claim text for auto lookup.
    with open(args.labels, encoding="utf-8-sig") as f:
        raw_rows = list(csv.DictReader(f))
    for r in raw_rows:
        pid = r["pack_id"]; slot = (r.get("slot") or "").strip()
        src = slot_map.get((pid, slot))
        sup = norm(r.get("human_support"))
        if not src or not sup:
            continue
        claim = r.get("claim", "")
        rows.append({"pack_id": pid, "category": cat_map.get(pid, r.get("category", "")),
                     "slot": slot, "source": src, "claim": claim,
                     "cited_ids": r.get("cited_ids", ""), "support": sup,
                     "label": LABELS[sup], "strict": sup == "yes",
                     "lenient": sup in ("yes", "partial"),
                     "auto": auto.get((pid, claim))})
    if not rows:
        raise SystemExit("no labeled rows")
    sources_present = [s for s in SOURCES if any(r["source"] == s for r in rows)]
    packs = sorted({r["pack_id"] for r in rows})
    print("rows:", len(rows), "packs:", len(packs), "sources:", sources_present, flush=True)

    def source_stats(src):
        rr = [r for r in rows if r["source"] == src]
        n = len(rr)
        yes = sum(r["label"] == 2 for r in rr)
        part = sum(r["label"] == 1 for r in rr)
        strict = sum(r["strict"] for r in rr)
        lenient = sum(r["lenient"] for r in rr)
        have_auto = [r for r in rr if r["auto"] is not None]
        res = {
            "n_claims": n, "n_packs": len({r["pack_id"] for r in rr}),
            "yes": yes, "partial": part, "no": sum(r["label"] == 0 for r in rr),
            "strict_rate": round(strict / max(n, 1), 4), "strict_wilson": wilson(strict, n),
            "lenient_rate": round(lenient / max(n, 1), 4), "lenient_wilson": wilson(lenient, n),
            "mean_claim_chars": round(sum(len(r["claim"]) for r in rr) / max(n, 1), 1),
            "quantifier_claim_share": round(sum(1 for r in rr if any(q in r["claim"] for q in QUANT)) / max(n, 1), 4),
        }
        if have_auto:
            y_h = [r["strict"] for r in have_auto]; y_a = [r["auto"] for r in have_auto]
            res["auto_qwen"] = {
                "n": len(have_auto), "auto_supported_rate": round(sum(y_a) / len(y_a), 4),
                "human_strict_rate": round(sum(y_h) / len(y_h), 4),
                "human_lenient_rate": round(sum(r["lenient"] for r in have_auto) / len(have_auto), 4),
                "auto_vs_human_strict_agreement": round(sum(a == h for a, h in zip(y_a, y_h)) / len(y_a), 4),
                "auto_vs_human_strict_kappa": kappa_bin(y_h, y_a),
                "auto_yes_human_not_strict": sum(1 for a, h in zip(y_a, y_h) if a and not h),
                "auto_no_human_strict": sum(1 for a, h in zip(y_a, y_h) if not a and h),
            }
        return res

    per_source = {src: source_stats(src) for src in sources_present}

    # Paired pack-level data (only packs where all 4 sources labeled).
    by_pack = defaultdict(dict)
    for r in rows:
        by_pack[r["pack_id"]][r["source"]] = r
    complete_packs = sorted(pid for pid, d in by_pack.items() if all(src in d for src in sources_present))

    def paired_metric(pick, byp, base, kind):
        diffs = []
        for pid in pick:
            d = byp[pid]
            if "local_pipeline" not in d or base not in d:
                continue
            diffs.append(float(d["local_pipeline"][kind]) - float(d[base][kind]))
        return sum(diffs) / max(len(diffs), 1)

    def avg_baseline_metric(pick, byp, kind):
        diffs = []
        for pid in pick:
            d = byp[pid]
            if "local_pipeline" not in d:
                continue
            bs = [float(d[b][kind]) for b in BASELINES if b in d]
            if bs:
                diffs.append(float(d["local_pipeline"][kind]) - sum(bs) / len(bs))
        return sum(diffs) / max(len(diffs), 1)

    paired = {}
    for kind in ("strict", "lenient"):
        keyname = "strict" if kind == "strict" else "lenient"
        comp = {}
        for b in BASELINES:
            if b not in sources_present:
                continue
            comp[b] = pack_bootstrap(by_pack, None, lambda pick, byp, b=b, kind=kind: paired_metric(pick, byp, b, kind),
                                     n_boot=args.n_boot, seed=args.seed)
            # McNemar on paired claims
            y = []; pa = []; pb = []
            for pid in complete_packs:
                d = by_pack[pid]
                y.append(d["local_pipeline"][kind]); pa.append(d["local_pipeline"][kind]); pb.append(d[b][kind])
            # McNemar compares correctness; here "correct" = strict/lenient support; use y=True for all? simpler compute discordant support.
            b_only = sum(1 for pid in complete_packs if by_pack[pid]["local_pipeline"][kind] and not by_pack[pid][b][kind])
            c_only = sum(1 for pid in complete_packs if not by_pack[pid]["local_pipeline"][kind] and by_pack[pid][b][kind])
            n = b_only + c_only
            p = float(binomtest(min(b_only, c_only), n, 0.5).pvalue) if n else 1.0
            comp[b]["mcnemar"] = {"pipeline_strict_baseline_not": b_only, "baseline_strict_pipeline_not": c_only,
                                  "n_discordant": n, "p_value": round(p, 6)}
        # local vs average of baselines
        avg = pack_bootstrap(by_pack, None, lambda pick, byp, kind=kind: avg_baseline_metric(pick, byp, kind),
                             n_boot=args.n_boot, seed=args.seed)
        paired[keyname] = {"vs_each_baseline": comp, "vs_average_baseline": avg, "n_paired_packs": len(complete_packs)}

    result = {
        "meta": {
            "preregistration": "docs/PREREGISTRATION_BASELINE_AUDIT.md",
            "package": key.get("name"), "kind": key.get("kind"),
            "labels_file": str(args.labels),
            "n_rows_labeled": len(rows), "n_rows_expected": len(slot_map),
            "n_packs_labeled": len(packs), "sources": sources_present,
            "note": "Human strict = yes; lenient = yes+partial. Primary endpoint = local_pipeline strict minus average baseline strict, "
                    "pack-clustered paired bootstrap 10,000 (seed 42). Sources are paired within pack. Single annotator (unless second).",
            "n_boot": args.n_boot, "seed": args.seed,
        },
        "per_source": per_source,
        "paired_pack_level": paired,
        "label_counts": {src: {k: v for k, v in Counter(r["support"] for r in rows if r["source"] == src).items()}
                         for src in sources_present},
    }
    out_json = Path(args.out_json); out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    # Markdown doc
    lines = [
        "# 闭源端到端基线的盲人审对照（Baseline Audit）",
        "",
        f"日期：2026-12-17 · 预注册：`docs/PREREGISTRATION_BASELINE_AUDIT.md` · 包：`{key.get('name')}`",
        "",
        f"**样本**：{len(rows)} / {len(slot_map)} 条已标注（{len(packs)} packs；每 pack 4 个来源匿名 A–D，顺序随机，来源对标注者隐藏）。",
        "",
        "## 1. 各来源人审结果（strict=yes；lenient=yes+partial）",
        "",
        "| 来源 | n | yes/partial/no | strict rate [Wilson 95%] | lenient rate [Wilson 95%] | 均长(字) | 限定词占比 | 自动 Qwen 支持率 | auto−human strict | auto vs human strict κ |",
        "|---|---:|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for src in sources_present:
        s = per_source[src]
        a = s.get("auto_qwen", {})
        lines.append(f"| {src} | {s['n_claims']} | {s['yes']}/{s['partial']}/{s['no']} | "
                     f"{s['strict_rate']:.3f} [{s['strict_wilson'][0]:.3f},{s['strict_wilson'][1]:.3f}] | "
                     f"{s['lenient_rate']:.3f} [{s['lenient_wilson'][0]:.3f},{s['lenient_wilson'][1]:.3f}] | "
                     f"{s['mean_claim_chars']} | {s['quantifier_claim_share']:.3f} | "
                     f"{a.get('auto_supported_rate', float('nan')):.3f} | "
                     f"{a.get('auto_supported_rate', 0) - a.get('human_strict_rate', 0):+.3f} | "
                     f"{a.get('auto_vs_human_strict_kappa')} |")
    lines += [
        "",
        "## 2. 配对比较（同一 pack 内；本地流水线 − 基线；pack-clustered bootstrap 10,000 次，seed=42）",
        "",
        "| 指标 | 比较 | Δ（本地−基线） | 95% CI | McNemar p（配对 pack） |",
        "|---|---|---|---|---|",
    ]
    for kind in ("strict", "lenient"):
        p = paired[kind]
        avg = p["vs_average_baseline"]
        lines.append(f"| {kind} | 本地 vs 平均基线 | {avg['point']:+.4f} | [{avg['ci95'][0]:+.4f}, {avg['ci95'][1]:+.4f}] | — |")
        for b, c in p["vs_each_baseline"].items():
            mc = c["mcnemar"]
            lines.append(f"| {kind} | 本地 vs {b} | {c['point']:+.4f} | [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] | {mc['p_value']} |")
    lines += [
        "",
        "## 3. 解释与边界",
        "",
        "- 主终点为 strict 支持率（yes vs partial/no）的本地流水线相对基线平均差值；若 CI 跨 0，只能报“未确认差异”，不能证明无差异。",
        "- 自动 Qwen judge 与人工 strict 的一致率/κ 用于检验自动对比（95% vs 76.5%）是否被 judge/风格偏差放大；自动分数见 `results/fresh2/e2e_baseline/auto_comparison_summary.json`。",
        "- 人审只判断“被引用评论是否直接支持 claim”，不评价信息覆盖/可行动性；基线输入是原始评论而流水线输入是聚合统计+证据池，prompt 不同；160 claims、单一标注者（除非另有第二标注者），不能声称“闭源模型全面更好”或“流水线无用”。",
        "",
    ]
    out_doc = Path(args.out_doc); out_doc.parent.mkdir(parents=True, exist_ok=True)
    out_doc.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"n_rows": len(rows), "n_packs": len(packs), "per_source": per_source,
                      "paired": paired}, ensure_ascii=False, indent=2)[:2500])
    print("wrote", out_json, out_doc)


if __name__ == "__main__":
    main()
