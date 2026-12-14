"""External test of the 3-class partial-aware judge on audit B.

Train the 3-class RoBERTa judge on the first 50-claim audit (A, 250 rows),
then evaluate on the second 50-claim audit (B, 250 rows).  A and B share no
claims, so B is a true claim-level external test.

Outputs:
  results/gpu_upgrade/partial_judge_external_b.json
  research/gpu_upgrade/docs/PARTIAL_JUDGE_B.md
"""
from __future__ import annotations

import csv
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/gpu_upgrade/partial_judge_external_b.json"
DOC = ROOT / "research/gpu_upgrade/docs/PARTIAL_JUDGE_B.md"

spec = importlib.util.spec_from_file_location(
    "pj", ROOT / "scripts/88_train_partial_judge.py")
pj = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pj)


def load_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def build_rows(path: Path) -> list[dict]:
    claims = {c["claim_id"]: c for c in pj.load_jsonl(pj.CLAIMS)}
    for c in claims.values():
        c["pool_by_id"] = {e["review_id"]: e for e in c.get("pool", [])}
    rows = []
    for r in load_csv(path):
        cid = int(r["claim_id"])
        pool = claims[cid]["pool_by_id"]
        cited = [x for x in (r.get("cited_ids") or "").split("|") if x]
        parts = []
        for rid in cited:
            e = pool.get(rid)
            if not e:
                continue
            parts.append(
                f"[{rid}] 评论：{e.get('text', '')}；方面：{e.get('aspect', '')}；"
                f"极性：{e.get('polarity', '')}；证据：{e.get('evidence', '')}")
        text = "\n".join(parts) if parts else "（无有效引用）"
        rows.append({
            "claim_id": cid, "version": r["version"], "claim": r["claim"],
            "text": text, "label": pj.LABELS[(r.get("human_support") or "").strip().lower()],
            "human": r.get("human_support", ""),
            "qwen": (r.get("qwen_supported") or "").strip().lower() == "true",
            "bert": (r.get("bert_supported") or "").strip().lower() == "true",
            "roberta": (r.get("roberta_supported") or "").strip().lower() == "true",
        })
    return rows


def main() -> None:
    a = build_rows(pj.HUMAN)
    b = build_rows(ROOT / "research/cra_pilot/data/human_audit_b.csv")
    print(f"A={len(a)} B={len(b)} overlap={len({r['claim_id'] for r in a} & {r['claim_id'] for r in b})}",
          flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(pj.MODELS["roberta"])
    probs = []
    for seed in (42, 43):
        p = pj.train_full_fold(pj.MODELS["roberta"], a, b, tokenizer, device,
                               seed, 512, 3, 8, 1e-5)
        probs.append(p)
        print(f"seed {seed} done", flush=True)
    prob = np.mean(probs, axis=0)
    labels = np.array([r["label"] for r in b])
    result = {
        "train": "audit_A_50_claims",
        "test": "audit_B_50_claims",
        "n_test": len(b),
        "model": "3C RoBERTa full (2 seeds)",
        "metrics": pj.metrics(prob, labels),
        "bootstrap": pj.bootstrap(prob, labels, np.array([r["claim_id"] for r in b])),
    }
    for name in ("qwen", "bert", "roberta"):
        hard = np.array([2 if r[name] else 0 for r in b])
        onehot = np.zeros((len(b), 3))
        onehot[np.arange(len(b)), hard] = 1.0
        result[f"binary_{name}"] = pj.metrics(onehot, labels, hard=hard)
    Path(OUT).parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    m = result["metrics"]
    lines = [
        "# 3-class Partial-Aware Judge：B 外部测试\n",
        "训练：第一批 50 条人审（A，250 行）· 测试：第二批 50 条人审（B，250 行）· "
        "A/B claim 零重叠\n",
        "| Judge | 3-class acc | QWK | partial R | strict κ | lenient κ |",
        "|---|---|---|---|---|---|",
        f"| 3C RoBERTa (A→B) | {m['accuracy']:.3f} | {m['qwk']:.4f} | "
        f"{100*m['partial_recall']:.1f}% | {m['strict']['kappa']:.4f} | {m['lenient']['kappa']:.4f} |",
    ]
    for name in ("qwen", "bert", "roberta"):
        r = result[f"binary_{name}"]
        lines.append(f"| {name} binary | {r['accuracy']:.3f} | {r['qwk']:.4f} | 0.0% | "
                     f"{r['strict']['kappa']:.4f} | {r['lenient']['kappa']:.4f} |")
    lines += ["", f"Bootstrap（按 claim 重采样 1000 次）：QWK 95% CI {result['bootstrap']['qwk_ci']}；"
              f"partial recall 95% CI {result['bootstrap']['partial_recall_ci']}。",
              "", "**局限**：B 是按 Qwen 判定分层抽的 29 支持 / 21 不支持，不是随机样本；"
              "这个外部测试只说明模型能迁移到另一批 claim，不代表总体泛化。"]
    Path(DOC).parent.mkdir(parents=True, exist_ok=True)
    DOC.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print("wrote", OUT, DOC)


if __name__ == "__main__":
    main()
