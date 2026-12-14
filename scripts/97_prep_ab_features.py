"""Prepare A/B base features and external 3C RoBERTa probabilities for checklist-stack experiment."""
from __future__ import annotations
import importlib.util, json, sys, time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results/gpu_upgrade/checklist_stack"
OUT = OUT_DIR / "three_c_ab_probs.json"

spec = importlib.util.spec_from_file_location("pj", ROOT / "scripts/88_train_partial_judge.py")
pj = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pj)

def build_rows_from_csv(path: Path) -> list[dict]:
    claims = {c["claim_id"]: c for c in pj.load_jsonl(pj.CLAIMS)}
    for c in claims.values():
        c["pool_by_id"] = {e["review_id"]: e for e in c.get("pool", [])}
    rows = []
    for r in pj.load_csv(path):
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
            "human": r.get("human_support", ""), "n_cited": len(parts),
            "qwen": (r.get("qwen_supported") or "").strip().lower() == "true",
            "bert": (r.get("bert_supported") or "").strip().lower() == "true",
            "roberta": (r.get("roberta_supported") or "").strip().lower() == "true",
        })
    return rows

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    a = build_rows_from_csv(pj.HUMAN)
    b = build_rows_from_csv(ROOT / "research/cra_pilot/data/human_audit_b.csv")
    assert len(a) == 250 and len(b) == 250
    assert len({r["claim_id"] for r in a} & {r["claim_id"] for r in b}) == 0
    pj_data = json.loads((ROOT / "results/gpu_upgrade/partial_judge.json").read_text(encoding="utf-8"))
    best = pj_data["best"]
    print("partial_judge best:", best, flush=True)
    assert best == "full_roberta", best
    a_map = {(int(x["claim_id"]), x["version"]): x for x in pj_data["rows"]}
    a_probs = []
    for r in a:
        key = (r["claim_id"], r["version"])
        assert key in a_map, key
        assert a_map[key]["label"] == r["label"], key
        a_probs.append(a_map[key]["probs"]["full_roberta"])
    a_probs = np.asarray(a_probs, dtype=float)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, "torch:", torch.__version__, flush=True)
    tokenizer = AutoTokenizer.from_pretrained(pj.MODELS["roberta"])
    probs = []
    t0 = time.time()
    for seed in (42, 43):
        p = pj.train_full_fold(pj.MODELS["roberta"], a, b, tokenizer, device,
                               seed, 512, 3, 8, 1e-5)
        probs.append(p)
        print(f"seed {seed} done in {time.time()-t0:.1f}s", flush=True)
    b_probs = np.mean(probs, axis=0)
    labels_b = np.array([r["label"] for r in b])
    metrics_b = pj.metrics(b_probs, labels_b)
    boot_b = pj.bootstrap(b_probs, labels_b, np.array([r["claim_id"] for r in b]))
    metrics_a = pj.metrics(a_probs, np.array([r["label"] for r in a]))
    print("B 3C metrics:", json.dumps(metrics_b, ensure_ascii=False))
    print("B bootstrap:", json.dumps(boot_b, ensure_ascii=False))
    out = {
        "note": "A probs = 3C RoBERTa OOF from partial_judge.json (full_roberta); B probs = 3C RoBERTa trained on all A (250 rows, seeds 42/43) and evaluated on B (250 rows).",
        "a_rows": [
            {"claim_id": r["claim_id"], "version": r["version"], "label": r["label"],
             "human": r["human"], "probs": [round(float(x), 6) for x in a_probs[i]]}
            for i, r in enumerate(a)
        ],
        "b_rows": [
            {"claim_id": r["claim_id"], "version": r["version"], "label": r["label"],
             "human": r["human"], "probs": [round(float(x), 6) for x in b_probs[i]]}
            for i, r in enumerate(b)
        ],
        "a_metrics": metrics_a,
        "b_metrics": metrics_b,
        "b_bootstrap": boot_b,
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", OUT, "in", f"{time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
