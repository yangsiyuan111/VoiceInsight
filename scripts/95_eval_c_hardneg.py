"""Evaluate the C hard-negative verifiers on the held-out audit B."""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import cohen_kappa_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results/gpu_upgrade/c_hardneg_eval.json"
DOC = ROOT / "research/gpu_upgrade/docs/C_HARDNEG.md"
VERSIONS = ["original", "P1_remove", "P2_replace", "P3_paraphrase", "P4_weaken"]
MODELS = {
    "c_strict_bert": ROOT / "results/models/gpu_upgrade/c_strict_bert",
    "c_strict_roberta": ROOT / "results/models/gpu_upgrade/c_strict_roberta",
    "c_lenient_bert": ROOT / "results/models/gpu_upgrade/c_lenient_bert",
    "c_lenient_roberta": ROOT / "results/models/gpu_upgrade/c_lenient_roberta",
}


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def load_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def meta_text(p: dict) -> str:
    return (f"评论：{p['review_text']}\n"
            f"候选方面：{p['aspect']}；候选极性：{p['polarity']}；"
            f"候选证据：{p['evidence']}")


@torch.no_grad()
def score_pairs(pairs: list[dict], tokenizer, model, device, max_len: int = 256,
                batch_size: int = 64) -> list[float]:
    probs = []
    for i in range(0, len(pairs), batch_size):
        chunk = pairs[i:i + batch_size]
        enc = tokenizer(
            [p["claim"] for p in chunk], [meta_text(p) for p in chunk],
            truncation=True, padding=True, max_length=max_len, return_tensors="pt",
        ).to(device)
        logits = model(**enc).logits
        probs.extend(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().tolist())
    return probs


def best_threshold(probs: list[float], labels: list[int]) -> tuple[float, float]:
    p = np.asarray(probs, dtype=float); y = np.asarray(labels, dtype=int)
    best = (-1.0, 0.5)
    for t in np.linspace(0.05, 0.95, 19):
        pred = (p >= t).astype(int)
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        if f1 > best[0]:
            best = (f1, float(t))
    return best[1], float(best[0])


def kappa_acc(yh, yp):
    n = len(yh)
    acc = round(sum(int(a == b) for a, b in zip(yh, yp)) / n, 4) if n else None
    if len(set(yh)) < 2 or len(set(yp)) < 2:
        k = None
    else:
        k = round(float(cohen_kappa_score(yh, yp)), 4)
    return {"kappa": k, "accuracy": acc, "n": n}


def build_b_rows(claims: dict[int, dict]) -> list[dict]:
    rows = []
    for r in load_csv(ROOT / "research/cra_pilot/data/human_audit_b.csv"):
        cid = int(r["claim_id"]); pool = claims[cid]["pool_by_id"]
        pairs = []
        for rid in [x for x in (r.get("cited_ids") or "").split("|") if x]:
            e = pool.get(rid)
            if not e:
                continue
            pairs.append({
                "claim": r["claim"], "review_text": e.get("text", ""),
                "aspect": e.get("aspect", ""), "polarity": e.get("polarity", ""),
                "evidence": e.get("evidence", ""),
            })
        rows.append({"claim_id": cid, "version": r["version"], "claim": r["claim"],
                     "human": (r.get("human_support") or "").strip().lower(),
                     "pairs": pairs})
    return rows


def score_rows(rows: list[dict], tokenizer, model, device) -> list[float]:
    flat, spans = [], []
    for r in rows:
        start = len(flat); flat.extend(r["pairs"]); spans.append((start, len(flat)))
    probs = score_pairs(flat, tokenizer, model, device, 384) if flat else []
    return [float(max(probs[s:e])) if e > s else 0.0 for s, e in spans]


def main() -> None:
    claims_rows = load_jsonl(ROOT / "research/cra_pilot/data/claims.jsonl")
    claims = {c["claim_id"]: c for c in claims_rows}
    for c in claims.values():
        c["pool_by_id"] = {e["review_id"]: e for e in c.get("pool", [])}
    b_rows = build_b_rows(claims)
    synth = load_jsonl(ROOT / "results/claim_pairs.jsonl")
    val = [r for r in synth if r["split"] == "val"]
    val_pairs = [{
        "claim": r["claim"], "review_text": r["review_text"],
        "aspect": r["cand_aspect"], "polarity": r["cand_polarity"],
        "evidence": r["cand_evidence"],
    } for r in val]
    val_labels = [int(r["label"]) for r in val]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = {}
    for name, path in MODELS.items():
        if not (path / "metrics.json").exists():
            print("missing", name, path, flush=True)
            continue
        tok = AutoTokenizer.from_pretrained(path)
        model = AutoModelForSequenceClassification.from_pretrained(path).to(device).eval()
        val_probs = score_pairs(val_pairs, tok, model, device, 384)
        thr, val_f1 = best_threshold(val_probs, val_labels)
        probs = score_rows(b_rows, tok, model, device)
        pred = {f"{r['claim_id']}::{r['version']}": bool(p >= thr)
                for r, p in zip(b_rows, probs)}
        strict = kappa_acc([int(r["human"] == "yes") for r in b_rows],
                           [int(pred[f"{r['claim_id']}::{r['version']}"]) for r in b_rows])
        lenient = kappa_acc([int(r["human"] in ("yes", "partial")) for r in b_rows],
                            [int(pred[f"{r['claim_id']}::{r['version']}"]) for r in b_rows])
        by_claim = defaultdict(dict)
        for r in b_rows:
            by_claim[r["claim_id"]][r["version"]] = pred[f"{r['claim_id']}::{r['version']}"]
        flips = {}
        for ver in VERSIONS[1:]:
            n_sup = n_unsup = br = fx = 0
            for cid, v in by_claim.items():
                if "original" not in v or ver not in v:
                    continue
                o = v["original"]; p = v[ver]
                if o:
                    n_sup += 1; br += int(not p)
                else:
                    n_unsup += 1; fx += int(p)
            flips[ver] = {
                "break_given_supported": round(br / n_sup, 4) if n_sup else None,
                "fix_given_unsupported": round(fx / n_unsup, 4) if n_unsup else None,
                "n_sup": n_sup, "n_unsup": n_unsup,
            }
        results[name] = {"threshold": round(thr, 4), "val_f1": round(val_f1, 4),
                         "strict": strict, "lenient": lenient, "flips": flips,
                         "support_rate": round(sum(pred.values()) / len(pred), 4)}
        print(name, "thr", round(thr, 2), "strict", strict, "lenient", lenient,
              "support", results[name]["support_rate"], flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Reference: B human-audit results for Qwen / base CE / 3C.
    audit = json.loads((ROOT / "results/gpu_upgrade/audit_b_results.json").read_text(encoding="utf-8"))
    ext = json.loads((ROOT / "results/gpu_upgrade/partial_judge_external_b.json").read_text(encoding="utf-8"))
    ref = {}
    for j in ("qwen", "bert", "roberta"):
        x = audit["B"]["judge_vs_human"]["all"][j]
        ref[f"{j}_binary"] = {"strict": x["strict"], "lenient": x["lenient"]}
    ref["3c_roberta_external"] = {
        "strict": {"kappa": ext["metrics"]["strict"]["kappa"], "accuracy": ext["metrics"]["strict"]["accuracy"]},
        "lenient": {"kappa": ext["metrics"]["lenient"]["kappa"], "accuracy": ext["metrics"]["lenient"]["accuracy"]},
        "qwk": ext["metrics"]["qwk"], "partial_recall": ext["metrics"]["partial_recall"],
    }
    payload = {"models": results, "reference_B": ref}
    Path(OUT).parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# C：真实硬负样本 verifier（B 外部测试）", "",
             "训练：合成 train 12,799 + A 50 条人审真实 pairs（strict 245 / lenient 460，"
             "human no 权重 2.5）；测试：B 50 条（零重叠）。", "",
             "| Judge | strict κ | strict acc | lenient κ | lenient acc | P1 break | P3 break |",
             "|---|---|---|---|---|---|---|"]
    for j in ("qwen", "bert", "roberta"):
        x = ref[f"{j}_binary"]
        lines.append(f"| {j} binary | {x['strict']['kappa']} | {100*x['strict']['accuracy']:.1f}% | "
                     f"{x['lenient']['kappa']} | {100*x['lenient']['accuracy']:.1f}% | — | — |")
    x = ref["3c_roberta_external"]
    lines.append(f"| 3C RoBERTa (A→B) | {x['strict']['kappa']} | {100*x['strict']['accuracy']:.1f}% | "
                 f"{x['lenient']['kappa']} | {100*x['lenient']['accuracy']:.1f}% | — | — |")
    for name, x in results.items():
        p1 = x["flips"]["P1_remove"]["break_given_supported"]
        p3 = x["flips"]["P3_paraphrase"]["break_given_supported"]
        lines.append(f"| {name} | {x['strict']['kappa']} | {100*x['strict']['accuracy']:.1f}% | "
                     f"{x['lenient']['kappa']} | {100*x['lenient']['accuracy']:.1f}% | "
                     f"{'—' if p1 is None else f'{100*p1:.1f}%'} | "
                     f"{'—' if p3 is None else f'{100*p3:.1f}%'} |")
    lines += ["", "**注**：C 的 strict/lenient 是两个分开训练的模型；B 是外部测试，未参与训练。"
              "P1/P3 break 是模型自己判支持 → 扰动后判不支持的比例。"]
    Path(DOC).parent.mkdir(parents=True, exist_ok=True)
    DOC.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print("wrote", OUT, DOC)


if __name__ == "__main__":
    main()
