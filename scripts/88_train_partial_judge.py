"""Train a 3-class partial-aware claim judge on the 50-claim human audit.

Two model families:
  1. Full fine-tune of the binary BERT/RoBERTa cross-encoder with a 3-class head.
  2. Frozen binary encoder + 3-class logistic head (more stable with 250 rows).

Evaluation is claim-level 5-fold GroupKFold: the 5 versions of a claim are always
in the same fold, so no claim leaks between train and test.  The 50 claims are
the same pilot used in 7.5; this is a calibration experiment, not an external
test set.

Outputs:
  results/gpu_upgrade/partial_judge.json
  research/gpu_upgrade/docs/PARTIAL_JUDGE.md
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
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix,
                             f1_score)
from sklearn.model_selection import GroupKFold
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
HUMAN = ROOT / "research/cra_pilot/data/human_audit.csv"
CLAIMS = ROOT / "research/cra_pilot/data/claims.jsonl"
OUT = ROOT / "results/gpu_upgrade/partial_judge.json"
DOC = ROOT / "research/gpu_upgrade/docs/PARTIAL_JUDGE.md"
MODELS = {
    "bert": ROOT / "results/models/claim_verifier_bert",
    "roberta": ROOT / "results/models/claim_verifier_roberta",
}
LABELS = {"no": 0, "partial": 1, "yes": 2}
LABEL_NAMES = ["no", "partial", "yes"]


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def load_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def build_rows() -> list[dict]:
    claims = {c["claim_id"]: c for c in load_jsonl(CLAIMS)}
    for c in claims.values():
        c["pool_by_id"] = {e["review_id"]: e for e in c.get("pool", [])}
    rows = []
    for r in load_csv(HUMAN):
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
                f"极性：{e.get('polarity', '')}；证据：{e.get('evidence', '')}"
            )
        text = "\n".join(parts) if parts else "（无有效引用）"
        label = LABELS[(r.get("human_support") or "").strip().lower()]
        rows.append({
            "claim_id": cid,
            "version": r["version"],
            "claim": r["claim"],
            "text": text,
            "label": label,
            "human": r.get("human_support", ""),
            "n_cited": len(parts),
            "qwen": (r.get("qwen_supported") or "").strip().lower() == "true",
            "bert": (r.get("bert_supported") or "").strip().lower() == "true",
            "roberta": (r.get("roberta_supported") or "").strip().lower() == "true",
        })
    return rows


class SetDataset(Dataset):
    def __init__(self, rows: list[dict], tokenizer, max_len: int):
        self.enc = tokenizer(
            [r["claim"] for r in rows], [r["text"] for r in rows],
            truncation=True, padding="max_length", max_length=max_len,
            return_tensors="pt",
        )
        self.y = torch.tensor([r["label"] for r in rows], dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item["labels"] = self.y[i]
        return item


def seed_all(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict(model, rows: list[dict], tokenizer, device, max_len: int,
            batch_size: int = 16) -> np.ndarray:
    model.eval()
    ds = SetDataset(rows, tokenizer, max_len)
    loader = DataLoader(ds, batch_size=batch_size)
    out = []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        batch.pop("labels", None)
        logits = model(**batch).logits
        out.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
    return np.concatenate(out, axis=0) if out else np.zeros((0, 3))


def train_full_fold(base_path: Path, train_rows: list[dict], test_rows: list[dict],
                    tokenizer, device, seed: int, max_len: int,
                    epochs: int, batch: int, lr: float) -> np.ndarray:
    seed_all(seed)
    model = AutoModelForSequenceClassification.from_pretrained(
        base_path, num_labels=3, ignore_mismatched_sizes=True).to(device)
    train_ds = SetDataset(train_rows, tokenizer, max_len)
    loader = DataLoader(train_ds, batch_size=batch, shuffle=True)
    counts = np.bincount([r["label"] for r in train_rows], minlength=3)
    weights = torch.tensor(
        [len(train_rows) / (3 * max(c, 1)) for c in counts], dtype=torch.float,
        device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    model.train()
    for _ in range(epochs):
        for b in loader:
            b = {k: v.to(device) for k, v in b.items()}
            labels = b.pop("labels")
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(**b).logits
                loss = loss_fn(logits.float(), labels)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    probs = predict(model, test_rows, tokenizer, device, max_len)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return probs


@torch.no_grad()
def extract_cls(base_path: Path, rows: list[dict], tokenizer, device,
                max_len: int, batch_size: int = 16) -> np.ndarray:
    model = AutoModelForSequenceClassification.from_pretrained(
        base_path, num_labels=2).to(device).eval()
    base = model.base_model
    ds = SetDataset(rows, tokenizer, max_len)
    loader = DataLoader(ds, batch_size=batch_size)
    feats = []
    for b in loader:
        b = {k: v.to(device) for k, v in b.items()}
        b.pop("labels", None)
        out = base(**b)
        feats.append(out.last_hidden_state[:, 0].float().cpu().numpy())
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return np.concatenate(feats, axis=0)


def metrics(probs: np.ndarray, labels: np.ndarray, hard: np.ndarray | None = None) -> dict:
    pred = np.argmax(probs, axis=1) if hard is None else hard
    out = {
        "n": int(len(labels)),
        "accuracy": round(float(accuracy_score(labels, pred)), 4),
        "macro_f1": round(float(f1_score(labels, pred, average="macro", zero_division=0)), 4),
        "qwk": round(float(cohen_kappa_score(labels, pred, weights="quadratic")), 4),
        "mae": round(float(np.mean(np.abs(pred - labels))), 4),
        "confusion": confusion_matrix(labels, pred, labels=[0, 1, 2]).tolist(),
    }
    for mode, yh, yp in [
        ("strict", labels == 2, pred == 2),
        ("lenient", labels >= 1, pred >= 1),
    ]:
        if len(set(yh.tolist())) < 2 or len(set(yp.tolist())) < 2:
            k = None
        else:
            k = round(float(cohen_kappa_score(yh, yp)), 4)
        out[mode] = {"kappa": k,
                     "accuracy": round(float(np.mean(yh == yp)), 4)}
    for name, cls in [("no", 0), ("partial", 1), ("yes", 2)]:
        m = labels == cls
        out[f"{name}_recall"] = round(float(np.mean(pred[m] == cls)), 4) if m.any() else None
    return out


def bootstrap(probs: np.ndarray, labels: np.ndarray, groups: np.ndarray,
              n_boot: int = 1000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    unique = np.unique(groups)
    vals_qwk, vals_partial = [], []
    for _ in range(n_boot):
        pick = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([np.where(groups == g)[0] for g in pick])
        y = labels[idx]; p = np.argmax(probs[idx], axis=1)
        if len(set(y.tolist())) > 1 and len(set(p.tolist())) > 1:
            vals_qwk.append(cohen_kappa_score(y, p, weights="quadratic"))
        m = y == 1
        if m.any():
            vals_partial.append(np.mean(p[m] == 1))
    def ci(v):
        if not v:
            return [None, None]
        return [round(float(np.percentile(v, 2.5)), 4),
                round(float(np.percentile(v, 97.5)), 4)]
    return {"n_boot": n_boot, "qwk_ci": ci(vals_qwk), "partial_recall_ci": ci(vals_partial)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="bert,roberta")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seeds", default="42,43")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--doc", default=str(DOC))
    args = ap.parse_args()

    rows = build_rows()
    labels = np.array([r["label"] for r in rows])
    groups = np.array([r["claim_id"] for r in rows])
    print(f"rows={len(rows)} claims={len(set(groups))} dist={Counter(labels.tolist())}",
          flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    gkf = GroupKFold(n_splits=args.folds)
    splits = list(gkf.split(rows, labels, groups))
    results: dict[str, dict] = {}
    probs_by_model: dict[str, np.ndarray] = {}

    for name in [x.strip() for x in args.models.split(",") if x.strip()]:
        base_path = MODELS[name]
        tokenizer = AutoTokenizer.from_pretrained(base_path)
        oof = np.zeros((len(rows), 3), dtype=float)
        for fi, (tr, te) in enumerate(splits, 1):
            train_rows = [rows[i] for i in tr]
            test_rows = [rows[i] for i in te]
            fold_probs = []
            for seed in seeds:
                fold_probs.append(train_full_fold(
                    base_path, train_rows, test_rows, tokenizer, device, seed,
                    args.max_len, args.epochs, args.batch, args.lr))
            oof[te] = np.mean(fold_probs, axis=0)
            print(f"[full] {name} fold {fi}/{len(splits)} done", flush=True)
        probs_by_model[f"full_{name}"] = oof
        results[f"full_{name}"] = metrics(oof, labels)

        # Frozen encoder + 3-class logistic head.
        feats = extract_cls(base_path, rows, tokenizer, device, args.max_len)
        oof_lr = np.zeros((len(rows), 3), dtype=float)
        for tr, te in splits:
            clf = LogisticRegression(max_iter=2000, class_weight="balanced",
                                     multi_class="multinomial")
            clf.fit(feats[tr], labels[tr])
            oof_lr[te] = clf.predict_proba(feats[te])
        probs_by_model[f"logreg_{name}"] = oof_lr
        results[f"logreg_{name}"] = metrics(oof_lr, labels)
        print(f"[logreg] {name} done", flush=True)

    # Ensemble full models and logreg models.
    def add_ensemble(key: str, names: list[str]) -> None:
        names = [n for n in names if n in probs_by_model]
        if len(names) >= 2:
            p = np.mean([probs_by_model[n] for n in names], axis=0)
            probs_by_model[key] = p
            results[key] = metrics(p, labels)
    add_ensemble("full_ensemble", ["full_bert", "full_roberta"])
    add_ensemble("logreg_ensemble", ["logreg_bert", "logreg_roberta"])
    add_ensemble("all_ensemble", ["full_bert", "full_roberta",
                                  "logreg_bert", "logreg_roberta"])

    # Binary baselines: map supported -> yes, unsupported -> no; no partial.
    for b in ("qwen", "bert", "roberta"):
        hard = np.array([2 if r[b] else 0 for r in rows])
        onehot = np.zeros((len(rows), 3)); onehot[np.arange(len(rows)), hard] = 1.0
        results[f"binary_{b}"] = metrics(onehot, labels, hard=hard)

    # Bootstrap for the best 3-class model (highest QWK).
    best = max([k for k in results if not k.startswith("binary_")],
               key=lambda k: results[k]["qwk"] if results[k]["qwk"] is not None else -1)
    boot = bootstrap(probs_by_model[best], labels, groups)
    results[best]["bootstrap"] = boot

    payload = {
        "n_rows": len(rows), "n_claims": len(set(groups)),
        "label_dist": dict(Counter(labels.tolist())),
        "best": best, "results": results,
        "rows": [{
            "claim_id": r["claim_id"], "version": r["version"],
            "label": r["label"], "human": r["human"],
            "probs": {k: [round(float(x), 4) for x in probs_by_model[k][i]]
                      for k in probs_by_model},
        } for i, r in enumerate(rows)],
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                              encoding="utf-8")

    # Markdown table.
    order = ["binary_qwen", "binary_bert", "binary_roberta",
             "full_bert", "full_roberta", "full_ensemble",
             "logreg_bert", "logreg_roberta", "logreg_ensemble", "all_ensemble"]
    lines = ["# 3-class Partial-Aware Judge（50 条人审，claim-level 5-fold OOF）\n",
             "日期：2026-12-14 · 250 行 = 50 claims × 5 versions · "
             "GroupKFold 按 claim_id 切分，同一 claim 的 5 个版本不跨折\n",
             "| Judge | 3-class acc | macro-F1 | QWK | no R | partial R | yes R | strict κ | lenient κ |",
             "|---|---|---|---|---|---|---|---|---|"]
    for k in order:
        if k not in results:
            continue
        r = results[k]
        lines.append(f"| {k} | {r['accuracy']} | {r['macro_f1']} | {r['qwk']} | "
                     f"{r['no_recall']} | {r['partial_recall']} | {r['yes_recall']} | "
                     f"{r['strict']['kappa']} | {r['lenient']['kappa']} |")
    lines.append("")
    b = results[best]
    lines.append(f"最佳 3-class 模型：**{best}**，QWK={b['qwk']}，"
                 f"partial recall={b['partial_recall']}，"
                 f"strict κ={b['strict']['kappa']}，lenient κ={b['lenient']['kappa']}。")
    lines.append(f"- Bootstrap（按 claim 重采样 1000 次）：QWK 95% CI {b.get('bootstrap', {}).get('qwk_ci')}，"
                 f"partial recall 95% CI {b.get('bootstrap', {}).get('partial_recall_ci')}。")
    lines.append("- 二分类 baseline 永远不会预测 partial，所以 3-class QWK/partial recall 是它们的主要短板；"
                 "strict/lenient κ 仍需与它们对比。")
    lines.append("- **局限**：50 条 claim、单人标注、OOF 仍是在同一批 claim 上；"
                 "这是 calibration pilot，不是外部测试集。")
    Path(args.doc).parent.mkdir(parents=True, exist_ok=True)
    Path(args.doc).write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print("wrote", args.out)
    print("wrote", args.doc)


if __name__ == "__main__":
    main()
