"""Train a cross-model claim-attribution verifier.

Input : results/claim_pairs.jsonl (claim, review_text, candidate aspect/polarity/
        evidence, label, split).
Model : BERT / RoBERTa cross-encoder, binary support classification.
Output: model dir + metrics.json (val/test accuracy, F1, AUC).

The verifier is trained ONLY on synthetic reports (train split) and validated
on held-out synthetic packs; the real 169 claims are never used for training.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import RESULTS, SEED


def meta_text(r: dict) -> str:
    return (f"评论：{r['review_text']}\n"
            f"候选方面：{r['cand_aspect']}；候选极性：{r['cand_polarity']}；"
            f"候选证据：{r['cand_evidence']}")


class PairDataset(Dataset):
    def __init__(self, rows: list[dict], tokenizer, max_len: int):
        self.enc = tokenizer(
            [r["claim"] for r in rows],
            [meta_text(r) for r in rows],
            truncation=True, padding="max_length", max_length=max_len,
            return_tensors="pt",
        )
        self.labels = torch.tensor([int(r["label"]) for r in rows], dtype=torch.long)
        # Optional per-example weight for hard-negative mining. Default 1.0.
        self.weights = torch.tensor([float(r.get("weight", 1.0)) for r in rows],
                                    dtype=torch.float)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item["labels"] = self.labels[i]
        item["weights"] = self.weights[i]
        return item


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    probs, preds, ys = [], [], []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        batch.pop("weights", None)
        labels = batch["labels"]
        logits = model(**batch).logits
        p = torch.softmax(logits.float(), dim=-1)[:, 1]
        probs.extend(p.cpu().tolist())
        preds.extend(logits.argmax(dim=-1).cpu().tolist())
        ys.extend(labels.cpu().tolist())
    return {
        "accuracy": float(accuracy_score(ys, preds)),
        "f1": float(f1_score(ys, preds, zero_division=0)),
        "auc": float(roc_auc_score(ys, probs)) if len(set(ys)) > 1 else None,
        "n": len(ys),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default=str(RESULTS / "claim_pairs.jsonl"))
    ap.add_argument("--model", default="bert-base-chinese")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} model={args.model} seed={args.seed} "
          f"grad_accum={args.grad_accum}", flush=True)

    rows = []
    with open(args.pairs, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]
    test = [r for r in rows if r["split"] == "test"]
    if args.max_train:
        train = train[: args.max_train]
    print(f"pairs train/val/test = {len(train)}/{len(val)}/{len(test)}", flush=True)
    if not train or not val:
        raise SystemExit("empty train/val split")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=2).to(device)
    if args.grad_checkpoint:
        model.gradient_checkpointing_enable()
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = False

    train_ds = PairDataset(train, tokenizer, args.max_len)
    val_ds = PairDataset(val, tokenizer, args.max_len)
    test_ds = PairDataset(test, tokenizer, args.max_len) if test else None
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=64)
    test_loader = DataLoader(test_ds, batch_size=64) if test_ds else None

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_steps = max(args.epochs * steps_per_epoch, 1)
    sched = torch.optim.lr_scheduler.LinearLR(
        opt, start_factor=1.0, end_factor=0.1, total_iters=total_steps)

    best_val = -1.0
    best_state = None
    history = []
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        opt.zero_grad()
        for step, batch in enumerate(train_loader, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch.pop("labels")
            weights = batch.pop("weights", None)
            if device.type == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits = model(**batch).logits
                    losses = F.cross_entropy(logits.float(), labels, reduction="none")
            else:
                logits = model(**batch).logits
                losses = F.cross_entropy(logits.float(), labels, reduction="none")
            if weights is not None:
                loss = (losses * weights).sum() / weights.sum().clamp_min(1e-6)
            else:
                loss = losses.mean()
            loss = loss / args.grad_accum
            loss.backward()
            running += float(loss.item()) * args.grad_accum
            if step % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad()
            if step % (100 * args.grad_accum) == 0:
                print(f"epoch {epoch} step {step}/{len(train_loader)} "
                      f"loss {running/(100*args.grad_accum):.4f} "
                      f"elapsed {time.time()-t0:.0f}s", flush=True)
                running = 0.0
        if len(train_loader) % args.grad_accum != 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
        vm = evaluate(model, val_loader, device)
        vm["epoch"] = epoch
        history.append(vm)
        print(f"epoch {epoch} val {vm}", flush=True)
        if vm["f1"] > best_val:
            best_val = vm["f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)

    weights_all = train_ds.weights
    metrics = {
        "model": args.model, "device": str(device),
        "n_train": len(train), "n_val": len(val), "n_test": len(test),
        "epochs": args.epochs, "batch": args.batch, "max_len": args.max_len,
        "seed": args.seed, "grad_accum": args.grad_accum,
        "grad_checkpoint": bool(args.grad_checkpoint),
        "n_weighted": int((weights_all != 1.0).sum().item()),
        "mean_weight": float(weights_all.mean().item()),
        "train_seconds": round(time.time() - t0, 1),
        "history": history,
        "best_val_f1": best_val,
    }
    if test_loader is not None:
        metrics["test"] = evaluate(model, test_loader, device)
    with open(out / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
