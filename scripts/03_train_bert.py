"""Fine-tune bert-base-chinese on CPU (manual loop, no Trainer dependency).

Defaults are CPU-friendly: 15k training samples, 2 epochs, max_len=128.
Usage: python scripts/03_train_bert.py [--sample 15000] [--epochs 2]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import INTERIM, RESULTS, SEED
from src.eval.metrics import bootstrap_ci, classification_metrics

MODEL_NAME = "bert-base-chinese"
LABEL_TO_ID = {"neg": 0, "pos": 1}
ID_TO_LABEL = {0: "neg", 1: "pos"}


class ReviewDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len: int = 128):
        self.enc = tokenizer(list(texts), truncation=True, padding="max_length",
                             max_length=max_len, return_tensors="pt")
        self.labels = torch.tensor([LABEL_TO_ID[y] for y in labels], dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item["labels"] = self.labels[i]
        return item


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    preds = []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = model(**batch).logits
        preds.extend(logits.argmax(dim=-1).cpu().tolist())
    return [ID_TO_LABEL[int(i)] for i in preds]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=15000)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-len", type=int, default=128)
    args = ap.parse_args()

    torch.set_num_threads(14)
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    device = torch.device("cpu")

    full = pd.read_csv(INTERIM / "splits_seed42.csv")
    train = full[full["split"] == "train"]
    if args.sample and len(train) > args.sample:
        train = train.sample(n=args.sample, random_state=SEED)
    val = full[full["split"] == "val"]
    test = full[full["split"] == "test"]
    llm_sub = pd.read_csv(INTERIM / "test_llm_2000.csv")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2).to(device)

    train_ds = ReviewDataset(train["text"], train["label"], tokenizer, args.max_len)
    val_ds = ReviewDataset(val["text"], val["label"], tokenizer, args.max_len)
    test_ds = ReviewDataset(test["text"], test["label"], tokenizer, args.max_len)
    sub_ds = ReviewDataset(llm_sub["text"], llm_sub["label"], tokenizer, args.max_len)

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=64)
    test_loader = DataLoader(test_ds, batch_size=64)
    sub_loader = DataLoader(sub_ds, batch_size=64)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = args.epochs * len(train_loader)
    sched = torch.optim.lr_scheduler.LinearLR(opt, start_factor=1.0, end_factor=0.1,
                                              total_iters=max(total_steps, 1))

    best_val, best_state = -1.0, None
    history = []
    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for step, batch in enumerate(train_loader, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            running += float(loss.item())
            if step % 100 == 0:
                print(f"epoch {epoch} step {step}/{len(train_loader)} loss {running/100:.4f} "
                      f"elapsed {time.time()-t_start:.0f}s", flush=True)
                running = 0.0
        val_pred = predict(model, val_loader, device)
        val_m = classification_metrics(val["label"].tolist(), val_pred)
        print(f"epoch {epoch} val macro-F1 {val_m['macro_f1']:.4f}", flush=True)
        history.append({"epoch": epoch, "val_metrics": val_m})
        if val_m["macro_f1"] > best_val:
            best_val = val_m["macro_f1"]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    test_pred = predict(model, test_loader, device)
    sub_pred = predict(model, sub_loader, device)
    test_m = classification_metrics(test["label"].tolist(), test_pred)
    test_m["bootstrap_ci_macro_f1"] = bootstrap_ci(test["label"].tolist(), test_pred)
    sub_m = classification_metrics(llm_sub["label"].tolist(), sub_pred)
    sub_m["bootstrap_ci_macro_f1"] = bootstrap_ci(llm_sub["label"].tolist(), sub_pred)

    out = {
        "model": MODEL_NAME, "device": "cpu", "train_sample": int(len(train)),
        "epochs": args.epochs, "batch": args.batch, "lr": args.lr, "max_len": args.max_len,
        "train_seconds": round(time.time() - t_start, 1),
        "history": history, "test": test_m, "test_llm_2000": sub_m,
    }
    with open(RESULTS / "exp_bert.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    pd.DataFrame({"id": test["id"], "label": test["label"], "pred": test_pred}).to_csv(
        RESULTS / "pred_bert_test.csv", index=False)
    pd.DataFrame({"id": llm_sub["id"], "label": llm_sub["label"], "pred": sub_pred}).to_csv(
        RESULTS / "pred_bert_test_llm_2000.csv", index=False)
    model.save_pretrained(RESULTS / "models" / "bert-base-chinese-sentiment")
    tokenizer.save_pretrained(RESULTS / "models" / "bert-base-chinese-sentiment")
    print("test macro-F1", round(test_m["macro_f1"], 4),
          "| 2k subset macro-F1", round(sub_m["macro_f1"], 4))


if __name__ == "__main__":
    main()
