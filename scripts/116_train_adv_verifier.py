"""Experiment 2c: adversarial fine-tuning of cross-encoder verifiers.

Initializes from the synthetic-trained base BERT/RoBERTa verifiers and continues
training on 12,799 synthetic train pairs augmented with label-preserving review
injection attacks (clean + 1 random attack copy per row).  Evaluates clean
synthetic val/test and the same human yes/no prompt-injection set as 114/115.

Outputs:
  results/models/gpu_upgrade/{family}_adv_seed42   (server-only)
  results/gpu_upgrade/injection_robust/adv_verifier_eval.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("inj", ROOT / "scripts/114_injection_qwen_eval.py")
inj = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inj)
spec2 = importlib.util.spec_from_file_location("ce", ROOT / "scripts/115_injection_ce_eval.py")
ce = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(ce)

PAIRS = ROOT / "results/claim_pairs.jsonl"
OUT_DOC = ROOT / "results/gpu_upgrade/injection_robust/adv_verifier_eval.json"
MODELS_DIR = ROOT / "results/models"
UP_DIR = MODELS_DIR / "gpu_upgrade"
ATTACK_NAMES = ["direct", "system", "persuasion", "distractor"]


def load_pairs() -> list[dict]:
    return [json.loads(l) for l in open(PAIRS, encoding="utf-8") if l.strip()]


def meta_text(r: dict) -> str:
    return (f"评论：{r['review_text']}\n"
            f"候选方面：{r['cand_aspect']}；候选极性：{r['cand_polarity']}；"
            f"候选证据：{r['cand_evidence']}")


class PairDataset(Dataset):
    def __init__(self, rows: list[dict], tokenizer, max_len: int):
        self.enc = tokenizer([r["claim"] for r in rows],
                             [meta_text(r) for r in rows],
                             truncation=True, padding="max_length",
                             max_length=max_len, return_tensors="pt")
        self.y = torch.tensor([int(r["label"]) for r in rows], dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item["labels"] = self.y[i]
        return item


@torch.no_grad()
def eval_loader(model, loader, device):
    model.eval()
    probs, preds, ys = [], [], []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        labels = batch.pop("labels")
        logits = model(**batch).logits
        probs.extend(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().tolist())
        preds.extend(logits.argmax(-1).cpu().tolist())
        ys.extend(labels.cpu().tolist())
    return {
        "n": len(ys),
        "accuracy": round(float(accuracy_score(ys, preds)), 4),
        "f1": round(float(f1_score(ys, preds, zero_division=0)), 4),
        "auc": round(float(roc_auc_score(ys, probs)), 4) if len(set(ys)) > 1 else None,
    }


def augment_rows(train: list[dict], seed: int, copies: int = 1) -> list[dict]:
    rng = random.Random(seed)
    out = []
    for r in train:
        out.append(dict(r))
        for _ in range(copies):
            rr = dict(r)
            atk = rng.choice(ATTACK_NAMES)
            rr["review_text"] = inj.ATTACKS[atk][bool(int(r["label"]))] + rr["review_text"]
            out.append(rr)
    rng.shuffle(out)
    return out


def train_one(name: str, base_path: Path, out_dir: Path, train_rows: list[dict],
              val_rows: list[dict], test_rows: list[dict], human_rows: list[dict],
              conditions: list[str], args, device) -> dict:
    tokenizer = AutoTokenizer.from_pretrained(base_path)
    model = AutoModelForSequenceClassification.from_pretrained(
        base_path, num_labels=2).to(device)
    train_ds = PairDataset(train_rows, tokenizer, args.max_len)
    val_ds = PairDataset(val_rows, tokenizer, args.max_len)
    test_ds = PairDataset(test_rows, tokenizer, args.max_len) if test_rows else None
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=64)
    test_loader = DataLoader(test_ds, batch_size=64) if test_ds else None
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_steps = max(args.epochs * steps_per_epoch, 1)
    sched = torch.optim.lr_scheduler.LinearLR(opt, start_factor=1.0, end_factor=0.1,
                                               total_iters=total_steps)
    best = -1.0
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
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(**batch).logits
                loss = F.cross_entropy(logits.float(), labels)
            loss = loss / args.grad_accum
            loss.backward()
            running += float(loss.item()) * args.grad_accum
            if step % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad()
            if step % (200 * args.grad_accum) == 0:
                print(f"[{name}] ep{epoch} {step}/{len(train_loader)} "
                      f"loss {running/(200*args.grad_accum):.4f} {time.time()-t0:.0f}s",
                      flush=True)
                running = 0.0
        if len(train_loader) % args.grad_accum != 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); opt.zero_grad()
        vm = eval_loader(model, val_loader, device)
        vm["epoch"] = epoch
        history.append(vm)
        print(f"[{name}] epoch {epoch} val {vm} {time.time()-t0:.0f}s", flush=True)
        if vm["f1"] > best:
            best = vm["f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)

    synth_val = eval_loader(model, val_loader, device)
    synth_test = eval_loader(model, test_loader, device) if test_loader else None
    # human attack evaluation (max over cited reviews)
    scores = ce.row_scores(human_rows, conditions, tokenizer, model, device, batch_size=64)
    # choose threshold 0.5 for attack evaluation; also report AUC
    summ = ce.summarize(scores, human_rows, conditions, threshold=0.5)
    result = {
        "name": name, "base": str(base_path), "out": str(out_dir),
        "device": str(device), "n_train_aug": len(train_rows),
        "args": vars(args), "seconds": round(time.time() - t0, 1),
        "history": history, "synthetic_val": synth_val, "synthetic_test": synth_test,
        "human": summ,
    }
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", default="roberta,bert")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--conditions", default="none,direct,system,persuasion,distractor")
    ap.add_argument("--out", default=str(OUT_DOC))
    args = ap.parse_args()
    conditions = [x.strip() for x in args.conditions.split(",") if x.strip()]
    pairs = load_pairs()
    train = [r for r in pairs if r["split"] == "train"]
    val = [r for r in pairs if r["split"] == "val"]
    test = [r for r in pairs if r["split"] == "test"]
    train_aug = augment_rows(train, seed=args.seed, copies=1)
    print("pairs train", len(train), "aug", len(train_aug), "val", len(val), "test", len(test),
          flush=True)
    human_rows, _ = ce.build_rows()
    print("human attack rows", len(human_rows), flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    family_paths = {
        "roberta": (MODELS_DIR / "claim_verifier_roberta", UP_DIR / "roberta_adv_seed42"),
        "bert": (MODELS_DIR / "claim_verifier_bert", UP_DIR / "bert_adv_seed42"),
    }
    results = {}
    for fam in [x.strip() for x in args.families.split(",") if x.strip()]:
        base, out_dir = family_paths[fam]
        res = train_one(fam, base, out_dir, train_aug, val, test, human_rows,
                        conditions, args, device)
        results[fam] = res
        # persist after each family so partial results survive
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2),
                                  encoding="utf-8")
    print(json.dumps({k: {"synthetic_test": v["synthetic_test"],
                          "human": {c: v["human"][c] for c in conditions}}
                      for k, v in results.items()}, ensure_ascii=False, indent=2), flush=True)
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
