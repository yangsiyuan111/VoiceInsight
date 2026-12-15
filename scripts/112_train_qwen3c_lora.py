"""Experiment 1: 3C-Qwen3-LoRA — ordinal partial-aware judge trained with QLoRA.

Training:
  Stage 1 : synthetic claim-review pairs (binary support) -> 3-class ordinal head
            (CORAL-style 2 threshold logits; binary pairs use no/yes).
  Stage 2 : human audit A (50 claims x 5 versions, no/partial/yes), claim-level
            5-fold OOF for A and train-on-all-A -> external test on audit B.

The model is Qwen3-8B with 4-bit QLoRA (nf4) and a sequence-classification head
(2 threshold logits).  Loss is the ordinal BCE over [y>=1, y>=2].

Outputs (under results/gpu_upgrade/lora_judge/):
  lora_judge_eval.json      metrics + per-row probabilities
  stage1_metrics.json       synthetic val/test metrics
  lora_judge.log            training log (server-side)
  adapters/                 LoRA adapters (server-only; ignored by git)
"""
from __future__ import annotations

import argparse
import csv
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
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score
from sklearn.model_selection import GroupKFold
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, PeftModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("pj", ROOT / "scripts/88_train_partial_judge.py")
pj = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pj)

OUT_DIR = ROOT / "results/gpu_upgrade/lora_judge"
OUT = OUT_DIR / "lora_judge_eval.json"
STAGE1_JSON = OUT_DIR / "stage1_metrics.json"
CLAIMS = ROOT / "research/cra_pilot/data/claims.jsonl"
HUMAN_A = ROOT / "research/cra_pilot/data/human_audit.csv"
HUMAN_B = ROOT / "research/cra_pilot/data/human_audit_b.csv"
PAIRS = ROOT / "results/claim_pairs.jsonl"
MODEL_DEFAULT = "/home/jsjb/data/models/Qwen3-8B"

LABELS = {"no": 0, "partial": 1, "yes": 2}
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj",
                  "gate_proj", "up_proj", "down_proj"]


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def load_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def build_human_rows(path: Path) -> list[dict]:
    claims = {int(c["claim_id"]): c for c in load_jsonl(CLAIMS)}
    for c in claims.values():
        c["pool_by_id"] = {str(e["review_id"]): e for e in c.get("pool", [])}
    rows = []
    for r in load_csv(path):
        cid = int(r["claim_id"])
        pool = claims[cid]["pool_by_id"]
        cited = [x for x in (r.get("cited_ids") or "").split("|") if x and x in pool]
        parts = []
        for rid in cited:
            e = pool[rid]
            parts.append(
                f"[{rid}] 评论：{e.get('text', '')}；方面：{e.get('aspect', '')}；"
                f"极性：{e.get('polarity', '')}；证据：{e.get('evidence', '')}")
        text = "\n".join(parts) if parts else "（无有效引用）"
        rows.append({
            "claim_id": cid, "version": r["version"], "claim": r["claim"],
            "text": text, "prompt": make_prompt(r["claim"], text),
            "label": LABELS[(r.get("human_support") or "").strip().lower()],
            "human": (r.get("human_support") or "").strip().lower(),
        })
    return rows


def synth_text(p: dict) -> str:
    return (f"[{p.get('review_id', '')}] 评论：{p.get('review_text', '')}；"
            f"方面：{p.get('cand_aspect', '')}；极性：{p.get('cand_polarity', '')}；"
            f"证据：{p.get('cand_evidence', '')}")


def build_synth(max_train: int = 0, seed: int = 42):
    pairs = load_jsonl(PAIRS)
    train = [r for r in pairs if r.get("split") == "train"]
    val = [r for r in pairs if r.get("split") == "val"]
    test = [r for r in pairs if r.get("split") == "test"]
    if max_train and len(train) > max_train:
        rng = random.Random(seed)
        pos = [r for r in train if int(r["label"]) == 1]
        neg = [r for r in train if int(r["label"]) == 0]
        rng.shuffle(pos); rng.shuffle(neg)
        # keep the original positive share while capping total
        p_share = len(pos) / max(len(train), 1)
        n_pos = int(round(max_train * p_share))
        n_neg = max_train - n_pos
        train = pos[:n_pos] + neg[:n_neg]
        rng.shuffle(train)
    def conv(rows):
        return [{
            "prompt": make_prompt(r["claim"], synth_text(r)),
            "label": 2 if int(r["label"]) == 1 else 0,
            "claim": r["claim"], "text": synth_text(r),
            "binary": int(r["label"]),
        } for r in rows]
    return conv(train), conv(val), conv(test)


def make_prompt(claim: str, text: str) -> str:
    return (
        "你是一个严格的证据归因审核员。判断 claim 是否被引用评论直接支持。"
        "支持程度分为：yes（完全支持，claim 的方面、极性和强度/范围都被引用评论直接支持）、"
        "partial（部分支持：方面和极性一致，但强度/范围/完整性只被部分支持）、"
        "no（不支持：方面/极性不一致，或没有有效支持）。\n\n"
        f"claim：{claim}\n\n引用评论：\n{text}\n\n支持程度："
    )


def seed_all(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class EncodedDataset(Dataset):
    def __init__(self, rows: list[dict], tokenizer, max_len: int):
        self.items = []
        for r in rows:
            ids = tokenizer(r["prompt"], truncation=True, max_length=max_len,
                            add_special_tokens=True)["input_ids"]
            self.items.append({"input_ids": ids, "label": int(r["label"])})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def make_collate(pad_id: int):
    def collate(batch):
        maxlen = max(len(x["input_ids"]) for x in batch)
        input_ids = torch.full((len(batch), maxlen), pad_id, dtype=torch.long)
        attn = torch.zeros((len(batch), maxlen), dtype=torch.long)
        labels = torch.tensor([x["label"] for x in batch], dtype=torch.long)
        for i, x in enumerate(batch):
            ids = torch.tensor(x["input_ids"], dtype=torch.long)
            input_ids[i, : len(ids)] = ids
            attn[i, : len(ids)] = 1
        return {"input_ids": input_ids, "attention_mask": attn, "labels": labels}
    return collate


def coral_probs(logits: torch.Tensor) -> torch.Tensor:
    """Map 2 threshold logits to 3-class probabilities [no, partial, yes]."""
    s = torch.sigmoid(logits.float())
    s0 = s[:, 0]
    s1 = torch.minimum(s[:, 1], s0)
    p0 = 1.0 - s0
    p1 = (s0 - s1).clamp_min(0.0)
    p2 = s1.clamp_min(0.0)
    return torch.stack([p0, p1, p2], dim=1)


def coral_loss(logits: torch.Tensor, labels: torch.Tensor,
               weights: torch.Tensor | None = None) -> torch.Tensor:
    targets = torch.stack([(labels >= 1).float(), (labels >= 2).float()], dim=1)
    per = F.binary_cross_entropy_with_logits(logits.float(), targets, reduction="none")
    per = per.mean(dim=1)
    if weights is not None:
        per = per * weights
        return per.sum() / weights.sum().clamp_min(1e-6)
    return per.mean()


@torch.no_grad()
def predict_probs(model, rows: list[dict], tokenizer, device, max_len: int,
                  batch_size: int = 8) -> np.ndarray:
    model.eval()
    ds = EncodedDataset(rows, tokenizer, max_len)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        collate_fn=make_collate(tokenizer.pad_token_id))
    outs = []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        batch.pop("labels", None)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(**batch).logits
        outs.append(coral_probs(logits).cpu())
    return torch.cat(outs, dim=0).numpy() if outs else np.zeros((0, 3))


def binary_metrics(probs: np.ndarray, labels_bin: list[int]) -> dict:
    # probs are 3-class; binary prediction = argmax >= 1? Use P(yes)+0.5*partial?
    # For synthetic val/test use argmax over [no, yes] mapped: P(yes) vs P(no)+...
    p = probs[:, 2] + 0.5 * probs[:, 1]
    pred = (p >= 0.5).astype(int)
    y = np.asarray(labels_bin, dtype=int)
    return {
        "n": int(len(y)),
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "f1": round(float(f1_score(y, pred, zero_division=0)), 4),
        "auc": round(float(roc_auc_score(y, p)), 4) if len(set(y.tolist())) > 1 else None,
    }


def build_model(model_path: str, tokenizer, lora_r: int, lora_alpha: int,
                lora_dropout: float):
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path, num_labels=2, quantization_config=bnb,
        device_map={"": 0},
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    try:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except Exception:
        pass
    cfg = LoraConfig(
        r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
        target_modules=TARGET_MODULES, bias="none",
        task_type="SEQ_CLS", modules_to_save=["score"],
    )
    model = get_peft_model(model, cfg)
    return model


def train_epochs(model, rows: list[dict], tokenizer, device, max_len: int,
                 epochs: int, batch_size: int, grad_accum: int, lr: float,
                 class_weights: bool = True, seed: int = 42, tag: str = "") -> None:
    seed_all(seed)
    ds = EncodedDataset(rows, tokenizer, max_len)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True,
                        collate_fn=make_collate(tokenizer.pad_token_id))
    if class_weights:
        counts = Counter(r["label"] for r in rows)
        w_by_class = {c: len(rows) / (3.0 * max(counts.get(c, 0), 1)) for c in range(3)}
    else:
        w_by_class = None
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=lr, weight_decay=0.01)
    total_steps = max(epochs * math.ceil(len(loader) / grad_accum), 1)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)
    model.train()
    t0 = time.time()
    for ep in range(1, epochs + 1):
        running = 0.0
        nrun = 0
        opt.zero_grad()
        for step, batch in enumerate(loader, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch.pop("labels")
            w = None
            if w_by_class is not None:
                w = torch.tensor([w_by_class[int(y)] for y in labels.cpu().tolist()],
                                 dtype=torch.float, device=device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(**batch).logits
                loss = coral_loss(logits, labels, w) / grad_accum
            loss.backward()
            running += float(loss.item()) * grad_accum
            nrun += 1
            if step % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step(); sched.step(); opt.zero_grad()
            if step % max(1, len(loader) // 4) == 0:
                print(f"[{tag}] ep{ep} {step}/{len(loader)} loss {running/max(nrun,1):.4f} "
                      f"{time.time()-t0:.0f}s", flush=True)
                running = 0.0; nrun = 0
        if len(loader) % grad_accum != 0:
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step(); opt.zero_grad()
        print(f"[{tag}] epoch {ep} done in {time.time()-t0:.0f}s", flush=True)


def trainable_state(model) -> dict:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            if ("lora" in k.lower() or "score" in k.lower()) and v.numel() < 50000000}


def load_state(model, state: dict) -> None:
    with torch.no_grad():
        for k, v in model.state_dict().items():
            if k in state and v.shape == state[k].shape:
                v.copy_(state[k].to(v.device))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_DEFAULT)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--max-synth-train", type=int, default=0)
    ap.add_argument("--synth-epochs", type=int, default=1)
    ap.add_argument("--synth-batch", type=int, default=4)
    ap.add_argument("--synth-grad-accum", type=int, default=2)
    ap.add_argument("--synth-lr", type=float, default=2e-4)
    ap.add_argument("--human-epochs", type=int, default=4)
    ap.add_argument("--human-batch", type=int, default=4)
    ap.add_argument("--human-grad-accum", type=int, default=2)
    ap.add_argument("--human-lr", type=float, default=1e-4)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seeds", default="42,43")
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--lora-alpha", type=int, default=16)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--skip-stage1", action="store_true")
    ap.add_argument("--stage1-adapter", default="")
    ap.add_argument("--quick", action="store_true", help="small debug run")
    args = ap.parse_args()

    if args.quick:
        args.max_synth_train = args.max_synth_train or 200
        args.synth_epochs = 1
        args.human_epochs = 1
        args.folds = 2
        args.seeds = "42"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "adapters").mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", device, "torch", torch.__version__, flush=True)
    model_path = args.model
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print("pad_token", tokenizer.pad_token, tokenizer.pad_token_id, flush=True)

    a_rows = build_human_rows(HUMAN_A)
    b_rows = build_human_rows(HUMAN_B)
    print(f"A={len(a_rows)} B={len(b_rows)} overlap={len({r['claim_id'] for r in a_rows}&{r['claim_id'] for r in b_rows})}",
          flush=True)

    t_start = time.time()
    model = build_model(model_path, tokenizer, args.lora_r, args.lora_alpha, args.lora_dropout)
    model.print_trainable_parameters()

    stage1_metrics = {}
    if args.stage1_adapter:
        print("loading stage1 adapter from", args.stage1_adapter, flush=True)
        # reload adapter over the freshly wrapped model
        sd = PeftModel.from_pretrained(model, args.stage1_adapter, is_trainable=True)
        model = sd
    elif not args.skip_stage1:
        tr, va, te = build_synth(args.max_synth_train, seed=42)
        print(f"synthetic train/val/test = {len(tr)}/{len(va)}/{len(te)} "
              f"train dist={Counter(r['label'] for r in tr)}", flush=True)
        train_epochs(model, tr, tokenizer, device, args.max_len,
                     args.synth_epochs, args.synth_batch, args.synth_grad_accum,
                     args.synth_lr, class_weights=True, seed=42, tag="synth")
        pv = predict_probs(model, va, tokenizer, device, args.max_len)
        pt = predict_probs(model, te, tokenizer, device, args.max_len) if te else np.zeros((0, 3))
        stage1_metrics = {
            "n_train": len(tr), "n_val": len(va), "n_test": len(te),
            "val": binary_metrics(pv, [r["binary"] for r in va]),
            "test": binary_metrics(pt, [r["binary"] for r in te]) if te else None,
        }
        STAGE1_JSON.write_text(json.dumps(stage1_metrics, ensure_ascii=False, indent=2),
                               encoding="utf-8")
        print("stage1 metrics", json.dumps(stage1_metrics, ensure_ascii=False), flush=True)
        # Save stage1 adapter.
        s1_dir = OUT_DIR / "adapters/stage1"
        s1_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(s1_dir)
        print("saved stage1 adapter", s1_dir, flush=True)

    # snapshot stage1 trainable weights for resetting between folds
    base_state = trainable_state(model)
    print("trainable state keys", len(base_state), flush=True)

    labels_a = np.array([r["label"] for r in a_rows])
    groups_a = np.array([r["claim_id"] for r in a_rows])
    labels_b = np.array([r["label"] for r in b_rows])
    groups_b = np.array([r["claim_id"] for r in b_rows])
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    splits = list(GroupKFold(n_splits=args.folds).split(a_rows, labels_a, groups_a))
    oof_by_seed = {s: np.zeros((len(a_rows), 3)) for s in seeds}
    b_by_seed = {s: np.zeros((len(b_rows), 3)) for s in seeds}

    for si, seed in enumerate(seeds, 1):
        print(f"=== seed {seed} ({si}/{len(seeds)}) ===", flush=True)
        for fi, (tr_idx, te_idx) in enumerate(splits, 1):
            load_state(model, base_state)
            tr_rows = [a_rows[i] for i in tr_idx]
            te_rows = [a_rows[i] for i in te_idx]
            train_epochs(model, tr_rows, tokenizer, device, args.max_len,
                         args.human_epochs, args.human_batch, args.human_grad_accum,
                         args.human_lr, class_weights=True, seed=seed,
                         tag=f"s{seed}-fold{fi}")
            p = predict_probs(model, te_rows, tokenizer, device, args.max_len)
            oof_by_seed[seed][te_idx] = p
            print(f"[s{seed}] fold {fi}/{len(splits)} done, "
                  f"acc={accuracy_score([r['label'] for r in te_rows], p.argmax(1)):.3f}",
                  flush=True)
        # train on all A -> external B
        load_state(model, base_state)
        train_epochs(model, a_rows, tokenizer, device, args.max_len,
                     args.human_epochs, args.human_batch, args.human_grad_accum,
                     args.human_lr, class_weights=True, seed=seed,
                     tag=f"s{seed}-allA")
        b_by_seed[seed] = predict_probs(model, b_rows, tokenizer, device, args.max_len)
        print(f"[s{seed}] B external done", flush=True)
        # save final adapter for this seed (server-only)
        try:
            model.save_pretrained(OUT_DIR / f"adapters/final_seed{seed}")
        except Exception as exc:
            print("adapter save failed:", exc, flush=True)

    oof = np.mean([oof_by_seed[s] for s in seeds], axis=0)
    b_probs = np.mean([b_by_seed[s] for s in seeds], axis=0)

    results = {
        "meta": {
            "model": model_path, "lora_r": args.lora_r, "lora_alpha": args.lora_alpha,
            "max_len": args.max_len, "synth_train": args.max_synth_train,
            "synth_epochs": args.synth_epochs, "human_epochs": args.human_epochs,
            "human_lr": args.human_lr, "seeds": seeds, "folds": args.folds,
            "n_A": len(a_rows), "n_B": len(b_rows),
            "note": "Stage1: synthetic binary; Stage2: human A 3-class ordinal CORAL; B external.",
        },
        "stage1": stage1_metrics,
        "A_oof_metrics": pj.metrics(oof, labels_a),
        "A_oof_bootstrap": pj.bootstrap(oof, labels_a, groups_a),
        "B_external_metrics": pj.metrics(b_probs, labels_b),
        "B_external_bootstrap": pj.bootstrap(b_probs, labels_b, groups_b),
        "A_oof_rows": [
            {"claim_id": int(a_rows[i]["claim_id"]), "version": a_rows[i]["version"],
             "label": int(labels_a[i]), "human": a_rows[i]["human"],
             "probs": [round(float(x), 6) for x in oof[i]]}
            for i in range(len(a_rows))
        ],
        "B_rows": [
            {"claim_id": int(b_rows[i]["claim_id"]), "version": b_rows[i]["version"],
             "label": int(labels_b[i]), "human": b_rows[i]["human"],
             "probs": [round(float(x), 6) for x in b_probs[i]]}
            for i in range(len(b_rows))
        ],
        "elapsed_seconds": round(time.time() - t_start, 1),
    }
    Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2),
                              encoding="utf-8")
    print("A OOF", json.dumps(results["A_oof_metrics"], ensure_ascii=False), flush=True)
    print("B external", json.dumps(results["B_external_metrics"], ensure_ascii=False), flush=True)
    print("wrote", args.out, "in", results["elapsed_seconds"], "s", flush=True)


if __name__ == "__main__":
    main()
