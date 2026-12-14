"""Train the GPU judge-robustness suite.

Jobs:
  * BERT-base / RoBERTa-base, 3 seeds each (seed variance)
  * Chinese RoBERTa-large, 2 seeds (model scale)
  * BERT/RoBERTa with hard-negative upweighting (method upgrade)

All models train on synthetic ``claim_pairs.jsonl`` only.  The real 169 report
claims are held out and used only for evaluation.

Usage (on the server, vLLM stopped):
  python scripts/81_train_judge_suite.py
  python scripts/81_train_judge_suite.py --only bert_seed42,roberta_large_seed42
  python scripts/81_train_judge_suite.py --resume
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/gpu_upgrade"
MODELS = ROOT / "results/models/gpu_upgrade"
TRAIN = ROOT / "scripts/38_train_claim_verifier.py"
HARDNEG = OUT / "claim_pairs_hardneg.jsonl"

BERT = "bert-base-chinese"
ROBERTA = "hfl/chinese-roberta-wwm-ext"
LARGE = "hfl/chinese-roberta-wwm-ext-large"


def job(name: str, model: str, seed: int, batch: int, grad_accum: int,
        lr: float, grad_checkpoint: bool = False, pairs: str | None = None,
        epochs: int = 2, max_len: int = 384) -> dict:
    return {
        "name": name, "model": model, "seed": seed, "batch": batch,
        "grad_accum": grad_accum, "lr": lr, "grad_checkpoint": grad_checkpoint,
        "pairs": pairs or str(ROOT / "results/claim_pairs.jsonl"),
        "epochs": epochs, "max_len": max_len,
        "out": str(MODELS / name),
    }


JOBS = [
    # seed variance: base models
    job("bert_seed42", BERT, 42, 32, 1, 2e-5),
    job("bert_seed43", BERT, 43, 32, 1, 2e-5),
    job("bert_seed44", BERT, 44, 32, 1, 2e-5),
    job("roberta_seed42", ROBERTA, 42, 32, 1, 2e-5),
    job("roberta_seed43", ROBERTA, 43, 32, 1, 2e-5),
    job("roberta_seed44", ROBERTA, 44, 32, 1, 2e-5),
    # model scale
    job("roberta_large_seed42", LARGE, 42, 8, 4, 1e-5, True),
    job("roberta_large_seed43", LARGE, 43, 8, 4, 1e-5, True),
    # hard-negative mining (same architecture, weighted train split)
    job("bert_hardneg_seed42", BERT, 42, 32, 1, 2e-5, pairs=str(HARDNEG)),
    job("roberta_hardneg_seed42", ROBERTA, 42, 32, 1, 2e-5, pairs=str(HARDNEG)),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma-separated job names")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--epochs", type=int, default=0, help="override epochs")
    args = ap.parse_args()

    selected = set(x.strip() for x in args.only.split(",") if x.strip())
    OUT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT / "train_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}

    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    env.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    env["TOKENIZERS_PARALLELISM"] = "false"

    for cfg in JOBS:
        name = cfg["name"]
        if selected and name not in selected:
            continue
        if args.resume and (Path(cfg["out"]) / "metrics.json").exists():
            print(f"[skip] {name} (metrics.json exists)", flush=True)
            manifest[name] = {**cfg, "status": "skipped"}
            continue
        if name.endswith("hardneg_seed42") and not HARDNEG.exists():
            print(f"[skip] {name}: missing {HARDNEG}; run 80_mine_hard_negatives.py first",
                  flush=True)
            manifest[name] = {**cfg, "status": "missing_hardneg"}
            continue
        epochs = args.epochs or cfg["epochs"]
        cmd = [
            sys.executable, str(TRAIN),
            "--pairs", cfg["pairs"],
            "--model", cfg["model"],
            "--epochs", str(epochs),
            "--batch", str(cfg["batch"]),
            "--grad-accum", str(cfg["grad_accum"]),
            "--lr", str(cfg["lr"]),
            "--max-len", str(cfg["max_len"]),
            "--seed", str(cfg["seed"]),
            "--out", cfg["out"],
        ]
        if cfg["grad_checkpoint"]:
            cmd.append("--grad-checkpoint")
        log_path = OUT / f"train_{name}.log"
        print(f"[train] {name} -> {log_path}", flush=True)
        t0 = time.time()
        with open(log_path, "w", encoding="utf-8") as log:
            proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log,
                                  stderr=subprocess.STDOUT)
        status = "ok" if proc.returncode == 0 else f"failed:{proc.returncode}"
        manifest[name] = {**cfg, "status": status,
                          "seconds": round(time.time() - t0, 1),
                          "log": str(log_path)}
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                 encoding="utf-8")
        print(f"[{status}] {name} {manifest[name]['seconds']}s", flush=True)

    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    print("wrote", manifest_path)


if __name__ == "__main__":
    main()
