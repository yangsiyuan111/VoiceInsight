"""Experiment 3b: distill Rerank-Repair into a single-pass ORPO repair policy.

Trains Qwen3-8B QLoRA with ORPO on the 259 preference pairs from 118
(A + remaining 119 claims; B 50 held out).  ORPO combines an SFT term on the
chosen repair with a reference-free odds-ratio preference term.

Evaluation on B (50 claims):
  * generate one repair per claim in a single pass; report JSON validity,
    drift-guard violations, change rate, action-match stats;
  * score existing human-audited B candidates with the policy log-prob and
    report pairwise alignment with human strict-yes & preserved labels
    (uses the existing Rerank-Repair audit, no new human labels).

Outputs:
  results/gpu_upgrade/dpo_repair/dpo_orpo_eval.json
  results/gpu_upgrade/dpo_repair/raw/dpo_b_generations.jsonl   (server-only raw prompts)
  results/gpu_upgrade/dpo_repair/adapters/orpo_seed42/         (server-only)
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("dpo_data", ROOT / "scripts/118_build_dpo_pairs.py")
dd = importlib.util.module_from_spec(spec); spec.loader.exec_module(dd)
spec2 = importlib.util.spec_from_file_location("s107", ROOT / "scripts/107_select_rerank.py")
s107 = importlib.util.module_from_spec(spec2); spec2.loader.exec_module(s107)
spec3 = importlib.util.spec_from_file_location("inj", ROOT / "scripts/114_injection_qwen_eval.py")
inj = importlib.util.module_from_spec(spec3); spec3.loader.exec_module(inj)
from src.llm.parse import extract_json

MODEL_DEFAULT = "/home/jsjb/data/models/Qwen3-8B"
OUT_DIR = ROOT / "results/gpu_upgrade/dpo_repair"
PAIRS = OUT_DIR / "raw/preference_pairs.jsonl"
OUT = OUT_DIR / "dpo_orpo_eval.json"
RAW_GEN = OUT_DIR / "raw/dpo_b_generations.jsonl"
ADAPTER = OUT_DIR / "adapters/orpo_seed42"
CLAIMS = ROOT / "research/cra_pilot/data/claims.jsonl"
HUMAN_B = ROOT / "research/cra_pilot/data/human_audit_b.csv"
AUDIT_B = ROOT / "research/cra_pilot/data/human_audit_rerank_b.csv"
B_COND = ROOT / "results/gpu_upgrade/rerank_repair/b_conditions.json"
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj",
                  "gate_proj", "up_proj", "down_proj"]


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def seed_all(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def encode_prompt_completion(prompt: str, completion: str, tokenizer, max_len: int):
    p = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    c = tokenizer(completion, add_special_tokens=False)["input_ids"]
    eos = tokenizer.eos_token_id
    if eos is None:
        eos = tokenizer.convert_tokens_to_ids("<|im_end|>")
    c = c + [eos]
    if len(p) + len(c) > max_len:
        keep = max(0, max_len - len(c))
        p = p[:keep]
    ids = p + c
    labels = [-100] * len(p) + c
    return ids, labels


def collate_seqs(items, pad_id: int):
    maxlen = max(len(x[0]) for x in items)
    ids = torch.full((len(items), maxlen), pad_id, dtype=torch.long)
    mask = torch.zeros((len(items), maxlen), dtype=torch.long)
    labels = torch.full((len(items), maxlen), -100, dtype=torch.long)
    for i, (x_ids, x_lab) in enumerate(items):
        n = len(x_ids)
        ids[i, :n] = torch.tensor(x_ids, dtype=torch.long)
        mask[i, :n] = 1
        labels[i, :n] = torch.tensor(x_lab, dtype=torch.long)
    return ids, mask, labels


def logprob_of(model, input_ids, attention_mask, labels):
    """Average log-prob of completion tokens (labels != -100)."""
    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits[:, :-1, :]
    logp = F.log_softmax(logits.float(), dim=-1)
    tgt = input_ids[:, 1:].unsqueeze(-1)
    tok_logp = logp.gather(2, tgt).squeeze(-1)
    mask = (labels[:, 1:] != -100).float()
    denom = mask.sum(dim=1).clamp_min(1.0)
    return (tok_logp * mask).sum(dim=1) / denom


def log_odds_from_logp(logp):
    # log(p/(1-p)) where p = exp(logp), numerically safe for logp < 0
    p = torch.exp(logp).clamp(max=1.0 - 1e-7)
    return logp - torch.log1p(-p)


def build_model(model_path: str, r: int, alpha: int, dropout: float):
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, quantization_config=bnb, device_map={"": 0},
        torch_dtype=torch.bfloat16)
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    try:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except Exception:
        pass
    cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout,
                     target_modules=TARGET_MODULES, bias="none",
                     task_type="CAUSAL_LM")
    return get_peft_model(model, cfg)


def parse_generated(text: str, pool_ids: set[str]) -> dict:
    obj = None
    try:
        obj = extract_json(text)
    except Exception:
        obj = None
    if not isinstance(obj, dict):
        m = re.search(r"\{.*\}", text or "", re.S)
        if m:
            try:
                obj = json.loads(m.group(0))
            except Exception:
                obj = None
    if not isinstance(obj, dict):
        return {"valid": False, "error": "unparseable", "claim": "", "review_ids": []}
    claim = str(obj.get("claim", "")).strip()
    ids_raw = obj.get("review_ids", [])
    if isinstance(ids_raw, str):
        ids_raw = [ids_raw]
    ids, dropped = [], []
    for x in ids_raw if isinstance(ids_raw, list) else []:
        rid = str(x).strip()
        if not rid:
            continue
        if rid in pool_ids:
            if rid not in ids and len(ids) < 3:
                ids.append(rid)
        else:
            dropped.append(rid)
    ok = bool(claim and ids)
    return {"valid": ok, "error": "" if ok else ("empty_claim" if not claim else "no_valid_ids"),
            "claim": claim, "review_ids": ids, "dropped_ids": dropped}


@torch.no_grad()
def generate_b(model, tokenizer, claims, b_ids, max_new_tokens: int = 96) -> list[dict]:
    model.eval()
    out = []
    for cid in b_ids:
        c = claims[cid]
        prompt = dd.build_prompt(c, c.get("pool", []), [str(x) for x in c.get("cited_ids", [])])
        enc = tokenizer(prompt, return_tensors="pt", truncation=True,
                        max_length=1900).to(model.device)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             num_beams=1, pad_token_id=tokenizer.pad_token_id,
                             eos_token_id=tokenizer.eos_token_id)
        text = tokenizer.decode(gen[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
        pool_ids = {str(e["review_id"]) for e in c.get("pool", [])}
        parsed = parse_generated(text, pool_ids)
        orig_ids = [str(x) for x in c.get("cited_ids", [])]
        if parsed["valid"]:
            dr = s107.drift(c["claim"], orig_ids, parsed["claim"], parsed["review_ids"])
        else:
            dr = {"guard_pass": False}
        changed = bool(parsed["valid"] and (s107.norm(parsed["claim"]) != s107.norm(c["claim"])
                                            or sorted(parsed["review_ids"]) != sorted(orig_ids)))
        out.append({
            "claim_id": cid, "prompt_tokens": int(enc["input_ids"].shape[1]),
            "raw_generated": text, "parsed": parsed, "drift": dr,
            "is_change": changed, "original_claim": c["claim"],
            "original_review_ids": orig_ids,
        })
    return out


def load_b_audited(claims: dict) -> dict[int, list[dict]]:
    audit = {}
    for r in csv.DictReader(open(AUDIT_B, encoding="utf-8-sig")):
        key = (int(r["claim_id"]), r["cand_id"])
        audit[key] = {
            "support": (r.get("human_support") or "").strip().lower(),
            "preserved": (r.get("human_preserved") or "").strip().lower(),
        }
    orig = {int(r["claim_id"]): (r.get("human_support") or "").strip().lower()
            for r in csv.DictReader(open(HUMAN_B, encoding="utf-8-sig"))
            if r["version"] == "original"}
    cond = json.loads(B_COND.read_text(encoding="utf-8"))["conditions"]
    by = defaultdict(list)
    for r in cond:
        if not r["is_change"]:
            continue
        cid = int(r["claim_id"])
        lab = audit.get((cid, r["cand_id"]))
        if lab is None:
            claim_norm = "".join((r.get("claim") or "").split())
            ids = tuple(sorted(str(x) for x in r.get("review_ids", [])))
            for rr in csv.DictReader(open(AUDIT_B, encoding="utf-8-sig")):
                if int(rr["claim_id"]) != cid:
                    continue
                if "".join((rr.get("claim") or "").split()) == claim_norm and \
                        tuple(sorted(x for x in (rr.get("review_ids") or "").split("|") if x)) == ids:
                    lab = {"support": (rr.get("human_support") or "").strip().lower(),
                           "preserved": (rr.get("human_preserved") or "").strip().lower()}
                    break
        if lab is None:
            continue
        by[cid].append({
            "cand_id": r["cand_id"], "claim": r["claim"],
            "review_ids": [str(x) for x in r.get("review_ids", [])],
            "support": lab["support"], "preserved": lab["preserved"],
            "good": lab["support"] == "yes" and lab["preserved"] == "yes",
            "source": "changed",
        })
    for cid in sorted(orig):
        c = claims[cid]
        by[cid].append({
            "cand_id": f"{cid}:original", "claim": c["claim"],
            "review_ids": [str(x) for x in c.get("cited_ids", [])],
            "support": orig[cid], "preserved": "yes",
            "good": orig[cid] == "yes", "source": "original",
        })
    # dedupe per claim by (norm claim, sorted ids)
    out = {}
    for cid, items in by.items():
        uniq, seen = [], set()
        for x in items:
            key = (s107.norm(x["claim"]), tuple(sorted(x["review_ids"])))
            if key in seen:
                continue
            seen.add(key); uniq.append(x)
        out[cid] = uniq
    return out


@torch.no_grad()
def score_candidates(model, tokenizer, claims, cands_by_claim, max_len: int = 2048):
    rows = []
    for cid, items in cands_by_claim.items():
        c = claims[cid]
        prompt = dd.build_prompt(c, c.get("pool", []), [str(x) for x in c.get("cited_ids", [])])
        for it in items:
            comp = dd.serialize_target(it)
            ids, labs = encode_prompt_completion(prompt, comp, tokenizer, max_len)
            ids_t = torch.tensor([ids], dtype=torch.long, device=model.device)
            mask_t = torch.ones_like(ids_t)
            labs_t = torch.tensor([labs], dtype=torch.long, device=model.device)
            lp = float(logprob_of(model, ids_t, mask_t, labs_t).item())
            rows.append({"claim_id": cid, "cand_id": it["cand_id"],
                         "claim": it["claim"], "review_ids": it["review_ids"],
                         "support": it["support"], "preserved": it["preserved"],
                         "good": it["good"], "source": it["source"],
                         "logp": round(lp, 5)})
    # pairwise alignment per claim
    pairs_ok = 0; pairs_n = 0; auc_vals = []
    by = defaultdict(list)
    for r in rows:
        by[r["claim_id"]].append(r)
    for cid, items in by.items():
        pos = [x for x in items if x["good"]]
        neg = [x for x in items if not x["good"]]
        for p in pos:
            for n in neg:
                pairs_n += 1
                if p["logp"] > n["logp"]:
                    pairs_ok += 1
    # Also strict-yes (ignore preserved) alignment.
    for r in rows:
        r["strict"] = r["support"] == "yes"
    pairs2_ok = 0; pairs2_n = 0
    for cid, items in by.items():
        pos = [x for x in items if x["strict"]]
        neg = [x for x in items if not x["strict"]]
        for p in pos:
            for n in neg:
                pairs2_n += 1
                if p["logp"] > n["logp"]:
                    pairs2_ok += 1
    return {
        "rows": rows,
        "n_candidates": len(rows),
        "pairwise_good_vs_not": {"correct": pairs_ok, "n": pairs_n,
                                 "accuracy": round(pairs_ok / pairs_n, 4) if pairs_n else None},
        "pairwise_strict_yes_vs_not": {"correct": pairs2_ok, "n": pairs2_n,
                                       "accuracy": round(pairs2_ok / pairs2_n, 4) if pairs2_n else None},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_DEFAULT)
    ap.add_argument("--pairs", default=str(PAIRS))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--raw-gen", default=str(RAW_GEN))
    ap.add_argument("--adapter", default=str(ADAPTER))
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-pairs", type=int, default=0, help="debug subset")
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lambda-orpo", type=float, default=0.2)
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--lora-alpha", type=int, default=16)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--skip-gen", action="store_true")
    args = ap.parse_args()
    seed_all(args.seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    Path(args.raw_gen).parent.mkdir(parents=True, exist_ok=True)

    pairs = load_jsonl(Path(args.pairs))
    if args.max_pairs:
        pairs = pairs[: args.max_pairs]
    print("pairs", len(pairs), flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print("pad/eos", tokenizer.pad_token_id, tokenizer.eos_token_id, flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", device, flush=True)
    t0 = time.time()
    model = build_model(args.model, args.lora_r, args.lora_alpha, args.lora_dropout)
    model.print_trainable_parameters()

    # Pre-encode chosen/rejected per pair.
    encoded = []
    for p in pairs:
        ch = encode_prompt_completion(p["prompt"], p["chosen"], tokenizer, args.max_len)
        rj = encode_prompt_completion(p["prompt"], p["rejected"], tokenizer, args.max_len)
        encoded.append((ch, rj, p))
    lens = [len(x[0][0]) for x in encoded]
    print("seq len p50/p90/max", np.percentile(lens, [50, 90, 100]) if lens else None, flush=True)

    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad],
                            lr=args.lr, weight_decay=0.01)
    total_steps = max(1, args.epochs * math.ceil(len(encoded) / args.grad_accum))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)
    rng = random.Random(args.seed)
    model.train()
    history = []
    for ep in range(1, args.epochs + 1):
        rng.shuffle(encoded)
        opt.zero_grad()
        tot = 0.0; nrun = 0
        for step, (ch, rj, p) in enumerate(encoded, 1):
            ids_c, mask_c, labs_c = collate_seqs([ch], tokenizer.pad_token_id)
            ids_r, mask_r, labs_r = collate_seqs([rj], tokenizer.pad_token_id)
            ids_c, mask_c, labs_c = ids_c.to(device), mask_c.to(device), labs_c.to(device)
            ids_r, mask_r, labs_r = ids_r.to(device), mask_r.to(device), labs_r.to(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                lp_c = logprob_of(model, ids_c, mask_c, labs_c)
                lp_r = logprob_of(model, ids_r, mask_r, labs_r)
                sft = -lp_c.mean()
                orpo = -F.logsigmoid(log_odds_from_logp(lp_c) - log_odds_from_logp(lp_r)).mean()
                loss = (sft + args.lambda_orpo * orpo) / args.grad_accum
            loss.backward()
            tot += float(loss.item()) * args.grad_accum
            nrun += 1
            if step % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_([q for q in model.parameters() if q.requires_grad], 1.0)
                opt.step(); sched.step(); opt.zero_grad()
            if step % max(1, len(encoded) // 10) == 0:
                print(f"[orpo] ep{ep} {step}/{len(encoded)} loss {tot/max(nrun,1):.4f} "
                      f"lp_ch {float(lp_c.mean()):.3f} lp_rj {float(lp_r.mean()):.3f} "
                      f"{time.time()-t0:.0f}s", flush=True)
                tot = 0.0; nrun = 0
        history.append({"epoch": ep, "elapsed": round(time.time() - t0, 1)})
    # final partial grad step
    if len(encoded) % args.grad_accum != 0:
        torch.nn.utils.clip_grad_norm_([q for q in model.parameters() if q.requires_grad], 1.0)
        opt.step(); opt.zero_grad()

    adapter = Path(args.adapter)
    adapter.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(adapter)
    print("saved adapter", adapter, "elapsed", round(time.time() - t0, 1), flush=True)

    claims = {int(c["claim_id"]): c for c in load_jsonl(CLAIMS)}
    for c in claims.values():
        c["pool_by_id"] = {str(e["review_id"]): e for e in c.get("pool", [])}
    b_ids = sorted({int(r["claim_id"]) for r in csv.DictReader(open(HUMAN_B, encoding="utf-8-sig")) if r["version"] == "original"})
    results = {
        "meta": {
            "model": args.model, "n_pairs": len(pairs), "epochs": args.epochs,
            "lr": args.lr, "lambda_orpo": args.lambda_orpo, "max_len": args.max_len,
            "lora_r": args.lora_r, "seed": args.seed,
            "note": "Trained on A+remaining (119 claims), B 50 excluded; no new human labels used for evaluation.",
        },
        "train_seconds": round(time.time() - t0, 1),
        "history": history,
    }
    if not args.skip_eval:
        if not args.skip_gen:
            gens = generate_b(model, tokenizer, claims, b_ids)
            with open(args.raw_gen, "w", encoding="utf-8") as f:
                for g in gens:
                    f.write(json.dumps(g, ensure_ascii=False) + "\n")
            valid = [g for g in gens if g["parsed"]["valid"]]
            changed = [g for g in valid if g["is_change"]]
            guard_ok = [g for g in changed if g["drift"].get("guard_pass")]
            results["generation"] = {
                "n_claims": len(gens), "n_valid": len(valid),
                "valid_rate": round(len(valid) / max(len(gens), 1), 4),
                "n_changed": len(changed),
                "changed_guard_pass": len(guard_ok),
                "changed_guard_violations": len(changed) - len(guard_ok),
                "changed_weakening": sum(1 for g in changed if g["drift"].get("weakening")),
                "changed_strengthening": sum(1 for g in changed if g["drift"].get("strengthening")),
                "changed_dropped_ids": sum(1 for g in changed if g["parsed"].get("dropped_ids")),
                "fields": ["claim_id", "prompt_tokens", "raw_generated", "parsed", "drift", "is_change"],
            }
            print("generation", json.dumps(results["generation"], ensure_ascii=False), flush=True)
        # Human-audited B candidate ranking alignment.
        audited = load_b_audited(claims)
        ranking = score_candidates(model, tokenizer, claims, audited, max_len=args.max_len)
        results["b_human_candidate_ranking"] = ranking
        print("ranking", {k: v for k, v in ranking.items() if k != "rows"}, flush=True)
    Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2),
                              encoding="utf-8")
    print("wrote", args.out, "total", round(time.time() - t0, 1), "s", flush=True)


if __name__ == "__main__":
    run = main()
