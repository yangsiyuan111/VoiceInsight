"""Experiment 3b (v2): re-generate ORPO B outputs with single-JSON stopping.

The v1 greedy generation repeated the same JSON (1-4 times) for 16/50 claims
because the policy did not emit EOS after the first complete JSON.  This script
keeps the same base model + ORPO adapter and greedy decoding, but adds a
stopping criterion that halts as soon as the first balanced JSON object is
complete.  It measures strict single-JSON rate, validity and guard stats again.

Outputs (server-only raw prompts):
  results/gpu_upgrade/dpo_repair/raw/dpo_b_generations_v2.jsonl
  results/gpu_upgrade/dpo_repair/dpo_orpo_eval_v2.json
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from peft import PeftModel
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                          StoppingCriteria, StoppingCriteriaList)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("s119", ROOT / "scripts/119_train_orpo_repair.py")
s119 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s119)
spec2 = importlib.util.spec_from_file_location("s107", ROOT / "scripts/107_select_rerank.py")
s107 = importlib.util.module_from_spec(spec2); spec2.loader.exec_module(s107)

RDIR = ROOT / "results/gpu_upgrade/dpo_repair"
OUT_RAW = RDIR / "raw/dpo_b_generations_v2.jsonl"
OUT_EVAL = RDIR / "dpo_orpo_eval_v2.json"
OLD_RAW = RDIR / "raw/dpo_b_generations.jsonl"
ADAPTER = RDIR / "adapters/orpo_seed42"
CLAIMS = ROOT / "research/cra_pilot/data/claims.jsonl"
HUMAN_B = ROOT / "research/cra_pilot/data/human_audit_b.csv"


def first_json_end(text: str) -> int | None:
    """Return index of the closing brace of the first complete JSON object."""
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
    return None


class FirstJSONStopping(StoppingCriteria):
    def __init__(self, prompt_len: int, tokenizer):
        self.prompt_len = prompt_len
        self.tokenizer = tokenizer

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        text = self.tokenizer.decode(input_ids[0][self.prompt_len:], skip_special_tokens=True)
        return first_json_end(text) is not None


def strict_single(text: str) -> bool:
    try:
        obj = json.loads((text or "").strip())
        return isinstance(obj, dict)
    except Exception:
        return False


def load_model(model_path: str, adapter: str):
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_use_double_quant=True)
    base = AutoModelForCausalLM.from_pretrained(
        model_path, quantization_config=bnb, device_map={"": 0},
        torch_dtype=torch.bfloat16)
    base.config.use_cache = True
    model = PeftModel.from_pretrained(base, adapter)
    model.eval()
    return model


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=s119.MODEL_DEFAULT)
    ap.add_argument("--adapter", default=str(ADAPTER))
    ap.add_argument("--out-raw", default=str(OUT_RAW))
    ap.add_argument("--out-eval", default=str(OUT_EVAL))
    ap.add_argument("--max-new-tokens", type=int, default=96)
    args = ap.parse_args()

    claims = {int(c["claim_id"]): c for c in s119.load_jsonl(CLAIMS)}
    b_rows = [r for r in csv.DictReader(open(HUMAN_B, encoding="utf-8-sig"))
              if r["version"] == "original"]
    b_ids = sorted(int(r["claim_id"]) for r in b_rows)
    print("B claims", len(b_ids), flush=True)

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = load_model(args.model, args.adapter)
    print("model loaded", round(time.time() - t0, 1), "s", flush=True)

    out = []
    for cid in b_ids:
        c = claims[cid]
        prompt = s119.dd.build_prompt(c, c.get("pool", []), [str(x) for x in c.get("cited_ids", [])])
        enc = tok(prompt, return_tensors="pt", truncation=True, max_length=1900).to(model.device)
        plen = enc["input_ids"].shape[1]
        stop = StoppingCriteriaList([FirstJSONStopping(plen, tok)])
        gen = model.generate(
            **enc, max_new_tokens=args.max_new_tokens, do_sample=False, num_beams=1,
            pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
            stopping_criteria=stop,
        )
        raw = tok.decode(gen[0][plen:], skip_special_tokens=True)
        end = first_json_end(raw)
        if end is not None:
            raw = raw[: end + 1]
        pool_ids = {str(e["review_id"]) for e in c.get("pool", [])}
        parsed = s119.parse_generated(raw, pool_ids)
        orig_ids = [str(x) for x in c.get("cited_ids", [])]
        if parsed["valid"]:
            dr = s107.drift(c["claim"], orig_ids, parsed["claim"], parsed["review_ids"])
        else:
            dr = {"guard_pass": False}
        changed = bool(parsed["valid"] and (s107.norm(parsed["claim"]) != s107.norm(c["claim"])
                                            or sorted(parsed["review_ids"]) != sorted(orig_ids)))
        out.append({
            "claim_id": cid, "prompt_tokens": plen,
            "raw_generated": raw, "parsed": parsed, "drift": dr,
            "is_change": changed, "original_claim": c["claim"],
            "original_review_ids": orig_ids,
        })
        print(cid, "strict", strict_single(raw), "valid", parsed["valid"], "changed", changed,
              round(time.time() - t0, 1), flush=True)

    Path(args.out_raw).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_raw, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    valid = [g for g in out if g["parsed"]["valid"]]
    changed = [g for g in valid if g["is_change"]]
    guard_ok = [g for g in changed if g["drift"].get("guard_pass")]
    raw_stats = {
        "n_raw": len(out),
        "strict_single_json": sum(1 for g in out if strict_single(g["raw_generated"])),
        "json_occurrence_counts": dict(Counter(g["raw_generated"].count('{"claim"') for g in out)),
    }
    raw_stats["strict_single_json_rate"] = round(raw_stats["strict_single_json"] / max(len(out), 1), 4)
    gen_stats = {
        "n_claims": len(out), "n_valid": len(valid),
        "valid_rate": round(len(valid) / max(len(out), 1), 4),
        "n_changed": len(changed),
        "changed_guard_pass": len(guard_ok),
        "changed_guard_violations": len(changed) - len(guard_ok),
        "changed_weakening": sum(1 for g in changed if g["drift"].get("weakening")),
        "changed_strengthening": sum(1 for g in changed if g["drift"].get("strengthening")),
        "changed_dropped_ids": sum(1 for g in changed if g["parsed"].get("dropped_ids")),
        "fields": ["claim_id", "prompt_tokens", "raw_generated", "parsed", "drift", "is_change"],
    }
    # Compare with v1 first-JSON parse and change decisions.
    old_by = {}
    if OLD_RAW.exists():
        for r in s119.load_jsonl(OLD_RAW):
            old_by[int(r["claim_id"])] = r
    same_parsed = 0
    same_changed = 0
    for g in out:
        o = old_by.get(int(g["claim_id"]))
        if not o:
            continue
        if (o["parsed"].get("claim") == g["parsed"].get("claim") and
                o["parsed"].get("review_ids") == g["parsed"].get("review_ids")):
            same_parsed += 1
        if o["is_change"] == g["is_change"]:
            same_changed += 1
    payload = {
        "meta": {
            "model": args.model, "adapter": args.adapter,
            "decoding": "greedy + stop at first complete balanced JSON object",
            "max_new_tokens": args.max_new_tokens,
            "note": "v2 of Experiment 3b B generation; same adapter as v1; no new human labels.",
        },
        "elapsed_seconds": round(time.time() - t0, 1),
        "generation": gen_stats,
        "raw_generation_stats": raw_stats,
        "comparison_to_v1": {
            "n_matched": len(old_by), "same_parsed_claim_and_ids": same_parsed,
            "same_changed_flag": same_changed,
        },
    }
    Path(args.out_eval).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)
    print("wrote", args.out_raw, args.out_eval, flush=True)


if __name__ == "__main__":
    main()
