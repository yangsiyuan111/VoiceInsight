"""Extractor -> verifier -> repair pipeline with switchable ablations."""
from __future__ import annotations

from src.absa.extract import extract_review, normalize_triples
from src.absa.prompts import build_repair_messages
from src.absa.verify import (is_exact_substring, verify_triples_batch,
                             verify_triples_batch_strict)
from src.llm.parse import extract_json


def analyze_review(client, review: str, *, use_verifier: bool = True,
                   use_repair: bool = True, max_rounds: int = 2,
                   verify_mode: str = "full",
                   taxonomy: dict[str, str] | None = None) -> dict:
    triples, first_out = extract_review(client, review, taxonomy=taxonomy)
    steps = [{
        "stage": "extract", "n": len(triples),
        "content": first_out["content"][:2000], "usage": first_out.get("usage"),
    }]
    if not use_verifier:
        return {"triples": triples, "accepted": triples, "rejected": [],
                "steps": steps, "n_calls": 1}

    accepted_all: list[dict] = []
    current = triples
    rejected_all: list[dict] = []
    rounds = max_rounds if use_repair else 1
    n_calls = 1
    allowed = set(taxonomy) if taxonomy else None
    for rnd in range(rounds):
        if current and verify_mode == "evidence_only":
            # Clean ablation: only the programmatic substring check, no LLM verifier call.
            verdicts = []
            for t in current:
                sub = is_exact_substring(t["evidence"], review)
                verdicts.append({
                    "triple": t, "evidence_substring": bool(sub),
                    "aspect_supported": None, "polarity_supported": None,
                    "passed": bool(sub),
                    "reason": "" if sub else "证据不是原文连续子串", "usage": None,
                })
        elif current and verify_mode == "strict":
            verdicts = verify_triples_batch_strict(client, review, current)
            n_calls += 1
        elif current:
            verdicts = verify_triples_batch(client, review, current)
            n_calls += 1
        else:
            verdicts = []
        passed_now = [v["triple"] for v in verdicts if v["passed"]]
        existing = {t["aspect"] for t in accepted_all}
        for t in passed_now:
            if t["aspect"] not in existing:
                accepted_all.append(t)
                existing.add(t["aspect"])
        failed = [(v["triple"], v["reason"] or _failure_desc(v)) for v in verdicts if not v["passed"]]
        rejected_all.extend([v for v in verdicts if not v["passed"]])
        steps.append({
            "stage": f"verify_round_{rnd+1}",
            "n_current": len(current), "n_passed": len(passed_now), "n_failed": len(failed),
            "verdicts": [{k: v[k] for k in ("evidence_substring", "aspect_supported",
                                            "polarity_supported", "passed", "reason")}
                         for v in verdicts],
        })
        if not failed or not use_repair or rnd == rounds - 1:
            break
        failed_triples = [t for t, _ in failed]
        feedback = [fb for _, fb in failed]
        out = client.chat(build_repair_messages(review, accepted_all, failed_triples, feedback,
                                                taxonomy=taxonomy),
                          max_tokens=384, enable_thinking=False)
        n_calls += 1
        try:
            repaired = normalize_triples(extract_json(out["content"]), allowed=allowed)
        except Exception:  # noqa: BLE001
            repaired = []
        seen = {t["aspect"] for t in accepted_all}
        current = [t for t in repaired if t["aspect"] not in seen]
        steps.append({"stage": f"repair_round_{rnd+1}", "n": len(current),
                      "content": out["content"][:2000], "usage": out.get("usage")})

    return {"triples": triples, "accepted": accepted_all,
            "rejected": [{"triple": v["triple"], "reason": v["reason"]} for v in rejected_all],
            "steps": steps, "n_calls": n_calls}


def _failure_desc(v: dict) -> str:
    parts = []
    if not v["evidence_substring"]:
        parts.append("证据不是原文连续子串")
    if not v["aspect_supported"]:
        parts.append("证据不支持该方面")
    if not v["polarity_supported"]:
        parts.append("证据不支持该极性")
    return "；".join(parts) or "审核未通过"
