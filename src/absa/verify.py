"""Triple verification: programmatic substring check + LLM judge (single or batched)."""
from __future__ import annotations

import re
import unicodedata

from src.absa.prompts import (build_verify_batch_messages, build_verify_batch_messages_strict,
                              build_verify_messages)
from src.llm.parse import extract_json

_WS = re.compile(r"\s+")


def norm_for_match(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "")
    return _WS.sub("", s)


def is_exact_substring(evidence: str, review: str) -> bool:
    return bool(evidence) and norm_for_match(evidence) in norm_for_match(review)


def verify_triple(client, review: str, triple: dict) -> dict:
    sub = is_exact_substring(triple["evidence"], review)
    out = client.chat(
        build_verify_messages(review, triple["aspect"], triple["polarity"],
                              triple["evidence"], sub),
        max_tokens=128, enable_thinking=False,
    )
    aspect_ok = pol_ok = False
    reason = ""
    try:
        obj = extract_json(out["content"])
        aspect_ok = bool(obj.get("aspect_supported"))
        pol_ok = bool(obj.get("polarity_supported"))
        reason = str(obj.get("reason", ""))
    except Exception:  # noqa: BLE001
        reason = "verifier_output_unparseable"
    return {
        "triple": triple, "evidence_substring": bool(sub),
        "aspect_supported": aspect_ok, "polarity_supported": pol_ok,
        "passed": bool(sub and aspect_ok and pol_ok), "reason": reason,
        "usage": out.get("usage"),
    }


def verify_triples_batch(client, review: str, triples: list[dict]) -> list[dict]:
    """Verify all triples of one review in a single LLM call; fall back per-triple if needed."""
    if not triples:
        return []
    flags = [is_exact_substring(t["evidence"], review) for t in triples]
    out = client.chat(build_verify_batch_messages(review, triples, flags),
                      max_tokens=min(1024, 96 * len(triples) + 64), enable_thinking=False)
    verdicts_by_i: dict[int, dict] = {}
    try:
        obj = extract_json(out["content"])
        for v in obj.get("verdicts", []):
            try:
                verdicts_by_i[int(v.get("i"))] = v
            except (TypeError, ValueError):
                continue
    except Exception:  # noqa: BLE001
        verdicts_by_i = {}

    results = []
    for i, t in enumerate(triples):
        v = verdicts_by_i.get(i)
        if v is None:
            results.append(verify_triple(client, review, t))
            continue
        aspect_ok = bool(v.get("aspect_supported"))
        pol_ok = bool(v.get("polarity_supported"))
        results.append({
            "triple": t, "evidence_substring": bool(flags[i]),
            "aspect_supported": aspect_ok, "polarity_supported": pol_ok,
            "passed": bool(flags[i] and aspect_ok and pol_ok),
            "reason": str(v.get("reason", "")), "usage": out.get("usage"),
        })
    return results


def verify_triples_batch_strict(client, review: str, triples: list[dict]) -> list[dict]:
    if not triples:
        return []
    flags = [is_exact_substring(t["evidence"], review) for t in triples]
    out = client.chat(build_verify_batch_messages_strict(review, triples, flags),
                      max_tokens=min(1024, 96 * len(triples) + 64), enable_thinking=False)
    verdicts_by_i: dict[int, dict] = {}
    try:
        obj = extract_json(out["content"])
        for v in obj.get("verdicts", []):
            try:
                verdicts_by_i[int(v.get("i"))] = v
            except (TypeError, ValueError):
                continue
    except Exception:  # noqa: BLE001
        verdicts_by_i = {}
    results = []
    for i, t in enumerate(triples):
        v = verdicts_by_i.get(i)
        if v is None:
            results.append({"triple": t, "evidence_substring": bool(flags[i]),
                            "aspect_supported": False, "polarity_supported": False,
                            "passed": False, "reason": "strict_verifier_missing_verdict",
                            "usage": out.get("usage")})
            continue
        aspect_ok = bool(v.get("aspect_supported"))
        pol_ok = bool(v.get("polarity_supported"))
        results.append({
            "triple": t, "evidence_substring": bool(flags[i]),
            "aspect_supported": aspect_ok, "polarity_supported": pol_ok,
            "passed": bool(flags[i] and aspect_ok and pol_ok),
            "reason": str(v.get("reason", "")), "usage": out.get("usage"),
        })
    return results
