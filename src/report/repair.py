"""Claim-level repair: revise unsupported claims / citations, then re-verify."""
from __future__ import annotations

from src.llm.parse import extract_json
from src.report.generate import verify_attribution, verify_grounded
from src.report.prompts import (build_claim_repair_messages, build_recite_messages,
                                build_rewrite_feedback_messages,
                                build_rewrite_only_messages)


def repair_claim_recite(client, claim: str, agg: dict) -> dict:
    """Claim text fixed; only citations change."""
    out = client.chat(build_recite_messages(claim, agg),
                      max_tokens=120, enable_thinking=False)
    try:
        obj = extract_json(out["content"])
        ids = [str(x) for x in (obj.get("review_ids") or [])]
        return {"claim": claim, "review_ids": ids, "usage": out.get("usage")}
    except Exception:  # noqa: BLE001
        return {"claim": claim, "review_ids": [], "usage": out.get("usage"),
                "parse_error": True}


def repair_claim_rewrite_feedback(client, claim: str, cited_ids: list[str],
                                  feedback: str, agg: dict) -> dict:
    """Citations fixed; rewrite with the original repair feedback."""
    out = client.chat(build_rewrite_feedback_messages(claim, cited_ids, feedback, agg),
                      max_tokens=300, enable_thinking=False)
    try:
        obj = extract_json(out["content"])
        new_claim = str(obj.get("claim", "")).strip()
        drop = bool(obj.get("drop")) or not new_claim
        return {"claim": new_claim, "review_ids": cited_ids, "drop": drop,
                "usage": out.get("usage")}
    except Exception:  # noqa: BLE001
        return {"claim": claim, "review_ids": cited_ids, "drop": False,
                "usage": out.get("usage"), "parse_error": True}


def repair_claim_rewrite_only(client, claim: str, cited_ids: list[str], agg: dict) -> dict:
    """Citations fixed; only the claim text changes."""
    out = client.chat(build_rewrite_only_messages(claim, cited_ids, agg),
                      max_tokens=300, enable_thinking=False)
    try:
        obj = extract_json(out["content"])
        new_claim = str(obj.get("claim", "")).strip()
        drop = bool(obj.get("drop")) or not new_claim
        return {"claim": new_claim, "review_ids": cited_ids, "drop": drop,
                "usage": out.get("usage")}
    except Exception:  # noqa: BLE001
        return {"claim": claim, "review_ids": cited_ids, "drop": False,
                "usage": out.get("usage"), "parse_error": True}


def repair_claim(client, claim: str, cited_ids: list[str], feedback: str, agg: dict) -> dict:
    out = client.chat(build_claim_repair_messages(claim, cited_ids, feedback, agg),
                      max_tokens=300, enable_thinking=False)
    try:
        obj = extract_json(out["content"])
        new_claim = str(obj.get("claim", "")).strip()
        new_ids = [str(x) for x in (obj.get("review_ids") or [])]
        drop = bool(obj.get("drop")) or not new_claim
        return {"claim": new_claim, "review_ids": new_ids, "drop": drop,
                "usage": out.get("usage")}
    except Exception:  # noqa: BLE001
        return {"claim": claim, "review_ids": cited_ids, "drop": False,
                "usage": out.get("usage"), "parse_error": True}


def repair_report(client, report: dict, agg: dict, texts: dict[str, str]) -> dict:
    repaired_claims = []
    n_before = len(report["claims"])
    n_dropped = 0
    for c in report["claims"]:
        g = verify_grounded(client, c["claim"], agg)
        a = verify_attribution(client, c["claim"], c["review_ids"], texts) if c["review_ids"] else {"supported": False, "reason": "无引用"}
        if g["supported"] and a["supported"]:
            repaired_claims.append({**c, "before": {"grounded": True, "attribution": True}})
            continue
        feedback = "；".join(x for x in [
            "" if g["supported"] else f"groundedness: {g['reason']}",
            "" if a["supported"] else f"attribution: {a.get('reason','')}",
        ] if x)
        r = repair_claim(client, c["claim"], c["review_ids"], feedback, agg)
        if r["drop"]:
            n_dropped += 1
            continue
        g2 = verify_grounded(client, r["claim"], agg)
        a2 = verify_attribution(client, r["claim"], r["review_ids"], texts) if r["review_ids"] else {"supported": False, "reason": "无引用"}
        repaired_claims.append({
            "claim": r["claim"], "review_ids": r["review_ids"],
            "before": {"grounded": g["supported"], "attribution": a["supported"]},
            "after": {"grounded": g2["supported"], "attribution": a2["supported"]},
            "feedback": feedback,
        })
    return {**report, "claims": repaired_claims, "n_before": n_before,
            "n_dropped": n_dropped}
