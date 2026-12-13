"""Generate reports and verify claims."""
from __future__ import annotations

from src.llm.parse import extract_json
from src.report.prompts import (build_attribution_messages, build_grounded_messages,
                                build_report_messages)


def generate_report(client, agg: dict, require_citation: bool) -> dict:
    out = client.chat(build_report_messages(agg, require_citation),
                      max_tokens=900, enable_thinking=False)
    claims = []
    try:
        obj = extract_json(out["content"])
        for c in obj.get("claims", []):
            if isinstance(c, dict) and str(c.get("claim", "")).strip():
                claims.append({"claim": str(c["claim"]).strip(),
                               "review_ids": [str(x) for x in (c.get("review_ids") or [])]})
    except Exception:  # noqa: BLE001
        claims = []
    return {"claims": claims, "raw": out["content"], "usage": out.get("usage"),
            "require_citation": require_citation}


def verify_grounded(client, claim: str, agg: dict) -> dict:
    out = client.chat(build_grounded_messages(claim, agg), max_tokens=96,
                      enable_thinking=False)
    try:
        obj = extract_json(out["content"])
        return {"supported": bool(obj.get("supported")), "reason": str(obj.get("reason", ""))}
    except Exception:  # noqa: BLE001
        return {"supported": False, "reason": "unparseable"}


def verify_attribution(client, claim: str, cited_ids: list[str],
                       texts: dict[str, str]) -> dict:
    valid = [rid for rid in cited_ids if rid in texts]
    if not valid:
        return {"supported": False, "reason": "no_valid_citation", "n_valid": 0}
    out = client.chat(build_attribution_messages(claim, [(rid, texts[rid]) for rid in valid]),
                      max_tokens=96, enable_thinking=False)
    try:
        obj = extract_json(out["content"])
        return {"supported": bool(obj.get("supported")), "reason": str(obj.get("reason", "")),
                "n_valid": len(valid)}
    except Exception:  # noqa: BLE001
        return {"supported": False, "reason": "unparseable", "n_valid": len(valid)}
