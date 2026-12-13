"""Generate a self-contained HTML annotation tool with LLM pre-annotations."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.absa.taxonomy import ASPECTS, TAXONOMY_VERSION
from src.config import GOLD, INTERIM, RESULTS

N_SLOTS = 5
TEMPLATE_PATH = Path(__file__).resolve().parents[1] / "src" / "absa" / "annotation_template.html"


def main() -> None:
    sheet = pd.read_csv(INTERIM / "absa_annotation_sheet.csv")
    preds = {}
    with open(RESULTS / "absa_single_pass.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            preds[str(r["review_id"])] = r["accepted"]

    reviews = []
    for _, row in sheet.iterrows():
        rid = str(row["review_id"])
        pre = preds.get(rid, [])[:N_SLOTS]
        reviews.append({
            "id": rid, "cat": str(row["cat"]), "text": str(row["review_text"]),
            "pre": [{"a": t["aspect"], "p": t["polarity"], "e": t["evidence"]} for t in pre],
        })

    zh = {"quality": "质量", "price": "价格", "logistics": "物流", "service": "服务",
          "appearance": "外观", "authenticity": "真伪", "experience": "体验", "OTHER": "其他"}
    data = {
        "taxonomyVersion": TAXONOMY_VERSION,
        "aspects": [{"key": k, "zh": zh.get(k, k), "def": v} for k, v in ASPECTS.items()],
        "reviews": reviews, "nSlots": N_SLOTS,
    }
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    html = TEMPLATE_PATH.read_text(encoding="utf-8").replace("__PAYLOAD__", payload)
    out = GOLD / "absa_annotation_tool.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print(f"wrote {out} ({len(html)} chars, {len(reviews)} reviews)")


if __name__ == "__main__":
    main()
