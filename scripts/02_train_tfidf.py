"""Train the TF-IDF + LR baseline on the frozen split and evaluate on val/test + the 2k LLM subset."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import INTERIM, RESULTS
from src.eval.metrics import bootstrap_ci, classification_metrics
from src.models.tfidf_lr import TfidfLRClassifier


def evaluate(model, df: pd.DataFrame, name: str) -> dict:
    t0 = time.time()
    pred = model.predict(df["text"].tolist())
    m = classification_metrics(df["label"].tolist(), pred)
    m["bootstrap_ci_macro_f1"] = bootstrap_ci(df["label"].tolist(), pred)
    m["inference_seconds"] = round(time.time() - t0, 2)
    m["split"] = name
    return m, pred


def main() -> None:
    full = pd.read_csv(INTERIM / "splits_seed42.csv")
    train, val, test = (full[full["split"] == s] for s in ("train", "val", "test"))
    llm_sub = pd.read_csv(INTERIM / "test_llm_2000.csv")

    best = None
    for C in (0.5, 1.0, 2.0):
        model = TfidfLRClassifier(C=C)
        t0 = time.time()
        model.fit(train["text"].tolist(), train["label"].tolist())
        val_m, _ = evaluate(model, val, "val")
        val_m["C"] = C
        val_m["train_seconds"] = round(time.time() - t0, 2)
        print("C=", C, "val macro-F1=", round(val_m["macro_f1"], 4))
        if best is None or val_m["macro_f1"] > best[0]["macro_f1"]:
            best = (val_m, model)
    val_m, model = best

    test_m, test_pred = evaluate(model, test, "test")
    sub_m, sub_pred = evaluate(model, llm_sub, "test_llm_2000")
    model.save(RESULTS / "tfidf_lr.joblib")

    out = {"model": "tfidf_char13_lr", "selected_C": val_m["C"],
           "val": val_m, "test": test_m, "test_llm_2000": sub_m}
    with open(RESULTS / "exp_tfidf.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    pd.DataFrame({"id": test["id"], "label": test["label"], "pred": test_pred}).to_csv(
        RESULTS / "pred_tfidf_test.csv", index=False)
    pd.DataFrame({"id": llm_sub["id"], "label": llm_sub["label"], "pred": sub_pred}).to_csv(
        RESULTS / "pred_tfidf_test_llm_2000.csv", index=False)
    print(json.dumps({k: out[k] for k in ("selected_C",)}, ensure_ascii=False))
    print("test macro-F1", round(test_m["macro_f1"], 4), "| 2k subset macro-F1", round(sub_m["macro_f1"], 4))


if __name__ == "__main__":
    main()
