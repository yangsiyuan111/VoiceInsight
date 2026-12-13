"""Evaluation metrics with bootstrap CIs and McNemar tests."""
from __future__ import annotations

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

LABELS = ("neg", "pos")


def classification_metrics(y_true, y_pred, labels=LABELS) -> dict:
    y_true = list(y_true); y_pred = list(y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=list(labels))
    per_class = {}
    prec = cm.diagonal() / np.clip(cm.sum(axis=0), 1, None)
    rec = cm.diagonal() / np.clip(cm.sum(axis=1), 1, None)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    for i, lab in enumerate(labels):
        per_class[lab] = {
            "precision": float(prec[i]), "recall": float(rec[i]), "f1": float(f1[i]),
            "support": int(cm.sum(axis=1)[i]),
        }
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=list(labels), average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=list(labels), average="weighted", zero_division=0)),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "labels": list(labels),
        "n": len(y_true),
    }


def bootstrap_ci(y_true, y_pred, n_boot: int = 1000, seed: int = 42, labels=LABELS) -> dict:
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        vals.append(f1_score(y_true[idx], y_pred[idx], labels=list(labels),
                             average="macro", zero_division=0))
    vals = np.asarray(vals)
    return {"mean": float(vals.mean()), "ci95": [float(np.percentile(vals, 2.5)),
                                                 float(np.percentile(vals, 97.5))]}


def mcnemar_test(y_true, pred_a, pred_b) -> dict:
    """Exact McNemar on discordant pairs (a vs b)."""
    y_true = np.asarray(y_true); pred_a = np.asarray(pred_a); pred_b = np.asarray(pred_b)
    a_only = int(np.sum((pred_a == y_true) & (pred_b != y_true)))
    b_only = int(np.sum((pred_a != y_true) & (pred_b == y_true)))
    n = a_only + b_only
    p = float(binomtest(min(a_only, b_only), n, 0.5).pvalue) if n > 0 else 1.0
    return {"a_correct_b_wrong": a_only, "b_correct_a_wrong": b_only, "n_discordant": n, "p_value": p}
