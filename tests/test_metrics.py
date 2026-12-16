"""Fast unit tests for core metric functions and analysis helpers (no data/models needed)."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.metrics import bootstrap_ci, classification_metrics, mcnemar_test
from src.llm.parse import extract_json


def load_script(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_classification_metrics_perfect():
    y = ["neg", "pos", "pos", "neg", "pos"]
    m = classification_metrics(y, y)
    assert m["n"] == 5
    assert m["accuracy"] == 1.0
    assert m["macro_f1"] == 1.0
    assert m["per_class"]["pos"]["support"] == 3
    assert m["per_class"]["neg"]["support"] == 2
    assert m["confusion_matrix"] == [[2, 0], [0, 3]]


def test_classification_metrics_errors():
    y_true = ["neg", "neg", "pos", "pos"]
    y_pred = ["neg", "pos", "pos", "neg"]
    m = classification_metrics(y_true, y_pred)
    assert m["accuracy"] == 0.5
    assert 0.0 <= m["macro_f1"] <= 1.0
    assert m["labels"] == ["neg", "pos"]


def test_mcnemar_exact_discordant_counts():
    y = [1, 1, 1, 1]
    a = [1, 1, 1, 1]
    b = [1, 0, 1, 0]
    r = mcnemar_test(y, a, b)
    assert r["a_correct_b_wrong"] == 2
    assert r["b_correct_a_wrong"] == 0
    assert r["n_discordant"] == 2
    assert abs(r["p_value"] - 0.5) < 1e-9


def test_mcnemar_no_discordant_p_is_one():
    y = [1, 0, 1]
    r = mcnemar_test(y, y, y)
    assert r["n_discordant"] == 0
    assert r["p_value"] == 1.0


def test_bootstrap_ci_shape_and_determinism():
    y = [0, 0, 1, 1, 1, 0, 1, 0]
    p = [0, 1, 1, 0, 1, 0, 1, 1]
    a = bootstrap_ci(y, p, n_boot=50, seed=7)
    b = bootstrap_ci(y, p, n_boot=50, seed=7)
    assert a == b
    assert a["ci95"][0] <= a["mean"] <= a["ci95"][1]
    assert 0.0 <= a["ci95"][0] <= a["ci95"][1] <= 1.0


def test_extract_json_variants():
    assert extract_json('{"supported": true, "reason": "ok"}')["supported"] is True
    fenced = "```json\n{\"claims\": [{\"claim\": \"x\", \"review_ids\": [\"a\"]}]}\n```"
    obj = extract_json(fenced)
    assert obj["claims"][0]["review_ids"] == ["a"]
    assert extract_json('prefix [1, 2, 3] suffix') == [1, 2, 3]
    with pytest.raises(ValueError):
        extract_json("not json at all")
    with pytest.raises(ValueError):
        extract_json("")


def test_blind_audit_kappa_helpers():
    mod = load_script("iaa", "137_analyze_second_annotator.py")
    same = [("yes", "yes"), ("partial", "partial"), ("no", "no"), ("yes", "partial"),
            ("no", "no"), ("partial", "yes")]
    m = mod.kappa_from_pairs(same)
    assert m["n"] == 6
    assert abs(m["exact_agreement"] - 4 / 6) < 1e-4
    assert m["strict_kappa"] is not None
    assert -1.0 <= m["strict_kappa"] <= 1.0
    perfect = mod.kappa_from_pairs([("yes", "yes"), ("no", "no"), ("partial", "partial")])
    assert perfect["strict_kappa"] == 1.0
    assert perfect["lenient_kappa"] == 1.0
    assert perfect["qwk_3class"] == 1.0


def test_fresh2_analysis_holm_and_mcnemar():
    mod = load_script("fresh2_an", "143_analyze_fresh2.py")
    r = mod.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert r["a"]["p_holm"] == 0.03
    assert r["c"]["p_holm"] == 0.06
    assert r["b"]["p_holm"] == 0.06
    single = mod.holm({"only": 0.02})
    assert single["only"]["p_holm"] == 0.02
    mc = mod.mcnemar_exact([1, 1, 1, 1], [1, 1, 1, 1], [1, 0, 1, 0])
    assert mc["a_correct_b_wrong"] == 2
    assert mc["b_correct_a_wrong"] == 0
    assert abs(mc["p_value"] - 0.5) < 1e-9


def test_fresh2_analysis_kappa_binary():
    mod = load_script("fresh2_an2", "143_analyze_fresh2.py")
    y = [True, True, False, False]
    assert mod.kappa_bin(y, y) == 1.0
    k = mod.kappa_bin(y, [True, False, False, True])
    assert k is not None and abs(k) < 1e-9


def test_chinese_audit_label_normalization():
    an = load_script("fresh2_an3", "143_analyze_fresh2.py")
    assert an.norm_support("支持") == "yes"
    assert an.norm_support("部分支持") == "partial"
    assert an.norm_support("不支持") == "no"
    assert an.norm_support("yes") == "yes"
    assert an.norm_preserved("保持") == "yes"
    assert an.norm_preserved("改变了") == "no"
    assert an.norm_preserved("") == ""
    iaa = load_script("iaa2", "137_analyze_second_annotator.py")
    assert iaa.norm("支持") == "yes"
    assert iaa.norm("部分支持") == "partial"
    assert iaa.norm("不支持") == "no"
    assert iaa.norm("保持") == "yes"
    assert iaa.norm("改变了") == "no"
