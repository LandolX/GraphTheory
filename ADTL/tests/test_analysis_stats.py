"""Numerical and boundary tests for src/adtl/analysis/stats.py (fast, CPU only)."""
from __future__ import annotations

import json
import math

import pytest

from adtl.analysis import stats as S


# ---------------------------------------------------------------------------
# alignment / input handling
# ---------------------------------------------------------------------------


def test_align_mappings_and_records_and_arrays():
    a = {"q1": 1, "q2": 0, "q3": 1}
    b = {"q1": 0, "q2": 0, "q3": 1}
    s = S.align_paired(a, b)
    assert s.n == 3
    assert s.ids == ["q1", "q2", "q3"]
    assert s.mean_diff == pytest.approx(1 / 3)
    assert s.n_dropped_a == 0 and s.n_dropped_b == 0

    rows_a = [{"id": "q3", "correct": False}, {"id": "q1", "correct": True}]
    rows_b = [{"id": "q1", "correct": False}, {"id": "q3", "correct": False}]
    s2 = S.align_paired(rows_a, rows_b)
    assert s2.ids == ["q3", "q1"]  # aligned on a's order
    assert list(s2.a) == [0.0, 1.0]
    assert list(s2.b) == [0.0, 0.0]

    s3 = S.align_paired([1, 0, 1], [0, 0, 1])
    assert s3.n == 3 and s3.mean_diff == pytest.approx(1 / 3)


def test_align_missing_error_or_drop_with_counts():
    a = {"q1": 1, "q2": 0}
    b = {"q1": 0, "q3": 1}
    with pytest.raises(S.AlignmentError, match="1 only in a"):
        S.align_paired(a, b)
    s = S.align_paired(a, b, on_missing="drop")
    assert s.n == 1
    assert s.ids == ["q1"]
    assert s.n_dropped_a == 1 and s.n_dropped_b == 1
    info = s.alignment_info()
    assert info["n_union"] == 3
    with pytest.raises(S.AnalysisError):
        S.align_paired(a, b, on_missing="bogus")
    # No overlap -> even drop raises
    with pytest.raises(S.AlignmentError):
        S.align_paired({"x": 1}, {"y": 1}, on_missing="drop")


def test_align_duplicate_ids_and_unequal_arrays_raise():
    rows = [{"id": "q1", "correct": True}, {"id": "q1", "correct": False}]
    with pytest.raises(S.AnalysisError, match="duplicate ids"):
        S.rows_to_correctness(rows)
    with pytest.raises(S.AlignmentError, match="different lengths"):
        S.align_paired([1, 0], [1])
    with pytest.raises(S.AlignmentError):
        S.align_paired({"q1": 1}, [1])


def test_align_mixed_bool_and_pa_scores():
    rows = [
        {"id": "a", "correct": True, "pa_score": 0.75},
        {"id": "b", "correct": False, "execution_failed": True},
        {"id": "c", "pa_score": 0.5},
    ]
    m = S.rows_to_correctness(rows)
    assert m == {"a": 1.0, "b": 0.0, "c": 0.5}
    bad = [{"id": "a", "execution_failed": False}]
    with pytest.raises(S.AnalysisError, match="no correctness"):
        S.rows_to_correctness(bad)


def test_read_correctness_jsonl(tmp_path):
    p = tmp_path / "per_question.jsonl"
    rows = [
        {"id": "q1", "correct": True},
        {"id": "q2", "correct": False},
        {"id": "q3", "execution_failed": True},
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    m = S.read_correctness_jsonl(p)
    assert m == {"q1": 1.0, "q2": 0.0, "q3": 0.0}
    p2 = tmp_path / "bad.jsonl"
    p2.write_text('{"id": "x", "correct": true}\nnot-json\n', encoding="utf-8")
    with pytest.raises(S.AnalysisError, match="invalid JSON"):
        S.read_correctness_jsonl(p2)


# ---------------------------------------------------------------------------
# permutation test
# ---------------------------------------------------------------------------


def test_permutation_exact_known_value():
    # 10 positive differences, 30 zeros -> exact two-sided p = 2/2^10
    a = [1.0] * 10 + [0.0] * 30
    b = [0.0] * 40
    r = S.paired_permutation_test(a, b)
    assert r["exact"] is True
    assert r["n"] == 40
    assert r["n_nonzero"] == 10
    assert r["n_zero"] == 30
    assert r["n_permutations"] == 1 << 10
    assert r["observed"] == pytest.approx(0.25)
    assert r["p_value"] == pytest.approx(2 / 1024)

    g = S.paired_permutation_test(a, b, alternative="greater")
    assert g["p_value"] == pytest.approx(1 / 1024)
    l = S.paired_permutation_test(a, b, alternative="less")
    assert l["p_value"] == pytest.approx(1.0)


def test_permutation_zero_diff_and_one_sample():
    a = [1, 1, 0, 0]
    r = S.paired_permutation_test(a, a)
    assert r["p_value"] == 1.0 and r["exact"] is True
    assert r["n_nonzero"] == 0
    # one non-zero diff: both sign assignments are as extreme -> p = 1.0
    r1 = S.paired_permutation_test([1.0], [0.0])
    assert r1["p_value"] == pytest.approx(1.0)
    assert r1["exact"] is True


def test_permutation_monte_carlo_reproducible():
    rng = __import__("numpy").random.default_rng(123)
    a = rng.integers(0, 2, size=200).astype(float)
    b = rng.integers(0, 2, size=200).astype(float)
    r1 = S.paired_permutation_test(a, b, n_permutations=2000, seed=11)
    r2 = S.paired_permutation_test(a, b, n_permutations=2000, seed=11)
    assert r1["exact"] is False
    assert r1["p_value"] == r2["p_value"]
    assert 0.0 <= r1["p_value"] <= 1.0
    assert r1["n_permutations"] == 2000
    with pytest.raises(S.AnalysisError):
        S.paired_permutation_test(a, b, alternative="bogus")


# ---------------------------------------------------------------------------
# bootstrap
# ---------------------------------------------------------------------------


def test_bootstrap_reproducible_and_known_boundaries():
    a = [1.0] * 12 + [0.0] * 8
    b = [1.0] * 8 + [0.0] * 12
    r1 = S.paired_bootstrap_ci(a, b, n_resamples=2000, seed=7)
    r2 = S.paired_bootstrap_ci(a, b, n_resamples=2000, seed=7)
    assert r1["estimate"] == pytest.approx(0.2)
    assert r1["ci_low"] == r2["ci_low"] and r1["ci_high"] == r2["ci_high"]
    assert r1["ci_low"] <= r1["estimate"] <= r1["ci_high"]
    r3 = S.paired_bootstrap_ci(a, b, n_resamples=2000, seed=8)
    assert r3["estimate"] == pytest.approx(0.2)

    # all a correct, all b wrong -> degenerate CI [1, 1]
    r = S.paired_bootstrap_ci([1.0] * 10, [0.0] * 10, n_resamples=500, seed=0)
    assert r["estimate"] == 1.0
    assert r["ci_low"] == 1.0 and r["ci_high"] == 1.0

    # zero differences -> CI [0, 0]
    r0 = S.paired_bootstrap_ci(a, a, n_resamples=500, seed=0)
    assert r0["ci_low"] == 0.0 and r0["ci_high"] == 0.0
    with pytest.raises(S.AnalysisError):
        S.paired_bootstrap_ci(a, b, n_resamples=0)
    with pytest.raises(S.AnalysisError):
        S.paired_bootstrap_ci(a, b, alpha=1.5)


def test_bootstrap_mean_ci_single_sample():
    r = S.bootstrap_mean_ci([1.0, 2.0, 3.0, 4.0, 5.0], n_resamples=1000, seed=3)
    assert r["estimate"] == pytest.approx(3.0)
    assert r["ci_low"] <= 3.0 <= r["ci_high"]
    with pytest.raises(S.AnalysisError):
        S.bootstrap_mean_ci([])


# ---------------------------------------------------------------------------
# Wilcoxon
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not S.scipy_available(), reason="scipy not installed")
def test_wilcoxon_scipy_known_value():
    a = [1.0] * 10 + [0.0] * 30
    b = [0.0] * 40
    r = S.wilcoxon_signed_rank(a, b)
    assert r["method"] == "scipy"
    assert r["n_nonzero"] == 10 and r["n_zero"] == 30
    assert r["p_value"] == pytest.approx(0.001953125)
    assert r["statistic"] == pytest.approx(0.0)
    # all zeros: no test, p=1
    z = S.wilcoxon_signed_rank(a, a)
    assert z["p_value"] == 1.0 and z["method"] == "none" and z["n_nonzero"] == 0
    # single non-zero pair: scipy returns p=1; must not crash
    one = S.wilcoxon_signed_rank([1.0], [0.0])
    assert one["p_value"] == pytest.approx(1.0)


def test_wilcoxon_forced_fallback():
    a = [1.0] * 10 + [0.0] * 30
    b = [0.0] * 40
    r = S.wilcoxon_signed_rank(a, b, force_fallback=True)
    assert r["method"] == "numpy_fallback_normal"
    assert r["n_nonzero"] == 10 and r["n_zero"] == 30
    assert 0.0 < r["p_value"] <= 1.0
    z = S.wilcoxon_signed_rank(a, a, force_fallback=True)
    assert z["p_value"] == 1.0


def test_wilcoxon_no_scipy_path(monkeypatch):
    monkeypatch.setattr(S, "_HAVE_SCIPY", False)
    a = [1, 1, 0, 0, 1, 0, 1, 1]
    b = [0, 1, 0, 0, 0, 0, 1, 0]
    r = S.wilcoxon_signed_rank(a, b)
    assert r["method"] == "numpy_fallback_normal"
    assert 0.0 <= r["p_value"] <= 1.0
    assert r["n"] == 8
    with pytest.raises(S.AnalysisError):
        S.wilcoxon_signed_rank(a, b, zero_method="pratt")


# ---------------------------------------------------------------------------
# Holm-Bonferroni
# ---------------------------------------------------------------------------


def test_holm_known_example():
    p = [0.01, 0.04, 0.03, 0.005]
    r = S.holm_bonferroni(p, alpha=0.05)
    assert r["n"] == 4
    assert r["p_adjusted"] == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert r["reject"] == [True, False, False, True]
    assert r["order"] == [3, 0, 2, 1]


def test_holm_ties_empty_and_invalid():
    r = S.holm_bonferroni([0.01, 0.01], alpha=0.05)
    assert r["p_adjusted"] == pytest.approx([0.02, 0.02])
    assert all(r["reject"])
    e = S.holm_bonferroni([], alpha=0.05)
    assert e["n"] == 0 and e["reject"] == [] and e["p_adjusted"] == []
    # mapping labels preserved
    m = S.holm_bonferroni({"a": 0.01, "b": 0.04}, alpha=0.05)
    assert m["labels"] == ["a", "b"]
    assert m["p_adjusted"] == pytest.approx([0.02, 0.04])
    for bad in ([-0.1], [1.1], [float("nan")], [True], ["0.1"]):
        with pytest.raises(S.AnalysisError):
            S.holm_bonferroni(bad)


# ---------------------------------------------------------------------------
# summary / effect size
# ---------------------------------------------------------------------------


def test_summarize_mean_std_and_single_value():
    r = S.summarize([1.0, 2.0, 3.0])
    assert r["n"] == 3
    assert r["mean"] == pytest.approx(2.0)
    assert r["std"] == pytest.approx(1.0)
    assert r["sem"] == pytest.approx(1.0 / math.sqrt(3))
    assert r["min"] == 1.0 and r["max"] == 3.0
    one = S.summarize([0.5])
    assert one["n"] == 1 and one["std"] is None and one["sem"] is None
    assert "n/a" in one["mean_std"]
    with pytest.raises(S.AnalysisError):
        S.summarize([])
    with pytest.raises(S.AnalysisError):
        S.summarize([1.0, float("nan")])


def test_effect_size_known_and_degenerate():
    a = [1, 1, 0, 0]
    b = [0, 1, 0, 0]
    e = S.paired_effect_size(a, b)
    assert e["mean_diff"] == pytest.approx(0.25)
    assert e["std_diff"] == pytest.approx(0.5)
    assert e["cohens_dz"] == pytest.approx(0.5)
    assert e["relative_diff"] == pytest.approx(1.0)

    const = S.paired_effect_size([1, 1, 1], [0, 0, 0])
    assert const["std_diff"] == 0.0
    assert math.isinf(const["cohens_dz"]) and const["cohens_dz"] > 0
    zero = S.paired_effect_size([1, 0], [1, 0])
    assert zero["cohens_dz"] == 0.0
    one = S.paired_effect_size([1], [0])
    assert one["cohens_dz"] is None


def test_paired_summary_bundles_all_analyses():
    a = [1.0] * 10 + [0.0] * 30
    b = [0.0] * 40
    r = S.paired_summary(a, b, n_resamples=500, n_permutations=1000, seed=5)
    assert r["test"] == "paired_summary"
    assert r["n"] == 40
    assert r["mean_diff"] == pytest.approx(0.25)
    assert r["bootstrap"]["estimate"] == pytest.approx(0.25)
    assert r["permutation"]["p_value"] == pytest.approx(2 / 1024)
    assert r["effect_size"]["cohens_dz"] == pytest.approx(0.25 / (7.5 / 39.0) ** 0.5)
    assert r["alignment"]["n"] == 40
    assert "p_value" in r["wilcoxon"]
