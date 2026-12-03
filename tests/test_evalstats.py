import math

import pytest

from kirtis.evalstats import (
    classify_stress_error,
    cluster_bootstrap_diff,
    expected_calibration_error,
    mcnemar_exact,
    wilson_interval,
)


def test_wilson_interval_matches_reference_values():
    lo, hi = wilson_interval(4671, 4696)
    # Reference: Wilson 95% for 4671/4696 = [99.22%, 99.64%]
    assert lo == pytest.approx(0.9922, abs=2e-4)
    assert hi == pytest.approx(0.9964, abs=2e-4)
    # Degenerate proportions stay inside [0, 1] and never collapse to a zero-width interval
    lo0, hi0 = wilson_interval(15, 15)
    assert hi0 == 1.0 and 0.78 < lo0 < 0.82
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_mcnemar_exact_is_symmetric_and_calibrated():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(5, 5) == 1.0
    assert mcnemar_exact(89, 11) == mcnemar_exact(11, 89)
    assert mcnemar_exact(89, 11) < 1e-10
    # 9 vs 3 discordant pairs: exact two-sided p = 2 * P(X <= 3 | n=12, p=.5) = 0.1460
    assert mcnemar_exact(9, 3) == pytest.approx(0.1460, abs=1e-4)


def test_cluster_bootstrap_diff_brackets_the_point_estimate():
    # A misses every 10th token, B every 5th, so the gap is spread over all 20 sentences
    hits_a = [i % 10 != 0 for i in range(100)]
    hits_b = [i % 5 != 0 for i in range(100)]
    clusters = [i // 5 for i in range(100)]
    diff, lo, hi = cluster_bootstrap_diff(hits_a, hits_b, clusters, n_boot=500, seed=1)
    assert diff == pytest.approx(0.10)
    assert lo <= diff <= hi
    assert lo > 0.0
    same = cluster_bootstrap_diff(hits_a, hits_a, clusters, n_boot=200)
    assert same == (0.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        cluster_bootstrap_diff([True], [True, False], [0])


def test_expected_calibration_error():
    assert expected_calibration_error([]) == 0.0
    # Perfectly confident and always right -> 0; perfectly confident and always wrong -> 1
    assert expected_calibration_error([(1.0, True)] * 10) == 0.0
    assert expected_calibration_error([(1.0, False)] * 10) == pytest.approx(1.0)
    # 80% confidence, 60% accuracy in one bin -> 0.2
    pairs = [(0.8, True)] * 6 + [(0.8, False)] * 4
    assert math.isclose(expected_calibration_error(pairs), 0.2, abs_tol=1e-9)


def test_classify_stress_error_kinds():
    assert classify_stress_error("kalbõs", "kalbõs") is None
    assert classify_stress_error("kalbos", "kalbõs") == "missing_mark"
    assert classify_stress_error("LSDPF", "LSDPF") is None
    assert classify_stress_error("Kubìlius", "Kubilius") == "spurious_mark"
    assert classify_stress_error("kal̃bos", "kalbõs") == "wrong_syllable"
    # Same syllable, different tone (acute on the first vs tilde on the second diphthong letter)
    assert classify_stress_error("áukštas", "aũkštas") == "wrong_tone"
    assert classify_stress_error("nàmo", "nãmo") == "wrong_tone"
