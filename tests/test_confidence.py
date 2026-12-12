"""Tests for the confidence scoring model and anti-hallucination guarantees."""

import pytest

from pi_search.confidence import compute_confidence, interpret_confidence


def test_exact_confidence_formula_weights():
    c = compute_confidence(S=0.8, R=1.0, V=0.9, K=0.8, D=1.0)
    expected = round(100.0 * (0.25 * 0.8 + 0.10 * 1.0 + 0.35 * 0.9 + 0.15 * 0.8 + 0.15 * 1.0), 2)
    assert c.score == pytest.approx(expected)
    assert c.interpretation == "High confidence"
    assert c.passed


def test_matching_digits_alone_never_yield_high_confidence():
    # Exact pi match (R=1.0) and clean decoding (D=1.0), but zero verification (V=0)
    c_pure_match = compute_confidence(S=0.0, R=1.0, V=0.0, K=0.0, D=1.0)
    assert c_pure_match.score == 25.0
    assert c_pure_match.interpretation == "Weak evidence"
    assert not c_pure_match.passed

    # Even if semantically aligned (S=0.8), unverified match must not pass
    c_unverified = compute_confidence(S=0.8, R=1.0, V=0.0, K=0.2, D=1.0)
    assert c_unverified.score < 50.0
    assert not c_unverified.passed

    # Contradicted match zeroes V and K and fails explicitly
    c_contra = compute_confidence(S=1.0, R=1.0, V=0.9, K=0.9, D=1.0, contradicted=True)
    assert c_contra.V == 0.0
    assert c_contra.K == 0.0
    assert c_contra.score == 50.0
    assert not c_contra.passed


def test_interpretation_bands():
    assert interpret_confidence(95.0) == "Strongly supported"
    assert interpret_confidence(82.0) == "High confidence"
    assert interpret_confidence(60.0) == "Partially supported"
    assert interpret_confidence(35.0) == "Weak evidence"
    assert interpret_confidence(10.0) == "Insufficient evidence"
