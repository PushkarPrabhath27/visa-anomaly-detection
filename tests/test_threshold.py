"""Unit tests for src/threshold.py (conformal quantile, boundary, warnings)."""

from __future__ import annotations

import numpy as np
import pytest

from src.threshold import (
    compute_all_thresholds,
    compute_conformal_threshold,
    predict_reject,
)


@pytest.mark.parametrize(
    ("n", "target_fpr", "expected_k", "expected_threshold"),
    [
        # n=19 -> ceil(20 * 0.95) = ceil(19.0) = 19 -> 19th smallest = 19.0
        (19, 0.05, 19, 19.0),
        # n=108 -> ceil(109 * 0.95) = ceil(103.55) = 104 -> 104.0
        (108, 0.05, 104, 104.0),
        # n=181 -> ceil(182 * 0.95) = ceil(172.9) = 173 -> 173.0
        (181, 0.05, 173, 173.0),
    ],
)
def test_compute_conformal_threshold_hand_computed(
    n: int,
    target_fpr: float,
    expected_k: int,
    expected_threshold: float,
) -> None:
    # Unsorted input to verify sorting inside compute_conformal_threshold.
    scores = np.arange(1, n + 1, dtype=np.float64)[::-1]
    res = compute_conformal_threshold(scores, target_fpr=target_fpr)
    assert res["n"] == n
    assert res["k"] == expected_k
    assert res["k_raw"] == expected_k
    assert res["clamped"] is False
    assert res["warning"] is None
    assert np.isclose(res["threshold"], expected_threshold)


def test_predict_reject_strict_greater_than_boundary() -> None:
    scores = np.array([0.5, 1.0, 1.00001], dtype=np.float64)
    preds = predict_reject(scores, threshold=1.0)
    assert preds.dtype == bool
    np.testing.assert_array_equal(preds, np.array([False, False, True]))


def test_k_overflow_clamp_with_warning() -> None:
    # n=8, target_fpr=0.01 -> ceil(9 * 0.99) = ceil(8.91) = 9 > 8 -> clamp to 8
    scores = np.linspace(0.1, 0.8, 8)
    res = compute_conformal_threshold(scores, target_fpr=0.01, k_overflow_policy="clamp_to_n_with_warning")
    assert res["n"] == 8
    assert res["k_raw"] == 9
    assert res["k"] == 8
    assert res["clamped"] is True
    assert res["warning"] is not None
    assert np.isclose(res["threshold"], 0.8)

    with pytest.raises(ValueError):
        compute_conformal_threshold(scores, target_fpr=0.01, k_overflow_policy="raise")


def test_compute_conformal_threshold_rejects_nan_and_empty() -> None:
    with pytest.raises(ValueError):
        compute_conformal_threshold([])
    with pytest.raises(ValueError):
        compute_conformal_threshold([0.1, np.nan, 0.3])
    with pytest.raises(ValueError):
        compute_conformal_threshold([0.1, np.inf, 0.3])
    with pytest.raises(ValueError):
        compute_conformal_threshold([0.1, 0.2], target_fpr=0.0)


def test_compute_all_thresholds_reports_small_n_warning() -> None:
    scores = np.linspace(0.1, 1.0, 50)
    out = compute_all_thresholds(scores, primary_fpr=0.05, secondary_fprs=(0.01, 0.10))
    assert out["n"] == 50
    assert "0.01" in out["secondary"]
    assert "0.10" in out["secondary"]
    assert out["secondary"]["0.01"]["clamped"] is True
    assert len(out["reliability_warnings"]) >= 1
