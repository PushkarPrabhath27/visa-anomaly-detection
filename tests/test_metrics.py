"""Unit tests for pure NumPy evaluation metrics (src/metrics.py)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.metrics import (
    bootstrap_metrics_ci,
    check_sanity_alarms,
    compute_auroc,
    compute_confusion_metrics,
    compute_roc_curve,
    summarize_across_seeds,
)


def test_auroc_perfect_inverted_and_all_tied() -> None:
    """AUROC equals 1.0 (perfect), 0.0 (inverted), and 0.5 (all tied)."""
    labels = [0, 0, 1, 1]
    assert math.isclose(compute_auroc(labels, [0.1, 0.2, 0.8, 0.9]), 1.0, abs_tol=1e-12)
    assert math.isclose(compute_auroc(labels, [0.9, 0.8, 0.2, 0.1]), 0.0, abs_tol=1e-12)
    assert math.isclose(compute_auroc(labels, [0.5, 0.5, 0.5, 0.5]), 0.5, abs_tol=1e-12)


def test_auroc_hand_computed_five_sample_with_ties() -> None:
    """Verify exact tie handling on a hand-computed 5-sample case.

    labels = [0, 0, 1, 1, 0], scores = [0.1, 0.5, 0.5, 0.9, 0.3]
    ranks (1-based avg): 0.1->1, 0.3->2, 0.5->3.5, 0.5->3.5, 0.9->5
    pos ranks = 3.5 + 5 = 8.5; U = 8.5 - 3 = 5.5; AUROC = 5.5 / 6.
    """
    labels = [0, 0, 1, 1, 0]
    scores = [0.1, 0.5, 0.5, 0.9, 0.3]
    expected = 5.5 / 6.0
    assert math.isclose(compute_auroc(labels, scores), expected, abs_tol=1e-12)


def test_score_direction_higher_is_more_anomalous() -> None:
    """Increasing defective scores raises AUROC; negating scores flips AUROC -> 1 - AUROC."""
    labels = [0, 0, 0, 1, 1, 1]
    scores = np.array([0.1, 0.2, 0.4, 0.3, 0.7, 0.9])
    a_pos = compute_auroc(labels, scores)
    a_neg = compute_auroc(labels, -scores)
    assert a_pos > 0.8
    assert math.isclose(a_pos + a_neg, 1.0, abs_tol=1e-12)


def test_auroc_rejects_invalid_inputs() -> None:
    """AUROC fails loudly on single-class labels, non-binary labels, or NaNs."""
    with pytest.raises(ValueError, match="both|at least one"):
        compute_auroc([0, 0, 0], [0.1, 0.2, 0.3])
    with pytest.raises(ValueError, match="binary"):
        compute_auroc([0, 1, 2], [0.1, 0.2, 0.3])
    with pytest.raises(ValueError, match="NaN|infinite"):
        compute_auroc([0, 1], [0.1, float("nan")])


def test_roc_curve_endpoints_and_monotonic() -> None:
    """ROC curve starts at (0,0), ends at (1,1), and is non-decreasing."""
    labels = [0, 0, 1, 1, 0, 1]
    scores = [0.1, 0.4, 0.4, 0.8, 0.2, 0.9]
    fpr, tpr, thr = compute_roc_curve(labels, scores)
    assert fpr.size == tpr.size == thr.size
    assert fpr[0] == 0.0 and tpr[0] == 0.0
    assert math.isclose(float(fpr[-1]), 1.0, abs_tol=1e-12)
    assert math.isclose(float(tpr[-1]), 1.0, abs_tol=1e-12)
    assert np.all(np.diff(fpr) >= -1e-12)
    assert np.all(np.diff(tpr) >= -1e-12)


def test_compute_confusion_metrics_hand_computed() -> None:
    """Verify exact TP/FP/TN/FN and missed/false-reject rates."""
    # labels:    good, good, good, good, def, def, def, def, def
    labels    = [0,    0,    0,    0,    1,   1,   1,   1,   1]
    decisions = [0,    0,    0,    1,    1,   1,   1,   0,   0]
    cm = compute_confusion_metrics(labels, decisions)
    assert cm["tp"] == 3
    assert cm["fn"] == 2
    assert cm["fp"] == 1
    assert cm["tn"] == 3
    assert cm["defective_total"] == 5
    assert cm["good_total"] == 4
    assert cm["missed_defects"] == 2
    assert cm["false_rejects"] == 1
    assert math.isclose(float(cm["missed_defect_rate"]), 2 / 5, abs_tol=1e-12)
    assert math.isclose(float(cm["false_reject_rate"]), 1 / 4, abs_tol=1e-12)


def test_bootstrap_metrics_ci_bounds_and_determinism() -> None:
    """Stratified bootstrap CIs are deterministic and bounded in [0, 1]."""
    labels = [0] * 10 + [1] * 10
    scores = [0.1 + 0.02 * i for i in range(10)] + [0.25 + 0.05 * i for i in range(10)]
    thr = 0.25
    ci1 = bootstrap_metrics_ci(labels, scores, thr, n_resamples=200, ci_level=0.95, seed=7)
    ci2 = bootstrap_metrics_ci(labels, scores, thr, n_resamples=200, ci_level=0.95, seed=7)
    assert ci1 == ci2
    for key in ("auroc", "missed_defect_rate", "false_reject_rate"):
        lo, hi = ci1[key]
        assert 0.0 <= lo <= hi <= 1.0


def test_check_sanity_alarms() -> None:
    """Sanity alarms trigger at <= 0.60 and >= 0.999, silent in between."""
    assert len(check_sanity_alarms(0.55)) == 1
    assert len(check_sanity_alarms(0.60)) == 1
    assert check_sanity_alarms(0.85) == []
    assert len(check_sanity_alarms(0.999)) == 1
    assert len(check_sanity_alarms(1.0)) == 1
    assert len(check_sanity_alarms(float("nan"))) == 1


def test_summarize_across_seeds_keeps_products_separate() -> None:
    """Cross-seed summary NEVER averages pcb1 and capsules together."""
    rows = [
        {"product": "pcb1", "seed": 0, "auroc": 0.90, "missed_defect_rate": 0.10, "false_reject_rate": 0.05},
        {"product": "pcb1", "seed": 1, "auroc": 0.94, "missed_defect_rate": 0.06, "false_reject_rate": 0.07},
        {"product": "capsules", "seed": 0, "auroc": 0.70, "missed_defect_rate": 0.40, "false_reject_rate": 0.08},
    ]
    summary = summarize_across_seeds(rows)
    assert len(summary) == 2
    by_prod = {r["product"]: r for r in summary}
    assert by_prod["pcb1"]["n_seeds"] == 2
    assert math.isclose(by_prod["pcb1"]["auroc_mean"], 0.92, abs_tol=1e-12)
    assert math.isclose(by_prod["pcb1"]["auroc_std"], math.sqrt(0.0008), abs_tol=1e-12)
    assert by_prod["capsules"]["n_seeds"] == 1
    assert math.isclose(by_prod["capsules"]["auroc_mean"], 0.70, abs_tol=1e-12)
    assert by_prod["capsules"]["auroc_std"] == 0.0
