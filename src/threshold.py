"""Conformal-style validation-only anomaly thresholding (Decision D10)."""

from __future__ import annotations

import logging
import math
from typing import Any, Sequence

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_PRIMARY_FPR = 0.05
DEFAULT_SECONDARY_FPRS: tuple[float, ...] = (0.01, 0.10)
DEFAULT_K_OVERFLOW_POLICY = "clamp_to_n_with_warning"
SMALL_N_WARNING_THRESHOLD = 100
EXTREME_FPR_NOISE_N = 150


def compute_conformal_threshold(
    val_scores: Sequence[float] | np.ndarray,
    target_fpr: float = DEFAULT_PRIMARY_FPR,
    k_overflow_policy: str = DEFAULT_K_OVERFLOW_POLICY,
) -> dict[str, Any]:
    """Compute a distribution-free pass/fail threshold from good validation scores.

    Sorts ``n`` validation scores ascending and selects the ``k``-th smallest
    value where ``k = ceil((n + 1) * (1 - target_fpr))``. An image is rejected
    only when ``score > threshold``.

    Args:
        val_scores: 1D sequence of finite anomaly scores from good validation images.
        target_fpr: Target false-reject rate in ``(0, 1)`` (e.g., ``0.05``).
        k_overflow_policy: Action when ``k > n``; ``"clamp_to_n_with_warning"``
            clamps ``k = n`` and attaches a warning string, otherwise raises.

    Returns:
        Dictionary with keys ``threshold``, ``n``, ``k``, ``k_raw``,
        ``target_fpr``, ``clamped``, and ``warning``.

    Raises:
        ValueError: If scores are empty, non-1D, non-finite, or ``target_fpr`` is invalid,
            or ``k > n`` under a strict policy.
    """
    scores = np.asarray(val_scores, dtype=np.float64)
    if scores.ndim != 1 or scores.size == 0:
        raise ValueError(f"Expected non-empty 1D val_scores, got shape {scores.shape}")
    if not np.isfinite(scores).all():
        raise ValueError("val_scores contains NaN or infinite values.")
    if not (0.0 < target_fpr < 1.0):
        raise ValueError(f"target_fpr must be strictly in (0, 1), got {target_fpr}")

    n = int(scores.size)
    sorted_scores = np.sort(scores)
    k_raw = int(math.ceil((n + 1) * (1.0 - float(target_fpr))))
    clamped = False
    warning: str | None = None

    if k_raw > n:
        if k_overflow_policy == DEFAULT_K_OVERFLOW_POLICY:
            k = n
            clamped = True
            warning = (
                f"k_raw={k_raw} exceeds n={n} for target_fpr={target_fpr}; "
                f"clamped k to n={n} (max validation score). Estimate is conservative/noisy."
            )
            logger.warning(warning)
        else:
            raise ValueError(
                f"k_raw={k_raw} exceeds n={n} for target_fpr={target_fpr} "
                f"(policy={k_overflow_policy!r})."
            )
    else:
        k = max(1, k_raw)

    threshold = float(sorted_scores[k - 1])
    assert math.isfinite(threshold), f"Computed non-finite threshold: {threshold}"

    return {
        "threshold": threshold,
        "n": n,
        "k": k,
        "k_raw": k_raw,
        "target_fpr": float(target_fpr),
        "clamped": clamped,
        "warning": warning,
    }


def predict_reject(
    scores: Sequence[float] | np.ndarray,
    threshold: float,
) -> np.ndarray:
    """Predict anomaly rejection strictly when ``score > threshold``.

    Args:
        scores: 1D sequence of finite image anomaly scores.
        threshold: Finite scalar threshold.

    Returns:
        Boolean NumPy array where ``True`` means reject (predicted defective)
        and ``False`` means pass (predicted good).
    """
    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D scores array, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("scores contains NaN or infinite values.")
    if not math.isfinite(float(threshold)):
        raise ValueError(f"threshold must be finite, got {threshold}")
    return arr > float(threshold)


def compute_all_thresholds(
    val_scores: Sequence[float] | np.ndarray,
    primary_fpr: float = DEFAULT_PRIMARY_FPR,
    secondary_fprs: Sequence[float] = DEFAULT_SECONDARY_FPRS,
    k_overflow_policy: str = DEFAULT_K_OVERFLOW_POLICY,
) -> dict[str, Any]:
    """Compute primary and secondary conformal thresholds with reliability notes.

    Args:
        val_scores: 1D sequence of finite good validation image scores.
        primary_fpr: Primary target false-reject rate (default ``0.05``).
        secondary_fprs: Secondary target rates (default ``(0.01, 0.10)``).
        k_overflow_policy: Policy when ``k > n``.

    Returns:
        Dictionary containing ``primary``, ``secondary`` (keyed by FPR string
        like ``"0.01"``), ``n``, and ``reliability_warnings``.
    """
    primary = compute_conformal_threshold(
        val_scores,
        target_fpr=primary_fpr,
        k_overflow_policy=k_overflow_policy,
    )
    secondary: dict[str, dict[str, Any]] = {}
    reliability_warnings: list[str] = []
    n = int(primary["n"])

    if n < SMALL_N_WARNING_THRESHOLD:
        reliability_warnings.append(
            f"Small validation set (n={n} < {SMALL_N_WARNING_THRESHOLD}): "
            "all tail thresholds have high variance."
        )
    if primary["warning"]:
        reliability_warnings.append(primary["warning"])

    for fpr in secondary_fprs:
        key = f"{float(fpr):.2f}"
        entry = compute_conformal_threshold(
            val_scores,
            target_fpr=float(fpr),
            k_overflow_policy=k_overflow_policy,
        )
        secondary[key] = entry
        if entry["warning"]:
            reliability_warnings.append(entry["warning"])
        elif float(fpr) <= 0.01 and n <= EXTREME_FPR_NOISE_N:
            reliability_warnings.append(
                f"Secondary FPR={float(fpr):.2f} on n={n} validation images is noisy "
                "(only ~1-2 images in the upper tail)."
            )

    return {
        "n": n,
        "primary": primary,
        "secondary": secondary,
        "reliability_warnings": reliability_warnings,
    }
