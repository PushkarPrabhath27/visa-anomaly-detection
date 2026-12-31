"""Pure NumPy/stdlib evaluation metrics for binary anomaly detection."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

DEFAULT_BOOTSTRAP_RESAMPLES = 10000
DEFAULT_BOOTSTRAP_CI_LEVEL = 0.95
DEFAULT_SANITY_AUROC_LOW = 0.60
DEFAULT_SANITY_AUROC_HIGH = 0.999


def _validate_labels_and_scores(
    labels: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    *,
    require_both_classes: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate 1D binary labels (0/1) and finite 1D float scores of equal length."""
    y = np.asarray(labels)
    s = np.asarray(scores, dtype=np.float64)
    if y.ndim != 1 or s.ndim != 1:
        raise ValueError(f"Expected 1D labels and scores, got shapes {y.shape} and {s.shape}.")
    if y.size == 0 or y.size != s.size:
        raise ValueError(f"Labels and scores must be non-empty and equal length, got {y.size} vs {s.size}.")
    if not np.isfinite(s).all():
        raise ValueError("scores contains NaN or infinite values.")
    unique_vals = set(np.unique(y).tolist())
    if not unique_vals.issubset({0, 1, 0.0, 1.0}):
        raise ValueError(f"labels must contain only binary 0/1 values, got {sorted(unique_vals)}.")
    y_int = y.astype(np.int64)
    if require_both_classes and (int(np.sum(y_int == 0)) == 0 or int(np.sum(y_int == 1)) == 0):
        raise ValueError("labels must contain at least one good (0) and one defective (1) sample.")
    return y_int, s


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Compute 1-based average ranks with proper tie handling (pure NumPy).

    # O(n log n) time · O(n) space
    """
    n = values.size
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    ranks = np.empty(n, dtype=np.float64)

    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (float(i) + float(j)) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    return ranks


def compute_auroc(
    labels: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
) -> float:
    """Compute exact Mann-Whitney U / rank-based AUROC handling ties properly.

    Uses average ranks for tied scores. Higher score means more anomalous
    (label ``1``).

    Args:
        labels: 1D binary ground-truth labels (``0`` = good, ``1`` = defective).
        scores: 1D finite anomaly scores.

    Returns:
        AUROC score in ``[0.0, 1.0]``.

    Raises:
        ValueError: If inputs are invalid, non-finite, or missing either class.
    """
    y, s = _validate_labels_and_scores(labels, scores, require_both_classes=True)
    pos_mask = y == 1
    n_pos = int(np.sum(pos_mask))
    n_neg = int(y.size - n_pos)

    ranks = _average_ranks(s)
    rank_sum_pos = float(np.sum(ranks[pos_mask]))
    u_stat = rank_sum_pos - (float(n_pos) * float(n_pos + 1) / 2.0)
    auroc = u_stat / (float(n_pos) * float(n_neg))
    auroc = float(min(1.0, max(0.0, auroc)))
    assert math.isfinite(auroc) and 0.0 <= auroc <= 1.0, f"Invalid AUROC: {auroc}"
    return auroc


def compute_roc_curve(
    labels: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute ROC curve ``(fpr, tpr, thresholds)`` starting at ``(0,0)`` and ending at ``(1,1)``.

    Uses exact descending distinct-threshold traversal consistent with strict
    tie grouping.

    Args:
        labels: 1D binary ground-truth labels (``0`` = good, ``1`` = defective).
        scores: 1D finite anomaly scores.

    Returns:
        Tuple of 1D float64 arrays ``(fpr, tpr, thresholds)``.
    """
    y, s = _validate_labels_and_scores(labels, scores, require_both_classes=True)
    n_pos = float(np.sum(y == 1))
    n_neg = float(np.sum(y == 0))

    desc_order = np.argsort(-s, kind="mergesort")
    y_sorted = y[desc_order]
    s_sorted = s[desc_order]

    distinct_ends = np.r_[np.where(np.diff(s_sorted) != 0)[0], y_sorted.size - 1]
    tps = np.cumsum(y_sorted)[distinct_ends].astype(np.float64)
    fps = (1 + distinct_ends - tps).astype(np.float64)
    thresholds = s_sorted[distinct_ends]

    fpr = np.r_[0.0, fps / n_neg]
    tpr = np.r_[0.0, tps / n_pos]
    thr = np.r_[np.inf, thresholds]

    assert fpr[0] == 0.0 and tpr[0] == 0.0
    assert math.isclose(float(fpr[-1]), 1.0, abs_tol=1e-12)
    assert math.isclose(float(tpr[-1]), 1.0, abs_tol=1e-12)
    return fpr, tpr, thr


def compute_confusion_metrics(
    labels: Sequence[int] | np.ndarray,
    decisions: Sequence[int | bool] | np.ndarray,
) -> dict[str, int | float]:
    """Compute confusion matrix counts and factory error rates from binary decisions.

    Decision ``1`` / ``True`` means reject (predicted defective); ``0`` / ``False``
    means pass (predicted good).

    Args:
        labels: 1D binary ground-truth labels (``0`` = good, ``1`` = defective).
        decisions: 1D binary/boolean predicted decisions.

    Returns:
        Dictionary containing ``tp``, ``fp``, ``tn``, ``fn``, ``defective_total``,
        ``good_total``, ``missed_defects``, ``missed_defect_rate``,
        ``false_rejects``, and ``false_reject_rate``.
    """
    y = np.asarray(labels)
    d = np.asarray(decisions)
    if y.ndim != 1 or d.ndim != 1 or y.size == 0 or y.size != d.size:
        raise ValueError(f"Expected non-empty equal-length 1D arrays, got {y.shape} and {d.shape}.")
    if d.dtype == np.bool_:
        d_int = d.astype(np.int64)
    else:
        uniq_d = set(np.unique(d).tolist())
        if not uniq_d.issubset({0, 1, 0.0, 1.0}):
            raise ValueError(f"decisions must be binary 0/1 or bool, got {sorted(uniq_d)}.")
        d_int = d.astype(np.int64)

    uniq_y = set(np.unique(y).tolist())
    if not uniq_y.issubset({0, 1, 0.0, 1.0}):
        raise ValueError(f"labels must be binary 0/1, got {sorted(uniq_y)}.")
    y_int = y.astype(np.int64)

    tp = int(np.sum((y_int == 1) & (d_int == 1)))
    fn = int(np.sum((y_int == 1) & (d_int == 0)))
    fp = int(np.sum((y_int == 0) & (d_int == 1)))
    tn = int(np.sum((y_int == 0) & (d_int == 0)))

    defective_total = tp + fn
    good_total = fp + tn
    missed_defect_rate = float(fn / defective_total) if defective_total > 0 else float("nan")
    false_reject_rate = float(fp / good_total) if good_total > 0 else float("nan")

    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "defective_total": defective_total,
        "good_total": good_total,
        "missed_defects": fn,
        "missed_defect_rate": missed_defect_rate,
        "false_rejects": fp,
        "false_reject_rate": false_reject_rate,
    }


def bootstrap_metrics_ci(
    labels: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    threshold: float,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    ci_level: float = DEFAULT_BOOTSTRAP_CI_LEVEL,
    seed: int = 0,
) -> dict[str, tuple[float, float]]:
    """Compute stratified bootstrap confidence intervals on test images.

    Resamples good (``0``) and defective (``1``) images separately with
    replacement so every resample preserves class counts and contains both classes.

    Args:
        labels: 1D binary ground-truth labels (``0`` = good, ``1`` = defective).
        scores: 1D finite image anomaly scores.
        threshold: Locked decision threshold (reject strictly when ``score > threshold``).
        n_resamples: Number of bootstrap resamples (must be >= 1).
        ci_level: Confidence level in ``(0, 1)`` (default ``0.95``).
        seed: Non-negative seed for deterministic resampling.

    Returns:
        Dictionary mapping ``auroc``, ``missed_defect_rate``, and
        ``false_reject_rate`` to ``(ci_low, ci_high)`` tuples.
    """
    y, s = _validate_labels_and_scores(labels, scores, require_both_classes=True)
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}")
    if not (0.0 < ci_level < 1.0):
        raise ValueError(f"ci_level must be strictly in (0, 1), got {ci_level}")
    if not math.isfinite(float(threshold)):
        raise ValueError(f"threshold must be finite, got {threshold}")
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")

    good_scores = s[y == 0]
    def_scores = s[y == 1]
    n_good = good_scores.size
    n_def = def_scores.size
    thr = float(threshold)
    rng = np.random.default_rng(seed)

    aurocs = np.empty(n_resamples, dtype=np.float64)
    missed_rates = np.empty(n_resamples, dtype=np.float64)
    false_rates = np.empty(n_resamples, dtype=np.float64)

    boot_labels = np.concatenate([np.zeros(n_good, dtype=np.int64), np.ones(n_def, dtype=np.int64)])
    good_reject = (good_scores > thr).astype(np.float64)
    def_miss = (def_scores <= thr).astype(np.float64)

    for idx in range(n_resamples):
        g_idx = rng.integers(0, n_good, size=n_good)
        d_idx = rng.integers(0, n_def, size=n_def)
        boot_scores = np.concatenate([good_scores[g_idx], def_scores[d_idx]])
        aurocs[idx] = compute_auroc(boot_labels, boot_scores)
        false_rates[idx] = float(np.mean(good_reject[g_idx]))
        missed_rates[idx] = float(np.mean(def_miss[d_idx]))

    alpha = 0.5 * (1.0 - float(ci_level))
    q_low = alpha * 100.0
    q_high = (1.0 - alpha) * 100.0

    def _ci_pair(arr: np.ndarray) -> tuple[float, float]:
        low, high = np.percentile(arr, [q_low, q_high])
        return float(low), float(high)

    return {
        "auroc": _ci_pair(aurocs),
        "missed_defect_rate": _ci_pair(missed_rates),
        "false_reject_rate": _ci_pair(false_rates),
    }


def check_sanity_alarms(
    auroc: float,
    low: float = DEFAULT_SANITY_AUROC_LOW,
    high: float = DEFAULT_SANITY_AUROC_HIGH,
) -> list[str]:
    """Flag implausibly low or high AUROC values that suggest bugs or leakage.

    Args:
        auroc: Computed AUROC value.
        low: Lower sanity threshold (warns if ``auroc <= low``).
        high: Upper sanity threshold (warns if ``auroc >= high``).

    Returns:
        List of warning strings (empty if no alarm triggered).
    """
    val = float(auroc)
    if not math.isfinite(val):
        return [f"SANITY ALARM: AUROC is non-finite ({val})."]
    warnings: list[str] = []
    if val <= float(low):
        warnings.append(
            f"SANITY ALARM: AUROC={val:.6f} <= {float(low):.3f} (check score direction, "
            "preprocessing mismatch, or broken memory bank)."
        )
    if val >= float(high):
        warnings.append(
            f"SANITY ALARM: AUROC={val:.6f} >= {float(high):.3f} (check for data leakage, "
            "duplicate images, or trivially easy test set)."
        )
    return warnings


def summarize_across_seeds(
    per_seed_rows: Sequence[Mapping[str, Any]],
    metric_keys: Sequence[str] = (
        "auroc",
        "missed_defect_rate",
        "false_reject_rate",
    ),
) -> list[dict[str, Any]]:
    """Aggregate per-seed metrics **within each product separately**.

    Never averages different products (e.g., ``pcb1`` and ``capsules``) together.

    Args:
        per_seed_rows: Sequence of row dicts each containing ``product``, ``seed``,
            and numeric values for ``metric_keys``.
        metric_keys: Metric column names to summarize.

    Returns:
        List of per-product summary dicts with ``product``, ``n_seeds``, and
        ``{metric}_mean``, ``{metric}_std``, ``{metric}_min``, ``{metric}_max``.
    """
    by_product: dict[str, list[Mapping[str, Any]]] = {}
    for row in per_seed_rows:
        product = str(row["product"])
        by_product.setdefault(product, []).append(row)

    summary_rows: list[dict[str, Any]] = []
    for product in sorted(by_product):
        rows = by_product[product]
        n_seeds = len(rows)
        entry: dict[str, Any] = {"product": product, "n_seeds": n_seeds}
        for key in metric_keys:
            vals = np.asarray([float(r[key]) for r in rows], dtype=np.float64)
            if not np.isfinite(vals).all():
                raise ValueError(f"Non-finite values for metric '{key}' in product '{product}'.")
            entry[f"{key}_mean"] = float(np.mean(vals))
            entry[f"{key}_std"] = float(np.std(vals, ddof=1)) if n_seeds > 1 else 0.0
            entry[f"{key}_min"] = float(np.min(vals))
            entry[f"{key}_max"] = float(np.max(vals))
        summary_rows.append(entry)
    return summary_rows
