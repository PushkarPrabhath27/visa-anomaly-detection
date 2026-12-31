"""Independent verification of Phase 3 metrics directly from per-image CSV."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from src.metrics import compute_auroc, compute_confusion_metrics

DEFAULT_TOL = 1e-9
INT_FIELDS: tuple[str, ...] = (
    "tp",
    "fp",
    "tn",
    "fn",
    "defective_total",
    "good_total",
    "missed_defects",
    "false_rejects",
)
FLOAT_FIELDS: tuple[str, ...] = (
    "auroc",
    "missed_defect_rate",
    "false_reject_rate",
)


def _group_per_image_rows(per_image_csv_path: Path) -> dict[tuple[str, int], list[dict[str, Any]]]:
    """Load and group ``per_image_scores.csv`` rows by ``(product, seed)``."""
    if not per_image_csv_path.is_file():
        raise FileNotFoundError(f"per_image_scores CSV not found: {per_image_csv_path}")

    grouped: dict[tuple[str, int], list[dict[str, Any]]] = {}
    with per_image_csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f"CSV is empty: {per_image_csv_path}")
        required = {"product", "seed", "label", "score", "decision", "threshold"}
        missing = required - set(reader.fieldnames)
        if missing:
            raise ValueError(f"Missing columns {sorted(missing)} in {per_image_csv_path}")

        for row in reader:
            key = (row["product"].strip(), int(row["seed"]))
            grouped.setdefault(key, []).append(
                {
                    "label": int(row["label"]),
                    "score": float(row["score"]),
                    "decision": int(row["decision"]),
                    "threshold": float(row["threshold"]),
                }
            )
    return grouped


def _load_metrics_rows(metrics_csv_path: Path) -> dict[tuple[str, int], dict[str, str]]:
    """Load ``metrics.csv`` indexed by ``(product, seed)``."""
    if not metrics_csv_path.is_file():
        raise FileNotFoundError(f"metrics CSV not found: {metrics_csv_path}")

    indexed: dict[tuple[str, int], dict[str, str]] = {}
    with metrics_csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f"CSV is empty: {metrics_csv_path}")
        for row in reader:
            key = (row["product"].strip(), int(row["seed"]))
            if key in indexed:
                raise ValueError(f"Duplicate (product, seed) key {key} in {metrics_csv_path}")
            indexed[key] = row
    return indexed


def verify_metrics_from_csv(
    per_image_csv_path: str | Path,
    metrics_csv_path: str | Path,
    tol: float = DEFAULT_TOL,
) -> dict[str, Any]:
    """Independently recompute and verify metrics directly from ``per_image_scores.csv``.

    Args:
        per_image_csv_path: Path to ``per_image_scores.csv``.
        metrics_csv_path: Path to ``metrics.csv``.
        tol: Maximum allowed absolute difference for floating-point metrics.

    Returns:
        Structured dictionary with ``all_matched`` boolean, ``tol``, and per-key
        ``checks`` list detailing any mismatches.
    """
    per_image_path = Path(per_image_csv_path)
    metrics_path = Path(metrics_csv_path)
    if tol < 0.0:
        raise ValueError(f"tol must be non-negative, got {tol}")

    grouped = _group_per_image_rows(per_image_path)
    reported = _load_metrics_rows(metrics_path)

    all_keys = sorted(set(grouped.keys()) | set(reported.keys()))
    checks: list[dict[str, Any]] = []
    all_matched = True

    for key in all_keys:
        product, seed = key
        if key not in grouped:
            all_matched = False
            checks.append(
                {
                    "product": product,
                    "seed": seed,
                    "matched": False,
                    "mismatches": ["Missing from per_image_scores.csv"],
                }
            )
            continue
        if key not in reported:
            all_matched = False
            checks.append(
                {
                    "product": product,
                    "seed": seed,
                    "matched": False,
                    "mismatches": ["Missing from metrics.csv"],
                }
            )
            continue

        items = grouped[key]
        labels = np.asarray([r["label"] for r in items], dtype=np.int64)
        scores = np.asarray([r["score"] for r in items], dtype=np.float64)
        decisions = np.asarray([r["decision"] for r in items], dtype=np.int64)
        thresholds = np.asarray([r["threshold"] for r in items], dtype=np.float64)

        recomputed: dict[str, int | float] = {"auroc": compute_auroc(labels, scores)}
        recomputed.update(compute_confusion_metrics(labels, decisions))

        row = reported[key]
        mismatches: list[str] = []

        # Also verify every row's decision strictly matches (score > threshold).
        expected_decisions = (scores > thresholds).astype(np.int64)
        if not np.array_equal(decisions, expected_decisions):
            n_bad = int(np.sum(decisions != expected_decisions))
            mismatches.append(f"decision != (score > threshold) on {n_bad} rows")

        for field in INT_FIELDS:
            rep_val = int(float(row[field]))
            rec_val = int(recomputed[field])
            if rep_val != rec_val:
                mismatches.append(f"{field}: reported={rep_val} vs recomputed={rec_val}")

        for field in FLOAT_FIELDS:
            rep_val = float(row[field])
            rec_val = float(recomputed[field])
            if not math.isfinite(rep_val) or not math.isfinite(rec_val) or abs(rep_val - rec_val) > tol:
                mismatches.append(
                    f"{field}: reported={rep_val:.12g} vs recomputed={rec_val:.12g} "
                    f"(diff={abs(rep_val - rec_val):.3e} > tol={tol:.1e})"
                )

        matched = len(mismatches) == 0
        if not matched:
            all_matched = False
        checks.append(
            {
                "product": product,
                "seed": seed,
                "matched": matched,
                "mismatches": mismatches,
                "recomputed": recomputed,
            }
        )

    return {
        "all_matched": all_matched,
        "tol": float(tol),
        "n_groups_checked": len(checks),
        "checks": checks,
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint: verify metrics CSV against per-image scores CSV."""
    parser = argparse.ArgumentParser(description="Verify Phase 3 metrics from per_image_scores.csv.")
    parser.add_argument("--per-image-csv", required=True, help="Path to per_image_scores.csv")
    parser.add_argument("--metrics-csv", required=True, help="Path to metrics.csv")
    parser.add_argument("--output-json", default=None, help="Optional path to write verification.json")
    parser.add_argument("--tol", type=float, default=DEFAULT_TOL, help="Absolute float tolerance")
    args = parser.parse_args(argv)

    result = verify_metrics_from_csv(args.per_image_csv, args.metrics_csv, tol=args.tol)
    payload = json.dumps(result, indent=2, sort_keys=True)
    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload, encoding="utf-8")
    print(payload)
    return 0 if result["all_matched"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
