"""Compute missed-defect (FN) breakdown per defect type, product, and seed.

Joins official per-product VisA ``{product}/image_anno.csv`` labels with Phase 3
``per_image_scores.csv``. Handles images that list multiple comma- or
semicolon-separated defect types by counting each type separately.
"""

from __future__ import annotations

import csv
import re
from collections import defaultdict
from pathlib import Path
from typing import Mapping, Sequence


def _split_defect_labels(raw_label: str) -> list[str]:
    """Split a raw annotation string into normalized defect-type tokens."""
    cleaned = raw_label.strip()
    if not cleaned:
        return ["unknown"]
    parts = [p.strip().lower() for p in re.split(r"[,;/|]+", cleaned) if p.strip()]
    return parts or ["unknown"]


def load_per_product_defect_labels(
    data_root: str | Path,
    products: Sequence[str],
) -> dict[str, list[str]]:
    """Load defect-type labels from ``{product}/image_anno.csv`` for each product.

    Args:
        data_root: Root directory containing extracted ``{product}/image_anno.csv``.
        products: Product folder names (e.g., ``["pcb1", "capsules"]``).

    Returns:
        Mapping from POSIX ``relative_path`` to list of defect-type strings.

    Raises:
        FileNotFoundError: If a requested product's ``image_anno.csv`` is missing.
    """
    root = Path(data_root)
    labels_by_path: dict[str, list[str]] = {}
    for product in products:
        anno_path = root / product / "image_anno.csv"
        if not anno_path.is_file():
            raise FileNotFoundError(f"Missing per-product annotation CSV: {anno_path}")
        with anno_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                rel = str(row.get("image", "")).strip().replace("\\", "/")
                if not rel:
                    continue
                if not rel.startswith(f"{product}/"):
                    rel = f"{product}/{rel.lstrip('/')}"
                raw_label = str(row.get("label", ""))
                labels_by_path[rel] = _split_defect_labels(raw_label)
    return labels_by_path


def compute_missed_by_defect_type(
    per_image_scores_csv: str | Path,
    labels_by_path: Mapping[str, Sequence[str]],
) -> list[dict[str, object]]:
    """Aggregate missed defects (FN) per ``(product, seed, defect_type)``.

    Multi-label defective images contribute to the count of each defect type
    they carry, so type totals may sum to more than total defective images.

    Args:
        per_image_scores_csv: Path to Phase 3 ``per_image_scores.csv``.
        labels_by_path: Mapping from relative image path to defect-type list.

    Returns:
        Sorted list of dicts with ``product``, ``seed``, ``defect_type``,
        ``total_defective``, ``missed_defects``, and ``missed_rate``.
    """
    totals: dict[tuple[str, int, str], int] = defaultdict(int)
    missed: dict[tuple[str, int, str], int] = defaultdict(int)

    with Path(per_image_scores_csv).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if int(row["label"]) != 1:
                continue
            product = str(row["product"])
            seed = int(row["seed"])
            rel = str(row["relative_path"]).replace("\\", "/")
            is_fn = int(row["decision"]) == 0
            dtypes = list(labels_by_path.get(rel, ["unmatched_annotation"]))
            for dtype in sorted(set(dtypes)):
                key = (product, seed, dtype)
                totals[key] += 1
                if is_fn:
                    missed[key] += 1

    results: list[dict[str, object]] = []
    for (product, seed, dtype) in sorted(totals):
        tot = totals[(product, seed, dtype)]
        fn_cnt = missed[(product, seed, dtype)]
        results.append(
            {
                "product": product,
                "seed": seed,
                "defect_type": dtype,
                "total_defective": tot,
                "missed_defects": fn_cnt,
                "missed_rate": float(fn_cnt / tot) if tot > 0 else 0.0,
            }
        )
    return results
