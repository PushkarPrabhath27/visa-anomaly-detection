"""Unit tests for src/defect_breakdown.py and per-product image_anno.csv parsing."""

from __future__ import annotations

import csv
from pathlib import Path

from src.data_check import _extract_defect_types
from src.defect_breakdown import (
    compute_missed_by_defect_type,
    load_per_product_defect_labels,
)


def test_load_per_product_defect_labels_and_missed_breakdown(tmp_path: Path) -> None:
    """Handles per-product image_anno.csv and multi-label defective images."""
    pcb_dir = tmp_path / "pcb1"
    pcb_dir.mkdir(parents=True)
    with (pcb_dir / "image_anno.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "label", "mask"])
        w.writerow(["pcb1/Data/Images/Anomaly/001.JPG", "missing_pin", ""])
        w.writerow(["pcb1/Data/Images/Anomaly/002.JPG", "scratch, bent_pin", ""])
        w.writerow(["pcb1/Data/Images/Normal/000.JPG", "normal", ""])

    labels = load_per_product_defect_labels(tmp_path, ["pcb1"])
    assert labels["pcb1/Data/Images/Anomaly/001.JPG"] == ["missing_pin"]
    assert labels["pcb1/Data/Images/Anomaly/002.JPG"] == ["scratch", "bent_pin"]

    scores_csv = tmp_path / "per_image_scores.csv"
    with scores_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["product", "seed", "relative_path", "label", "score", "threshold", "decision"])
        w.writerow(["pcb1", 0, "pcb1/Data/Images/Anomaly/001.JPG", 1, 0.40, 0.45, 0])  # FN
        w.writerow(["pcb1", 0, "pcb1/Data/Images/Anomaly/002.JPG", 1, 0.60, 0.45, 1])  # TP (2 defect types)
        w.writerow(["pcb1", 0, "pcb1/Data/Images/Normal/000.JPG", 0, 0.35, 0.45, 0])   # TN

    rows = compute_missed_by_defect_type(scores_csv, labels)
    by_type = {r["defect_type"]: r for r in rows}
    assert by_type["missing_pin"]["missed_defects"] == 1
    assert by_type["missing_pin"]["total_defective"] == 1
    assert by_type["scratch"]["missed_defects"] == 0
    assert by_type["scratch"]["total_defective"] == 1
    assert by_type["bent_pin"]["missed_defects"] == 0
    assert by_type["bent_pin"]["total_defective"] == 1


def test_extract_defect_types_finds_per_product_csv(tmp_path: Path) -> None:
    """_extract_defect_types must find {product}/image_anno.csv even if root file is absent."""
    pcb_dir = tmp_path / "pcb1"
    pcb_dir.mkdir(parents=True)
    with (pcb_dir / "image_anno.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "label", "mask"])
        w.writerow(["pcb1/Data/Images/Anomaly/001.JPG", "scratch", ""])
        w.writerow(["pcb1/Data/Images/Normal/000.JPG", "normal", ""])

    out_csv = tmp_path / "defect_types.csv"
    res = _extract_defect_types(tmp_path, "image_anno.csv", ["pcb1"], out_csv)
    assert res["status"] == "found"
    assert res["counts"]["pcb1"]["scratch"] == 1
    assert res["counts"]["pcb1"]["normal"] == 1
