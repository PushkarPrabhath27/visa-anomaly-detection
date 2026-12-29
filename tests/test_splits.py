"""Unit tests for src/splits.py."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from src.splits import (
    apply_duplicate_policy,
    create_fixed_splits,
    load_official_1cls_csv,
    save_splits,
)


def _touch_image(data_root: Path, rel_path: str, content: bytes = b"img") -> None:
    full = data_root / Path(*rel_path.split("/"))
    full.parent.mkdir(parents=True, exist_ok=True)
    full.write_bytes(content)


def _make_records(data_root: Path, product: str, n_train: int, n_test_good: int, n_test_def: int) -> list[dict]:
    records = []
    for i in range(n_train):
        rel = f"{product}/Data/Images/Normal/train_{i:04d}.png"
        _touch_image(data_root, rel, f"{product}-tr-{i}".encode())
        records.append({"product": product, "relative_path": rel, "label": 0, "label_name": "normal", "split": "train"})
    for i in range(n_test_good):
        rel = f"{product}/Data/Images/Normal/test_{i:04d}.png"
        _touch_image(data_root, rel, f"{product}-tg-{i}".encode())
        records.append({"product": product, "relative_path": rel, "label": 0, "label_name": "normal", "split": "test"})
    for i in range(n_test_def):
        rel = f"{product}/Data/Images/Anomaly/def_{i:04d}.png"
        _touch_image(data_root, rel, f"{product}-td-{i}".encode())
        records.append({"product": product, "relative_path": rel, "label": 1, "label_name": "anomaly", "split": "test"})
    return records


def test_load_official_1cls_csv_refuses_2cls(tmp_path: Path) -> None:
    bad = tmp_path / "2cls_highshot.csv"
    bad.write_text("object,split,label,image\npcb1,train,anomaly,a.png\n", encoding="utf-8")
    with pytest.raises(ValueError, match="2-class"):
        load_official_1cls_csv(bad, ["pcb1"])


def test_load_official_1cls_csv_refuses_train_anomaly(tmp_path: Path) -> None:
    bad = tmp_path / "1cls.csv"
    bad.write_text("object,split,label,image\npcb1,train,anomaly,pcb1/a.png\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Defective image"):
        load_official_1cls_csv(bad, ["pcb1"])


def test_create_fixed_splits_exact_counts_and_determinism(tmp_path: Path) -> None:
    recs = _make_records(tmp_path, "pcb1", 904, 10, 10) + _make_records(tmp_path, "capsules", 542, 6, 10)
    splits_a = create_fixed_splits(recs, ["pcb1", "capsules"], [0, 1], 0.80, 0.20, tmp_path)
    splits_b = create_fixed_splits(recs, ["pcb1", "capsules"], [0, 1], 0.80, 0.20, tmp_path)

    pcb_s0 = splits_a[("pcb1", 0)]
    cap_s0 = splits_a[("capsules", 0)]
    assert sum(1 for r in pcb_s0 if r["split"] == "train") == 723
    assert sum(1 for r in pcb_s0 if r["split"] == "val") == 181
    assert sum(1 for r in cap_s0 if r["split"] == "train") == 434
    assert sum(1 for r in cap_s0 if r["split"] == "val") == 108

    # Deterministic across calls.
    assert pcb_s0 == splits_b[("pcb1", 0)]

    # Zero overlap and no defective image in train/val.
    train_p = {r["relative_path"] for r in pcb_s0 if r["split"] == "train"}
    val_p = {r["relative_path"] for r in pcb_s0 if r["split"] == "val"}
    test_p = {r["relative_path"] for r in pcb_s0 if r["split"] == "test"}
    assert train_p.isdisjoint(val_p)
    assert train_p.isdisjoint(test_p)
    assert val_p.isdisjoint(test_p)
    assert all(r["label"] == 0 for r in pcb_s0 if r["split"] in {"train", "val"})

    # Test set identical across seeds.
    test_s1 = {r["relative_path"] for r in splits_a[("pcb1", 1)] if r["split"] == "test"}
    assert test_p == test_s1

    written = save_splits(splits_a, tmp_path / "splits")
    assert len(written) == 4
    with (tmp_path / "splits" / "pcb1_seed0.csv").open("r", encoding="utf-8") as fh:
        header = next(csv.reader(fh))
    assert header == ["relative_path", "label", "split", "seed", "sha256"]


def test_apply_duplicate_policy_never_touches_test() -> None:
    records = [
        {"product": "pcb1", "relative_path": "pcb1/train_1.png", "split": "train", "label": 0},
        {"product": "pcb1", "relative_path": "pcb1/val_1.png", "split": "val", "label": 0},
        {"product": "pcb1", "relative_path": "pcb1/test_1.png", "split": "test", "label": 0},
    ]
    dups = [
        {
            "path_a": "pcb1/train_1.png",
            "path_b": "pcb1/test_1.png",
            "split_a": "train",
            "split_b": "test",
            "reason": "exact_file_sha256",
        },
        {
            "path_a": "pcb1/test_1.png",
            "path_b": "pcb1/test_1.png",
            "split_a": "test",
            "split_b": "test",
            "reason": "within_test",
        },
    ]
    removed, kept = apply_duplicate_policy(records, dups)
    assert len(removed) == 1
    assert removed[0]["removed_path"] == "pcb1/train_1.png"
    kept_paths = {r["relative_path"] for r in kept}
    assert kept_paths == {"pcb1/val_1.png", "pcb1/test_1.png"}
