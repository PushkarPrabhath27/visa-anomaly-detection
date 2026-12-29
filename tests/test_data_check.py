"""End-to-end tests for src/data_check.py on tiny fake VisA datasets."""

from __future__ import annotations

import csv
import json
import zipfile
from pathlib import Path
from typing import Sequence

import numpy as np
import pytest
import yaml
from PIL import Image

from src.data_check import run_phase1


def _build_fake_visa(
    root: Path,
    counts: dict[str, tuple[int, int, int]],
    duplicate_train_into_test: bool = False,
) -> Path:
    """Create a tiny VisA-layout folder and return its root path."""
    rng = np.random.default_rng(123)
    (root / "split_csv").mkdir(parents=True, exist_ok=True)
    rows: list[tuple[str, str, str, str, str]] = []
    saved_first_test_bytes: dict[str, bytes] = {}

    for prod, (n_tr, n_tg, n_td) in counts.items():
        for split, label_str, count, sub in [
            ("train", "normal", n_tr, "Normal"),
            ("test", "normal", n_tg, "Normal"),
            ("test", "anomaly", n_td, "Anomaly"),
        ]:
            img_dir = root / prod / "Data" / "Images" / sub
            img_dir.mkdir(parents=True, exist_ok=True)
            for i in range(count):
                fname = f"{split}_{sub}_{i:03d}.JPG"
                out_path = img_dir / fname
                arr = rng.integers(0, 255, size=(48, 64, 3), dtype=np.uint8)
                Image.fromarray(arr).save(out_path, format="JPEG")
                if split == "test" and label_str == "normal" and i == 0:
                    saved_first_test_bytes[prod] = out_path.read_bytes()
                if duplicate_train_into_test and prod == "pcb1" and split == "train" and i == 0:
                    out_path.write_bytes(saved_first_test_bytes["pcb1"]) if prod in saved_first_test_bytes else None
                rel = f"{prod}/Data/Images/{sub}/{fname}"
                rows.append((prod, split, label_str, rel, ""))

    if duplicate_train_into_test:
        # Ensure pcb1 train_000 is an exact byte copy of pcb1 test_Normal_000.
        src = root / "pcb1/Data/Images/Normal/test_Normal_000.JPG"
        dst = root / "pcb1/Data/Images/Normal/train_Normal_000.JPG"
        dst.write_bytes(src.read_bytes())

    csv_path = root / "split_csv" / "1cls.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["object", "split", "label", "image", "mask"])
        w.writerows(rows)

    (root / "LICENSE-DATASET").write_text("CC BY 4.0 test licence\n", encoding="utf-8")
    return root


def _fake_embeddings(paths: Sequence[Path], **_kwargs: object) -> np.ndarray:
    rng = np.random.default_rng(7)
    arr = rng.normal(size=(len(paths), 16)).astype(np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.clip(norms, 1e-12, None)


def test_run_phase1_smoke_and_d04_rebuild(tmp_path: Path) -> None:
    data_root = _build_fake_visa(
        tmp_path / "visa",
        {"pcb1": (5, 2, 2), "capsules": (5, 2, 2)},
        duplicate_train_into_test=True,
    )
    cfg = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    out_dir = tmp_path / "out_smoke"
    splits_dir = tmp_path / "splits_smoke"
    zip_path = tmp_path / "phase_1_smoke_outputs.zip"

    summary = run_phase1(
        config_path=cfg_path,
        data_root=data_root,
        output_dir=out_dir,
        splits_dir=splits_dir,
        zip_path=zip_path,
        smoke_test=True,
        embedding_extractor=_fake_embeddings,
        split_csv_path=data_root / "split_csv" / "1cls.csv",
    )

    assert summary["smoke_test"] is True
    assert summary["image_size_summary_file"] == "confounder_check.json"
    assert "hardware" in summary
    assert len(summary["d04_removed_trainval_duplicates"]) == 1
    assert summary["d04_removed_trainval_duplicates"][0]["removed_path"] == "pcb1/Data/Images/Normal/train_Normal_000.JPG"

    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
    assert manifest["smoke_test"] is True
    assert "hardware" in manifest["meta"]
    assert {"data_summary.json", "duplicate_report.json", "confounder_check.json", "license_check.txt"} <= names


def test_run_phase1_full_mode_enforces_expected_counts(tmp_path: Path) -> None:
    data_root = _build_fake_visa(
        tmp_path / "visa_small",
        {"pcb1": (5, 2, 2), "capsules": (5, 2, 2)},
    )
    with pytest.raises(AssertionError, match="train_good mismatch"):
        run_phase1(
            config_path=Path("config.yaml"),
            data_root=data_root,
            output_dir=tmp_path / "out_full",
            splits_dir=tmp_path / "splits_full",
            zip_path=tmp_path / "phase_1_outputs.zip",
            smoke_test=False,
            skip_embeddings=True,
        )
