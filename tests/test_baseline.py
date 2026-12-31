"""End-to-end tests for src/baseline.py proving zero test access and config lock."""

from __future__ import annotations

import csv
import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from PIL import Image

from src.baseline import load_good_train_val_rows, run_phase2
from src.utils import config_sha256


def _write_fake_phase2_env(tmp_path: Path) -> tuple[Path, Path, Path, dict[str, Any]]:
    data_root = tmp_path / "data"
    splits_dir = tmp_path / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    products = ["pcb1", "capsules"]
    seeds = [0, 1, 2]

    for product in products:
        normal_dir = data_root / product / "Data" / "Images" / "Normal"
        normal_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(10):
            img = Image.new("RGB", (56, 56), color=(100 + idx * 5, 120, 140))
            img.save(normal_dir / f"{idx:03d}.png")

        for seed in seeds:
            csv_path = splits_dir / f"{product}_seed{seed}.csv"
            with csv_path.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(
                    fh,
                    fieldnames=["relative_path", "label", "split", "seed", "sha256"],
                )
                writer.writeheader()
                # 6 train good + 4 val good (all valid PNGs)
                for idx in range(6):
                    writer.writerow(
                        {
                            "relative_path": f"{product}/Data/Images/Normal/{idx:03d}.png",
                            "label": 0,
                            "split": "train",
                            "seed": seed,
                            "sha256": f"fake_sha_tr_{idx}",
                        }
                    )
                for idx in range(6, 10):
                    writer.writerow(
                        {
                            "relative_path": f"{product}/Data/Images/Normal/{idx:03d}.png",
                            "label": 0,
                            "split": "val",
                            "seed": seed,
                            "sha256": f"fake_sha_va_{idx}",
                        }
                    )
                # Poisoned/non-existent test rows — Phase 2 MUST NEVER open or inspect these!
                writer.writerow(
                    {
                        "relative_path": f"{product}/DO_NOT_OPEN/test_good_MISSING.png",
                        "label": 0,
                        "split": "test",
                        "seed": seed,
                        "sha256": "SEALED",
                    }
                )
                writer.writerow(
                    {
                        "relative_path": f"{product}/DO_NOT_OPEN/test_defect_MISSING.png",
                        "label": 1,
                        "split": "test",
                        "seed": seed,
                        "sha256": "SEALED",
                    }
                )

    cfg: dict[str, Any] = {
        "project": {"name": "visa-test", "products": products, "seeds": seeds},
        "model": {
            "backbone_name": "fake_dinov2",
            "pretrained": False,
            "dynamic_img_size": True,
            "patch_size": 14,
            "embedding_dim": 8,
            "device": "cpu",
            "amp_dtype": "float32",
            "fp32_fallback_on_nonfinite": True,
        },
        "preprocessing": {
            "shorter_side": 56,
            "size_multiple": 14,
            "center_crop": False,
            "imagenet_mean": [0.485, 0.456, 0.406],
            "imagenet_std": [0.229, 0.224, 0.225],
        },
        "memory_bank": {
            "l2_normalize": True,
            "max_patches_per_image": 8,
            "coreset_size": 16,
            "distance_metric": "euclidean",
            "distance_chunk_size": 8,
        },
        "scoring": {"top_fraction": 0.25, "higher_is_more_anomalous": True},
        "threshold": {
            "primary_target_fpr": 0.05,
            "secondary_target_fprs": [0.01, 0.10],
            "rule": "ceil((n + 1) * (1 - target_fpr))",
            "k_overflow_policy": "clamp_to_n_with_warning",
        },
        "smoke_test": {
            "images_per_split": 4,
            "max_patches_per_image": 6,
            "coreset_size": 10,
            "output_subdir": "smoke_test",
        },
    }
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return cfg_path, data_root, splits_dir, cfg


def _fake_extractor(image_path: Path, _cfg: dict[str, Any]) -> tuple[np.ndarray, tuple[int, int]]:
    # Assert no test path is EVER passed to the extractor.
    assert "DO_NOT_OPEN" not in str(image_path), f"Test image leaked to extractor: {image_path}"
    with Image.open(image_path) as img:
        arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    base_val = float(arr.mean()) / 255.0
    rng = np.random.default_rng(int(round(base_val * 10000)))
    patches = rng.normal(loc=base_val, scale=0.05, size=(16, 8)).astype(np.float32)
    norms = np.linalg.norm(patches, axis=1, keepdims=True)
    patches = patches / np.maximum(norms, 1e-12)
    return patches, (4, 4)


def test_load_good_train_val_rows_excludes_test_and_rejects_defective_train(tmp_path: Path) -> None:
    bad_csv = tmp_path / "bad_seed0.csv"
    bad_csv.write_text(
        "relative_path,label,split,seed,sha256\n"
        "pcb1/good.png,0,train,0,a\n"
        "pcb1/defect.png,1,val,0,b\n",
        encoding="utf-8",
    )
    with pytest.raises(AssertionError):
        load_good_train_val_rows(bad_csv)


def test_run_phase2_smoke_isolation_zero_test_access_and_config_lock(tmp_path: Path) -> None:
    cfg_path, data_root, splits_dir, _ = _write_fake_phase2_env(tmp_path)
    out_dir = tmp_path / "outputs" / "smoke_test"
    zip_path = tmp_path / "phase_2_smoke_outputs.zip"

    stats = run_phase2(
        config_path=cfg_path,
        data_root=data_root,
        splits_dir=splits_dir,
        output_dir=out_dir,
        zip_path=zip_path,
        smoke_test=True,
        feature_extractor=_fake_extractor,
        use_torch_gpu=False,
    )

    assert stats["smoke_test"] is True
    assert stats["test_set_sealed"] is True
    assert all(v == 2 for v in stats["test_rows_excluded_counts"].values())
    assert len(stats["memory_bank_shapes"]) == 6

    for product in ("pcb1", "capsules"):
        for seed in (0, 1, 2):
            bank_path = out_dir / "memory_banks" / f"{product}_seed{seed}.npz"
            assert bank_path.is_file()
            with np.load(bank_path) as data:
                assert data["memory_bank"].dtype == np.float16
                assert data["memory_bank"].shape == (10, 8)

    assert (out_dir / "val_scores.csv").is_file()
    assert (out_dir / "thresholds.json").is_file()
    assert (out_dir / "val_histograms.png").is_file()
    assert (out_dir / "run_stats.json").is_file()

    locked_path = out_dir / "config_locked.yaml"
    sha_path = out_dir / "config_locked.sha256"
    assert locked_path.is_file() and sha_path.is_file()
    expected_sha = config_sha256(locked_path)
    assert sha_path.read_text(encoding="utf-8").startswith(expected_sha)
    assert stats["config_locked_sha256"] == expected_sha

    with zipfile.ZipFile(zip_path, "r") as zf:
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        assert manifest["smoke_test"] is True
        assert manifest["config_hash"] == expected_sha
        assert "config_locked.yaml" in zf.namelist()
        assert "val_histograms.png" in zf.namelist()
