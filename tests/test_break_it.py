"""Unit and integration tests for Phase 4 robustness and failure-case analysis."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from PIL import Image

from src.break_it import (
    compute_mask_stats,
    find_gt_mask_path,
    run_phase4,
    select_failure_cases,
)
from src.utils import config_sha256


def _write_rgb_image(path: Path, value: int, *, defect_patch: bool = False) -> None:
    """Write a tiny 28x28 RGB image with an optional bright corner patch."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((28, 28, 3), value, dtype=np.uint8)
    if defect_patch:
        arr[:14, :14, :] = 250
    Image.fromarray(arr, mode="RGB").save(path)


def _write_mask(path: Path, size: tuple[int, int] = (28, 28), box: tuple[int, int, int, int] = (0, 0, 14, 14)) -> None:
    """Write a binary grayscale GT defect mask PNG."""
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = size
    arr = np.zeros((h, w), dtype=np.uint8)
    x0, y0, x1, y1 = box
    arr[y0:y1, x0:x1] = 255
    Image.fromarray(arr, mode="L").save(path)


def test_find_gt_mask_path_maps_anomaly_and_handles_normal(tmp_path: Path) -> None:
    """Maps Data/Images/Anomaly/000.JPG -> Data/Masks/Anomaly/000.png and skips Normal."""
    mask_path = tmp_path / "pcb1" / "Data" / "Masks" / "Anomaly" / "000.png"
    _write_mask(mask_path)

    found = find_gt_mask_path(tmp_path, "pcb1/Data/Images/Anomaly/000.JPG")
    assert found == mask_path
    assert find_gt_mask_path(tmp_path, "pcb1/Data/Images/Normal/000.JPG") is None
    assert find_gt_mask_path(tmp_path, "pcb1/Data/Images/Anomaly/999.JPG") is None


def test_compute_mask_stats_pixel_patch_and_hottest_alignment(tmp_path: Path) -> None:
    """Computes exact pixel area, patch area, and hottest-patch-in-mask True/False."""
    mask_path = tmp_path / "mask.png"
    # Top-left 14x14 quadrant of a 28x28 image -> 196 defect pixels, 1 patch out of 2x2.
    _write_mask(mask_path, size=(28, 28), box=(0, 0, 14, 14))

    dists_hit = np.array([2.0, 0.1, 0.2, 0.3], dtype=np.float32)
    stats_hit = compute_mask_stats(mask_path, grid_hw=(2, 2), patch_dists=dists_hit, top_fraction=0.25)
    assert stats_hit["mask_found"] is True
    assert stats_hit["defect_px"] == 196
    assert stats_hit["defect_patches"] == 1
    assert stats_hit["hottest_patch_xy"] == [0, 0]
    assert stats_hit["hottest_patch_in_mask"] is True
    assert stats_hit["top_frac_overlap"] == 1.0

    dists_miss = np.array([0.1, 0.2, 0.3, 2.5], dtype=np.float32)
    stats_miss = compute_mask_stats(mask_path, grid_hw=(2, 2), patch_dists=dists_miss, top_fraction=0.25)
    assert stats_miss["hottest_patch_xy"] == [1, 1]
    assert stats_miss["hottest_patch_in_mask"] is False
    assert stats_miss["top_frac_overlap"] == 0.0

    stats_none = compute_mask_stats(None, grid_hw=(2, 2), patch_dists=dists_hit)
    assert stats_none["mask_found"] is False
    assert stats_none["defect_px"] is None
    assert stats_none["hottest_patch_in_mask"] is None


def test_select_failure_cases_farthest_stratified_and_empty_buckets() -> None:
    """D14 selector picks farthest-from-threshold errors across buckets and reports empties."""
    rows = [
        # pcb1 FN clean: margins 0.2 and 0.8 (should pick 0.8 first)
        {"product": "pcb1", "seed": 0, "condition": "clean", "relative_path": "a.png", "label": 1, "decision": 0, "score": 0.3, "threshold": 0.5},
        {"product": "pcb1", "seed": 0, "condition": "clean", "relative_path": "b.png", "label": 1, "decision": 0, "score": -0.3, "threshold": 0.5},
        # pcb1 FP perturbed: margin 0.6
        {"product": "pcb1", "seed": 0, "condition": "brightness_1.5", "relative_path": "c.png", "label": 0, "decision": 1, "score": 1.1, "threshold": 0.5},
        # Correct prediction (must be ignored)
        {"product": "pcb1", "seed": 0, "condition": "clean", "relative_path": "ok.png", "label": 1, "decision": 1, "score": 2.0, "threshold": 0.5},
        # capsules FP clean: margin 0.4
        {"product": "capsules", "seed": 1, "condition": "clean", "relative_path": "d.png", "label": 0, "decision": 1, "score": 0.9, "threshold": 0.5},
    ]

    result = select_failure_cases(rows, target_cases=3)
    assert result["total_errors"] == 4
    assert len(result["selected"]) == 3
    picked_paths = {r["relative_path"] for r in result["selected"]}
    # Must pick one from each non-empty bucket first: b.png (0.8), c.png (0.6), d.png (0.4).
    assert picked_paths == {"b.png", "c.png", "d.png"}
    assert "pcb1|FP|clean" in result["empty_buckets"]
    assert "pcb1|FN|perturbed" in result["empty_buckets"]
    assert "capsules|FN|clean" in result["empty_buckets"]


def _setup_fake_phase4_env(tmp_path: Path) -> dict[str, Path]:
    """Create a tiny fake VisA dataset with masks, splits, Phase 2 banks, and locked config."""
    data_root = tmp_path / "visa"
    splits_dir = tmp_path / "splits"
    p2_dir = tmp_path / "phase2"
    banks_dir = p2_dir / "memory_banks"
    splits_dir.mkdir(parents=True)
    banks_dir.mkdir(parents=True)

    products = ["pcb1", "capsules"]
    seeds = [0, 1]
    thresholds: dict[str, Any] = {}

    for prod in products:
        thresholds[prod] = {}
        rows_for_prod: list[tuple[str, int]] = []
        for idx in range(3):
            rel_g = f"{prod}/Data/Images/Normal/test_g_{idx}.png"
            _write_rgb_image(data_root / rel_g, 50 + idx * 10, defect_patch=False)
            rows_for_prod.append((rel_g, 0))

            rel_d = f"{prod}/Data/Images/Anomaly/test_d_{idx}.png"
            _write_rgb_image(data_root / rel_d, 100 + idx * 20, defect_patch=True)
            _write_mask(data_root / prod / "Data" / "Masks" / "Anomaly" / f"test_d_{idx}.png")
            rows_for_prod.append((rel_d, 1))

        for seed in seeds:
            split_csv = splits_dir / f"{prod}_seed{seed}.csv"
            with split_csv.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=["relative_path", "label", "split", "seed", "sha256"])
                writer.writeheader()
                for rel_path, label in rows_for_prod:
                    writer.writerow(
                        {
                            "relative_path": rel_path,
                            "label": label,
                            "split": "test",
                            "seed": seed,
                            "sha256": "dummy",
                        }
                    )
            bank = np.zeros((4, 4), dtype=np.float16)
            bank[:, 0] = 1.0
            np.savez_compressed(banks_dir / f"{prod}_seed{seed}.npz", memory_bank=bank)
            thresholds[prod][f"seed{seed}"] = {
                "n": 10,
                "primary": {"target_fpr": 0.05, "threshold": 0.50, "k": 10, "k_raw": 10, "clamped": False, "warning": None},
                "secondary": {},
                "reliability_warnings": [],
            }

    cfg = {
        "project": {"name": "visa-test", "products": products, "seeds": seeds},
        "model": {"backbone_name": "fake", "pretrained": False, "dynamic_img_size": True, "patch_size": 14, "embedding_dim": 4, "device": "cpu", "amp_dtype": "float32", "fp32_fallback_on_nonfinite": True},
        "preprocessing": {"shorter_side": 28, "size_multiple": 14, "imagenet_mean": [0.5, 0.5, 0.5], "imagenet_std": [0.5, 0.5, 0.5]},
        "memory_bank": {"l2_normalize": True, "distance_chunk_size": 16},
        "scoring": {"top_fraction": 0.25},
        "threshold": {"primary_target_fpr": 0.05},
        "robustness": {"brightness_factors": [0.5, 0.7, 1.3, 1.5], "gaussian_blur_sigmas": [1.0, 2.0, 4.0]},
        "failure_analysis": {"min_cases": 5, "target_cases": 8},
        "smoke_test": {"images_per_split": 3},
    }
    cfg_path = p2_dir / "config_locked.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    sha_hex = config_sha256(cfg_path)
    sha_path = p2_dir / "config_locked.sha256"
    sha_path.write_text(f"{sha_hex}  config_locked.yaml\n", encoding="utf-8")

    (p2_dir / "thresholds.json").write_text(json.dumps(thresholds, indent=2), encoding="utf-8")
    (p2_dir / "manifest.json").write_text(json.dumps({"smoke_test": False, "config_hash": sha_hex}), encoding="utf-8")
    return {
        "data_root": data_root,
        "splits_dir": splits_dir,
        "phase2_dir": p2_dir,
        "cfg_path": cfg_path,
        "sha_path": sha_path,
    }


def _fake_pil_extractor(image: Image.Image, cfg: dict[str, Any]) -> tuple[np.ndarray, tuple[int, int]]:
    """Produce deterministic 2x2 (or 3x3 at 896 diag) patch vectors from image brightness."""
    arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    shorter = int(cfg["preprocessing"]["shorter_side"])
    grid_n = 3 if shorter >= 896 else 2
    h, w = arr.shape[:2]
    patches = []
    for r in range(grid_n):
        for c in range(grid_n):
            y0, y1 = (r * h) // grid_n, ((r + 1) * h) // grid_n
            x0, x1 = (c * w) // grid_n, ((c + 1) * w) // grid_n
            mean_val = float(arr[y0:y1, x0:x1].mean())
            angle = mean_val * (np.pi / 2.0)
            patches.append([np.cos(angle), np.sin(angle), 0.0, 0.0])
    return np.asarray(patches, dtype=np.float32), (grid_n, grid_n)


def test_run_phase4_end_to_end_and_tamper_rejection(tmp_path: Path) -> None:
    """run_phase4 produces all outputs, runs 896px post-hoc diagnostic, and rejects tampered config."""
    env = _setup_fake_phase4_env(tmp_path)
    out_dir = tmp_path / "out_phase4"
    zip_path = tmp_path / "phase_4_smoke_outputs.zip"

    stats = run_phase4(
        config_locked_path=env["cfg_path"],
        expected_sha_path=env["sha_path"],
        phase2_dir=env["phase2_dir"],
        data_root=env["data_root"],
        splits_dir=env["splits_dir"],
        output_dir=out_dir,
        zip_path=zip_path,
        smoke_test=True,
        feature_extractor=_fake_pil_extractor,
        use_torch_gpu=False,
    )

    assert stats["phase"] == 4
    assert len(stats["conditions"]) == 8
    assert zip_path.is_file()
    for fname in (
        "robustness_metrics.csv",
        "robustness_summary.csv",
        "perturbation_examples.png",
        "score_shift_plots.png",
        "failure_cases.json",
        "run_stats.json",
        "manifest.json",
    ):
        assert (out_dir / fname).is_file(), f"Missing output file: {fname}"

    failures = json.loads((out_dir / "failure_cases.json").read_text(encoding="utf-8"))
    assert failures["selected_count"] > 0
    for case in failures["cases"]:
        assert case["post_hoc_diagnosis_only"] is True
        assert case["diag_highres_shorter_side"] == 896
        assert (out_dir / case["figure_file"]).is_file()

    # Tampered config_locked.yaml must fail loudly before evaluation.
    env["cfg_path"].write_text(env["cfg_path"].read_text(encoding="utf-8") + "\n# tamper\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        run_phase4(
            config_locked_path=env["cfg_path"],
            expected_sha_path=env["sha_path"],
            phase2_dir=env["phase2_dir"],
            data_root=env["data_root"],
            splits_dir=env["splits_dir"],
            output_dir=tmp_path / "out_tampered",
            zip_path=tmp_path / "tampered.zip",
            smoke_test=True,
            feature_extractor=_fake_pil_extractor,
            use_torch_gpu=False,
        )


def test_compute_mask_stats_preserves_single_pixel_defect_on_large_mask(tmp_path: Path) -> None:
    """Regression test: float32 BOX downsampling must not round a 1-px defect to 0."""
    mask = np.zeros((1500, 1500), dtype=np.uint8)
    mask[10, 10] = 255  # top-left patch (0, 0) in 48x48 grid
    mask_path = tmp_path / "tiny_defect.png"
    Image.fromarray(mask).save(mask_path)

    dists = np.zeros(48 * 48, dtype=np.float32)
    dists[0] = 1.0  # hottest patch at (x=0, y=0)
    stats = compute_mask_stats(mask_path, (48, 48), dists, top_fraction=0.01)

    assert stats["defect_px"] == 1
    assert stats["defect_patches"] == 1
    assert stats["hottest_patch_xy"] == [0, 0]
    assert stats["hottest_patch_in_mask"] is True


def test_save_failure_case_figure_binarizes_low_value_mask(tmp_path: Path) -> None:
    """VisA masks use raw 0/1 indices; failure figures must display any nonzero pixel as white."""
    from src.break_it import save_failure_case_figure

    img_path = tmp_path / "img.png"
    mask_path = tmp_path / "mask.png"
    Image.fromarray(np.full((40, 40, 3), 100, dtype=np.uint8)).save(img_path)
    mask = np.zeros((40, 40), dtype=np.uint8)
    mask[10:30, 10:30] = 1  # raw VisA 0/1 value (visually invisible without binarization)
    Image.fromarray(mask, mode="L").save(mask_path)

    out_png = tmp_path / "fig.png"
    save_failure_case_figure(
        image_path=img_path,
        condition_spec={"name": "clean", "condition_type": "clean", "params": {}},
        patch_dists=np.linspace(0.1, 0.9, 16, dtype=np.float32),
        grid_hw=(4, 4),
        mask_path=mask_path,
        metadata={
            "product": "pcb1",
            "seed": 0,
            "condition": "clean",
            "error_type": "FN",
            "score": 0.4,
            "threshold": 0.5,
            "margin": 0.1,
            "defect_px": 400,
            "defect_patches": 4,
            "hottest_patch_in_mask": True,
        },
        out_path=out_png,
    )
    assert out_png.is_file() and out_png.stat().st_size > 1000
    # Verify the right-hand mask panel actually renders pure white defect pixels (>= 250).
    with Image.open(out_png) as fig_im:
        arr = np.asarray(fig_im.convert("L"))
    h, w = arr.shape
    mask_panel_center = arr[int(h * 0.45) : int(h * 0.70), int(w * 0.75) : int(w * 0.90)]
    assert int(mask_panel_center.max()) >= 250
    assert int(mask_panel_center.min()) <= 5
