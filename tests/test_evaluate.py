"""Unit and integration tests for Phase 3 evaluation and verification."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from PIL import Image

from src.evaluate import run_phase3, verify_locked_config
from src.utils import config_sha256
from src.verify_metrics import verify_metrics_from_csv


def _write_fake_image(path: Path, value: int) -> None:
    """Write a tiny solid RGB image deterministically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((28, 28, 3), value, dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(path)


def _setup_fake_phase3_env(tmp_path: Path, *, phase2_smoke: bool) -> dict[str, Path]:
    """Create a tiny fake VisA dataset, split CSVs, Phase 2 banks, and locked config."""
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
        # 4 good test images (pixel value 10..40) and 4 defective test images (200..230).
        for idx in range(4):
            rel_g = f"{prod}/Data/Images/Normal/test_g_{idx}.png"
            _write_fake_image(data_root / rel_g, 10 + idx * 10)
            rows_for_prod.append((rel_g, 0))
            rel_d = f"{prod}/Data/Images/Anomaly/test_d_{idx}.png"
            _write_fake_image(data_root / rel_d, 200 + idx * 10)
            rows_for_prod.append((rel_d, 1))

        for seed in seeds:
            split_csv = splits_dir / f"{prod}_seed{seed}.csv"
            with split_csv.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=["relative_path", "label", "split", "seed", "sha256"])
                writer.writeheader()
                # Add a dummy train row to verify load_test_rows ignores non-test rows.
                writer.writerow(
                    {
                        "relative_path": f"{prod}/Data/Images/Normal/train_0.png",
                        "label": 0,
                        "split": "train",
                        "seed": seed,
                        "sha256": "dummy",
                    }
                )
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

            # Normal bank vectors near [1, 0, 0, 0].
            bank = np.zeros((4, 4), dtype=np.float16)
            bank[:, 0] = 1.0
            np.savez_compressed(banks_dir / f"{prod}_seed{seed}.npz", memory_bank=bank)
            thresholds[prod][f"seed{seed}"] = {
                "n": 10,
                "primary": {"target_fpr": 0.05, "threshold": 0.35, "k": 10, "k_raw": 10, "clamped": False, "warning": None},
                "secondary": {},
                "reliability_warnings": [],
            }

    (p2_dir / "thresholds.json").write_text(json.dumps(thresholds, indent=2), encoding="utf-8")
    (p2_dir / "manifest.json").write_text(json.dumps({"smoke_test": phase2_smoke}), encoding="utf-8")

    cfg = {
        "project": {"name": "visa-test", "products": products, "seeds": seeds},
        "model": {"backbone_name": "fake", "pretrained": False, "dynamic_img_size": True, "patch_size": 14, "embedding_dim": 4, "device": "cpu", "amp_dtype": "float32", "fp32_fallback_on_nonfinite": True},
        "preprocessing": {"shorter_side": 28, "size_multiple": 14, "imagenet_mean": [0.5, 0.5, 0.5], "imagenet_std": [0.5, 0.5, 0.5]},
        "memory_bank": {"l2_normalize": True, "distance_chunk_size": 16},
        "scoring": {"top_fraction": 0.25},
        "threshold": {"primary_target_fpr": 0.05},
        "metrics": {"bootstrap_resamples": 50, "bootstrap_ci_level": 0.95, "sanity_alarm_auroc_low": 0.60, "sanity_alarm_auroc_high": 0.999},
        "smoke_test": {"images_per_split": 4, "bootstrap_resamples": 25},
    }
    cfg_path = p2_dir / "config_locked.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    sha_hex = config_sha256(cfg_path)
    sha_path = p2_dir / "config_locked.sha256"
    sha_path.write_text(f"{sha_hex}  config_locked.yaml\n", encoding="utf-8")

    return {
        "data_root": data_root,
        "splits_dir": splits_dir,
        "phase2_dir": p2_dir,
        "cfg_path": cfg_path,
        "sha_path": sha_path,
    }


def _fake_extractor(image_path: Path, _cfg: dict[str, Any]) -> tuple[np.ndarray, tuple[int, int]]:
    """Map brighter (defective) images farther from the [1,0,0,0] normal bank."""
    with Image.open(image_path) as img:
        mean_val = float(np.asarray(img, dtype=np.float32).mean()) / 255.0
    angle = mean_val * (np.pi / 2.0)
    vec = np.array([np.cos(angle), np.sin(angle), 0.0, 0.0], dtype=np.float32)
    patches = np.tile(vec, (4, 1))
    return patches, (2, 2)


def test_verify_locked_config_detects_tampering(tmp_path: Path) -> None:
    """verify_locked_config raises ValueError loudly if config_locked.yaml is altered."""
    env = _setup_fake_phase3_env(tmp_path, phase2_smoke=False)
    verified = verify_locked_config(env["cfg_path"], env["sha_path"])
    assert len(verified) == 64

    env["cfg_path"].write_text(env["cfg_path"].read_text(encoding="utf-8") + "\n# tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_locked_config(env["cfg_path"], env["sha_path"])


def test_full_mode_rejects_smoke_phase2_banks(tmp_path: Path) -> None:
    """run_phase3(smoke_test=False) refuses to evaluate against smoke Phase 2 banks."""
    env = _setup_fake_phase3_env(tmp_path, phase2_smoke=True)
    with pytest.raises(ValueError, match="non-full Phase 2 banks"):
        run_phase3(
            config_locked_path=env["cfg_path"],
            expected_sha_path=env["sha_path"],
            phase2_dir=env["phase2_dir"],
            data_root=env["data_root"],
            splits_dir=env["splits_dir"],
            output_dir=tmp_path / "out_full",
            zip_path=tmp_path / "phase_3_outputs.zip",
            smoke_test=False,
            feature_extractor=_fake_extractor,
            use_torch_gpu=False,
        )


def test_run_phase3_end_to_end_and_tamper_verification(tmp_path: Path) -> None:
    """End-to-end Phase 3 run writes all artifacts and passes independent CSV verification."""
    env = _setup_fake_phase3_env(tmp_path, phase2_smoke=False)
    out_dir = tmp_path / "out_phase3"
    zip_path = tmp_path / "phase_3_smoke_outputs.zip"

    stats = run_phase3(
        config_locked_path=env["cfg_path"],
        expected_sha_path=env["sha_path"],
        phase2_dir=env["phase2_dir"],
        data_root=env["data_root"],
        splits_dir=env["splits_dir"],
        output_dir=out_dir,
        zip_path=zip_path,
        smoke_test=True,
        feature_extractor=_fake_extractor,
        use_torch_gpu=False,
    )

    assert stats["verification_all_matched"] is True
    assert zip_path.is_file()
    for fname in (
        "per_image_scores.csv",
        "metrics.csv",
        "metrics_summary.csv",
        "roc_curves.png",
        "score_histograms.png",
        "confusion_matrices.png",
        "verification.json",
        "run_stats.json",
        "manifest.json",
    ):
        assert (out_dir / fname).is_file(), f"Missing output file: {fname}"
    assert stats["heatmaps_written"] == 16  # 2 products * 8 overlays (seed 0)
    assert len(list((out_dir / "heatmaps").glob("*.png"))) == 16

    # Re-verify cleanly, then tamper with metrics.csv and assert verifier catches it.
    v_ok = verify_metrics_from_csv(out_dir / "per_image_scores.csv", out_dir / "metrics.csv")
    assert v_ok["all_matched"] is True

    metrics_text = (out_dir / "metrics.csv").read_text(encoding="utf-8")
    tampered = metrics_text.replace(",1.0,", ",0.5,", 1)
    assert tampered != metrics_text
    tampered_csv = tmp_path / "metrics_tampered.csv"
    tampered_csv.write_text(tampered, encoding="utf-8")
    v_bad = verify_metrics_from_csv(out_dir / "per_image_scores.csv", tampered_csv)
    assert v_bad["all_matched"] is False


def test_safe_extract_phase2_zip_rejects_traversal_and_filters_allowlist(tmp_path: Path) -> None:
    """Only allowlisted safe Phase 2 files may be extracted; traversal is skipped."""
    import zipfile

    from src.evaluate import _safe_extract_phase2_zip

    zpath = tmp_path / "phase_2_outputs.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("../escape.npz", b"evil")
        zf.writestr("extra.exe", b"nope")
        zf.writestr("thresholds.json", b"{}")
        zf.writestr("memory_banks/pcb1_seed0.npz", b"fake-npz")

    dest = tmp_path / "p2_extracted"
    _safe_extract_phase2_zip(zpath, dest)
    assert (dest / "thresholds.json").is_file()
    assert (dest / "memory_banks" / "pcb1_seed0.npz").is_file()
    assert not (dest / "extra.exe").exists()
    assert not (tmp_path / "escape.npz").exists()
