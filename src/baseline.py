"""Phase 2 baseline runner: memory bank build, val scoring, and config lock."""

from __future__ import annotations

import copy
import csv
import gc
import json
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import matplotlib
import numpy as np
import yaml
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.model import (
    compute_image_score,
    compute_patch_distances,
    extract_patch_features,
    greedy_kcenter_coreset,
    load_dinov2_model,
    preprocess_image,
    subsample_patches_per_image,
)
from src.threshold import compute_all_thresholds
from src.utils import (
    collect_env_versions,
    collect_hardware_info,
    config_sha256,
    set_all_seeds,
    write_manifest_and_zip,
)

FeatureExtractorFn = Callable[[Path, dict[str, Any]], tuple[np.ndarray, tuple[int, int]]]
ALLOWED_SPLITS = frozenset({"train", "val", "test"})
PRIMARY_LINE_COLOR = "#d62728"
SECONDARY_LINE_COLORS = ("#1f77b4", "#2ca02c", "#9467bd")
HISTOGRAM_BINS = 25


def load_good_train_val_rows(
    split_csv_path: str | Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """Load strictly good ``train`` and ``val`` rows from a Phase 1 split CSV.

    Counts excluded ``test`` rows without inspecting test paths, opening test
    images, or storing test labels.

    Args:
        split_csv_path: Path to ``{product}_seed{seed}.csv``.

    Returns:
        Tuple ``(train_rows, val_rows, test_rows_excluded_count)``.

    Raises:
        FileNotFoundError: If ``split_csv_path`` does not exist.
        ValueError: If schema/split/label validation fails or train/val overlap.
    """
    path = Path(split_csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Split CSV not found: {path}")

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    test_rows_excluded = 0

    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f"Split CSV is empty: {path}")
        required = {"relative_path", "label", "split", "seed"}
        missing = required - set(reader.fieldnames)
        if missing:
            raise ValueError(f"Missing columns {sorted(missing)} in {path}")

        for row_idx, row in enumerate(reader, start=2):
            split_name = row["split"].strip().lower()
            if split_name not in ALLOWED_SPLITS:
                raise ValueError(f"Unknown split {split_name!r} at row {row_idx} in {path}")
            if split_name == "test":
                test_rows_excluded += 1
                continue

            label_val = int(row["label"])
            if label_val != 0:
                raise AssertionError(
                    f"Non-normal label {label_val} found in {split_name} split "
                    f"at row {row_idx} of {path}"
                )
            record = {
                "relative_path": row["relative_path"].strip().replace("\\", "/").lstrip("/"),
                "label": 0,
                "split": split_name,
                "seed": int(row["seed"]),
                "sha256": row.get("sha256", "").strip(),
            }
            if split_name == "train":
                train_rows.append(record)
            else:
                val_rows.append(record)

    train_paths = {r["relative_path"] for r in train_rows}
    val_paths = {r["relative_path"] for r in val_rows}
    assert train_paths.isdisjoint(val_paths), f"Overlap between train and val in {path}"
    if not train_rows or not val_rows:
        raise ValueError(f"Empty train ({len(train_rows)}) or val ({len(val_rows)}) in {path}")
    return train_rows, val_rows, test_rows_excluded


def _get_peak_rss_mb() -> float | None:
    """Return peak process RSS in MB on POSIX systems, else ``None``."""
    try:
        import resource

        return round(float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0, 2)
    except Exception:
        return None


def _get_peak_gpu_vram_mb() -> float | None:
    """Return peak allocated CUDA memory in MB if CUDA is active, else ``None``."""
    try:
        import torch

        if torch.cuda.is_available():
            return round(float(torch.cuda.max_memory_allocated()) / (1024.0 ** 2), 2)
    except Exception:
        return None
    return None


def _build_torch_feature_extractor(cfg: dict[str, Any]) -> tuple[FeatureExtractorFn, Any]:
    """Instantiate frozen DINOv2 model and return a single-image feature extractor."""
    import torch

    model_cfg = cfg["model"]
    prep_cfg = cfg["preprocessing"]
    bank_cfg = cfg["memory_bank"]

    model = load_dinov2_model(
        backbone_name=str(model_cfg["backbone_name"]),
        pretrained=bool(model_cfg["pretrained"]),
        dynamic_img_size=bool(model_cfg["dynamic_img_size"]),
        device=str(model_cfg["device"]),
    )
    device = next(model.parameters()).device

    def _extract(image_path: Path, _cfg: dict[str, Any]) -> tuple[np.ndarray, tuple[int, int]]:
        with Image.open(image_path) as img:
            tensor, grid_hw = preprocess_image(
                img,
                shorter_side=int(prep_cfg["shorter_side"]),
                size_multiple=int(prep_cfg["size_multiple"]),
                imagenet_mean=prep_cfg["imagenet_mean"],
                imagenet_std=prep_cfg["imagenet_std"],
                return_torch=True,
            )
        tensor = tensor.to(device=device, non_blocking=False)
        patches, patch_grid = extract_patch_features(
            model=model,
            image_tensor=tensor,
            patch_size=int(model_cfg["patch_size"]),
            expected_dim=int(model_cfg["embedding_dim"]),
            l2_normalize=bool(bank_cfg["l2_normalize"]),
            amp_dtype=str(model_cfg["amp_dtype"]),
            fp32_fallback=bool(model_cfg["fp32_fallback_on_nonfinite"]),
        )
        assert patch_grid == grid_hw, f"Grid mismatch: {patch_grid} != {grid_hw}"
        return patches.detach().cpu().numpy().astype(np.float32), patch_grid

    return _extract, model


def _cap_rows_for_smoke(rows: Sequence[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """Take deterministic sorted prefix of rows when ``SMOKE_TEST=True``."""
    return list(rows[:limit])


def _extract_product_cache(
    product_paths: Sequence[str],
    data_root: Path,
    cfg: dict[str, Any],
    extractor: FeatureExtractorFn,
) -> tuple[dict[str, np.ndarray], dict[str, list[int]], int]:
    """Extract patch features once per unique good train+val image (stored as float16)."""
    cache: dict[str, np.ndarray] = {}
    grid_shapes: dict[str, list[int]] = {}
    total_patches = 0

    for rel_path in sorted(product_paths):
        full_path = data_root / Path(*rel_path.split("/"))
        if not full_path.is_file():
            raise FileNotFoundError(f"Good image missing on disk: {full_path}")
        patches, grid_hw = extractor(full_path, cfg)
        arr = np.asarray(patches, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] == 0:
            raise AssertionError(f"Invalid patch tensor shape {arr.shape} for {rel_path}")
        if not np.isfinite(arr).all():
            raise AssertionError(f"Non-finite features extracted for {rel_path}")
        assert arr.shape[0] == grid_hw[0] * grid_hw[1], (
            f"Patch count {arr.shape[0]} != grid {grid_hw} for {rel_path}"
        )
        cache[rel_path] = arr.astype(np.float16)
        grid_shapes[rel_path] = [int(grid_hw[0]), int(grid_hw[1])]
        total_patches += int(arr.shape[0])

    return cache, grid_shapes, total_patches


def save_val_histograms(
    val_scores_by_key: Mapping[tuple[str, int], Sequence[float]],
    thresholds_by_key: Mapping[tuple[str, int], dict[str, Any]],
    products: Sequence[str],
    seeds: Sequence[int],
    out_path: str | Path,
) -> Path:
    """Plot validation good score histograms with primary and secondary threshold lines."""
    n_rows = len(products)
    n_cols = len(seeds)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(4.8 * n_cols, 3.6 * n_rows),
        squeeze=False,
    )

    for r_idx, product in enumerate(products):
        for c_idx, seed in enumerate(seeds):
            ax = axes[r_idx][c_idx]
            key = (product, int(seed))
            scores = np.asarray(val_scores_by_key[key], dtype=np.float64)
            thresh_info = thresholds_by_key[key]
            primary = thresh_info["primary"]

            ax.hist(scores, bins=min(HISTOGRAM_BINS, max(5, scores.size // 3)), color="#aec7e8", edgecolor="#1f77b4", alpha=0.85)
            ax.axvline(
                primary["threshold"],
                color=PRIMARY_LINE_COLOR,
                linewidth=2.0,
                label=f"{primary['target_fpr'] * 100:.0f}% thr={primary['threshold']:.4f}",
            )
            for s_idx, (fpr_key, s_info) in enumerate(sorted(thresh_info["secondary"].items())):
                color = SECONDARY_LINE_COLORS[s_idx % len(SECONDARY_LINE_COLORS)]
                ax.axvline(
                    s_info["threshold"],
                    color=color,
                    linewidth=1.2,
                    linestyle="--",
                    alpha=0.8,
                    label=f"{float(fpr_key) * 100:.0f}% thr={s_info['threshold']:.4f}",
                )
            ax.set_title(f"{product} — seed {seed} (n={scores.size})")
            ax.set_xlabel("Image anomaly score (val good)")
            ax.set_ylabel("Count")
            ax.legend(fontsize=7, loc="upper right")
            ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Phase 2 Validation Good Score Distributions & Conformal Thresholds", fontsize=12)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=150)
    plt.close(fig)
    return target


def _write_locked_config(
    cfg: dict[str, Any],
    source_config_hash: str,
    max_patches_per_image: int,
    coreset_size: int,
    smoke_test: bool,
    bank_shapes: Mapping[str, list[int]],
    output_dir: Path,
) -> tuple[Path, Path, str]:
    """Write ``config_locked.yaml`` and ``config_locked.sha256`` and return their hash."""
    locked = copy.deepcopy(cfg)
    locked["memory_bank"]["max_patches_per_image"] = int(max_patches_per_image)
    locked["memory_bank"]["coreset_size"] = int(coreset_size)
    locked["phase2_lock"] = {
        "source_config_sha256": source_config_hash,
        "smoke_test": bool(smoke_test),
        "test_set_sealed": True,
        "memory_bank_shapes": dict(sorted(bank_shapes.items())),
    }

    locked_path = output_dir / "config_locked.yaml"
    with locked_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(locked, fh, sort_keys=False)

    locked_hash = config_sha256(locked_path)
    sha_path = output_dir / "config_locked.sha256"
    sha_path.write_text(f"{locked_hash}  config_locked.yaml\n", encoding="utf-8")
    return locked_path, sha_path, locked_hash


def _write_val_scores_csv(rows: Sequence[dict[str, Any]], out_path: Path) -> None:
    """Write per-image validation good scores to CSV."""
    fieldnames = ["product", "seed", "relative_path", "split", "label", "score", "n_patches"]
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in fieldnames})


def run_phase2(
    config_path: str | Path,
    data_root: str | Path,
    splits_dir: str | Path,
    output_dir: str | Path,
    zip_path: str | Path,
    smoke_test: bool = True,
    feature_extractor: FeatureExtractorFn | None = None,
    use_torch_gpu: bool = True,
) -> dict[str, Any]:
    """Execute Phase 2 baseline build, validation thresholding, and config locking.

    Strictly never opens any test image or reads any test label.

    Args:
        config_path: Path to ``config.yaml``.
        data_root: Root directory containing extracted VisA product folders.
        splits_dir: Directory containing immutable Phase 1 ``{product}_seed{seed}.csv`` files.
        output_dir: Destination directory for Phase 2 outputs.
        zip_path: Destination zip archive path.
        smoke_test: If True, caps images/patches/coreset using ``smoke_test`` config.
        feature_extractor: Optional injected callable for CPU unit tests without torch/timm.
        use_torch_gpu: Use PyTorch CUDA for coreset and NN distances when available.

    Returns:
        Summary dictionary (also written to ``run_stats.json``).
    """
    from src.utils import load_config

    t_start = time.perf_counter()
    cfg = load_config(config_path)
    src_cfg_hash = config_sha256(config_path)
    root = Path(data_root)
    splits_root = Path(splits_dir)
    out_dir = Path(output_dir)
    banks_dir = out_dir / "memory_banks"
    banks_dir.mkdir(parents=True, exist_ok=True)

    products: list[str] = list(cfg["project"]["products"])
    seeds: list[int] = [int(s) for s in cfg["project"]["seeds"]]
    bank_cfg = cfg["memory_bank"]
    scoring_cfg = cfg["scoring"]
    thr_cfg = cfg["threshold"]
    smoke_cfg = cfg["smoke_test"]

    max_patches = int(
        smoke_cfg["max_patches_per_image"] if smoke_test else bank_cfg["max_patches_per_image"]
    )
    coreset_size = int(
        smoke_cfg["coreset_size"] if smoke_test else bank_cfg["coreset_size"]
    )
    chunk_size = int(bank_cfg["distance_chunk_size"])
    top_fraction = float(scoring_cfg["top_fraction"])
    primary_fpr = float(thr_cfg["primary_target_fpr"])
    secondary_fprs = [float(x) for x in thr_cfg["secondary_target_fprs"]]
    k_policy = str(thr_cfg["k_overflow_policy"])
    smoke_img_cap = int(smoke_cfg["images_per_split"]) if smoke_test else None

    model_obj: Any = None
    if feature_extractor is not None:
        extractor = feature_extractor
    else:
        extractor, model_obj = _build_torch_feature_extractor(cfg)

    val_score_rows: list[dict[str, Any]] = []
    val_scores_by_key: dict[tuple[str, int], list[float]] = {}
    thresholds_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    thresholds_json: dict[str, dict[str, Any]] = {}
    bank_shapes: dict[str, list[int]] = {}
    bank_file_bytes: dict[str, int] = {}
    test_excluded_counts: dict[str, int] = {}
    product_feature_stats: dict[str, dict[str, Any]] = {}

    for product in products:
        rows_by_seed: dict[int, tuple[list[dict[str, Any]], list[dict[str, Any]]]] = {}
        unique_paths: set[str] = set()
        for seed in seeds:
            split_csv = splits_root / f"{product}_seed{seed}.csv"
            train_rows, val_rows, test_excluded = load_good_train_val_rows(split_csv)
            if smoke_img_cap is not None:
                train_rows = _cap_rows_for_smoke(train_rows, smoke_img_cap)
                val_rows = _cap_rows_for_smoke(val_rows, smoke_img_cap)
            rows_by_seed[seed] = (train_rows, val_rows)
            test_excluded_counts[f"{product}_seed{seed}"] = test_excluded
            unique_paths.update(r["relative_path"] for r in train_rows)
            unique_paths.update(r["relative_path"] for r in val_rows)

        t_feat = time.perf_counter()
        feat_cache, grid_shapes, total_patches = _extract_product_cache(
            product_paths=sorted(unique_paths),
            data_root=root,
            cfg=cfg,
            extractor=extractor,
        )
        feat_elapsed = time.perf_counter() - t_feat
        sample_grid = next(iter(grid_shapes.values()))
        sample_dim = int(next(iter(feat_cache.values())).shape[1])
        product_feature_stats[product] = {
            "unique_good_images": len(unique_paths),
            "total_patches_cached": total_patches,
            "sample_grid_hw": sample_grid,
            "patches_per_image_sample": int(sample_grid[0] * sample_grid[1]),
            "embedding_dim": sample_dim,
            "extract_elapsed_sec": round(feat_elapsed, 2),
        }

        thresholds_json[product] = {}
        for seed in seeds:
            set_all_seeds(seed)
            rng = np.random.default_rng(seed)
            train_rows, val_rows = rows_by_seed[seed]

            subsampled_list: list[np.ndarray] = []
            for row in train_rows:
                raw_patches = feat_cache[row["relative_path"]].astype(np.float32)
                subsampled_list.append(subsample_patches_per_image(raw_patches, max_patches, rng))
            candidate_pool = np.concatenate(subsampled_list, axis=0)
            assert np.isfinite(candidate_pool).all(), f"Non-finite candidate pool for {product} seed {seed}"

            bank_f32 = greedy_kcenter_coreset(
                features=candidate_pool,
                coreset_size=coreset_size,
                seed=seed,
                distance_chunk_size=chunk_size,
                use_torch_gpu=use_torch_gpu,
            )
            bank_f16 = bank_f32.astype(np.float16)
            bank_key = f"{product}_seed{seed}"
            bank_path = banks_dir / f"{bank_key}.npz"
            np.savez_compressed(
                bank_path,
                memory_bank=bank_f16,
                product=np.array(product),
                seed=np.array(seed, dtype=np.int64),
                coreset_size=np.array(bank_f16.shape[0], dtype=np.int64),
                max_patches_per_image=np.array(max_patches, dtype=np.int64),
            )
            bank_shapes[bank_key] = [int(bank_f16.shape[0]), int(bank_f16.shape[1])]
            bank_file_bytes[bank_key] = int(bank_path.stat().st_size)

            # Score validation good images against the exact saved float16 bank cast to float32.
            eval_bank = bank_f16.astype(np.float32)
            val_scores: list[float] = []
            for row in val_rows:
                val_patches = feat_cache[row["relative_path"]].astype(np.float32)
                dists = compute_patch_distances(
                    patches=val_patches,
                    memory_bank=eval_bank,
                    distance_chunk_size=chunk_size,
                    use_torch_gpu=use_torch_gpu,
                )
                score = compute_image_score(dists, top_fraction=top_fraction)
                val_scores.append(score)
                val_score_rows.append(
                    {
                        "product": product,
                        "seed": seed,
                        "relative_path": row["relative_path"],
                        "split": "val",
                        "label": 0,
                        "score": score,
                        "n_patches": int(val_patches.shape[0]),
                    }
                )

            thr_info = compute_all_thresholds(
                val_scores=val_scores,
                primary_fpr=primary_fpr,
                secondary_fprs=secondary_fprs,
                k_overflow_policy=k_policy,
            )
            val_scores_by_key[(product, seed)] = val_scores
            thresholds_by_key[(product, seed)] = thr_info
            thresholds_json[product][f"seed{seed}"] = thr_info

        # Free product feature cache immediately to keep RAM bounded.
        del feat_cache
        gc.collect()

    del model_obj

    _write_val_scores_csv(val_score_rows, out_dir / "val_scores.csv")
    (out_dir / "thresholds.json").write_text(
        json.dumps(thresholds_json, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    save_val_histograms(
        val_scores_by_key=val_scores_by_key,
        thresholds_by_key=thresholds_by_key,
        products=products,
        seeds=seeds,
        out_path=out_dir / "val_histograms.png",
    )
    _, _, locked_sha256 = _write_locked_config(
        cfg=cfg,
        source_config_hash=src_cfg_hash,
        max_patches_per_image=max_patches,
        coreset_size=coreset_size,
        smoke_test=smoke_test,
        bank_shapes=bank_shapes,
        output_dir=out_dir,
    )

    elapsed_sec = round(time.perf_counter() - t_start, 2)
    run_stats: dict[str, Any] = {
        "phase": 2,
        "smoke_test": bool(smoke_test),
        "test_set_sealed": True,
        "source_config_sha256": src_cfg_hash,
        "config_locked_sha256": locked_sha256,
        "backbone_name": str(cfg["model"]["backbone_name"]),
        "max_patches_per_image": max_patches,
        "coreset_size_target": coreset_size,
        "memory_bank_shapes": bank_shapes,
        "memory_bank_file_bytes": bank_file_bytes,
        "memory_bank_total_mb": round(sum(bank_file_bytes.values()) / (1024.0 ** 2), 2),
        "test_rows_excluded_counts": test_excluded_counts,
        "product_feature_stats": product_feature_stats,
        "thresholds": thresholds_json,
        "elapsed_sec": elapsed_sec,
        "peak_rss_mb": _get_peak_rss_mb(),
        "peak_gpu_vram_mb": _get_peak_gpu_vram_mb(),
        "env_versions": collect_env_versions(),
        "hardware": collect_hardware_info(),
    }
    (out_dir / "run_stats.json").write_text(
        json.dumps(run_stats, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    write_manifest_and_zip(
        output_dir=out_dir,
        zip_path=zip_path,
        config_hash=locked_sha256,
        smoke_test=smoke_test,
        extra_meta={"phase": 2, "test_set_sealed": True},
    )
    return run_stats
