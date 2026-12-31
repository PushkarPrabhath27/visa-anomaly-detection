"""Phase 3 honest test-set evaluation runner (locked config + independent verification)."""

from __future__ import annotations

import csv
import gc
import json
import shutil
import time
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Sequence

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.metrics import (
    bootstrap_metrics_ci,
    check_sanity_alarms,
    compute_auroc,
    compute_confusion_metrics,
    compute_roc_curve,
    summarize_across_seeds,
)
from src.model import (
    compute_image_score,
    compute_patch_distances,
    extract_patch_features,
    load_dinov2_model,
    preprocess_image,
)
from src.threshold import predict_reject
from src.utils import (
    collect_env_versions,
    collect_hardware_info,
    config_sha256,
    load_config,
    set_all_seeds,
    write_manifest_and_zip,
)
from src.verify_metrics import verify_metrics_from_csv

FeatureExtractorFn = Any
ALLOWED_PHASE2_TOP_FILES = frozenset(
    {"thresholds.json", "config_locked.yaml", "config_locked.sha256", "manifest.json"}
)
PHASE2_ZIP_NAME = "phase_2_outputs.zip"
HEATMAP_SEED = 0
HEATMAP_PER_BUCKET = 2
HEATMAP_DPI = 120
CACHE_QUANTIZATION_NOTE = (
    "Test patch features are cached in RAM as float16 (matching Phase 2 memory-bank "
    "and val-cache quantization) and cast to float32 before L2 distance computation "
    "against float16->float32 memory banks."
)


def _parse_expected_sha256(expected_sha_path: Path) -> str:
    """Parse a 64-char hex SHA-256 digest from a ``sha256sum``-style file."""
    if not expected_sha_path.is_file():
        raise FileNotFoundError(f"Expected SHA-256 file not found: {expected_sha_path}")
    raw = expected_sha_path.read_text(encoding="utf-8").strip()
    if not raw:
        raise ValueError(f"SHA-256 file is empty: {expected_sha_path}")
    token = raw.split()[0].strip().lower()
    if len(token) != 64 or any(c not in "0123456789abcdef" for c in token):
        raise ValueError(f"Invalid SHA-256 digest in {expected_sha_path}: {token!r}")
    return token


def verify_locked_config(
    config_locked_path: str | Path,
    expected_sha_path: str | Path,
) -> str:
    """Verify ``config_locked.yaml`` matches the recorded SHA-256 exactly.

    Args:
        config_locked_path: Path to ``config_locked.yaml``.
        expected_sha_path: Path to ``config_locked.sha256``.

    Returns:
        Verified lowercase 64-character SHA-256 hex digest.

    Raises:
        ValueError: If the computed digest does not match the expected digest.
    """
    cfg_path = Path(config_locked_path)
    sha_path = Path(expected_sha_path)
    expected = _parse_expected_sha256(sha_path)
    actual = config_sha256(cfg_path)
    if actual != expected:
        raise ValueError(
            f"Locked config SHA-256 mismatch for {cfg_path}! "
            f"expected={expected}, actual={actual}. Refusing to evaluate with modified config."
        )
    return actual


def _has_required_phase2_files(candidate: Path, required_banks: Sequence[str]) -> bool:
    """Return True if ``candidate`` contains ``thresholds.json`` and all required banks."""
    if not (candidate / "thresholds.json").is_file():
        return False
    banks_dir = candidate / "memory_banks"
    if not banks_dir.is_dir():
        return False
    return all((banks_dir / f"{bank_key}.npz").is_file() for bank_key in required_banks)


def _is_safe_phase2_zip_member(member_name: str) -> PurePosixPath | None:
    """Allowlist safe relative Phase 2 zip members and reject traversal paths."""
    posix = PurePosixPath(member_name.replace("\\", "/"))
    if posix.is_absolute() or ".." in posix.parts or not posix.parts:
        return None
    if len(posix.parts) == 1 and posix.parts[0] in ALLOWED_PHASE2_TOP_FILES:
        return posix
    if len(posix.parts) == 2 and posix.parts[0] == "memory_banks" and posix.parts[1].endswith(".npz"):
        return posix
    return None


def _safe_extract_phase2_zip(zip_path: Path, dest_dir: Path) -> Path:
    """Safely extract only allowlisted Phase 2 artifacts from a zip archive."""
    dest_root = dest_dir.resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, mode="r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            rel = _is_safe_phase2_zip_member(info.filename)
            if rel is None:
                continue
            out_path = (dest_root / Path(*rel.parts)).resolve()
            if dest_root not in out_path.parents and out_path != dest_root:
                raise ValueError(f"Path traversal detected in {zip_path}: {info.filename!r}")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, mode="r") as src_fh, out_path.open("wb") as dst_fh:
                shutil.copyfileobj(src_fh, dst_fh)
    return dest_dir


def discover_phase2_dir(
    search_roots: Sequence[str | Path],
    required_banks: Sequence[str],
    work_dir: str | Path | None = None,
    max_depth: int = 4,
) -> Path | None:
    """Locate Phase 2 outputs directory (or safely extract ``phase_2_outputs.zip``).

    Args:
        search_roots: Directories to scan (e.g. ``/kaggle/input``, ``/kaggle/working``).
        required_banks: Bank keys like ``["pcb1_seed0", "capsules_seed0", ...]``.
        work_dir: Writable directory where zip extraction places ``phase2_inputs``.
        max_depth: Maximum subdirectory depth to traverse per root.

    Returns:
        Path containing ``memory_banks/*.npz`` and ``thresholds.json``, or ``None``.
    """
    extract_target = (Path(work_dir) if work_dir is not None else Path.cwd()) / "phase2_inputs"
    found_zip: Path | None = None

    for raw_root in search_roots:
        root = Path(raw_root)
        if not root.exists():
            continue
        queue: list[tuple[Path, int]] = [(root, 0)]
        while queue:
            current, depth = queue.pop(0)
            if _has_required_phase2_files(current, required_banks):
                return current
            if found_zip is None and (current / PHASE2_ZIP_NAME).is_file():
                found_zip = current / PHASE2_ZIP_NAME
            if depth >= max_depth:
                continue
            try:
                subdirs = sorted(p for p in current.iterdir() if p.is_dir())
            except PermissionError:
                continue
            for sub in subdirs:
                queue.append((sub, depth + 1))

    if found_zip is not None:
        _safe_extract_phase2_zip(found_zip, extract_target)
        if _has_required_phase2_files(extract_target, required_banks):
            return extract_target
    return None


def load_test_rows(split_csv_path: str | Path) -> list[dict[str, Any]]:
    """Load strictly ``split == 'test'`` rows from a Phase 1 split CSV.

    Asserts labels are binary ``0``/``1`` and that both classes are present.

    Args:
        split_csv_path: Path to ``{product}_seed{seed}.csv``.

    Returns:
        List of row dicts with ``relative_path``, ``label``, ``split``, and ``seed``.
    """
    path = Path(split_csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Split CSV not found: {path}")

    test_rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f"Split CSV is empty: {path}")
        required = {"relative_path", "label", "split", "seed"}
        missing = required - set(reader.fieldnames)
        if missing:
            raise ValueError(f"Missing columns {sorted(missing)} in {path}")
        for row_idx, row in enumerate(reader, start=2):
            if row["split"].strip().lower() != "test":
                continue
            label_val = int(row["label"])
            if label_val not in (0, 1):
                raise AssertionError(f"Non-binary label {label_val} at row {row_idx} of {path}")
            test_rows.append(
                {
                    "relative_path": row["relative_path"].strip().replace("\\", "/").lstrip("/"),
                    "label": label_val,
                    "split": "test",
                    "seed": int(row["seed"]),
                    "sha256": row.get("sha256", "").strip(),
                }
            )

    n_good = sum(1 for r in test_rows if r["label"] == 0)
    n_def = sum(1 for r in test_rows if r["label"] == 1)
    if n_good == 0 or n_def == 0:
        raise AssertionError(
            f"Test split in {path} must contain both classes; got good={n_good}, defective={n_def}."
        )
    return test_rows


def _cap_test_rows_for_smoke(rows: Sequence[dict[str, Any]], per_class_cap: int) -> list[dict[str, Any]]:
    """Take deterministic prefix of good and defective test rows for smoke runs."""
    good = [r for r in rows if r["label"] == 0][:per_class_cap]
    defective = [r for r in rows if r["label"] == 1][:per_class_cap]
    return good + defective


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
    """Instantiate frozen DINOv2 model matching locked config."""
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


def _verify_phase2_manifest_not_smoke(
    phase2_root: Path,
    smoke_test: bool,
    verified_sha: str | None = None,
) -> None:
    """Refuse to run full Phase 3 evaluation against smoke-test or mismatched Phase 2 banks."""
    if smoke_test:
        return
    manifest_path = phase2_root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Full Phase 3 evaluation requires Phase 2 manifest.json at {manifest_path}."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("smoke_test") is not False:
        raise ValueError(
            f"Refusing to evaluate full test set with non-full Phase 2 banks: "
            f"manifest smoke_test={manifest.get('smoke_test')!r}."
        )
    if verified_sha is not None and manifest.get("config_hash") != verified_sha:
        raise ValueError(
            f"Phase 2 manifest config_hash mismatch: "
            f"expected={verified_sha}, got={manifest.get('config_hash')!r}."
        )


def _select_heatmap_cases(
    records: Sequence[dict[str, Any]],
    per_bucket: int = HEATMAP_PER_BUCKET,
) -> list[tuple[str, dict[str, Any]]]:
    """Select highest/median defective and highest/lowest good cases for overlays."""
    defective = sorted((r for r in records if r["label"] == 1), key=lambda r: float(r["score"]))
    good = sorted((r for r in records if r["label"] == 0), key=lambda r: float(r["score"]))
    selected: list[tuple[str, dict[str, Any]]] = []

    if defective:
        for i, item in enumerate(reversed(defective[-per_bucket:])):
            selected.append((f"defective_highest_{i + 1}", item))
        mid = len(defective) // 2
        start = max(0, mid - per_bucket // 2)
        for i, item in enumerate(defective[start : start + per_bucket]):
            selected.append((f"defective_median_{i + 1}", item))

    if good:
        for i, item in enumerate(reversed(good[-per_bucket:])):
            selected.append((f"good_highest_{i + 1}", item))
        for i, item in enumerate(good[:per_bucket]):
            selected.append((f"good_lowest_{i + 1}", item))

    return selected


def _save_single_heatmap_overlay(
    image_path: Path,
    patch_dists: np.ndarray,
    grid_hw: tuple[int, int],
    title: str,
    out_path: Path,
) -> None:
    """Save side-by-side original image and bicubic-upsampled patch-distance heatmap."""
    grid_h, grid_w = grid_hw
    heat_2d = patch_dists.reshape(grid_h, grid_w).astype(np.float32)
    h_min = float(np.min(heat_2d))
    h_max = float(np.max(heat_2d))
    norm_2d = (heat_2d - h_min) / (h_max - h_min) if h_max > h_min else np.zeros_like(heat_2d)

    with Image.open(image_path) as img:
        rgb = img.convert("RGB")
        rgb.thumbnail((512, 512))
        w, h = rgb.size
        heat_img = Image.fromarray(np.uint8(np.clip(norm_2d * 255.0, 0, 255)), mode="L")
        heat_up = np.asarray(heat_img.resize((w, h), resample=Image.Resampling.BICUBIC), dtype=np.float32) / 255.0

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.3))
    axes[0].imshow(rgb)
    axes[0].set_title("Input image")
    axes[0].axis("off")

    axes[1].imshow(rgb)
    axes[1].imshow(heat_up, cmap="jet", alpha=0.45, vmin=0.0, vmax=1.0)
    axes[1].set_title(f"Patch distance (min={h_min:.2f}, max={h_max:.2f})")
    axes[1].axis("off")

    fig.suptitle(title, fontsize=9)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=HEATMAP_DPI)
    plt.close(fig)


def save_evaluation_plots(
    roc_data: Mapping[tuple[str, int], tuple[np.ndarray, np.ndarray, float]],
    score_data: Mapping[tuple[str, int], dict[str, Any]],
    cm_data: Mapping[tuple[str, int], Mapping[str, int | float]],
    products: Sequence[str],
    seeds: Sequence[int],
    output_dir: Path,
) -> None:
    """Save ROC curves, score histograms, and confusion matrices for all (product, seed)."""
    n_rows, n_cols = len(products), len(seeds)

    # 1. ROC curves
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.4 * n_cols, 3.6 * n_rows), squeeze=False)
    for r_idx, product in enumerate(products):
        for c_idx, seed in enumerate(seeds):
            ax = axes[r_idx][c_idx]
            fpr, tpr, auroc = roc_data[(product, seed)]
            ax.plot(fpr, tpr, color="#1f77b4", linewidth=1.8, label=f"AUROC={auroc:.4f}")
            ax.plot([0, 1], [0, 1], linestyle="--", color="#888888", linewidth=1.0)
            ax.set_title(f"{product} — seed {seed}")
            ax.set_xlabel("False Positive Rate")
            ax.set_ylabel("True Positive Rate")
            ax.legend(loc="lower right", fontsize=8)
            ax.grid(alpha=0.25)
    fig.suptitle("Phase 3 ROC Curves (Test Set — Honest Locked Evaluation)", fontsize=12)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig.savefig(output_dir / "roc_curves.png", dpi=150)
    plt.close(fig)

    # 2. Score histograms
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.6 * n_cols, 3.6 * n_rows), squeeze=False)
    for r_idx, product in enumerate(products):
        for c_idx, seed in enumerate(seeds):
            ax = axes[r_idx][c_idx]
            info = score_data[(product, seed)]
            labels = info["labels"]
            scores = info["scores"]
            thr = float(info["threshold"])
            good_s = scores[labels == 0]
            def_s = scores[labels == 1]
            bins = min(25, max(6, scores.size // 6))
            ax.hist(good_s, bins=bins, alpha=0.65, color="#2ca02c", label=f"Good (n={good_s.size})")
            ax.hist(def_s, bins=bins, alpha=0.65, color="#d62728", label=f"Defective (n={def_s.size})")
            ax.axvline(thr, color="#111111", linestyle="--", linewidth=1.8, label=f"Locked thr={thr:.4f}")
            ax.set_title(f"{product} — seed {seed}")
            ax.set_xlabel("Anomaly score (higher = more anomalous)")
            ax.set_ylabel("Count")
            ax.legend(fontsize=7, loc="upper right")
            ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Phase 3 Test Score Distributions & Locked Threshold", fontsize=12)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig.savefig(output_dir / "score_histograms.png", dpi=150)
    plt.close(fig)

    # 3. Confusion matrices
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.0 * n_cols, 3.5 * n_rows), squeeze=False)
    for r_idx, product in enumerate(products):
        for c_idx, seed in enumerate(seeds):
            ax = axes[r_idx][c_idx]
            cm = cm_data[(product, seed)]
            mat = np.array([[int(cm["tn"]), int(cm["fp"])], [int(cm["fn"]), int(cm["tp"])]], dtype=np.int64)
            ax.imshow(mat, cmap="Blues")
            cell_labels = [["TN", "FP\n(false rej)"], ["FN\n(missed)", "TP"]]
            vmax = max(1, int(mat.max()))
            for i in range(2):
                for j in range(2):
                    color = "white" if mat[i, j] > 0.55 * vmax else "black"
                    ax.text(j, i, f"{cell_labels[i][j]}\n{mat[i, j]}", ha="center", va="center", color=color, fontsize=9)
            ax.set_xticks([0, 1], labels=["Pass (0)", "Reject (1)"])
            ax.set_yticks([0, 1], labels=["Good (0)", "Defective (1)"])
            ax.set_title(f"{product} — seed {seed}")
    fig.suptitle("Phase 3 Confusion Matrices at Locked Primary Threshold", fontsize=12)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig.savefig(output_dir / "confusion_matrices.png", dpi=150)
    plt.close(fig)


def _write_csv(rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str], out_path: Path) -> None:
    """Write rows to a UTF-8 CSV file using explicit column ordering."""
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in fieldnames})


def run_phase3(
    config_locked_path: str | Path,
    expected_sha_path: str | Path,
    phase2_dir: str | Path,
    data_root: str | Path,
    splits_dir: str | Path,
    output_dir: str | Path,
    zip_path: str | Path,
    smoke_test: bool = True,
    feature_extractor: FeatureExtractorFn | None = None,
    use_torch_gpu: bool = True,
) -> dict[str, Any]:
    """Execute Phase 3 honest test-set evaluation with locked config & verification.

    Args:
        config_locked_path: Path to ``config_locked.yaml``.
        expected_sha_path: Path to ``config_locked.sha256``.
        phase2_dir: Directory containing Phase 2 ``memory_banks/*.npz`` and ``thresholds.json``.
        data_root: Root directory containing VisA product folders.
        splits_dir: Directory containing immutable Phase 1 ``{product}_seed{seed}.csv`` files.
        output_dir: Destination directory for Phase 3 outputs.
        zip_path: Destination zip archive path.
        smoke_test: If True, caps test images per class and bootstrap resamples.
        feature_extractor: Optional injected callable for CPU unit tests.
        use_torch_gpu: Use PyTorch CUDA for NN distances when available.

    Returns:
        Summary dictionary (also written to ``run_stats.json``).
    """
    t_start = time.perf_counter()
    verified_sha = verify_locked_config(config_locked_path, expected_sha_path)
    cfg = load_config(config_locked_path)
    p2_root = Path(phase2_dir)
    _verify_phase2_manifest_not_smoke(p2_root, smoke_test=smoke_test, verified_sha=verified_sha)

    thresholds_all = json.loads((p2_root / "thresholds.json").read_text(encoding="utf-8"))
    products: list[str] = list(cfg["project"]["products"])
    seeds: list[int] = [int(s) for s in cfg["project"]["seeds"]]
    chunk_size = int(cfg["memory_bank"]["distance_chunk_size"])
    top_fraction = float(cfg["scoring"]["top_fraction"])
    primary_fpr = float(cfg["threshold"]["primary_target_fpr"])
    metrics_cfg = cfg["metrics"]
    smoke_cfg = cfg["smoke_test"]

    n_boot = int(smoke_cfg["bootstrap_resamples"] if smoke_test else metrics_cfg["bootstrap_resamples"])
    ci_level = float(metrics_cfg["bootstrap_ci_level"])
    alarm_low = float(metrics_cfg["sanity_alarm_auroc_low"])
    alarm_high = float(metrics_cfg["sanity_alarm_auroc_high"])
    smoke_cap = int(smoke_cfg["images_per_split"]) if smoke_test else None

    out_dir = Path(output_dir)
    heatmaps_dir = out_dir / "heatmaps"
    out_dir.mkdir(parents=True, exist_ok=True)
    heatmaps_dir.mkdir(parents=True, exist_ok=True)
    root = Path(data_root)
    splits_root = Path(splits_dir)

    model_obj: Any = None
    if feature_extractor is not None:
        extractor = feature_extractor
    else:
        extractor, model_obj = _build_torch_feature_extractor(cfg)

    per_image_rows: list[dict[str, Any]] = []
    metrics_rows: list[dict[str, Any]] = []
    roc_data: dict[tuple[str, int], tuple[np.ndarray, np.ndarray, float]] = {}
    score_data: dict[tuple[str, int], dict[str, Any]] = {}
    cm_data: dict[tuple[str, int], Mapping[str, int | float]] = {}
    latency_stats: dict[str, dict[str, Any]] = {}
    all_sanity_alarms: list[str] = []
    heatmaps_written = 0

    for product in products:
        rows_by_seed: dict[int, list[dict[str, Any]]] = {}
        unique_paths: set[str] = set()
        for seed in seeds:
            test_rows = load_test_rows(splits_root / f"{product}_seed{seed}.csv")
            if smoke_cap is not None:
                test_rows = _cap_test_rows_for_smoke(test_rows, smoke_cap)
            rows_by_seed[seed] = test_rows
            unique_paths.update(r["relative_path"] for r in test_rows)

        feat_cache: dict[str, np.ndarray] = {}
        grid_shapes: dict[str, tuple[int, int]] = {}
        t_feat = time.perf_counter()
        for rel_path in sorted(unique_paths):
            full_path = root / Path(*rel_path.split("/"))
            if not full_path.is_file():
                raise FileNotFoundError(f"Test image missing on disk: {full_path}")
            patches, grid_hw = extractor(full_path, cfg)
            arr = np.asarray(patches, dtype=np.float32)
            assert arr.ndim == 2 and arr.shape[0] == grid_hw[0] * grid_hw[1]
            assert np.isfinite(arr).all(), f"Non-finite test features for {rel_path}"
            feat_cache[rel_path] = arr.astype(np.float16)
            grid_shapes[rel_path] = (int(grid_hw[0]), int(grid_hw[1]))
        feat_elapsed_sec = time.perf_counter() - t_feat

        total_score_elapsed = 0.0
        total_scored_images = 0

        for seed in seeds:
            set_all_seeds(seed)
            bank_path = p2_root / "memory_banks" / f"{product}_seed{seed}.npz"
            if not bank_path.is_file():
                raise FileNotFoundError(f"Missing Phase 2 memory bank: {bank_path}")
            with np.load(bank_path, allow_pickle=False) as bank_npz:
                bank_f32 = bank_npz["memory_bank"].astype(np.float32)
            assert bank_f32.ndim == 2 and np.isfinite(bank_f32).all()
            if not smoke_test:
                expected_shapes = cfg.get("phase2_lock", {}).get("memory_bank_shapes", {})
                bank_key = f"{product}_seed{seed}"
                if bank_key in expected_shapes:
                    assert list(bank_f32.shape) == list(expected_shapes[bank_key]), (
                        f"Memory bank shape mismatch for {bank_key}: "
                        f"{list(bank_f32.shape)} != {list(expected_shapes[bank_key])}"
                    )

            locked_thr = float(thresholds_all[product][f"seed{seed}"]["primary"]["threshold"])
            test_rows = rows_by_seed[seed]
            seed_labels: list[int] = []
            seed_scores: list[float] = []
            seed_records: list[dict[str, Any]] = []
            seed_dists_map: dict[str, np.ndarray] = {}

            t_score = time.perf_counter()
            for row in test_rows:
                rel_path = row["relative_path"]
                patches_f32 = feat_cache[rel_path].astype(np.float32)
                dists = compute_patch_distances(
                    patches=patches_f32,
                    memory_bank=bank_f32,
                    distance_chunk_size=chunk_size,
                    use_torch_gpu=use_torch_gpu,
                )
                score = compute_image_score(dists, top_fraction=top_fraction)
                decision = int(bool(predict_reject([score], locked_thr)[0]))
                rec = {
                    "product": product,
                    "seed": seed,
                    "relative_path": rel_path,
                    "label": int(row["label"]),
                    "score": score,
                    "threshold": locked_thr,
                    "decision": decision,
                    "n_patches": int(patches_f32.shape[0]),
                }
                per_image_rows.append(rec)
                seed_records.append(rec)
                seed_labels.append(int(row["label"]))
                seed_scores.append(score)
                if seed == HEATMAP_SEED:
                    seed_dists_map[rel_path] = dists
            score_elapsed = time.perf_counter() - t_score
            total_score_elapsed += score_elapsed
            total_scored_images += len(test_rows)

            y_arr = np.asarray(seed_labels, dtype=np.int64)
            s_arr = np.asarray(seed_scores, dtype=np.float64)
            d_arr = np.asarray([r["decision"] for r in seed_records], dtype=np.int64)

            auroc = compute_auroc(y_arr, s_arr)
            fpr, tpr, _ = compute_roc_curve(y_arr, s_arr)
            cm = compute_confusion_metrics(y_arr, d_arr)
            ci = bootstrap_metrics_ci(
                y_arr, s_arr, locked_thr, n_resamples=n_boot, ci_level=ci_level, seed=seed
            )
            alarms = check_sanity_alarms(auroc, low=alarm_low, high=alarm_high)
            all_sanity_alarms.extend([f"[{product} seed {seed}] {msg}" for msg in alarms])

            roc_data[(product, seed)] = (fpr, tpr, auroc)
            score_data[(product, seed)] = {"labels": y_arr, "scores": s_arr, "threshold": locked_thr}
            cm_data[(product, seed)] = cm

            metrics_rows.append(
                {
                    "product": product,
                    "seed": seed,
                    "n_test": int(y_arr.size),
                    "target_fpr": primary_fpr,
                    "threshold": locked_thr,
                    "auroc": auroc,
                    "auroc_ci_low": ci["auroc"][0],
                    "auroc_ci_high": ci["auroc"][1],
                    "tp": cm["tp"],
                    "fp": cm["fp"],
                    "tn": cm["tn"],
                    "fn": cm["fn"],
                    "defective_total": cm["defective_total"],
                    "good_total": cm["good_total"],
                    "missed_defects": cm["missed_defects"],
                    "missed_defect_rate": cm["missed_defect_rate"],
                    "missed_defect_rate_ci_low": ci["missed_defect_rate"][0],
                    "missed_defect_rate_ci_high": ci["missed_defect_rate"][1],
                    "false_rejects": cm["false_rejects"],
                    "false_reject_rate": cm["false_reject_rate"],
                    "false_reject_rate_ci_low": ci["false_reject_rate"][0],
                    "false_reject_rate_ci_high": ci["false_reject_rate"][1],
                    "sanity_alarms": "; ".join(alarms),
                }
            )

            if seed == HEATMAP_SEED:
                for bucket_name, case in _select_heatmap_cases(seed_records, HEATMAP_PER_BUCKET):
                    rel_path = case["relative_path"]
                    title = (
                        f"{product} {bucket_name} | y={case['label']} "
                        f"score={case['score']:.4f} thr={locked_thr:.4f} pred={case['decision']}"
                    )
                    out_png = heatmaps_dir / f"{product}_seed{seed}_{bucket_name}.png"
                    _save_single_heatmap_overlay(
                        image_path=root / Path(*rel_path.split("/")),
                        patch_dists=seed_dists_map[rel_path],
                        grid_hw=grid_shapes[rel_path],
                        title=title,
                        out_path=out_png,
                    )
                    heatmaps_written += 1

        n_unique = len(unique_paths)
        feat_ms = (feat_elapsed_sec * 1000.0) / max(1, n_unique)
        score_ms = (total_score_elapsed * 1000.0) / max(1, total_scored_images)
        latency_stats[product] = {
            "unique_test_images": n_unique,
            "feature_extract_ms_per_image": round(feat_ms, 3),
            "nn_score_ms_per_image": round(score_ms, 3),
            "total_ms_per_image": round(feat_ms + score_ms, 3),
        }

        del feat_cache
        gc.collect()

    del model_obj

    summary_rows = summarize_across_seeds(metrics_rows)
    per_image_fields = ["product", "seed", "relative_path", "label", "score", "threshold", "decision", "n_patches"]
    metrics_fields = list(metrics_rows[0].keys())
    summary_fields = list(summary_rows[0].keys())

    per_image_csv = out_dir / "per_image_scores.csv"
    metrics_csv = out_dir / "metrics.csv"
    summary_csv = out_dir / "metrics_summary.csv"
    _write_csv(per_image_rows, per_image_fields, per_image_csv)
    _write_csv(metrics_rows, metrics_fields, metrics_csv)
    _write_csv(summary_rows, summary_fields, summary_csv)

    save_evaluation_plots(roc_data, score_data, cm_data, products, seeds, out_dir)

    verification = verify_metrics_from_csv(per_image_csv, metrics_csv)
    (out_dir / "verification.json").write_text(
        json.dumps(verification, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    if not verification["all_matched"]:
        raise AssertionError(
            f"Independent metric verification FAILED: {json.dumps(verification, indent=2)}"
        )

    elapsed_sec = round(time.perf_counter() - t_start, 2)
    run_stats: dict[str, Any] = {
        "phase": 3,
        "smoke_test": bool(smoke_test),
        "config_locked_sha256": verified_sha,
        "backbone_name": str(cfg["model"]["backbone_name"]),
        "bootstrap_resamples": n_boot,
        "bootstrap_ci_level": ci_level,
        "cache_quantization_note": CACHE_QUANTIZATION_NOTE,
        "latency_ms_per_image": latency_stats,
        "heatmaps_written": heatmaps_written,
        "sanity_alarms": all_sanity_alarms,
        "verification_all_matched": bool(verification["all_matched"]),
        "metrics_summary": summary_rows,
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
        config_hash=verified_sha,
        smoke_test=smoke_test,
        extra_meta={"phase": 3, "config_locked_sha256": verified_sha},
    )
    return run_stats
