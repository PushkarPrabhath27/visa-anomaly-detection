"""Phase 4 robustness ("Try to Break It") & systematic failure-case analysis."""

from __future__ import annotations

import copy
import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.evaluate import (
    _cap_test_rows_for_smoke,
    _get_peak_gpu_vram_mb,
    _get_peak_rss_mb,
    _verify_phase2_manifest_not_smoke,
    _write_csv,
    load_test_rows,
    verify_locked_config,
)
from src.metrics import compute_auroc, compute_confusion_metrics
from src.model import (
    compute_image_score,
    compute_patch_distances,
    extract_patch_features,
    load_dinov2_model,
    preprocess_image,
)
from src.perturbations import (
    apply_condition,
    build_condition_specs,
    save_perturbation_examples,
)
from src.threshold import predict_reject
from src.utils import (
    collect_env_versions,
    collect_hardware_info,
    load_config,
    set_all_seeds,
    write_manifest_and_zip,
)

MASK_EXTENSIONS: tuple[str, ...] = (".png", ".bmp", ".jpg", ".tif")
AUROC_HOLDS_MIN = 0.90
THRESHOLD_FAIL_RATE_MAX = 0.25
HIGHRES_DIAG_SHORTER_SIDE = 896
DEFAULT_TARGET_FAILURE_CASES = 8
FAILURE_FIG_DPI = 125
FAILURE_THUMB_SIZE = (448, 448)
SCORE_PLOT_DPI = 140
DIAG_SCORE_TOL = 1e-3
DIAG_LABEL_NOTE = (
    "post_hoc_diagnosis_only: re-extracted at shorter_side=896 and scored against the "
    "locked 672-trained memory bank (same embedding_dim via dynamic_img_size=True). "
    "Does not modify baseline metrics or thresholds."
)

PilFeatureExtractorFn = Any


def find_gt_mask_path(data_root: str | Path, image_relpath: str) -> Path | None:
    """Map a VisA anomaly image relative path to its ground-truth mask file.

    Maps ``.../Data/Images/Anomaly/000.JPG`` to ``.../Data/Masks/Anomaly/000.png``
    and tries ``.png``, ``.bmp``, ``.jpg``, ``.tif`` (also checking uppercase variants).

    Args:
        data_root: Root directory containing VisA product folders.
        image_relpath: Relative image path from the split CSV.

    Returns:
        Path to the ground-truth mask file if found, else ``None``.
    """
    norm_rel = image_relpath.strip().replace("\\", "/").lstrip("/")
    marker = "/Data/Images/Anomaly/"
    if marker not in norm_rel:
        return None
    prefix, remainder = norm_rel.split(marker, 1)
    stem = Path(remainder).stem
    mask_dir = Path(data_root) / Path(*prefix.split("/")) / "Data" / "Masks" / "Anomaly"
    if not mask_dir.is_dir():
        return None

    for ext in MASK_EXTENSIONS:
        for candidate_ext in (ext, ext.upper()):
            candidate = mask_dir / f"{stem}{candidate_ext}"
            if candidate.is_file():
                return candidate
    return None


def compute_mask_stats(
    mask_path: str | Path | None,
    grid_hw: tuple[int, int],
    patch_dists: np.ndarray,
    top_fraction: float = 0.01,
) -> dict[str, Any]:
    """Compute ground-truth defect area and heatmap alignment statistics.

    Args:
        mask_path: Path to grayscale defect mask (or ``None`` for good/missing masks).
        grid_hw: Model patch grid ``(grid_h, grid_w)``.
        patch_dists: 1D array of per-patch anomaly distances of length ``grid_h * grid_w``.
        top_fraction: Fraction of highest-scoring patches checked for mask overlap.

    Returns:
        Dictionary with pixel area, patch area, hottest patch coords,
        ``hottest_patch_in_mask``, and ``top_frac_overlap``.
    """
    grid_h, grid_w = int(grid_hw[0]), int(grid_hw[1])
    total_patches = grid_h * grid_w
    dists = np.asarray(patch_dists, dtype=np.float64)
    if dists.ndim != 1 or dists.size != total_patches:
        raise ValueError(
            f"patch_dists shape {dists.shape} does not match grid_hw={grid_hw} ({total_patches})."
        )
    if not np.isfinite(dists).all():
        raise ValueError("patch_dists contains non-finite values.")
    if not (0.0 < top_fraction <= 1.0):
        raise ValueError(f"top_fraction must be in (0, 1], got {top_fraction}")

    hottest_idx = int(np.argmax(dists))
    hy, hx = divmod(hottest_idx, grid_w)

    if mask_path is None or not Path(mask_path).is_file():
        return {
            "mask_found": False,
            "mask_path": None,
            "defect_px": None,
            "mask_total_px": None,
            "defect_frac_px": None,
            "defect_patches": None,
            "total_patches": total_patches,
            "hottest_patch_xy": [int(hx), int(hy)],
            "hottest_patch_in_mask": None,
            "top_frac_overlap": None,
        }

    with Image.open(mask_path) as m_img:
        gray = m_img.convert("L")
        mask_arr = np.asarray(gray, dtype=np.uint8)
        mask_bin = mask_arr > 0
        defect_px = int(np.sum(mask_bin))
        mask_total_px = int(mask_bin.size)
        defect_frac_px = float(defect_px / mask_total_px) if mask_total_px > 0 else 0.0

        # Box resampling on float32 binary mask preserves even a 1-px defect inside large patches.
        down_img = Image.fromarray(mask_bin.astype(np.float32), mode="F").resize(
            (grid_w, grid_h), resample=Image.Resampling.BOX
        )
        patch_mask = np.asarray(down_img, dtype=np.float32) > 0.0

    defect_patches = int(np.sum(patch_mask))
    hottest_in_mask = bool(patch_mask[hy, hx])
    k = max(1, int(math.ceil(dists.size * top_fraction)))
    top_indices = np.argpartition(dists, dists.size - k)[dists.size - k :]
    top_frac_overlap = float(np.mean(patch_mask.ravel()[top_indices]))

    return {
        "mask_found": True,
        "mask_path": str(mask_path),
        "defect_px": defect_px,
        "mask_total_px": mask_total_px,
        "defect_frac_px": round(defect_frac_px, 6),
        "defect_patches": defect_patches,
        "total_patches": total_patches,
        "hottest_patch_xy": [int(hx), int(hy)],
        "hottest_patch_in_mask": hottest_in_mask,
        "top_frac_overlap": round(top_frac_overlap, 4),
    }


def _classify_error(label: int, decision: int) -> str | None:
    """Return ``'FN'`` for missed defect, ``'FP'`` for false reject, else ``None``."""
    if int(label) == 1 and int(decision) == 0:
        return "FN"
    if int(label) == 0 and int(decision) == 1:
        return "FP"
    return None


def select_failure_cases(
    all_per_image_rows: Sequence[Mapping[str, Any]],
    target_cases: int = DEFAULT_TARGET_FAILURE_CASES,
) -> dict[str, Any]:
    """Select failure cases using the fixed pre-locked D14 rule (no cherry-picking).

    Stratifies errors across ``(product, error_type in {FN, FP}, group in {clean, perturbed})``
    and pulls errors **farthest from the threshold** (``|score - threshold|``)
    round-robin across non-empty buckets up to ``target_cases``. Records every
    empty bucket explicitly.

    Args:
        all_per_image_rows: Per-image evaluation records across all conditions.
        target_cases: Maximum number of failure cases to select.

    Returns:
        Dictionary containing ``selected``, ``empty_buckets``, ``bucket_counts``,
        and ``total_errors``.
    """
    if target_cases < 0:
        raise ValueError(f"target_cases must be >= 0, got {target_cases}")

    products = sorted({str(r["product"]) for r in all_per_image_rows})
    buckets: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for prod in products:
        for err_type in ("FN", "FP"):
            for group in ("clean", "perturbed"):
                buckets[(prod, err_type, group)] = []

    total_errors = 0
    for row in all_per_image_rows:
        err_type = _classify_error(int(row["label"]), int(row["decision"]))
        if err_type is None:
            continue
        total_errors += 1
        prod = str(row["product"])
        cond = str(row["condition"])
        group = "clean" if cond == "clean" else "perturbed"
        score = float(row["score"])
        thr = float(row["threshold"])
        enriched = dict(row)
        enriched["error_type"] = err_type
        enriched["condition_group"] = group
        enriched["margin"] = abs(score - thr)
        buckets[(prod, err_type, group)].append(enriched)

    bucket_keys = sorted(buckets.keys())
    empty_buckets: list[str] = []
    bucket_counts: dict[str, int] = {}
    for key in bucket_keys:
        key_str = f"{key[0]}|{key[1]}|{key[2]}"
        entries = buckets[key]
        entries.sort(
            key=lambda r: (
                -float(r["margin"]),
                str(r["product"]),
                str(r["condition"]),
                str(r["relative_path"]),
                int(r["seed"]),
            )
        )
        bucket_counts[key_str] = len(entries)
        if not entries:
            empty_buckets.append(key_str)

    selected: list[dict[str, Any]] = []
    cursor: dict[tuple[str, str, str], int] = {k: 0 for k in bucket_keys}
    while len(selected) < target_cases:
        added_any = False
        for key in bucket_keys:
            if len(selected) >= target_cases:
                break
            idx = cursor[key]
            entries = buckets[key]
            if idx < len(entries):
                selected.append(entries[idx])
                cursor[key] = idx + 1
                added_any = True
        if not added_any:
            break

    return {
        "selected": selected,
        "empty_buckets": empty_buckets,
        "bucket_counts": bucket_counts,
        "total_errors": total_errors,
    }


def save_failure_case_figure(
    image_path: str | Path,
    condition_spec: Mapping[str, Any],
    patch_dists: np.ndarray,
    grid_hw: tuple[int, int],
    mask_path: str | Path | None,
    metadata: Mapping[str, Any],
    out_path: str | Path,
) -> Path:
    """Save compact 3-panel failure-case diagnostic PNG (image, heatmap, GT mask)."""
    with Image.open(image_path) as raw_img:
        perturbed = apply_condition(
            raw_img,
            str(condition_spec["condition_type"]),
            condition_spec.get("params", {}),
        )
    disp = perturbed.copy()
    disp.thumbnail(FAILURE_THUMB_SIZE)
    disp_w, disp_h = disp.size

    grid_h, grid_w = int(grid_hw[0]), int(grid_hw[1])
    heat_2d = np.asarray(patch_dists, dtype=np.float32).reshape(grid_h, grid_w)
    h_min, h_max = float(np.min(heat_2d)), float(np.max(heat_2d))
    norm_2d = (heat_2d - h_min) / (h_max - h_min) if h_max > h_min else np.zeros_like(heat_2d)
    heat_img = Image.fromarray(np.uint8(np.clip(norm_2d * 255.0, 0, 255)), mode="L")
    heat_up = np.asarray(
        heat_img.resize((disp_w, disp_h), resample=Image.Resampling.BICUBIC),
        dtype=np.float32,
    ) / 255.0

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.6))
    axes[0].imshow(disp)
    axes[0].set_title(f"Input ({metadata['condition']})", fontsize=8)
    axes[0].axis("off")

    axes[1].imshow(disp)
    axes[1].imshow(heat_up, cmap="jet", alpha=0.45, vmin=0.0, vmax=1.0)
    axes[1].set_title(f"Heatmap (max={h_max:.3f})", fontsize=8)
    axes[1].axis("off")

    if mask_path is not None and Path(mask_path).is_file():
        with Image.open(mask_path) as m_img:
            # Map any nonzero mask pixel (VisA masks use 0/1 or low indices) to white (255) for visibility.
            m_bin = (np.asarray(m_img.convert("L")) > 0).astype(np.uint8) * 255
            m_disp = Image.fromarray(m_bin, mode="L").resize((disp_w, disp_h), resample=Image.Resampling.NEAREST)
        axes[2].imshow(np.asarray(m_disp), cmap="gray", vmin=0, vmax=255)
        axes[2].set_title("GT Defect Mask (binarized)", fontsize=8)
    else:
        axes[2].text(0.5, 0.5, "No GT mask\n(good or missing)", ha="center", va="center", fontsize=9)
        axes[2].set_facecolor("#f0f0f0")
        axes[2].set_title("GT Defect Mask", fontsize=8)
    axes[2].axis("off")

    title_line1 = (
        f"{metadata['product']} | seed={metadata['seed']} | {metadata['condition']} | "
        f"{metadata['error_type']} | score={float(metadata['score']):.4f} "
        f"thr={float(metadata['threshold']):.4f} margin={float(metadata['margin']):.4f}"
    )
    title_line2 = (
        f"defect_px={metadata.get('defect_px')} | defect_patches={metadata.get('defect_patches')} | "
        f"hottest_in_mask={metadata.get('hottest_patch_in_mask')}"
    )
    fig.suptitle(f"{title_line1}\n{title_line2}", fontsize=8.5)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.89))

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=FAILURE_FIG_DPI)
    plt.close(fig)
    return dest


def save_score_shift_plots(
    score_summary_rows: Sequence[Mapping[str, Any]],
    out_path: str | Path,
) -> Path:
    """Plot median and IQR of good vs defective scores across brightness & blur shifts."""
    products = sorted({str(r["product"]) for r in score_summary_rows})
    if not products:
        raise ValueError("score_summary_rows must be non-empty.")

    fig, axes = plt.subplots(len(products), 2, figsize=(10.0, 3.6 * len(products)), squeeze=False)
    for r_idx, product in enumerate(products):
        prod_rows = [r for r in score_summary_rows if str(r["product"]) == product]
        clean_row = next((r for r in prod_rows if str(r["condition"]) == "clean"), None)

        # Brightness panel (clean acts as factor=1.0).
        bright_pts: list[tuple[float, Mapping[str, Any]]] = []
        if clean_row is not None:
            bright_pts.append((1.0, clean_row))
        for r in prod_rows:
            if str(r["condition_type"]) == "brightness":
                bright_pts.append((float(r["param_value"]), r))
        bright_pts.sort(key=lambda item: item[0])

        # Blur panel (clean acts as sigma=0.0).
        blur_pts: list[tuple[float, Mapping[str, Any]]] = []
        if clean_row is not None:
            blur_pts.append((0.0, clean_row))
        for r in prod_rows:
            if str(r["condition_type"]) == "blur":
                blur_pts.append((float(r["param_value"]), r))
        blur_pts.sort(key=lambda item: item[0])

        for c_idx, (pts, xlabel, panel_title) in enumerate(
            [
                (bright_pts, "Brightness factor (1.0 = clean)", f"{product} — Brightness Shift"),
                (blur_pts, "Gaussian blur sigma (0 = clean)", f"{product} — Blur Shift"),
            ]
        ):
            ax = axes[r_idx][c_idx]
            if not pts:
                ax.text(0.5, 0.5, "No data", ha="center", va="center")
                continue
            xs = np.asarray([p[0] for p in pts], dtype=np.float64)
            g_med = np.asarray([float(p[1]["good_score_median"]) for p in pts])
            g_q25 = np.asarray([float(p[1]["good_score_q25"]) for p in pts])
            g_q75 = np.asarray([float(p[1]["good_score_q75"]) for p in pts])
            d_med = np.asarray([float(p[1]["defective_score_median"]) for p in pts])
            d_q25 = np.asarray([float(p[1]["defective_score_q25"]) for p in pts])
            d_q75 = np.asarray([float(p[1]["defective_score_q75"]) for p in pts])
            thr = float(pts[0][1]["threshold_mean"])

            ax.plot(xs, g_med, marker="o", color="#2ca02c", label="Good (median, IQR)")
            ax.fill_between(xs, g_q25, g_q75, color="#2ca02c", alpha=0.18)
            ax.plot(xs, d_med, marker="s", color="#d62728", label="Defective (median, IQR)")
            ax.fill_between(xs, d_q25, d_q75, color="#d62728", alpha=0.18)
            ax.axhline(thr, color="#111111", linestyle="--", linewidth=1.5, label=f"Locked thr={thr:.4f}")
            ax.set_xlabel(xlabel)
            ax.set_ylabel("Anomaly score")
            ax.set_title(panel_title)
            ax.grid(alpha=0.25)
            ax.legend(fontsize=7.5, loc="best")

    fig.suptitle("Phase 4 Score Shifts Under Perturbations (Threshold & Banks Unchanged)", fontsize=11.5)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=SCORE_PLOT_DPI)
    plt.close(fig)
    return dest


def _build_torch_pil_extractor(cfg: Mapping[str, Any]) -> tuple[PilFeatureExtractorFn, Any]:
    """Instantiate frozen DINOv2 model that extracts patch features directly from PIL images."""
    model_cfg = cfg["model"]
    bank_cfg = cfg["memory_bank"]

    model = load_dinov2_model(
        backbone_name=str(model_cfg["backbone_name"]),
        pretrained=bool(model_cfg["pretrained"]),
        dynamic_img_size=bool(model_cfg["dynamic_img_size"]),
        device=str(model_cfg["device"]),
    )
    device = next(model.parameters()).device

    def _extract(image: Image.Image, local_cfg: Mapping[str, Any]) -> tuple[np.ndarray, tuple[int, int]]:
        prep_cfg = local_cfg["preprocessing"]
        tensor, grid_hw = preprocess_image(
            image,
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


def _load_bank(
    p2_root: Path,
    cfg: Mapping[str, Any],
    product: str,
    seed: int,
    smoke_test: bool,
) -> np.ndarray:
    """Load and validate a locked Phase 2 memory bank as float32."""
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
    return bank_f32


def _score_distribution_stats(values: np.ndarray) -> dict[str, float]:
    """Return mean, std, median, q25, q75 for a 1D non-empty score array."""
    arr = np.asarray(values, dtype=np.float64)
    q25, med, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "median": float(med),
        "q25": float(q25),
        "q75": float(q75),
    }


def _extract_param_value(spec: Mapping[str, Any]) -> float:
    """Return numeric parameter value for summary plotting (1.0 for clean brightness, 0.0 clean)."""
    ctype = str(spec["condition_type"])
    params = spec.get("params", {})
    if ctype == "brightness":
        return float(params["factor"])
    if ctype == "blur":
        return float(params["sigma"])
    return 0.0


def _summarize_robustness_rows(
    metrics_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Aggregate Phase 4 metrics across seeds within each ``(product, condition)``."""
    grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    order: list[tuple[str, str]] = []
    for row in metrics_rows:
        key = (str(row["product"]), str(row["condition"]))
        if key not in grouped:
            grouped[key] = []
            order.append(key)
        grouped[key].append(row)

    summary_keys = (
        "auroc",
        "missed_defect_rate",
        "false_reject_rate",
        "good_score_mean",
        "good_score_median",
        "good_score_q25",
        "good_score_q75",
        "defective_score_mean",
        "defective_score_median",
        "defective_score_q25",
        "defective_score_q75",
    )
    out_rows: list[dict[str, Any]] = []
    for prod, cond in order:
        rows = grouped[(prod, cond)]
        n_seeds = len(rows)
        first = rows[0]
        entry: dict[str, Any] = {
            "product": prod,
            "condition": cond,
            "condition_type": first["condition_type"],
            "param_value": first["param_value"],
            "n_seeds": n_seeds,
            "threshold_mean": float(np.mean([float(r["threshold"]) for r in rows])),
        }
        for key in summary_keys:
            vals = np.asarray([float(r[key]) for r in rows], dtype=np.float64)
            entry[f"{key}_mean" if key in ("auroc", "missed_defect_rate", "false_reject_rate") else key] = float(
                np.mean(vals)
            )
            if key in ("auroc", "missed_defect_rate", "false_reject_rate"):
                entry[f"{key}_std"] = float(np.std(vals, ddof=1)) if n_seeds > 1 else 0.0
        entry["any_auroc_holds_threshold_fails"] = any(
            bool(r["auroc_holds_threshold_fails"]) for r in rows
        )
        out_rows.append(entry)
    return out_rows


def _run_highres_diagnostic(
    image_path: Path,
    condition_spec: Mapping[str, Any],
    extractor: PilFeatureExtractorFn,
    cfg: Mapping[str, Any],
    bank_f32: np.ndarray,
    chunk_size: int,
    top_fraction: float,
    locked_thr: float,
    orig_decision: int,
    orig_score: float,
    use_torch_gpu: bool,
) -> dict[str, Any]:
    """Run one post-hoc 896px diagnostic check against the locked 672-trained bank."""
    diag_cfg = copy.deepcopy(dict(cfg))
    diag_cfg["preprocessing"]["shorter_side"] = HIGHRES_DIAG_SHORTER_SIDE
    with Image.open(image_path) as raw_img:
        perturbed = apply_condition(
            raw_img,
            str(condition_spec["condition_type"]),
            condition_spec.get("params", {}),
        )
    patches, grid_hw = extractor(perturbed, diag_cfg)
    arr = np.asarray(patches, dtype=np.float32)
    assert arr.ndim == 2 and arr.shape[0] == grid_hw[0] * grid_hw[1]
    assert np.isfinite(arr).all()
    dists = compute_patch_distances(arr, bank_f32, distance_chunk_size=chunk_size, use_torch_gpu=use_torch_gpu)
    diag_score = compute_image_score(dists, top_fraction=top_fraction)
    diag_decision = int(bool(predict_reject([diag_score], locked_thr)[0]))
    return {
        "post_hoc_diagnosis_only": True,
        "diag_note": DIAG_LABEL_NOTE,
        "diag_highres_shorter_side": HIGHRES_DIAG_SHORTER_SIDE,
        "diag_highres_grid_hw": [int(grid_hw[0]), int(grid_hw[1])],
        "diag_highres_score": float(diag_score),
        "diag_highres_delta": float(diag_score - orig_score),
        "diag_highres_decision": diag_decision,
        "diag_highres_flips_decision": bool(diag_decision != orig_decision),
    }


def run_phase4(
    config_locked_path: str | Path,
    expected_sha_path: str | Path,
    phase2_dir: str | Path,
    data_root: str | Path,
    splits_dir: str | Path,
    output_dir: str | Path,
    zip_path: str | Path,
    smoke_test: bool = True,
    feature_extractor: PilFeatureExtractorFn | None = None,
    use_torch_gpu: bool = True,
) -> dict[str, Any]:
    """Execute Phase 4 robustness tests and systematic failure-case analysis.

    Args:
        config_locked_path: Path to ``config_locked.yaml``.
        expected_sha_path: Path to ``config_locked.sha256``.
        phase2_dir: Directory containing Phase 2 ``memory_banks/*.npz`` and ``thresholds.json``.
        data_root: Root directory containing VisA product folders.
        splits_dir: Directory containing immutable Phase 1 ``{product}_seed{seed}.csv`` files.
        output_dir: Destination directory for Phase 4 outputs.
        zip_path: Destination zip archive path.
        smoke_test: If True, caps test images per class.
        feature_extractor: Optional callable ``(image: PIL.Image, cfg: Mapping) -> (patches, grid_hw)``.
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
    condition_specs = build_condition_specs(cfg)
    spec_by_name = {str(s["name"]): s for s in condition_specs}

    products: list[str] = list(cfg["project"]["products"])
    seeds: list[int] = [int(s) for s in cfg["project"]["seeds"]]
    chunk_size = int(cfg["memory_bank"]["distance_chunk_size"])
    top_fraction = float(cfg["scoring"]["top_fraction"])
    smoke_cap = int(cfg["smoke_test"]["images_per_split"]) if smoke_test else None
    target_cases = int(cfg.get("failure_analysis", {}).get("target_cases", DEFAULT_TARGET_FAILURE_CASES))

    out_dir = Path(output_dir)
    fail_dir = out_dir / "failure_cases"
    out_dir.mkdir(parents=True, exist_ok=True)
    fail_dir.mkdir(parents=True, exist_ok=True)
    root = Path(data_root)
    splits_root = Path(splits_dir)

    model_obj: Any = None
    if feature_extractor is not None:
        extractor = feature_extractor
    else:
        extractor, model_obj = _build_torch_pil_extractor(cfg)

    all_per_image_rows: list[dict[str, Any]] = []
    robustness_rows: list[dict[str, Any]] = []
    sample_images_by_product: dict[str, Image.Image] = {}

    for product in products:
        rows_by_seed: dict[int, list[dict[str, Any]]] = {}
        unique_paths: set[str] = set()
        for seed in seeds:
            test_rows = load_test_rows(splits_root / f"{product}_seed{seed}.csv")
            if smoke_cap is not None:
                test_rows = _cap_test_rows_for_smoke(test_rows, smoke_cap)
            rows_by_seed[seed] = test_rows
            unique_paths.update(r["relative_path"] for r in test_rows)

        # Save one clean sample image per product (first defective if present, else first image).
        sample_rel = sorted(unique_paths)[0]
        for r in rows_by_seed[seeds[0]]:
            if int(r["label"]) == 1:
                sample_rel = str(r["relative_path"])
                break
        with Image.open(root / Path(*sample_rel.split("/"))) as s_img:
            sample_images_by_product[product] = s_img.convert("RGB").copy()

        banks_by_seed: dict[int, np.ndarray] = {
            seed: _load_bank(p2_root, cfg, product, seed, smoke_test=smoke_test)
            for seed in seeds
        }

        for spec in condition_specs:
            cond_name = str(spec["name"])
            cond_type = str(spec["condition_type"])
            cond_params = spec.get("params", {})
            param_val = _extract_param_value(spec)

            feat_cache: dict[str, np.ndarray] = {}
            for rel_path in sorted(unique_paths):
                full_path = root / Path(*rel_path.split("/"))
                if not full_path.is_file():
                    raise FileNotFoundError(f"Test image missing on disk: {full_path}")
                with Image.open(full_path) as raw_img:
                    perturbed = apply_condition(raw_img, cond_type, cond_params)
                patches, grid_hw = extractor(perturbed, cfg)
                arr = np.asarray(patches, dtype=np.float32)
                assert arr.ndim == 2 and arr.shape[0] == grid_hw[0] * grid_hw[1]
                assert np.isfinite(arr).all(), f"Non-finite features for {rel_path} ({cond_name})"
                feat_cache[rel_path] = arr.astype(np.float16)

            for seed in seeds:
                set_all_seeds(seed)
                locked_thr = float(thresholds_all[product][f"seed{seed}"]["primary"]["threshold"])
                bank_f32 = banks_by_seed[seed]
                seed_labels: list[int] = []
                seed_scores: list[float] = []
                seed_decisions: list[int] = []

                for row in rows_by_seed[seed]:
                    rel_path = str(row["relative_path"])
                    patches_f32 = feat_cache[rel_path].astype(np.float32)
                    dists = compute_patch_distances(
                        patches_f32,
                        bank_f32,
                        distance_chunk_size=chunk_size,
                        use_torch_gpu=use_torch_gpu,
                    )
                    score = compute_image_score(dists, top_fraction=top_fraction)
                    decision = int(bool(predict_reject([score], locked_thr)[0]))
                    label = int(row["label"])

                    all_per_image_rows.append(
                        {
                            "product": product,
                            "seed": seed,
                            "condition": cond_name,
                            "condition_type": cond_type,
                            "relative_path": rel_path,
                            "label": label,
                            "score": score,
                            "threshold": locked_thr,
                            "decision": decision,
                        }
                    )
                    seed_labels.append(label)
                    seed_scores.append(score)
                    seed_decisions.append(decision)

                y_arr = np.asarray(seed_labels, dtype=np.int64)
                s_arr = np.asarray(seed_scores, dtype=np.float64)
                d_arr = np.asarray(seed_decisions, dtype=np.int64)
                auroc = compute_auroc(y_arr, s_arr)
                cm = compute_confusion_metrics(y_arr, d_arr)
                g_stats = _score_distribution_stats(s_arr[y_arr == 0])
                d_stats = _score_distribution_stats(s_arr[y_arr == 1])
                auroc_holds_thr_fails = bool(
                    (auroc >= AUROC_HOLDS_MIN)
                    and (
                        float(cm["missed_defect_rate"]) > THRESHOLD_FAIL_RATE_MAX
                        or float(cm["false_reject_rate"]) > THRESHOLD_FAIL_RATE_MAX
                    )
                )

                robustness_rows.append(
                    {
                        "product": product,
                        "seed": seed,
                        "condition": cond_name,
                        "condition_type": cond_type,
                        "param_value": param_val,
                        "n_test": int(y_arr.size),
                        "threshold": locked_thr,
                        "auroc": auroc,
                        "tp": cm["tp"],
                        "fp": cm["fp"],
                        "tn": cm["tn"],
                        "fn": cm["fn"],
                        "defective_total": cm["defective_total"],
                        "good_total": cm["good_total"],
                        "missed_defects": cm["missed_defects"],
                        "missed_defect_rate": cm["missed_defect_rate"],
                        "false_rejects": cm["false_rejects"],
                        "false_reject_rate": cm["false_reject_rate"],
                        "good_score_mean": g_stats["mean"],
                        "good_score_std": g_stats["std"],
                        "good_score_median": g_stats["median"],
                        "good_score_q25": g_stats["q25"],
                        "good_score_q75": g_stats["q75"],
                        "defective_score_mean": d_stats["mean"],
                        "defective_score_std": d_stats["std"],
                        "defective_score_median": d_stats["median"],
                        "defective_score_q25": d_stats["q25"],
                        "defective_score_q75": d_stats["q75"],
                        "auroc_holds_threshold_fails": auroc_holds_thr_fails,
                    }
                )

            del feat_cache
            gc.collect()

        del banks_by_seed
        gc.collect()

    summary_rows = _summarize_robustness_rows(robustness_rows)
    assert robustness_rows, "robustness_rows must not be empty"
    assert summary_rows, "summary_rows must not be empty"
    _write_csv(robustness_rows, list(robustness_rows[0].keys()), out_dir / "robustness_metrics.csv")
    _write_csv(summary_rows, list(summary_rows[0].keys()), out_dir / "robustness_summary.csv")

    save_perturbation_examples(sample_images_by_product, condition_specs, out_dir / "perturbation_examples.png")
    save_score_shift_plots(summary_rows, out_dir / "score_shift_plots.png")

    selection = select_failure_cases(all_per_image_rows, target_cases=target_cases)
    failure_records: list[dict[str, Any]] = []
    for rank, case in enumerate(selection["selected"], start=1):
        prod = str(case["product"])
        seed = int(case["seed"])
        cond_name = str(case["condition"])
        rel_path = str(case["relative_path"])
        spec = spec_by_name[cond_name]
        img_path = root / Path(*rel_path.split("/"))
        bank_f32 = _load_bank(p2_root, cfg, prod, seed, smoke_test=smoke_test)

        with Image.open(img_path) as raw_img:
            perturbed = apply_condition(raw_img, str(spec["condition_type"]), spec.get("params", {}))
        patches, grid_hw = extractor(perturbed, cfg)
        arr = np.asarray(patches, dtype=np.float32)
        dists = compute_patch_distances(arr, bank_f32, distance_chunk_size=chunk_size, use_torch_gpu=use_torch_gpu)
        recomputed_score = compute_image_score(dists, top_fraction=top_fraction)
        assert math.isclose(recomputed_score, float(case["score"]), abs_tol=DIAG_SCORE_TOL), (
            f"Recomputed score drift for {rel_path}: {recomputed_score} vs {case['score']}"
        )

        mask_path = find_gt_mask_path(root, rel_path) if int(case["label"]) == 1 else None
        mask_stats = compute_mask_stats(mask_path, grid_hw, dists, top_fraction=top_fraction)

        diag = _run_highres_diagnostic(
            image_path=img_path,
            condition_spec=spec,
            extractor=extractor,
            cfg=cfg,
            bank_f32=bank_f32,
            chunk_size=chunk_size,
            top_fraction=top_fraction,
            locked_thr=float(case["threshold"]),
            orig_decision=int(case["decision"]),
            orig_score=float(case["score"]),
            use_torch_gpu=use_torch_gpu,
        )

        fig_name = f"{rank:02d}_{prod}_seed{seed}_{cond_name}_{case['error_type']}.png"
        fig_path = fail_dir / fig_name
        record = {
            "rank": rank,
            "product": prod,
            "seed": seed,
            "condition": cond_name,
            "condition_group": str(case["condition_group"]),
            "error_type": str(case["error_type"]),
            "relative_path": rel_path,
            "label": int(case["label"]),
            "decision": int(case["decision"]),
            "score": float(case["score"]),
            "threshold": float(case["threshold"]),
            "margin": float(case["margin"]),
            "figure_file": f"failure_cases/{fig_name}",
            **mask_stats,
            **diag,
        }
        save_failure_case_figure(img_path, spec, dists, grid_hw, mask_path, record, fig_path)
        failure_records.append(record)

    del model_obj

    failure_payload: dict[str, Any] = {
        "selection_rule": (
            "D14 automated rule: farthest |score - threshold| stratified across "
            "(product, FN/FP, clean/perturbed). Defect-type clause checked manually "
            "if image_anno.csv is available (absent from VisA_20220922.tar in Phase 1)."
        ),
        "target_cases": target_cases,
        "selected_count": len(failure_records),
        "total_errors": int(selection["total_errors"]),
        "empty_buckets": selection["empty_buckets"],
        "bucket_counts": selection["bucket_counts"],
        "cases": failure_records,
    }
    (out_dir / "failure_cases.json").write_text(
        json.dumps(failure_payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    elapsed_sec = round(time.perf_counter() - t_start, 2)
    flagged_combos = [
        f"{r['product']}_seed{r['seed']}_{r['condition']}"
        for r in robustness_rows
        if bool(r["auroc_holds_threshold_fails"])
    ]
    run_stats: dict[str, Any] = {
        "phase": 4,
        "smoke_test": bool(smoke_test),
        "config_locked_sha256": verified_sha,
        "backbone_name": str(cfg["model"]["backbone_name"]),
        "conditions": [str(s["name"]) for s in condition_specs],
        "auroc_holds_min": AUROC_HOLDS_MIN,
        "threshold_fail_rate_max": THRESHOLD_FAIL_RATE_MAX,
        "auroc_holds_threshold_fails_flags": flagged_combos,
        "robustness_summary": summary_rows,
        "failure_cases_selected": len(failure_records),
        "failure_cases_total_errors": int(selection["total_errors"]),
        "empty_failure_buckets": selection["empty_buckets"],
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
        extra_meta={"phase": 4, "config_locked_sha256": verified_sha},
    )
    return run_stats
