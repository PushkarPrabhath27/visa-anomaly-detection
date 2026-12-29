"""Confounder checks comparing resolution, brightness, and border tone."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from PIL import Image

BORDER_FRACTION = 0.05
MIN_BORDER_PIXELS = 1
DEFAULT_DPI = 120


def _compute_border_mean(gray: np.ndarray, border_fraction: float = BORDER_FRACTION) -> float:
    """Compute the mean brightness of the outer border strip of a grayscale image."""
    height, width = gray.shape
    pad_h = max(MIN_BORDER_PIXELS, int(round(height * border_fraction)))
    pad_w = max(MIN_BORDER_PIXELS, int(round(width * border_fraction)))
    mask = np.zeros((height, width), dtype=bool)
    mask[:pad_h, :] = True
    mask[-pad_h:, :] = True
    mask[:, :pad_w] = True
    mask[:, -pad_w:] = True
    return float(gray[mask].mean())


def compute_image_stats(
    records: Sequence[dict[str, Any]],
    data_root: str | Path,
) -> pd.DataFrame:
    """Compute basic image statistics for confounder checking.

    Args:
        records: List of image record dicts with ``product``, ``relative_path``,
            ``split``, and ``label`` (0=normal, 1=anomaly).
        data_root: Root directory containing the extracted VisA images.

    Returns:
        DataFrame with columns ``product``, ``relative_path``, ``split``,
        ``label``, ``width``, ``height``, ``aspect_ratio``, ``mean_brightness``,
        ``std_brightness``, and ``border_mean_brightness``.
    """
    root = Path(data_root)
    rows: list[dict[str, Any]] = []

    for rec in records:
        rel_path = str(rec["relative_path"])
        full_path = root / Path(*rel_path.split("/"))
        with Image.open(full_path) as img:
            rgb = img.convert("RGB")
            arr = np.asarray(rgb, dtype=np.float32)
        height, width, _ = arr.shape
        gray = arr.mean(axis=2)
        rows.append(
            {
                "product": str(rec["product"]),
                "relative_path": rel_path,
                "split": str(rec["split"]),
                "label": int(rec["label"]),
                "width": int(width),
                "height": int(height),
                "aspect_ratio": float(width) / float(height),
                "mean_brightness": float(gray.mean()),
                "std_brightness": float(gray.std()),
                "border_mean_brightness": _compute_border_mean(gray),
            }
        )

    return pd.DataFrame(rows)


def _metric_summary(values: pd.Series) -> dict[str, float]:
    """Return descriptive statistics for a numeric Series."""
    if values.empty:
        return {
            "count": 0.0,
            "mean": float("nan"),
            "std": float("nan"),
            "min": float("nan"),
            "median": float("nan"),
            "max": float("nan"),
        }
    return {
        "count": float(len(values)),
        "mean": float(values.mean()),
        "std": float(values.std(ddof=0)),
        "min": float(values.min()),
        "median": float(values.median()),
        "max": float(values.max()),
    }


def summarize_confounders(stats_df: pd.DataFrame) -> dict[str, Any]:
    """Summarize good vs. defective image statistics per product.

    Args:
        stats_df: DataFrame returned by :func:`compute_image_stats`.

    Returns:
        Nested dictionary keyed by product name and feature name containing
        ``good``, ``defective``, and ``diff_mean_defective_minus_good``.
    """
    features = (
        "width",
        "height",
        "aspect_ratio",
        "mean_brightness",
        "std_brightness",
        "border_mean_brightness",
    )
    summary: dict[str, Any] = {}
    if stats_df.empty:
        return summary

    for product, group in stats_df.groupby("product"):
        good = group[group["label"] == 0]
        defective = group[group["label"] == 1]
        prod_summary: dict[str, Any] = {
            "n_good": int(len(good)),
            "n_defective": int(len(defective)),
            "features": {},
        }
        for feat in features:
            g_stats = _metric_summary(good[feat])
            d_stats = _metric_summary(defective[feat])
            diff = (
                float(d_stats["mean"] - g_stats["mean"])
                if not (np.isnan(d_stats["mean"]) or np.isnan(g_stats["mean"]))
                else None
            )
            prod_summary["features"][feat] = {
                "good": g_stats,
                "defective": d_stats,
                "diff_mean_defective_minus_good": diff,
            }
        summary[str(product)] = prod_summary
    return summary


def plot_confounders(stats_df: pd.DataFrame, out_path: str | Path) -> Path:
    """Save compact box plots comparing good vs. defective stats per product.

    Args:
        stats_df: DataFrame returned by :func:`compute_image_stats`.
        out_path: Output PNG file path.

    Returns:
        Resolved output path.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    products = sorted(stats_df["product"].unique()) if not stats_df.empty else []
    features = (
        ("mean_brightness", "Mean brightness"),
        ("border_mean_brightness", "Border brightness"),
        ("aspect_ratio", "Aspect ratio (W/H)"),
    )

    if not products:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, "No images to plot", ha="center", va="center")
        ax.axis("off")
        fig.savefig(target, dpi=DEFAULT_DPI, bbox_inches="tight")
        plt.close(fig)
        return target

    fig, axes = plt.subplots(
        len(products),
        len(features),
        figsize=(4.0 * len(features), 3.2 * len(products)),
        squeeze=False,
    )
    for row_idx, product in enumerate(products):
        sub = stats_df[stats_df["product"] == product]
        good = sub[sub["label"] == 0]
        defective = sub[sub["label"] == 1]
        for col_idx, (col_name, title) in enumerate(features):
            ax = axes[row_idx, col_idx]
            data: list[np.ndarray] = []
            labels: list[str] = []
            if not good.empty:
                data.append(good[col_name].to_numpy())
                labels.append(f"good (n={len(good)})")
            if not defective.empty:
                data.append(defective[col_name].to_numpy())
                labels.append(f"defective (n={len(defective)})")
            if data:
                ax.boxplot(data, tick_labels=labels)
            ax.set_title(f"{product} — {title}", fontsize=9)
            ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(target, dpi=DEFAULT_DPI, bbox_inches="tight")
    plt.close(fig)
    return target
