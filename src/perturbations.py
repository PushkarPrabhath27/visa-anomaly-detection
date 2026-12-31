"""Fixed image perturbations for Phase 4 robustness testing."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib
import numpy as np
from PIL import Image, ImageFilter

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

EXAMPLE_THUMBNAIL_SIZE = (256, 256)
EXAMPLE_PLOT_DPI = 130


def apply_brightness(image: Image.Image, factor: float) -> Image.Image:
    """Scale RGB pixel intensities by ``factor`` and clip to ``[0, 255]``.

    Args:
        image: Input Pillow image (converted to RGB if needed).
        factor: Positive multiplicative brightness factor (e.g. ``0.5``, ``1.5``).

    Returns:
        New ``uint8`` RGB ``PIL.Image`` with the exact original ``(W, H)``.

    Raises:
        ValueError: If ``factor`` is non-finite or ``<= 0``.
    """
    f = float(factor)
    if not math.isfinite(f) or f <= 0.0:
        raise ValueError(f"brightness factor must be finite and > 0, got {factor}")

    rgb = image.convert("RGB")
    orig_size = rgb.size
    arr = np.asarray(rgb, dtype=np.float32)
    scaled = np.rint(np.clip(arr * f, 0.0, 255.0)).astype(np.uint8)
    out = Image.fromarray(scaled, mode="RGB")
    assert out.size == orig_size, f"Size changed: {out.size} != {orig_size}"
    return out


def apply_gaussian_blur(image: Image.Image, sigma: float) -> Image.Image:
    """Apply Gaussian blur at original image resolution.

    Args:
        image: Input Pillow image (converted to RGB if needed).
        sigma: Non-negative blur radius / standard deviation in pixels.

    Returns:
        New ``uint8`` RGB ``PIL.Image`` with the exact original ``(W, H)``.

    Raises:
        ValueError: If ``sigma`` is non-finite or ``< 0``.
    """
    s = float(sigma)
    if not math.isfinite(s) or s < 0.0:
        raise ValueError(f"gaussian blur sigma must be finite and >= 0, got {sigma}")

    rgb = image.convert("RGB")
    orig_size = rgb.size
    if s == 0.0:
        out = rgb.copy()
    else:
        out = rgb.filter(ImageFilter.GaussianBlur(radius=s))
    assert out.size == orig_size, f"Size changed: {out.size} != {orig_size}"
    return out


def apply_condition(
    image: Image.Image,
    condition_name: str,
    params: Mapping[str, Any] | None = None,
) -> Image.Image:
    """Apply a named Phase 4 perturbation condition at original resolution.

    Args:
        image: Input Pillow image.
        condition_name: One of ``"clean"``, ``"brightness"``, or ``"blur"``.
        params: Optional parameter mapping (``{"factor": float}`` for brightness,
            ``{"sigma": float}`` for blur).

    Returns:
        New RGB ``PIL.Image`` preserving exact ``(W, H)``.

    Raises:
        ValueError: If ``condition_name`` is unknown or required params are missing.
    """
    cfg_params = params or {}
    norm = condition_name.strip().lower()
    if norm == "clean":
        return image.convert("RGB").copy()
    if norm == "brightness":
        if "factor" not in cfg_params:
            raise ValueError("brightness condition requires params={'factor': <float>}.")
        return apply_brightness(image, float(cfg_params["factor"]))
    if norm == "blur":
        if "sigma" not in cfg_params:
            raise ValueError("blur condition requires params={'sigma': <float>}.")
        return apply_gaussian_blur(image, float(cfg_params["sigma"]))
    raise ValueError(
        f"Unknown condition_name {condition_name!r}. Expected 'clean', 'brightness', or 'blur'."
    )


def build_condition_specs(cfg: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Build the ordered Phase 4 condition list from locked config.

    Args:
        cfg: Loaded ``config_locked.yaml`` dictionary containing ``"robustness"``.

    Returns:
        Ordered list of condition dicts each with ``name``, ``condition_type``,
        ``params``, and ``label``.

    Raises:
        KeyError: If ``robustness`` section or expected keys are missing.
    """
    rob = cfg["robustness"]
    brightness_factors = [float(x) for x in rob["brightness_factors"]]
    blur_sigmas = [float(x) for x in rob["gaussian_blur_sigmas"]]

    specs: list[dict[str, Any]] = [
        {
            "name": "clean",
            "condition_type": "clean",
            "params": {},
            "label": "clean",
        }
    ]
    for factor in brightness_factors:
        specs.append(
            {
                "name": f"brightness_{factor}",
                "condition_type": "brightness",
                "params": {"factor": factor},
                "label": f"bright x{factor:g}",
            }
        )
    for sigma in blur_sigmas:
        specs.append(
            {
                "name": f"blur_{sigma}",
                "condition_type": "blur",
                "params": {"sigma": sigma},
                "label": f"blur sigma={sigma:g}",
            }
        )
    return specs


def save_perturbation_examples(
    sample_images_by_product: Mapping[str, Image.Image],
    condition_specs: Sequence[Mapping[str, Any]],
    out_path: str | Path,
) -> Path:
    """Save a compact grid PNG showing one sample image per product across conditions.

    Perturbations are applied at original image resolution first; thumbnails
    are used strictly for display in the saved figure.

    Args:
        sample_images_by_product: Mapping ``{product_name: PIL.Image}``.
        condition_specs: Ordered condition specs from ``build_condition_specs``.
        out_path: Destination PNG file path.

    Returns:
        Resolved output ``Path``.

    Raises:
        ValueError: If no sample images or conditions are provided.
    """
    products = sorted(sample_images_by_product.keys())
    if not products:
        raise ValueError("sample_images_by_product must be non-empty.")
    if not condition_specs:
        raise ValueError("condition_specs must be non-empty.")

    n_rows = len(products)
    n_cols = len(condition_specs)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(2.2 * n_cols, 2.35 * n_rows),
        squeeze=False,
    )
    for r_idx, product in enumerate(products):
        base_img = sample_images_by_product[product].convert("RGB")
        for c_idx, spec in enumerate(condition_specs):
            ax = axes[r_idx][c_idx]
            perturbed = apply_condition(
                base_img,
                str(spec["condition_type"]),
                spec.get("params", {}),
            )
            thumb = perturbed.copy()
            thumb.thumbnail(EXAMPLE_THUMBNAIL_SIZE)
            ax.imshow(thumb)
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(str(spec["label"]), fontsize=8)
            if c_idx == 0:
                ax.set_ylabel(product, fontsize=9)

    fig.suptitle("Phase 4 Fixed Perturbation Conditions (Applied at Original Resolution)", fontsize=11)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=EXAMPLE_PLOT_DPI)
    plt.close(fig)
    return dest
