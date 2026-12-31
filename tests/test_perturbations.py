"""Unit tests for Phase 4 fixed image perturbations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.perturbations import (
    apply_brightness,
    apply_condition,
    apply_gaussian_blur,
    build_condition_specs,
    save_perturbation_examples,
)


def _make_checkerboard(width: int = 40, height: int = 32) -> Image.Image:
    """Create a deterministic high-contrast RGB checkerboard image."""
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    for y in range(height):
        for x in range(width):
            val = 220 if ((x // 4 + y // 4) % 2 == 0) else 40
            arr[y, x] = (val, val, val)
    return Image.fromarray(arr, mode="RGB")


def test_apply_brightness_scales_and_clips_preserving_size() -> None:
    """Brightness scales pixel values accurately, clips to [0, 255], keeps (W, H)."""
    arr = np.array([[[100, 200, 250], [0, 50, 120]]], dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")

    dark = apply_brightness(img, 0.5)
    assert dark.size == img.size
    assert dark.mode == "RGB"
    np.testing.assert_array_equal(
        np.asarray(dark),
        np.array([[[50, 100, 125], [0, 25, 60]]], dtype=np.uint8),
    )

    bright = apply_brightness(img, 1.5)
    assert bright.size == img.size
    np.testing.assert_array_equal(
        np.asarray(bright),
        np.array([[[150, 255, 255], [0, 75, 180]]], dtype=np.uint8),
    )


def test_apply_brightness_rejects_nonpositive_or_nonfinite() -> None:
    """Invalid brightness factors must fail loudly."""
    img = _make_checkerboard()
    for bad in (0.0, -0.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="brightness factor"):
            apply_brightness(img, bad)


def test_apply_gaussian_blur_reduces_variance_monotonically() -> None:
    """Gaussian blur preserves size and decreases variance monotonically with sigma."""
    img = _make_checkerboard(48, 36)
    var_0 = float(np.asarray(apply_gaussian_blur(img, 0.0), dtype=np.float64).var())
    var_1 = float(np.asarray(apply_gaussian_blur(img, 1.0), dtype=np.float64).var())
    var_2 = float(np.asarray(apply_gaussian_blur(img, 2.0), dtype=np.float64).var())
    var_4 = float(np.asarray(apply_gaussian_blur(img, 4.0), dtype=np.float64).var())

    blurred = apply_gaussian_blur(img, 2.0)
    assert blurred.size == img.size
    assert blurred.mode == "RGB"
    assert var_0 > var_1 > var_2 > var_4


def test_apply_gaussian_blur_rejects_negative_or_nonfinite() -> None:
    """Invalid blur sigmas must fail loudly."""
    img = _make_checkerboard()
    for bad in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="gaussian blur sigma"):
            apply_gaussian_blur(img, bad)


def test_apply_condition_clean_identity_and_unknown_error() -> None:
    """clean returns exact RGB identity copy; unknown conditions raise ValueError."""
    img = _make_checkerboard()
    out = apply_condition(img, "clean")
    assert out.size == img.size
    np.testing.assert_array_equal(np.asarray(out), np.asarray(img))

    b_out = apply_condition(img, "brightness", {"factor": 0.7})
    np.testing.assert_array_equal(np.asarray(b_out), np.asarray(apply_brightness(img, 0.7)))

    g_out = apply_condition(img, "blur", {"sigma": 1.0})
    np.testing.assert_array_equal(np.asarray(g_out), np.asarray(apply_gaussian_blur(img, 1.0)))

    with pytest.raises(ValueError, match="Unknown condition_name"):
        apply_condition(img, "rotate", {"angle": 90})

    with pytest.raises(ValueError, match="requires params"):
        apply_condition(img, "brightness", {})

    with pytest.raises(ValueError, match="requires params"):
        apply_condition(img, "blur", {})


def test_build_condition_specs_returns_exact_eight_conditions() -> None:
    """Condition builder returns the exact ordered 8 conditions from locked config."""
    cfg = {
        "robustness": {
            "brightness_factors": [0.5, 0.7, 1.3, 1.5],
            "gaussian_blur_sigmas": [1.0, 2.0, 4.0],
        }
    }
    specs = build_condition_specs(cfg)
    assert [s["name"] for s in specs] == [
        "clean",
        "brightness_0.5",
        "brightness_0.7",
        "brightness_1.3",
        "brightness_1.5",
        "blur_1.0",
        "blur_2.0",
        "blur_4.0",
    ]


def test_save_perturbation_examples_creates_png(tmp_path: Path) -> None:
    """save_perturbation_examples writes a non-empty PNG grid."""
    cfg = {
        "robustness": {
            "brightness_factors": [0.5, 1.5],
            "gaussian_blur_sigmas": [1.0, 4.0],
        }
    }
    specs = build_condition_specs(cfg)
    samples = {"pcb1": _make_checkerboard(32, 24), "capsules": _make_checkerboard(24, 32)}
    out_png = tmp_path / "perturbation_examples.png"
    result = save_perturbation_examples(samples, specs, out_png)
    assert result == out_png
    assert out_png.is_file()
    assert out_png.stat().st_size > 0
