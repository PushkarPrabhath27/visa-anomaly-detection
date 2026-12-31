"""Unit tests for src/model.py (preprocessing, coreset, distances, score direction)."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from src.model import (
    compute_image_score,
    compute_patch_distances,
    compute_target_size,
    greedy_kcenter_coreset,
    preprocess_image,
    subsample_patches_per_image,
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@pytest.mark.parametrize(
    ("height", "width", "expected_hw", "expected_grid"),
    [
        (1070, 1404, (672, 882), (48, 63)),
        (1000, 1500, (672, 1008), (48, 72)),
        (1404, 1070, (882, 672), (63, 48)),
    ],
)
def test_compute_target_size_exact_visa_shapes(
    height: int,
    width: int,
    expected_hw: tuple[int, int],
    expected_grid: tuple[int, int],
) -> None:
    target_h, target_w = compute_target_size(height, width, shorter_side=672, size_multiple=14)
    assert (target_h, target_w) == expected_hw
    assert (target_h // 14, target_w // 14) == expected_grid
    assert target_h % 14 == 0 and target_w % 14 == 0


def test_compute_target_size_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        compute_target_size(0, 100, 672, 14)
    with pytest.raises(ValueError):
        compute_target_size(100, 100, -1, 14)
    with pytest.raises(ValueError):
        compute_target_size(100, 100, 672, 0)


def test_preprocess_image_no_center_crop_and_exact_normalization() -> None:
    # Constant RGB image so resizing leaves every pixel value identical.
    raw_rgb = (123, 200, 50)
    img = Image.new("RGB", (1404, 1070), color=raw_rgb)
    # Paint distinctive corner marker pixels to prove no center-crop removes edges.
    img.putpixel((0, 0), (255, 0, 0))
    img.putpixel((1403, 1069), (0, 255, 0))

    tensor, grid_hw = preprocess_image(
        img,
        shorter_side=672,
        size_multiple=14,
        imagenet_mean=IMAGENET_MEAN,
        imagenet_std=IMAGENET_STD,
        return_torch=False,
    )
    assert tensor.shape == (3, 672, 882)
    assert grid_hw == (48, 63)
    assert tensor.dtype == np.float32
    assert np.isfinite(tensor).all()

    # Check interior pixel matches exact (pixel/255 - mean) / std.
    for ch in range(3):
        expected = (raw_rgb[ch] / 255.0 - IMAGENET_MEAN[ch]) / IMAGENET_STD[ch]
        assert np.isclose(tensor[ch, 336, 441], expected, atol=1e-4)

    # Confirm the red top-left marker is still present near (0, 0) (not cropped out).
    normal_r = (raw_rgb[0] / 255.0 - IMAGENET_MEAN[0]) / IMAGENET_STD[0]
    assert tensor[0, 0, 0] > normal_r + 0.1


def test_subsample_patches_per_image_deterministic_and_bounds() -> None:
    rng_a = np.random.default_rng(7)
    rng_b = np.random.default_rng(7)
    patches = np.arange(100 * 4, dtype=np.float32).reshape(100, 4)

    sub_a = subsample_patches_per_image(patches, max_patches=16, rng=rng_a)
    sub_b = subsample_patches_per_image(patches, max_patches=16, rng=rng_b)
    assert sub_a.shape == (16, 4)
    np.testing.assert_array_equal(sub_a, sub_b)

    keep_all = subsample_patches_per_image(patches, max_patches=200, rng=np.random.default_rng(0))
    assert keep_all.shape == (100, 4)
    np.testing.assert_array_equal(keep_all, patches)


def test_greedy_kcenter_coreset_coverage_and_determinism() -> None:
    # Three widely separated clusters: any coreset of size >= 3 MUST hit all 3 clusters.
    rng = np.random.default_rng(42)
    c0 = np.array([0.0, 0.0], dtype=np.float32) + rng.normal(0, 0.01, (20, 2)).astype(np.float32)
    c1 = np.array([10.0, 0.0], dtype=np.float32) + rng.normal(0, 0.01, (20, 2)).astype(np.float32)
    c2 = np.array([0.0, 10.0], dtype=np.float32) + rng.normal(0, 0.01, (20, 2)).astype(np.float32)
    feats = np.vstack([c0, c1, c2])

    bank_a = greedy_kcenter_coreset(feats, coreset_size=3, seed=1, distance_chunk_size=16, use_torch_gpu=False)
    bank_b = greedy_kcenter_coreset(feats, coreset_size=3, seed=1, distance_chunk_size=16, use_torch_gpu=False)
    assert bank_a.shape == (3, 2)
    assert np.isfinite(bank_a).all()
    np.testing.assert_array_equal(bank_a, bank_b)

    # Every cluster center must be within 0.2 of some selected coreset vector.
    for center in (np.array([0.0, 0.0]), np.array([10.0, 0.0]), np.array([0.0, 10.0])):
        min_d = np.min(np.linalg.norm(bank_a - center, axis=1))
        assert min_d < 0.2


def test_compute_patch_distances_exact_hand_computed() -> None:
    bank = np.array([[0.0, 0.0], [3.0, 4.0]], dtype=np.float32)
    queries = np.array(
        [
            [0.0, 0.0],   # exact match -> dist 0.0
            [3.0, 0.0],   # dist to [0,0] = 3.0, to [3,4] = 4.0 -> min 3.0
            [6.0, 8.0],   # dist to [3,4] = 5.0
        ],
        dtype=np.float32,
    )
    dists = compute_patch_distances(queries, bank, distance_chunk_size=2, use_torch_gpu=False)
    np.testing.assert_allclose(dists, np.array([0.0, 3.0, 5.0], dtype=np.float32), atol=1e-5)


def test_compute_image_score_exact_top_fraction_and_direction() -> None:
    # 100 patches: 99 zeros, 1 anomalous patch with distance 10.0 -> top 1% (k=1) mean = 10.0
    normal_dists = np.zeros(100, dtype=np.float32)
    anomalous_dists = normal_dists.copy()
    anomalous_dists[37] = 10.0

    normal_score = compute_image_score(normal_dists, top_fraction=0.01)
    anomalous_score = compute_image_score(anomalous_dists, top_fraction=0.01)
    assert np.isclose(normal_score, 0.0)
    assert np.isclose(anomalous_score, 10.0)
    assert anomalous_score > normal_score

    # 101 patches -> ceil(101 * 0.01) = 2 -> mean of top 2 values (10.0 and 6.0) = 8.0
    dists_101 = np.zeros(101, dtype=np.float32)
    dists_101[10] = 10.0
    dists_101[90] = 6.0
    assert np.isclose(compute_image_score(dists_101, top_fraction=0.01), 8.0)


def test_compute_image_score_rejects_nonfinite_and_negative() -> None:
    with pytest.raises(AssertionError):
        compute_image_score(np.array([0.1, np.nan], dtype=np.float32))
    with pytest.raises(ValueError):
        compute_image_score(np.array([-0.1, 0.2], dtype=np.float32))
