"""Pure PyTorch DINOv2 patch-NN detector and NumPy-compatible helpers."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from PIL import Image

NORM_EPS = 1e-12
DEFAULT_DISTANCE_CHUNK_SIZE = 4096
DEFAULT_TOP_FRACTION = 0.01
VALID_AMP_DTYPES = ("float16", "bfloat16", "float32", "none")


def compute_target_size(
    height: int,
    width: int,
    shorter_side: int,
    size_multiple: int,
) -> tuple[int, int]:
    """Compute resized ``(height, width)`` preserving aspect ratio with no crop.

    Scales the shorter side to approximately ``shorter_side`` and rounds both
    dimensions to the nearest positive multiple of ``size_multiple``.

    Args:
        height: Original image height in pixels (must be > 0).
        width: Original image width in pixels (must be > 0).
        shorter_side: Target length for the shorter side (must be > 0).
        size_multiple: Required divisor for both sides (e.g., patch size 14).

    Returns:
        Tuple ``(target_height, target_width)``.

    Raises:
        ValueError: If any input dimension or multiple is non-positive.
    """
    if height <= 0 or width <= 0:
        raise ValueError(f"Image dimensions must be positive, got ({height}, {width})")
    if shorter_side <= 0:
        raise ValueError(f"shorter_side must be positive, got {shorter_side}")
    if size_multiple <= 0:
        raise ValueError(f"size_multiple must be positive, got {size_multiple}")

    scale = float(shorter_side) / float(min(height, width))
    raw_h = height * scale
    raw_w = width * scale
    target_h = max(size_multiple, int(round(raw_h / size_multiple)) * size_multiple)
    target_w = max(size_multiple, int(round(raw_w / size_multiple)) * size_multiple)
    assert target_h % size_multiple == 0 and target_w % size_multiple == 0
    return target_h, target_w


def preprocess_image(
    image: Image.Image,
    shorter_side: int,
    size_multiple: int,
    imagenet_mean: Sequence[float],
    imagenet_std: Sequence[float],
    *,
    return_torch: bool = False,
) -> tuple[Any, tuple[int, int]]:
    """Resize and normalize an image with NO centre-crop (identical for train/val/test).

    Args:
        image: Input Pillow image (converted to RGB if needed).
        shorter_side: Target shorter side length in pixels.
        size_multiple: Required divisor for both height and width (patch size).
        imagenet_mean: Three-element RGB channel mean.
        imagenet_std: Three-element RGB channel standard deviation.
        return_torch: If True, return a ``torch.Tensor`` instead of ``np.ndarray``.

    Returns:
        Tuple ``(tensor_chw, grid_hw)`` where ``tensor_chw`` has shape
        ``(3, H, W)`` float32 and ``grid_hw`` is ``(H // size_multiple, W // size_multiple)``.

    Raises:
        ValueError: If mean/std do not have length 3 or contain non-positive std.
    """
    if len(imagenet_mean) != 3 or len(imagenet_std) != 3:
        raise ValueError("imagenet_mean and imagenet_std must each have 3 elements.")
    std = np.asarray(imagenet_std, dtype=np.float32)
    mean = np.asarray(imagenet_mean, dtype=np.float32)
    if np.any(std <= 0.0):
        raise ValueError(f"imagenet_std values must be positive, got {imagenet_std}")

    rgb = image.convert("RGB")
    orig_w, orig_h = rgb.size
    target_h, target_w = compute_target_size(orig_h, orig_w, shorter_side, size_multiple)
    if (orig_w, orig_h) != (target_w, target_h):
        rgb = rgb.resize((target_w, target_h), resample=Image.Resampling.BICUBIC)

    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    arr = (arr - mean[None, None, :]) / std[None, None, :]
    chw = np.ascontiguousarray(arr.transpose(2, 0, 1), dtype=np.float32)
    assert chw.shape == (3, target_h, target_w), f"Unexpected preprocessed shape: {chw.shape}"
    assert np.isfinite(chw).all(), "Non-finite values produced by preprocess_image."

    grid_hw = (target_h // size_multiple, target_w // size_multiple)
    if return_torch:
        import torch

        return torch.from_numpy(chw), grid_hw
    return chw, grid_hw


def load_dinov2_model(
    backbone_name: str,
    pretrained: bool = True,
    dynamic_img_size: bool = True,
    device: str = "cuda",
) -> Any:
    """Load a frozen ``timm`` DINOv2 model in eval mode.

    Args:
        backbone_name: ``timm`` model identifier (e.g. ``vit_small_patch14_dinov2.lvd142m``).
        pretrained: Whether to load pretrained weights.
        dynamic_img_size: Allow variable non-square input resolutions without cropping.
        device: Target device string (falls back to ``cpu`` if CUDA unavailable).

    Returns:
        Frozen ``timm`` model moved to the resolved device.
    """
    import timm
    import torch

    resolved_device = (
        device if (not device.startswith("cuda") or torch.cuda.is_available()) else "cpu"
    )
    model = timm.create_model(
        backbone_name,
        pretrained=pretrained,
        dynamic_img_size=dynamic_img_size,
        num_classes=0,
    )
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    model.to(resolved_device)
    return model


def _resolve_torch_amp_dtype(amp_dtype: str) -> Any:
    """Map config string ``amp_dtype`` to a ``torch.dtype`` or ``None``."""
    import torch

    normalized = amp_dtype.strip().lower()
    if normalized not in VALID_AMP_DTYPES:
        raise ValueError(f"Unsupported amp_dtype '{amp_dtype}'. Expected one of {VALID_AMP_DTYPES}.")
    if normalized == "float16":
        return torch.float16
    if normalized == "bfloat16":
        return torch.bfloat16
    return None


def _forward_patch_tokens(
    model: Any,
    batch: Any,
    patch_size: int,
    expected_dim: int,
) -> tuple[Any, tuple[int, int]]:
    """Run ``model.forward_features`` and strip prefix tokens (CLS/registers)."""
    _, _, height, width = batch.shape
    if height % patch_size != 0 or width % patch_size != 0:
        raise ValueError(
            f"Input spatial size ({height}, {width}) must be divisible by patch_size={patch_size}."
        )
    grid_h = height // patch_size
    grid_w = width // patch_size
    expected_patches = grid_h * grid_w

    tokens = model.forward_features(batch)
    if tokens.ndim != 3:
        raise AssertionError(
            f"Expected 3D token tensor [B, T, D] from forward_features, got {tuple(tokens.shape)}"
        )
    num_prefix = int(getattr(model, "num_prefix_tokens", 1))
    patches = tokens[:, num_prefix:, :]
    if patches.shape[1] != expected_patches:
        raise AssertionError(
            f"Patch token count mismatch: got {patches.shape[1]}, expected "
            f"{grid_h}*{grid_w}={expected_patches} (num_prefix_tokens={num_prefix})"
        )
    if patches.shape[2] != expected_dim:
        raise AssertionError(
            f"Patch embedding dim mismatch: got {patches.shape[2]}, expected {expected_dim}"
        )
    return patches, (grid_h, grid_w)


def extract_patch_features(
    model: Any,
    image_tensor: Any,
    patch_size: int,
    expected_dim: int,
    l2_normalize: bool = True,
    amp_dtype: str = "float16",
    fp32_fallback: bool = True,
) -> tuple[Any, tuple[int, int]]:
    """Extract frozen DINOv2 patch embeddings with optional AMP and fp32 fallback.

    When ``l2_normalize=True``, patch vectors lie on the unit hypersphere where
    squared Euclidean distance ``||a - b||^2 = 2 - 2 (a . b)`` is strictly
    monotonic with cosine distance.

    Args:
        model: Frozen ``timm`` ViT/DINOv2 model.
        image_tensor: Input tensor of shape ``[3, H, W]`` or ``[B, 3, H, W]``.
        patch_size: Spatial patch size (14 for DINOv2 ViT-S/14).
        expected_dim: Expected feature dimension (384 for ViT-S/14).
        l2_normalize: Whether to L2-normalize each patch vector.
        amp_dtype: Mixed-precision dtype (``"float16"``, ``"bfloat16"``, ``"float32"``, ``"none"``).
        fp32_fallback: Retry in float32 if AMP produces non-finite activations.

    Returns:
        Tuple ``(patches, grid_hw)`` as float32 tensor: shape ``[N, D]`` for a
        single image input or ``[B, N, D]`` for a batched input.
    """
    import torch

    single_image = image_tensor.ndim == 3
    if single_image:
        batch = image_tensor.unsqueeze(0)
    elif image_tensor.ndim == 4:
        batch = image_tensor
    else:
        raise ValueError(
            f"Expected 3D [3,H,W] or 4D [B,3,H,W] image_tensor, got shape {tuple(image_tensor.shape)}"
        )
    if batch.shape[1] != 3:
        raise ValueError(f"Expected 3 RGB channels, got {batch.shape[1]}")

    dtype = _resolve_torch_amp_dtype(amp_dtype)
    use_amp = batch.is_cuda and dtype is not None

    with torch.inference_mode():
        if use_amp:
            with torch.amp.autocast(device_type="cuda", dtype=dtype):
                patches, grid_hw = _forward_patch_tokens(model, batch, patch_size, expected_dim)
            if not torch.isfinite(patches).all():
                if not fp32_fallback:
                    raise AssertionError("Non-finite patch features under AMP and fp32_fallback=False.")
                with torch.amp.autocast(device_type="cuda", enabled=False):
                    patches, grid_hw = _forward_patch_tokens(
                        model, batch.float(), patch_size, expected_dim
                    )
        else:
            patches, grid_hw = _forward_patch_tokens(model, batch.float(), patch_size, expected_dim)

        patches = patches.float()
        if not torch.isfinite(patches).all():
            raise AssertionError("Non-finite patch features even after float32 execution.")

        if l2_normalize:
            norms = patches.norm(dim=-1, keepdim=True).clamp_min(NORM_EPS)
            patches = patches / norms
            if not torch.isfinite(patches).all():
                raise AssertionError("Non-finite values after L2 normalization.")

    if single_image:
        return patches[0], grid_hw
    return patches, grid_hw


def subsample_patches_per_image(
    patches: np.ndarray,
    max_patches: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Deterministically subsample patches from one image without replacement.

    Args:
        patches: 2D array of shape ``(N, D)``.
        max_patches: Maximum number of patches to keep per image (must be > 0).
        rng: NumPy random generator for reproducible selection.

    Returns:
        2D float32 array of shape ``(min(N, max_patches), D)``.
    """
    arr = np.asarray(patches, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D patches array (N, D), got shape {arr.shape}")
    if max_patches <= 0:
        raise ValueError(f"max_patches must be positive, got {max_patches}")
    if not np.isfinite(arr).all():
        raise AssertionError("Non-finite values passed to subsample_patches_per_image.")

    n_patches = arr.shape[0]
    if n_patches <= max_patches:
        return arr.copy()
    chosen = np.sort(rng.choice(n_patches, size=max_patches, replace=False))
    return arr[chosen].copy()


def _greedy_kcenter_numpy(
    features: np.ndarray,
    coreset_size: int,
    first_idx: int,
    distance_chunk_size: int,
) -> np.ndarray:
    """CPU NumPy greedy k-center selection.

    # O(K * N * D) time · O(N) min-distance space
    """
    n_total = features.shape[0]
    feat_norms = np.sum(features * features, axis=1)
    min_dist_sq = np.full(n_total, np.inf, dtype=np.float64)
    selected_indices = np.empty(coreset_size, dtype=np.int64)
    selected_mask = np.zeros(n_total, dtype=bool)

    current_idx = first_idx
    for step in range(coreset_size):
        selected_indices[step] = current_idx
        selected_mask[current_idx] = True
        center = features[current_idx]
        center_norm = float(feat_norms[current_idx])

        for start in range(0, n_total, distance_chunk_size):
            end = min(start + distance_chunk_size, n_total)
            chunk = features[start:end]
            dots = chunk @ center
            dist_sq = np.maximum(feat_norms[start:end] + center_norm - 2.0 * dots, 0.0)
            min_dist_sq[start:end] = np.minimum(min_dist_sq[start:end], dist_sq)

        min_dist_sq[selected_mask] = -1.0
        if step + 1 < coreset_size:
            current_idx = int(np.argmax(min_dist_sq))

    return features[selected_indices].astype(np.float32, copy=True)


def _greedy_kcenter_torch(
    features: np.ndarray,
    coreset_size: int,
    first_idx: int,
    distance_chunk_size: int,
) -> np.ndarray:
    """CUDA PyTorch greedy k-center selection for fast T4 execution.

    # O(K * N * D) time · O(N) min-distance space
    """
    import torch

    n_total = features.shape[0]
    device = torch.device("cuda")
    with torch.inference_mode():
        feats = torch.from_numpy(features).to(device=device, dtype=torch.float32)
        feat_norms = torch.sum(feats * feats, dim=1)
        min_dist_sq = torch.full((n_total,), float("inf"), device=device, dtype=torch.float32)
        selected_mask = torch.zeros((n_total,), device=device, dtype=torch.bool)
        selected_indices = np.empty(coreset_size, dtype=np.int64)

        current_idx = first_idx
        for step in range(coreset_size):
            selected_indices[step] = current_idx
            selected_mask[current_idx] = True
            center = feats[current_idx]
            center_norm = feat_norms[current_idx]
            # Single matrix-vector op produces only an N-length vector (~740 KB for 185k patches).
            dots = torch.matmul(feats, center)
            dist_sq = torch.clamp(feat_norms + center_norm - 2.0 * dots, min=0.0)
            min_dist_sq = torch.minimum(min_dist_sq, dist_sq)
            min_dist_sq[selected_mask] = -1.0
            if step + 1 < coreset_size:
                current_idx = int(torch.argmax(min_dist_sq).item())

        return feats[selected_indices].cpu().numpy().astype(np.float32, copy=True)


def greedy_kcenter_coreset(
    features: np.ndarray,
    coreset_size: int,
    seed: int,
    distance_chunk_size: int = DEFAULT_DISTANCE_CHUNK_SIZE,
    use_torch_gpu: bool = True,
) -> np.ndarray:
    """Select a representative memory bank via deterministic greedy k-center sampling.

    Iteratively adds the patch farthest (in Euclidean distance) from the
    currently selected centers. Starts from a seeded random index.

    Args:
        features: 2D array of candidate patch vectors ``(N, D)``.
        coreset_size: Target memory bank size ``K`` (clamped to ``N`` if ``N <= K``).
        seed: Non-negative seed controlling the initial center selection.
        distance_chunk_size: Row chunk size for bounded memory usage.
        use_torch_gpu: Use PyTorch CUDA when installed and available.

    Returns:
        2D float32 array of shape ``(min(N, coreset_size), D)``.
    """
    arr = np.asarray(features, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2D features (N, D), got shape {arr.shape}")
    if coreset_size <= 0:
        raise ValueError(f"coreset_size must be positive, got {coreset_size}")
    if distance_chunk_size <= 0:
        raise ValueError(f"distance_chunk_size must be positive, got {distance_chunk_size}")
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")
    if not np.isfinite(arr).all():
        raise AssertionError("Non-finite input features passed to greedy_kcenter_coreset.")

    n_total, dim = arr.shape
    if n_total <= coreset_size:
        return arr.copy()

    rng = np.random.default_rng(seed)
    first_idx = int(rng.integers(0, n_total))

    cuda_ready = False
    if use_torch_gpu:
        try:
            import torch

            cuda_ready = bool(torch.cuda.is_available())
        except ImportError:
            cuda_ready = False

    if cuda_ready:
        coreset = _greedy_kcenter_torch(arr, coreset_size, first_idx, distance_chunk_size)
    else:
        coreset = _greedy_kcenter_numpy(arr, coreset_size, first_idx, distance_chunk_size)

    assert coreset.shape == (coreset_size, dim), f"Unexpected coreset shape: {coreset.shape}"
    assert np.isfinite(coreset).all(), "Non-finite values in greedy_kcenter_coreset output."
    return coreset


def _patch_distances_numpy(
    patches: np.ndarray,
    memory_bank: np.ndarray,
    distance_chunk_size: int,
) -> np.ndarray:
    """Compute chunked Euclidean NN distances on CPU with NumPy.

    # O(N * M * D) time · O(chunk * M) space
    """
    n_patches = patches.shape[0]
    bank_norms = np.sum(memory_bank * memory_bank, axis=1)
    min_dists = np.empty(n_patches, dtype=np.float32)

    for start in range(0, n_patches, distance_chunk_size):
        end = min(start + distance_chunk_size, n_patches)
        chunk = patches[start:end]
        chunk_norms = np.sum(chunk * chunk, axis=1, keepdims=True)
        dist_sq = chunk_norms + bank_norms[None, :] - 2.0 * (chunk @ memory_bank.T)
        dist_sq = np.maximum(dist_sq, 0.0)
        min_dists[start:end] = np.sqrt(np.min(dist_sq, axis=1)).astype(np.float32)

    return min_dists


def _patch_distances_torch(
    patches: np.ndarray,
    memory_bank: np.ndarray,
    distance_chunk_size: int,
) -> np.ndarray:
    """Compute chunked Euclidean NN distances on CUDA with PyTorch.

    # O(N * M * D) time · O(chunk * M) space
    """
    import torch

    n_patches = patches.shape[0]
    device = torch.device("cuda")
    out = np.empty(n_patches, dtype=np.float32)
    with torch.inference_mode():
        bank_t = torch.from_numpy(memory_bank).to(device=device, dtype=torch.float32)
        bank_norms = torch.sum(bank_t * bank_t, dim=1)
        for start in range(0, n_patches, distance_chunk_size):
            end = min(start + distance_chunk_size, n_patches)
            chunk_t = torch.from_numpy(patches[start:end]).to(device=device, dtype=torch.float32)
            chunk_norms = torch.sum(chunk_t * chunk_t, dim=1, keepdim=True)
            dist_sq = chunk_norms + bank_norms.unsqueeze(0) - 2.0 * (chunk_t @ bank_t.T)
            dist_sq = torch.clamp(dist_sq, min=0.0)
            out[start:end] = torch.sqrt(torch.min(dist_sq, dim=1).values).cpu().numpy()
    return out


def compute_patch_distances(
    patches: np.ndarray,
    memory_bank: np.ndarray,
    distance_chunk_size: int = DEFAULT_DISTANCE_CHUNK_SIZE,
    use_torch_gpu: bool = True,
) -> np.ndarray:
    """Compute nearest-neighbor Euclidean distance from each patch to ``memory_bank``.

    Higher distance indicates a patch farther from normal training patches
    (more anomalous). On L2-normalized unit vectors, Euclidean distance is
    monotonically equivalent to cosine distance.

    Args:
        patches: 2D array of query patch features ``(N, D)``.
        memory_bank: 2D array of normal memory bank vectors ``(M, D)``.
        distance_chunk_size: Query chunk size to cap peak memory.
        use_torch_gpu: Use PyTorch CUDA when installed and available.

    Returns:
        1D float32 array of shape ``(N,)`` containing minimum Euclidean distances.
    """
    q = np.asarray(patches, dtype=np.float32)
    bank = np.asarray(memory_bank, dtype=np.float32)
    if q.ndim != 2 or q.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2D patches (N, D), got shape {q.shape}")
    if bank.ndim != 2 or bank.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2D memory_bank (M, D), got shape {bank.shape}")
    if q.shape[1] != bank.shape[1]:
        raise ValueError(
            f"Feature dimension mismatch: patches dim={q.shape[1]} vs memory_bank dim={bank.shape[1]}"
        )
    if distance_chunk_size <= 0:
        raise ValueError(f"distance_chunk_size must be positive, got {distance_chunk_size}")
    if not np.isfinite(q).all() or not np.isfinite(bank).all():
        raise AssertionError("Non-finite values passed to compute_patch_distances.")

    cuda_ready = False
    if use_torch_gpu:
        try:
            import torch

            cuda_ready = bool(torch.cuda.is_available())
        except ImportError:
            cuda_ready = False

    if cuda_ready:
        min_dists = _patch_distances_torch(q, bank, distance_chunk_size)
    else:
        min_dists = _patch_distances_numpy(q, bank, distance_chunk_size)

    assert min_dists.shape == (q.shape[0],)
    assert np.isfinite(min_dists).all(), "Non-finite patch distances computed."
    assert np.all(min_dists >= 0.0), "Negative patch distances computed."
    return min_dists


def compute_image_score(
    patch_distances: np.ndarray,
    top_fraction: float = DEFAULT_TOP_FRACTION,
) -> float:
    """Aggregate patch distances into one image anomaly score (higher = more anomalous).

    Takes the mean of the top ``max(1, ceil(N * top_fraction))`` largest patch
    nearest-neighbor distances.

    Args:
        patch_distances: 1D non-empty array of finite non-negative patch distances.
        top_fraction: Fraction of highest-scoring patches to average (in ``(0, 1]``).

    Returns:
        Finite non-negative scalar image anomaly score.
    """
    dists = np.asarray(patch_distances, dtype=np.float64)
    if dists.ndim != 1 or dists.size == 0:
        raise ValueError(f"Expected non-empty 1D patch_distances, got shape {dists.shape}")
    if not (0.0 < top_fraction <= 1.0):
        raise ValueError(f"top_fraction must be in (0, 1], got {top_fraction}")
    if not np.isfinite(dists).all():
        raise AssertionError("Non-finite patch distances passed to compute_image_score.")
    if np.any(dists < 0.0):
        raise ValueError("patch_distances must be non-negative.")

    k = max(1, int(math.ceil(dists.size * top_fraction)))
    # O(N) time · O(N) space via partition
    if k >= dists.size:
        top_values = dists
    else:
        top_values = np.partition(dists, dists.size - k)[dists.size - k :]
    score = float(np.mean(top_values))
    assert math.isfinite(score) and score >= 0.0, f"Invalid image score: {score}"
    return score
