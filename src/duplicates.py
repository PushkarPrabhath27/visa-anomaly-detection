"""Exact and near-duplicate audit pipeline for VisA images."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from PIL import Image

from src.utils import file_sha256, pixel_sha256

DEFAULT_COMPARE_SIZE = 256
DEFAULT_THUMB_SIZE = 160
DEFAULT_DPI = 110
DEFAULT_BATCH_SIZE = 16
DEFAULT_DINO_IMG_SIZE = 518
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
EPS_NORM = 1e-12


def _combo_label(split_a: str, split_b: str) -> str:
    """Return a canonical unordered split-pair label like ``train_vs_test``."""
    order = sorted([split_a, split_b])
    return f"{order[0]}_vs_{order[1]}"


def _class_combo_label(label_a: int, label_b: int) -> str:
    """Return a canonical unordered class-pair label."""
    names = {0: "good", 1: "defective"}
    order = sorted([names.get(label_a, str(label_a)), names.get(label_b, str(label_b))])
    return f"{order[0]}_vs_{order[1]}"


def _dist_summary(values: Sequence[float]) -> dict[str, float | int | None]:
    """Compute min/percentile/max summary statistics for a sequence of distances."""
    if not values:
        return {
            "count": 0,
            "min": None,
            "p5": None,
            "p25": None,
            "median": None,
            "p75": None,
            "p95": None,
            "max": None,
        }
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "min": float(arr.min()),
        "p5": float(np.percentile(arr, 5)),
        "p25": float(np.percentile(arr, 25)),
        "median": float(np.percentile(arr, 50)),
        "p75": float(np.percentile(arr, 75)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(arr.max()),
    }


def _resolve_image_path(data_root: Path, rel_path: str) -> Path:
    """Join ``data_root`` with a POSIX relative image path."""
    return data_root / Path(*rel_path.split("/"))


def compute_file_and_pixel_hashes(
    records: Sequence[dict[str, Any]],
    data_root: str | Path,
) -> list[dict[str, Any]]:
    """Compute file-byte SHA-256 and decoded-pixel SHA-256 for every record.

    Args:
        records: Image records containing ``product``, ``relative_path``, ``split``, ``label``.
        data_root: Root directory containing the extracted VisA images.

    Returns:
        New list of record dicts augmented with ``file_sha256`` and ``pixel_sha256``.
    """
    root = Path(data_root)
    hashed: list[dict[str, Any]] = []
    for rec in records:
        rel = str(rec["relative_path"])
        full = _resolve_image_path(root, rel)
        item = dict(rec)
        item["file_sha256"] = file_sha256(full)
        item["pixel_sha256"] = pixel_sha256(full)
        hashed.append(item)
    return hashed


def _pairs_from_hash_groups(
    hash_records: Sequence[dict[str, Any]],
    hash_key: str,
    reason: str,
) -> list[dict[str, Any]]:
    """Build all unique duplicate pairs sharing the same value of ``hash_key``."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in hash_records:
        groups[str(rec[hash_key])].append(rec)

    pairs: list[dict[str, Any]] = []
    for _, items in sorted(groups.items()):
        if len(items) < 2:
            continue
        ordered = sorted(items, key=lambda r: str(r["relative_path"]))
        for rec_a, rec_b in combinations(ordered, 2):
            pairs.append(
                {
                    "product_a": str(rec_a["product"]),
                    "product_b": str(rec_b["product"]),
                    "path_a": str(rec_a["relative_path"]),
                    "path_b": str(rec_b["relative_path"]),
                    "split_a": str(rec_a["split"]),
                    "split_b": str(rec_b["split"]),
                    "label_a": int(rec_a["label"]),
                    "label_b": int(rec_b["label"]),
                    "split_combo": _combo_label(str(rec_a["split"]), str(rec_b["split"])),
                    "class_combo": _class_combo_label(int(rec_a["label"]), int(rec_b["label"])),
                    "reason": reason,
                    "hash_value": str(rec_a[hash_key]),
                }
            )
    return pairs


def find_exact_duplicates(
    hash_records: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Find exact byte-level and decoded-pixel duplicates across all records.

    Args:
        hash_records: Output of :func:`compute_file_and_pixel_hashes`.

    Returns:
        Dictionary with ``file_pairs``, ``pixel_pairs``, ``unique_pairs``,
        and counts broken down by ``split_combo`` and ``class_combo``.
    """
    file_pairs = _pairs_from_hash_groups(hash_records, "file_sha256", "exact_file_sha256")
    pixel_pairs = _pairs_from_hash_groups(hash_records, "pixel_sha256", "exact_pixel_sha256")

    merged: dict[tuple[str, str], dict[str, Any]] = {}
    for pair in file_pairs + pixel_pairs:
        key = (pair["path_a"], pair["path_b"])
        if key not in merged:
            merged[key] = dict(pair)
        elif merged[key]["reason"] != pair["reason"]:
            merged[key]["reason"] = "exact_file_and_pixel_sha256"

    unique_pairs = sorted(merged.values(), key=lambda p: (p["path_a"], p["path_b"]))
    by_split: dict[str, int] = defaultdict(int)
    by_class: dict[str, int] = defaultdict(int)
    for pair in unique_pairs:
        by_split[pair["split_combo"]] += 1
        by_class[pair["class_combo"]] += 1

    return {
        "file_pairs": file_pairs,
        "pixel_pairs": pixel_pairs,
        "unique_pairs": unique_pairs,
        "counts": {
            "exact_file_pairs": len(file_pairs),
            "exact_pixel_pairs": len(pixel_pairs),
            "exact_unique_pairs": len(unique_pairs),
            "by_split_combo": dict(sorted(by_split.items())),
            "by_class_combo": dict(sorted(by_class.items())),
        },
    }


def compute_phash(image_path: str | Path, hash_size: int = 8) -> Any:
    """Compute perceptual hash (pHash) for an image using ``imagehash``.

    Args:
        image_path: Path to an image file.
        hash_size: Side length of the DCT hash grid (8 produces a 64-bit hash).

    Returns:
        ``imagehash.ImageHash`` object supporting ``h1 - h2`` Hamming distance.
    """
    import imagehash

    with Image.open(image_path) as img:
        return imagehash.phash(img.convert("RGB"), hash_size=hash_size)


def find_phash_candidates(
    phash_map: Mapping[str, Any],
    records: Sequence[dict[str, Any]],
    max_hamming: int,
) -> tuple[list[dict[str, Any]], dict[str, float | int | None]]:
    """Find image pairs within ``max_hamming`` perceptual-hash distance.

    Compares pairs within the same product and returns both the candidate list
    and summary statistics over all pairwise Hamming distances.

    Args:
        phash_map: Mapping from ``relative_path`` to ``ImageHash``.
        records: Image records.
        max_hamming: Maximum Hamming distance (inclusive) to flag as candidate.

    Returns:
        Tuple ``(candidate_pairs, distance_summary)``.
    """
    by_product: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_product[str(rec["product"])].append(rec)

    all_dists: list[float] = []
    candidates: list[dict[str, Any]] = []
    for _, items in sorted(by_product.items()):
        ordered = sorted(items, key=lambda r: str(r["relative_path"]))
        for rec_a, rec_b in combinations(ordered, 2):
            path_a = str(rec_a["relative_path"])
            path_b = str(rec_b["relative_path"])
            dist = int(phash_map[path_a] - phash_map[path_b])
            all_dists.append(float(dist))
            if dist <= max_hamming:
                candidates.append(
                    {
                        "product": str(rec_a["product"]),
                        "path_a": path_a,
                        "path_b": path_b,
                        "split_a": str(rec_a["split"]),
                        "split_b": str(rec_b["split"]),
                        "label_a": int(rec_a["label"]),
                        "label_b": int(rec_b["label"]),
                        "split_combo": _combo_label(str(rec_a["split"]), str(rec_b["split"])),
                        "class_combo": _class_combo_label(int(rec_a["label"]), int(rec_b["label"])),
                        "phash_dist": dist,
                        "embedding_cosine_dist": None,
                        "source": "phash",
                    }
                )

    candidates.sort(key=lambda c: (c["phash_dist"], c["path_a"], c["path_b"]))
    return candidates, _dist_summary(all_dists)


def extract_dinov2_embeddings(
    image_paths: Sequence[str | Path],
    model_name: str,
    device: str = "cuda",
    batch_size: int = DEFAULT_BATCH_SIZE,
    fp32_fallback: bool = True,
    img_size: int = DEFAULT_DINO_IMG_SIZE,
    imagenet_mean: Sequence[float] = IMAGENET_MEAN,
    imagenet_std: Sequence[float] = IMAGENET_STD,
    expected_embedding_dim: int | None = None,
) -> np.ndarray:
    """Extract L2-normalized DINOv2 CLS embeddings for a list of image paths.

    Runs in pure PyTorch with frozen ``timm`` weights, guards against non-finite
    outputs, and falls back to ``float32`` if needed.

    Args:
        image_paths: Sequence of image paths in order.
        model_name: ``timm`` model identifier (e.g., ``vit_small_patch14_dinov2.lvd142m``).
        device: Preferred device (``"cuda"`` or ``"cpu"``); falls back to CPU if unavailable.
        batch_size: Number of images per forward pass.
        fp32_fallback: Whether to retry in ``float32`` if ``float16`` produces non-finite values.
        img_size: Square resize side length for DINOv2 embedding extraction.
        imagenet_mean: Per-channel RGB normalization mean.
        imagenet_std: Per-channel RGB normalization std.
        expected_embedding_dim: Optional embedding dimension assertion.

    Returns:
        Array of shape ``(len(image_paths), D)`` containing finite float32 vectors.
    """
    import timm
    import torch

    if not image_paths:
        return np.empty((0, 0), dtype=np.float32)

    target_device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    model = timm.create_model(model_name, pretrained=True, dynamic_img_size=True)
    model.eval().to(target_device)

    mean = torch.tensor(tuple(imagenet_mean), dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(tuple(imagenet_std), dtype=torch.float32).view(3, 1, 1)

    def _load_batch(paths: Sequence[str | Path]) -> Any:
        tensors = []
        for p in paths:
            with Image.open(p) as img:
                rgb = img.convert("RGB").resize((img_size, img_size), Image.BICUBIC)
                arr = np.asarray(rgb, dtype=np.float32) / 255.0
            t = torch.from_numpy(arr).permute(2, 0, 1)
            tensors.append((t - mean) / std)
        return torch.stack(tensors, dim=0).to(target_device)

    outputs: list[np.ndarray] = []
    use_amp = target_device.type == "cuda"
    with torch.no_grad():
        for start in range(0, len(image_paths), batch_size):
            batch = _load_batch(image_paths[start : start + batch_size])
            if use_amp:
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                    feats = model.forward_features(batch)
            else:
                feats = model.forward_features(batch)

            cls_tok = feats[:, 0, :].float() if feats.ndim == 3 else feats.float()
            if not torch.isfinite(cls_tok).all():
                if fp32_fallback:
                    feats = model.forward_features(batch.float())
                    cls_tok = feats[:, 0, :].float() if feats.ndim == 3 else feats.float()
                assert torch.isfinite(cls_tok).all(), "Non-finite DINOv2 embeddings after fp32 fallback."

            if expected_embedding_dim is not None:
                assert cls_tok.shape[-1] == expected_embedding_dim, (
                    f"Unexpected embedding dim {cls_tok.shape[-1]} != {expected_embedding_dim}"
                )
            cls_tok = cls_tok / torch.clamp(cls_tok.norm(dim=-1, keepdim=True), min=EPS_NORM)
            outputs.append(cls_tok.cpu().numpy())

    return np.concatenate(outputs, axis=0).astype(np.float32)


def find_embedding_candidates(
    embeddings: np.ndarray,
    records: Sequence[dict[str, Any]],
    topk: int = 10,
) -> tuple[list[dict[str, Any]], dict[str, float | int | None]]:
    """Find top-k nearest-neighbor pairs per image by cosine distance within each product.

    Args:
        embeddings: 2D array of shape ``(N, D)`` aligned with ``records``.
        records: Image records of length ``N``.
        topk: Number of nearest neighbors to retain per image.

    Returns:
        Tuple ``(deduplicated_candidate_pairs, nn1_distance_summary)``.
    """
    assert embeddings.ndim == 2, f"Expected 2D embeddings, got shape {embeddings.shape}"
    assert embeddings.shape[0] == len(records), (
        f"Embeddings count {embeddings.shape[0]} != records count {len(records)}"
    )
    assert np.isfinite(embeddings).all(), "Embeddings contain NaN or Inf values."

    if len(records) < 2 or topk <= 0:
        return [], _dist_summary([])

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    normed = embeddings / np.maximum(norms, EPS_NORM)

    by_product_idx: dict[str, list[int]] = defaultdict(list)
    for idx, rec in enumerate(records):
        by_product_idx[str(rec["product"])].append(idx)

    pair_map: dict[tuple[str, str], dict[str, Any]] = {}
    nn1_dists: list[float] = []

    for product, idxs in sorted(by_product_idx.items()):
        if len(idxs) < 2:
            continue
        sub_emb = normed[idxs]
        sim_matrix = sub_emb @ sub_emb.T
        np.fill_diagonal(sim_matrix, -np.inf)
        dist_matrix = np.clip(1.0 - sim_matrix, 0.0, 2.0)

        k_eff = min(topk, len(idxs) - 1)
        for local_i in range(len(idxs)):
            row_dists = dist_matrix[local_i]
            order = np.argsort(row_dists)[:k_eff]
            nn1_dists.append(float(row_dists[order[0]]))
            rec_a = records[idxs[local_i]]
            for local_j in order:
                rec_b = records[idxs[int(local_j)]]
                path_a = str(rec_a["relative_path"])
                path_b = str(rec_b["relative_path"])
                canon_a, canon_b = (path_a, path_b) if path_a < path_b else (path_b, path_a)
                r_a, r_b = (rec_a, rec_b) if path_a < path_b else (rec_b, rec_a)
                dist_val = float(row_dists[int(local_j)])
                key = (canon_a, canon_b)
                if key not in pair_map:
                    pair_map[key] = {
                        "product": product,
                        "path_a": canon_a,
                        "path_b": canon_b,
                        "split_a": str(r_a["split"]),
                        "split_b": str(r_b["split"]),
                        "label_a": int(r_a["label"]),
                        "label_b": int(r_b["label"]),
                        "split_combo": _combo_label(str(r_a["split"]), str(r_b["split"])),
                        "class_combo": _class_combo_label(int(r_a["label"]), int(r_b["label"])),
                        "phash_dist": None,
                        "embedding_cosine_dist": dist_val,
                        "source": "embedding_nn",
                    }

    candidates = sorted(
        pair_map.values(),
        key=lambda c: (float(c["embedding_cosine_dist"]), c["path_a"], c["path_b"]),
    )
    return candidates, _dist_summary(nn1_dists)


def verify_candidate_pairs(
    candidates: Sequence[dict[str, Any]],
    data_root: str | Path,
    mae_threshold: float,
    compare_size: int = DEFAULT_COMPARE_SIZE,
) -> list[dict[str, Any]]:
    """Verify candidate duplicate pairs via resized RGB pixel MAE (0-255 scale).

    Args:
        candidates: Candidate pair dicts with ``path_a`` and ``path_b``.
        data_root: Root directory containing the extracted VisA images.
        mae_threshold: Threshold at or below which a pair is verified as duplicate.
        compare_size: Common square size used for pixel comparison.

    Returns:
        New list of candidate dicts augmented with ``pixel_mae`` and ``verified_duplicate``.
    """
    root = Path(data_root)
    verified: list[dict[str, Any]] = []
    cache: dict[str, np.ndarray] = {}

    def _load_arr(rel_path: str) -> np.ndarray:
        if rel_path not in cache:
            full = _resolve_image_path(root, rel_path)
            with Image.open(full) as img:
                resized = img.convert("RGB").resize((compare_size, compare_size), Image.BILINEAR)
                cache[rel_path] = np.asarray(resized, dtype=np.float32)
        return cache[rel_path]

    for cand in candidates:
        arr_a = _load_arr(str(cand["path_a"]))
        arr_b = _load_arr(str(cand["path_b"]))
        mae = float(np.mean(np.abs(arr_a - arr_b)))
        item = dict(cand)
        item["pixel_mae"] = mae
        item["verified_duplicate"] = bool(mae <= mae_threshold)
        verified.append(item)

    return verified


def save_contact_sheets(
    pairs: Sequence[dict[str, Any]],
    data_root: str | Path,
    out_dir: str | Path,
    pairs_per_combo: int,
    product: str,
) -> list[Path]:
    """Save compact side-by-side contact sheets grouped by split combination.

    Args:
        pairs: Verified candidate pairs for ``product``.
        data_root: Root directory containing the extracted VisA images.
        out_dir: Directory to write contact sheet PNG files.
        pairs_per_combo: Maximum number of closest pairs per split combo sheet.
        product: Product name used for filenames and titles.

    Returns:
        Sorted list of saved PNG paths.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root = Path(data_root)
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    by_combo: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for pair in pairs:
        if pair.get("product", pair.get("product_a")) == product:
            by_combo[str(pair["split_combo"])].append(pair)

    saved: list[Path] = []
    for combo, items in sorted(by_combo.items()):
        ordered = sorted(
            items,
            key=lambda p: (
                float(p["pixel_mae"]) if p.get("pixel_mae") is not None else 999.0,
                float(p["phash_dist"]) if p.get("phash_dist") is not None else 999.0,
            ),
        )[:pairs_per_combo]
        if not ordered:
            continue

        n_rows = len(ordered)
        fig, axes = plt.subplots(n_rows, 2, figsize=(5.2, 2.1 * n_rows), squeeze=False)
        for row_idx, pair in enumerate(ordered):
            for col_idx, side in enumerate(("a", "b")):
                rel = str(pair[f"path_{side}"])
                with Image.open(_resolve_image_path(root, rel)) as img:
                    thumb = img.convert("RGB")
                    thumb.thumbnail((DEFAULT_THUMB_SIZE, DEFAULT_THUMB_SIZE))
                    axes[row_idx, col_idx].imshow(thumb)
                split_name = pair[f"split_{side}"]
                label_name = "good" if int(pair[f"label_{side}"]) == 0 else "def"
                axes[row_idx, col_idx].set_title(
                    f"{split_name}/{label_name}: {Path(rel).name}",
                    fontsize=7,
                )
                axes[row_idx, col_idx].axis("off")

            ph = pair.get("phash_dist")
            ed = pair.get("embedding_cosine_dist")
            mae = pair.get("pixel_mae")
            ph_txt = f"pHash={ph}" if ph is not None else "pHash=n/a"
            ed_txt = f"cos={ed:.3f}" if isinstance(ed, (int, float)) else "cos=n/a"
            mae_txt = f"MAE={mae:.2f}" if isinstance(mae, (int, float)) else "MAE=n/a"
            fig.text(
                0.5,
                1.0 - (row_idx + 0.04) / max(n_rows, 1),
                f"{ph_txt} | {ed_txt} | {mae_txt}",
                ha="center",
                va="top",
                fontsize=6,
                color="#333333",
            )

        fig.suptitle(f"{product} — {combo} (top {len(ordered)} closest)", fontsize=9)
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.98))
        out_path = target_dir / f"{product}_{combo}.png"
        fig.savefig(out_path, dpi=DEFAULT_DPI, bbox_inches="tight")
        plt.close(fig)
        saved.append(out_path)

    return sorted(saved)


def _write_pairs_csv(path: Path, pairs: Sequence[dict[str, Any]], fieldnames: Sequence[str]) -> None:
    """Write pair rows to CSV (creating an empty file with header when zero rows)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for row in pairs:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def _merge_candidates(
    phash_cands: Sequence[dict[str, Any]],
    emb_cands: Sequence[dict[str, Any]],
    phash_map: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Union pHash and embedding candidates and backfill pHash distance."""
    merged: dict[tuple[str, str], dict[str, Any]] = {}
    for cand in phash_cands:
        key = (cand["path_a"], cand["path_b"])
        merged[key] = dict(cand)
    for cand in emb_cands:
        key = (cand["path_a"], cand["path_b"])
        if key in merged:
            merged[key]["embedding_cosine_dist"] = cand["embedding_cosine_dist"]
            merged[key]["source"] = "phash_and_embedding_nn"
        else:
            item = dict(cand)
            if item["path_a"] in phash_map and item["path_b"] in phash_map:
                item["phash_dist"] = int(phash_map[item["path_a"]] - phash_map[item["path_b"]])
            merged[key] = item
    return sorted(merged.values(), key=lambda c: (c["product"], c["path_a"], c["path_b"]))


def run_duplicate_audit(
    records: Sequence[dict[str, Any]],
    data_root: str | Path,
    output_dir: str | Path,
    config: Mapping[str, Any],
    embedding_extractor: Callable[..., np.ndarray] | None = None,
    skip_embeddings: bool = False,
) -> dict[str, Any]:
    """Run exact, pHash, DINOv2 embedding NN, pixel-verification, and contact-sheet audit.

    Args:
        records: Image records covering train, val, and test (single-seed view for audit).
        data_root: Root directory containing the extracted VisA images.
        output_dir: Directory to write CSVs, ``duplicate_report.json``, and contact sheets.
        config: Full loaded YAML configuration dictionary.
        embedding_extractor: Optional custom extractor callable (for unit tests/injection).
        skip_embeddings: Explicitly skip DINOv2 embedding stage (for offline tests only).

    Returns:
        Structured report dictionary with stage counts (including 0) and verified pairs.
    """
    root = Path(data_root)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dup_cfg = config["duplicate_audit"]
    model_cfg = config["model"]

    hash_records = compute_file_and_pixel_hashes(records, root)
    exact_res = find_exact_duplicates(hash_records)

    hash_size = int(dup_cfg["phash_hash_size"])
    max_hamming = int(dup_cfg["phash_candidate_hamming_threshold"])
    phash_map = {
        str(rec["relative_path"]): compute_phash(_resolve_image_path(root, str(rec["relative_path"])), hash_size)
        for rec in records
    }
    phash_cands, phash_dist_stats = find_phash_candidates(phash_map, records, max_hamming)

    emb_cands: list[dict[str, Any]] = []
    emb_dist_stats: dict[str, float | int | None] = _dist_summary([])
    emb_status = "skipped_explicitly"
    if not skip_embeddings:
        extractor = embedding_extractor or extract_dinov2_embeddings
        img_paths = [_resolve_image_path(root, str(rec["relative_path"])) for rec in records]
        embeddings = extractor(
            img_paths,
            model_name=str(model_cfg["backbone_name"]),
            device=str(model_cfg["device"]),
            fp32_fallback=bool(model_cfg.get("fp32_fallback_on_nonfinite", True)),
            img_size=int(dup_cfg.get("dino_embed_img_size", DEFAULT_DINO_IMG_SIZE)),
            imagenet_mean=config.get("preprocessing", {}).get("imagenet_mean", IMAGENET_MEAN),
            imagenet_std=config.get("preprocessing", {}).get("imagenet_std", IMAGENET_STD),
            expected_embedding_dim=int(model_cfg.get("embedding_dim", 0)) or None,
        )
        emb_cands, emb_dist_stats = find_embedding_candidates(
            embeddings=embeddings,
            records=records,
            topk=int(dup_cfg["embedding_topk_neighbors"]),
        )
        emb_status = "computed"

    merged_cands = _merge_candidates(phash_cands, emb_cands, phash_map)
    verified_cands = verify_candidate_pairs(
        merged_cands,
        data_root=root,
        mae_threshold=float(dup_cfg["pixel_verify_mae_threshold"]),
    )
    verified_near = [c for c in verified_cands if c["verified_duplicate"]]

    contact_paths: list[str] = []
    sheet_dir = out_dir / "contact_sheets"
    products = sorted({str(r["product"]) for r in records})
    for prod in products:
        saved = save_contact_sheets(
            pairs=verified_cands,
            data_root=root,
            out_dir=sheet_dir,
            pairs_per_combo=int(dup_cfg["contact_sheet_pairs_per_combo"]),
            product=prod,
        )
        contact_paths.extend(p.relative_to(out_dir).as_posix() for p in saved)

    exact_fields = (
        "product_a", "product_b", "path_a", "path_b",
        "split_a", "split_b", "label_a", "label_b",
        "split_combo", "class_combo", "reason", "hash_value",
    )
    near_fields = (
        "product", "path_a", "path_b", "split_a", "split_b",
        "label_a", "label_b", "split_combo", "class_combo",
        "phash_dist", "embedding_cosine_dist", "pixel_mae",
        "verified_duplicate", "source",
    )
    _write_pairs_csv(out_dir / "duplicates_exact.csv", exact_res["unique_pairs"], exact_fields)
    _write_pairs_csv(out_dir / "duplicates_near.csv", verified_cands, near_fields)

    exact_cross_test = [
        p for p in exact_res["unique_pairs"]
        if (p["split_a"] == "test" and p["split_b"] in {"train", "val"})
        or (p["split_b"] == "test" and p["split_a"] in {"train", "val"})
    ]
    near_cross_test = [
        p for p in verified_near
        if (p["split_a"] == "test" and p["split_b"] in {"train", "val"})
        or (p["split_b"] == "test" and p["split_a"] in {"train", "val"})
    ]
    within_test_exact = [
        p for p in exact_res["unique_pairs"]
        if p["split_a"] == "test" and p["split_b"] == "test"
    ]
    within_test_near = [
        p for p in verified_near
        if p["split_a"] == "test" and p["split_b"] == "test"
    ]

    report: dict[str, Any] = {
        "audit_split_seed": int(config.get("project", {}).get("seeds", [0])[0]),
        "rule": {
            "exact": "file_sha256 or pixel_sha256 (RGB + shape)",
            "phash_hash_size": hash_size,
            "phash_candidate_hamming_threshold": max_hamming,
            "embedding_status": emb_status,
            "embedding_topk_neighbors": int(dup_cfg["embedding_topk_neighbors"]),
            "pixel_verify_mae_threshold": float(dup_cfg["pixel_verify_mae_threshold"]),
            "alignment": f"none (resized {DEFAULT_COMPARE_SIZE}x{DEFAULT_COMPARE_SIZE})",
        },
        "counts": {
            "total_images_audited": len(records),
            "exact_file_pairs": exact_res["counts"]["exact_file_pairs"],
            "exact_pixel_pairs": exact_res["counts"]["exact_pixel_pairs"],
            "exact_unique_pairs": exact_res["counts"]["exact_unique_pairs"],
            "exact_by_split_combo": exact_res["counts"]["by_split_combo"],
            "exact_by_class_combo": exact_res["counts"]["by_class_combo"],
            "phash_candidates": len(phash_cands),
            "embedding_candidates": len(emb_cands),
            "merged_candidates": len(merged_cands),
            "verified_near_duplicates": len(verified_near),
            "cross_split_trainval_test_exact": len(exact_cross_test),
            "cross_split_trainval_test_verified_near": len(near_cross_test),
            "within_test_exact": len(within_test_exact),
            "within_test_verified_near": len(within_test_near),
        },
        "distance_distributions": {
            "phash_hamming": phash_dist_stats,
            "embedding_nn1_cosine": emb_dist_stats,
        },
        "contact_sheets": contact_paths,
        "exact_pairs": exact_res["unique_pairs"],
        "verified_near_pairs": verified_near,
        "cross_split_pairs_for_policy": exact_cross_test + near_cross_test,
    }
    with (out_dir / "duplicate_report.json").open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, sort_keys=True)

    return report
