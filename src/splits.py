"""Official 1-class split loading, deterministic 80/20 splitting, and D04 policy."""

from __future__ import annotations

import csv
import math
import random
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.utils import file_sha256

REQUIRED_COLUMNS: tuple[str, ...] = ("object", "split", "label", "image")
LABEL_TO_INT: dict[str, int] = {"normal": 0, "anomaly": 1}
SPLIT_CSV_COLUMNS: tuple[str, ...] = (
    "relative_path",
    "label",
    "split",
    "seed",
    "sha256",
)
FORBIDDEN_SPLIT_MARKER = "2cls"
EXPECTED_ONE_CLASS_FILENAME = "1cls.csv"
FRACTION_TOLERANCE = 1e-9


def _normalize_relpath(raw_path: str) -> str:
    """Normalize CSV image paths to clean POSIX relative paths."""
    return raw_path.strip().replace("\\", "/").lstrip("/")


def load_official_1cls_csv(
    csv_path: str | Path,
    products: Sequence[str],
) -> list[dict[str, Any]]:
    """Load and validate the official VisA ``split_csv/1cls.csv`` file.

    Refuses ``2cls_*`` split files (which leak defective images into training).

    Args:
        csv_path: Path to ``1cls.csv``.
        products: Product names to keep (e.g., ``["pcb1", "capsules"]``).

    Returns:
        List of validated record dicts with keys ``product``, ``relative_path``,
        ``label`` (0=normal, 1=anomaly), ``label_name``, and ``split``
        (``"train"`` or ``"test"``).

    Raises:
        FileNotFoundError: If ``csv_path`` does not exist.
        ValueError: If the file is not ``1cls.csv``, has invalid schema/labels,
            or contains defective images in the official train split.
    """
    path = Path(csv_path)
    if FORBIDDEN_SPLIT_MARKER in path.name.lower():
        raise ValueError(
            f"Refusing 2-class split file '{path.name}'. Only '{EXPECTED_ONE_CLASS_FILENAME}' is allowed."
        )
    if path.name.lower() != EXPECTED_ONE_CLASS_FILENAME:
        raise ValueError(
            f"Expected '{EXPECTED_ONE_CLASS_FILENAME}', got '{path.name}'."
        )
    if not path.is_file():
        raise FileNotFoundError(f"Split CSV not found: {path}")

    allowed_products = set(products)
    records: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f"Split CSV is empty or missing header: {path}")
        missing_cols = [c for c in REQUIRED_COLUMNS if c not in reader.fieldnames]
        if missing_cols:
            raise ValueError(f"Missing required columns {missing_cols} in {path}")

        for row_idx, row in enumerate(reader, start=2):
            product = row["object"].strip()
            if product not in allowed_products:
                continue
            raw_split = row["split"].strip().lower()
            if raw_split not in {"train", "test"}:
                raise ValueError(
                    f"Invalid split '{raw_split}' at row {row_idx} in {path}"
                )
            raw_label = row["label"].strip().lower()
            if raw_label not in LABEL_TO_INT:
                raise ValueError(
                    f"Invalid label '{raw_label}' at row {row_idx} in {path}"
                )
            label_int = LABEL_TO_INT[raw_label]
            if raw_split == "train" and label_int != 0:
                raise ValueError(
                    f"Defective image found in official train split at row {row_idx}: {row['image']}"
                )
            records.append(
                {
                    "product": product,
                    "relative_path": _normalize_relpath(row["image"]),
                    "label": label_int,
                    "label_name": raw_label,
                    "split": raw_split,
                }
            )

    if not records:
        raise ValueError(
            f"No records found in {path} for requested products: {sorted(allowed_products)}"
        )
    return records


def _compute_split_rows(
    product_records: Sequence[dict[str, Any]],
    seed: int,
    train_fraction: float,
    data_root: Path,
    excluded: set[str],
) -> list[dict[str, Any]]:
    """Build deterministic train/val/test rows for one product and one seed."""
    train_pool = sorted(
        (r for r in product_records if r["split"] == "train" and r["relative_path"] not in excluded),
        key=lambda r: r["relative_path"],
    )
    test_rows_src = sorted(
        (r for r in product_records if r["split"] == "test"),
        key=lambda r: r["relative_path"],
    )

    for rec in train_pool:
        if rec["label"] != 0:
            raise ValueError(
                f"Non-normal label {rec['label']} in train pool: {rec['relative_path']}"
            )

    n_train_pool = len(train_pool)
    if n_train_pool < 2:
        raise ValueError(
            f"Need at least 2 good training images to split train/val, got {n_train_pool}"
        )

    n_train = int(round(n_train_pool * train_fraction))
    n_train = max(1, min(n_train_pool - 1, n_train))

    rng = random.Random(seed)
    shuffled = list(train_pool)
    rng.shuffle(shuffled)
    train_items = sorted(shuffled[:n_train], key=lambda r: r["relative_path"])
    val_items = sorted(shuffled[n_train:], key=lambda r: r["relative_path"])

    train_paths = {r["relative_path"] for r in train_items}
    val_paths = {r["relative_path"] for r in val_items}
    test_paths = {r["relative_path"] for r in test_rows_src}

    assert train_paths.isdisjoint(val_paths), "Overlap detected between train and val!"
    assert train_paths.isdisjoint(test_paths), "Overlap detected between train and test!"
    assert val_paths.isdisjoint(test_paths), "Overlap detected between val and test!"

    def _materialize(items: Sequence[dict[str, Any]], split_name: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for item in items:
            if split_name in {"train", "val"} and item["label"] != 0:
                raise ValueError(
                    f"Defective image leaked into {split_name}: {item['relative_path']}"
                )
            full_path = data_root / Path(*item["relative_path"].split("/"))
            if not full_path.is_file():
                raise FileNotFoundError(f"Split image missing on disk: {full_path}")
            out.append(
                {
                    "relative_path": item["relative_path"],
                    "label": int(item["label"]),
                    "split": split_name,
                    "seed": int(seed),
                    "sha256": file_sha256(full_path),
                }
            )
        return out

    return (
        _materialize(train_items, "train")
        + _materialize(val_items, "val")
        + _materialize(test_rows_src, "test")
    )


def create_fixed_splits(
    records: Sequence[dict[str, Any]],
    products: Sequence[str],
    seeds: Sequence[int],
    train_fraction: float,
    val_fraction: float,
    data_root: str | Path,
    excluded_paths: set[str] | None = None,
) -> dict[tuple[str, int], list[dict[str, Any]]]:
    """Create deterministic fixed train/val/test split lists for each product and seed.

    The official test set is kept unchanged across all seeds. Good training
    images are split according to ``train_fraction`` / ``val_fraction`` using
    ``round(n * train_fraction)`` (yielding 723/181 from 904 for ``pcb1`` and
    434/108 from 542 for ``capsules``).

    Args:
        records: Validated records from ``load_official_1cls_csv``.
        products: Product names to include.
        seeds: Random seeds (e.g., ``[0, 1, 2]``).
        train_fraction: Fraction of good train images assigned to train.
        val_fraction: Fraction of good train images assigned to val.
        data_root: Root directory containing the extracted VisA images.
        excluded_paths: Optional set of normalized relative paths to exclude
            from train/val (e.g., duplicates removed under D04).

    Returns:
        Mapping ``(product, seed) -> list[row_dict]`` where each row has
        ``relative_path, label, split, seed, sha256``.

    Raises:
        ValueError: If fractions do not sum to 1 or a product has no records.
    """
    if not math.isclose(train_fraction + val_fraction, 1.0, abs_tol=FRACTION_TOLERANCE):
        raise ValueError(
            f"train_fraction ({train_fraction}) + val_fraction ({val_fraction}) must equal 1.0"
        )
    if train_fraction <= 0.0 or val_fraction <= 0.0:
        raise ValueError("train_fraction and val_fraction must both be strictly positive")

    root = Path(data_root)
    excluded = {_normalize_relpath(p) for p in (excluded_paths or set())}
    splits_by_key: dict[tuple[str, int], list[dict[str, Any]]] = {}

    for product in products:
        prod_records = [r for r in records if r["product"] == product]
        if not prod_records:
            raise ValueError(f"No records found for product '{product}'")
        for seed in seeds:
            splits_by_key[(product, int(seed))] = _compute_split_rows(
                product_records=prod_records,
                seed=int(seed),
                train_fraction=train_fraction,
                data_root=root,
                excluded=excluded,
            )

    return splits_by_key


def save_splits(
    splits_by_key: Mapping[tuple[str, int], Sequence[dict[str, Any]]],
    output_dir: str | Path,
) -> list[Path]:
    """Write split lists to ``{product}_seed{seed}.csv``.

    Args:
        splits_by_key: Mapping from ``(product, seed)`` to list of split rows.
        output_dir: Directory where CSV files will be written.

    Returns:
        Sorted list of written CSV file paths.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for (product, seed), rows in sorted(splits_by_key.items()):
        csv_path = out_dir / f"{product}_seed{seed}.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(SPLIT_CSV_COLUMNS))
            writer.writeheader()
            for row in rows:
                writer.writerow({col: row[col] for col in SPLIT_CSV_COLUMNS})
        written.append(csv_path)
    return written


def apply_duplicate_policy(
    records: Sequence[dict[str, Any]],
    dup_pairs: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Apply decision D04: remove train/val images that duplicate any test image.

    The official test set is never modified. If a duplicate pair links a
    ``train`` or ``val`` image with a ``test`` image, the ``train``/``val``
    image is removed and recorded in the removal log.

    Args:
        records: Original official records (each having ``relative_path``, ``split``).
        dup_pairs: Duplicate pair dicts containing ``path_a``, ``path_b``,
            ``split_a``, ``split_b``, and optional ``reason``.

    Returns:
        Tuple ``(removed_list, kept_records)``.
    """
    to_remove: dict[str, dict[str, Any]] = {}
    for pair in dup_pairs:
        path_a = _normalize_relpath(str(pair["path_a"]))
        path_b = _normalize_relpath(str(pair["path_b"]))
        split_a = str(pair["split_a"]).lower()
        split_b = str(pair["split_b"]).lower()
        reason = str(pair.get("reason", "duplicate_with_test"))

        if split_a == "test" and split_b in {"train", "val"}:
            to_remove[path_b] = {
                "removed_path": path_b,
                "removed_split": split_b,
                "matched_test_path": path_a,
                "reason": reason,
            }
        elif split_b == "test" and split_a in {"train", "val"}:
            to_remove[path_a] = {
                "removed_path": path_a,
                "removed_split": split_a,
                "matched_test_path": path_b,
                "reason": reason,
            }

    kept: list[dict[str, Any]] = []
    for rec in records:
        rel = _normalize_relpath(str(rec["relative_path"]))
        if rec["split"] == "test" or rel not in to_remove:
            kept.append(dict(rec))

    removed_list = [to_remove[k] for k in sorted(to_remove)]
    return removed_list, kept
