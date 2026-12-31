"""Phase 1 runner: data verification, fixed splits, duplicate audit, and confounders."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from PIL import Image

from src.confounders import compute_image_stats, plot_confounders, summarize_confounders
from src.duplicates import run_duplicate_audit
from src.splits import (
    apply_duplicate_policy,
    create_fixed_splits,
    load_official_1cls_csv,
    save_splits,
)
from src.utils import (
    collect_env_versions,
    collect_hardware_info,
    config_sha256,
    file_sha256,
    load_config,
    set_all_seeds,
    write_manifest_and_zip,
)

LICENSE_DISCREPANCY_NOTE = (
    "Official repo/AWS Open Data licence: CC BY 4.0.\n"
    "Discrepancy noted: Anomalib documentation lists CC BY-NC-SA 4.0.\n"
)


def _subset_records_for_smoke(
    records: Sequence[dict[str, Any]],
    products: Sequence[str],
    images_per_split: int,
) -> list[dict[str, Any]]:
    """Take a small balanced subset per product, split, and label for smoke testing."""
    grouped: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        grouped[(str(rec["product"]), str(rec["split"]), int(rec["label"]))].append(rec)

    subset: list[dict[str, Any]] = []
    for product in products:
        for split_name in ("train", "test"):
            for label in (0, 1):
                items = sorted(
                    grouped.get((product, split_name, label), []),
                    key=lambda r: str(r["relative_path"]),
                )
                subset.extend(items[:images_per_split])
    return subset


def _count_records(records: Sequence[dict[str, Any]], products: Sequence[str]) -> dict[str, dict[str, int]]:
    """Count train_good, test_good, test_defective, and total per product."""
    counts: dict[str, dict[str, int]] = {}
    for product in products:
        prod_rows = [r for r in records if r["product"] == product]
        train_good = sum(1 for r in prod_rows if r["split"] == "train" and r["label"] == 0)
        test_good = sum(1 for r in prod_rows if r["split"] == "test" and r["label"] == 0)
        test_def = sum(1 for r in prod_rows if r["split"] == "test" and r["label"] == 1)
        counts[product] = {
            "train_good": train_good,
            "test_good": test_good,
            "test_defective": test_def,
            "total": train_good + test_good + test_def,
        }
    return counts


def _check_unreadable_images(records: Sequence[dict[str, Any]], data_root: Path) -> list[str]:
    """Attempt to open and decode every image; return list of unreadable relative paths."""
    unreadable: list[str] = []
    for rec in records:
        rel = str(rec["relative_path"])
        full = data_root / Path(*rel.split("/"))
        if not full.is_file():
            unreadable.append(f"{rel} (missing)")
            continue
        try:
            with Image.open(full) as img:
                img.convert("RGB").load()
        except Exception as exc:
            unreadable.append(f"{rel} ({type(exc).__name__}: {exc})")
    return unreadable


def _extract_defect_types(
    data_root: Path,
    image_anno_relpath: str,
    products: Sequence[str],
    out_csv: Path,
) -> dict[str, Any]:
    """Parse defect types from ``{product}/image_anno.csv`` (or root fallback)."""
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    allowed = set(products)
    type_counts: dict[str, Counter[str]] = defaultdict(Counter)
    found_paths: list[str] = []

    # Official VisA layout stores annotations per product: {product}/image_anno.csv.
    for product in products:
        prod_anno = data_root / product / "image_anno.csv"
        if not prod_anno.is_file():
            continue
        found_paths.append(str(prod_anno))
        with prod_anno.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                raw_label = str(row.get("label", "")).strip() or "unknown"
                type_counts[product][raw_label] += 1

    # Fallback: root-level image_anno.csv (if a repackaged archive provides one).
    if not found_paths:
        anno_path = data_root / Path(*image_anno_relpath.split("/"))
        if anno_path.is_file():
            found_paths.append(str(anno_path))
            with anno_path.open("r", encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh)
                for row in reader:
                    img_path = str(row.get("image", "")).strip().replace("\\", "/")
                    product = img_path.split("/")[0] if img_path else ""
                    if product not in allowed:
                        continue
                    raw_label = str(row.get("label", "")).strip() or "unknown"
                    type_counts[product][raw_label] += 1

    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["product", "label", "count"])
        for product in sorted(type_counts):
            for label_name, cnt in sorted(type_counts[product].items()):
                writer.writerow([product, label_name, cnt])

    if not found_paths:
        checked = [str(data_root / p / "image_anno.csv") for p in products]
        checked.append(str(data_root / Path(*image_anno_relpath.split("/"))))
        return {"status": "missing", "paths_checked": checked, "counts": {}}

    return {
        "status": "found",
        "paths": found_paths,
        "counts": {prod: dict(sorted(c.items())) for prod, c in sorted(type_counts.items())},
    }


def _record_license(data_root: Path, out_path: Path) -> dict[str, Any]:
    """Read any ``LICENSE*`` file in ``data_root`` and write ``license_check.txt``."""
    license_files = sorted(
        p for p in data_root.iterdir()
        if p.is_file() and p.name.upper().startswith("LICENSE")
    )
    parts: list[str] = [LICENSE_DISCREPANCY_NOTE]
    found_names: list[str] = []
    if license_files:
        for lf in license_files:
            found_names.append(lf.name)
            parts.append(f"\n--- {lf.name} ---\n")
            parts.append(lf.read_text(encoding="utf-8", errors="replace"))
    else:
        parts.append("\nNo LICENSE* file found in extracted data root.\n")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(parts), encoding="utf-8")
    return {
        "official_license": "CC BY 4.0",
        "anomalib_doc_note": "CC BY-NC-SA 4.0",
        "license_files_found": found_names,
    }


def _build_audit_view(
    records: Sequence[dict[str, Any]],
    split_rows_by_product: Mapping[str, Sequence[dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Map product/path records onto the seed-0 train/val/test split labels for auditing."""
    split_lookup: dict[str, str] = {}
    for rows in split_rows_by_product.values():
        for row in rows:
            split_lookup[str(row["relative_path"])] = str(row["split"])

    view: list[dict[str, Any]] = []
    for rec in records:
        item = dict(rec)
        rel = str(item["relative_path"])
        item["split"] = split_lookup.get(rel, str(item["split"]))
        view.append(item)
    return view


def run_phase1(
    config_path: str | Path,
    data_root: str | Path,
    output_dir: str | Path,
    splits_dir: str | Path,
    zip_path: str | Path,
    smoke_test: bool = True,
    archive_path: str | Path | None = None,
    embedding_extractor: Callable[..., np.ndarray] | None = None,
    skip_embeddings: bool = False,
    split_csv_path: str | Path | None = None,
) -> dict[str, Any]:
    """Execute the complete Phase 1 data check pipeline.

    Args:
        config_path: Path to ``config.yaml``.
        data_root: Root directory containing extracted VisA data and ``split_csv/1cls.csv``.
        output_dir: Directory where Phase 1 reports, plots, and CSVs are saved.
        splits_dir: Directory where ``{product}_seed{seed}.csv`` files are saved.
        zip_path: Destination zip archive path.
        smoke_test: If True, run on a small subset and write a smoke-marked zip.
        archive_path: Optional path to the original ``VisA_20220922.tar`` to hash/size-check.
        embedding_extractor: Optional injected callable for DINOv2 embedding extraction.
        skip_embeddings: Explicitly skip DINOv2 embeddings (for offline local unit tests only).
        split_csv_path: Optional explicit path to ``1cls.csv`` (avoids writing to read-only input).

    Returns:
        Summary dictionary matching ``data_summary.json``.
    """
    cfg = load_config(config_path)
    cfg_hash = config_sha256(config_path)
    products = list(cfg["project"]["products"])
    seeds = [int(s) for s in cfg["project"]["seeds"]]
    set_all_seeds(seeds[0])

    root = Path(data_root)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    split_out = Path(splits_dir)

    csv_path = (
        Path(split_csv_path)
        if split_csv_path is not None
        else root / Path(*str(cfg["dataset"]["split_csv_relpath"]).split("/"))
    )
    all_records = load_official_1cls_csv(csv_path, products)
    observed_counts = _count_records(all_records, products)

    if smoke_test:
        per_split = int(cfg["smoke_test"]["images_per_split"])
        working_records = _subset_records_for_smoke(all_records, products, per_split)
    else:
        working_records = all_records
        expected = cfg["dataset"]["expected_counts"]
        for product in products:
            exp = expected[product]
            obs = observed_counts[product]
            assert obs["train_good"] == exp["train_good"], (
                f"{product} train_good mismatch: {obs['train_good']} != {exp['train_good']}"
            )
            assert obs["test_good"] == exp["test_good"], (
                f"{product} test_good mismatch: {obs['test_good']} != {exp['test_good']}"
            )
            assert obs["test_defective"] == exp["test_defective"], (
                f"{product} test_defective mismatch: {obs['test_defective']} != {exp['test_defective']}"
            )

    unreadable = _check_unreadable_images(working_records, root)
    assert not unreadable, f"Unreadable images detected: {unreadable[:5]}"

    archive_info: dict[str, Any] = {"present": False}
    if archive_path is not None and Path(archive_path).is_file():
        ap = Path(archive_path)
        archive_info = {
            "present": True,
            "filename": ap.name,
            "size_bytes": ap.stat().st_size,
            "sha256": file_sha256(ap),
        }

    license_info = _record_license(root, out_dir / "license_check.txt")
    defect_types = _extract_defect_types(
        data_root=root,
        image_anno_relpath=str(cfg["dataset"]["image_anno_relpath"]),
        products=products,
        out_csv=out_dir / "defect_types.csv",
    )

    train_frac = float(cfg["splits"]["train_fraction"])
    val_frac = float(cfg["splits"]["val_fraction"])
    splits_by_key = create_fixed_splits(
        records=working_records,
        products=products,
        seeds=seeds,
        train_fraction=train_frac,
        val_fraction=val_frac,
        data_root=root,
    )

    seed0_by_prod = {p: splits_by_key[(p, seeds[0])] for p in products}
    audit_view = _build_audit_view(working_records, seed0_by_prod)
    dup_report = run_duplicate_audit(
        records=audit_view,
        data_root=root,
        output_dir=out_dir,
        config=cfg,
        embedding_extractor=embedding_extractor,
        skip_embeddings=skip_embeddings,
    )

    removed_dups, kept_records = apply_duplicate_policy(
        working_records,
        dup_report["cross_split_pairs_for_policy"],
    )
    if removed_dups:
        excluded_paths = {item["removed_path"] for item in removed_dups}
        splits_by_key = create_fixed_splits(
            records=kept_records,
            products=products,
            seeds=seeds,
            train_fraction=train_frac,
            val_fraction=val_frac,
            data_root=root,
            excluded_paths=excluded_paths,
        )

    written_split_files = save_splits(splits_by_key, split_out)
    # Also copy split CSVs into output_dir/splits so they are inside phase_1_outputs.zip.
    save_splits(splits_by_key, out_dir / "splits")

    stats_df = compute_image_stats(kept_records, root)
    confounder_summary = summarize_confounders(stats_df)
    plot_confounders(stats_df, out_dir / "confounder_plots.png")
    with (out_dir / "confounder_check.json").open("w", encoding="utf-8") as fh:
        json.dump(confounder_summary, fh, indent=2, sort_keys=True)

    hw_info = collect_hardware_info()
    summary: dict[str, Any] = {
        "smoke_test": bool(smoke_test),
        "config_hash": cfg_hash,
        "dataset_source": {
            "repo_url": cfg["dataset"]["repo_url"],
            "repo_commit": cfg["dataset"]["repo_commit"],
            "archive_url": cfg["dataset"]["archive_url"],
            "archive": archive_info,
        },
        "license": license_info,
        "counts_pre_dedup": observed_counts,
        "working_image_count": len(working_records),
        "unreadable_images": unreadable,
        "defect_types": defect_types,
        "image_size_summary_file": "confounder_check.json",
        "split_counts_seed0": {
            p: dict(Counter(row["split"] for row in splits_by_key[(p, seeds[0])]))
            for p in products
        },
        "split_files": [p.name for p in written_split_files],
        "duplicate_counts": dup_report["counts"],
        "d04_removed_trainval_duplicates": removed_dups,
        "env_versions": collect_env_versions(),
        "hardware": hw_info,
    }
    with (out_dir / "data_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, sort_keys=True)

    write_manifest_and_zip(
        output_dir=out_dir,
        zip_path=zip_path,
        config_hash=cfg_hash,
        smoke_test=smoke_test,
        extra_meta={"phase": 1, "products": products, "seeds": seeds, "hardware": hw_info},
    )
    return summary
