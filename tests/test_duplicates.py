"""Unit tests for src/duplicates.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from src.duplicates import (
    compute_file_and_pixel_hashes,
    find_embedding_candidates,
    find_exact_duplicates,
    run_duplicate_audit,
    save_contact_sheets,
    verify_candidate_pairs,
)


def _save_rgb(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr.astype(np.uint8), mode="RGB").save(path)


def _make_config() -> dict:
    return {
        "duplicate_audit": {
            "phash_hash_size": 8,
            "phash_candidate_hamming_threshold": 8,
            "embedding_topk_neighbors": 2,
            "contact_sheet_pairs_per_combo": 4,
            "pixel_verify_mae_threshold": 2.0,
        },
        "model": {
            "backbone_name": "vit_small_patch14_dinov2.lvd142m",
            "device": "cpu",
            "fp32_fallback_on_nonfinite": True,
        },
    }


def test_exact_duplicates_and_zero_case(tmp_path: Path) -> None:
    base = np.full((32, 32, 3), 120, dtype=np.uint8)
    other = np.full((32, 32, 3), 10, dtype=np.uint8)
    _save_rgb(tmp_path / "pcb1/a.png", base)
    _save_rgb(tmp_path / "pcb1/b.png", base)
    _save_rgb(tmp_path / "pcb1/c.png", other)

    records = [
        {"product": "pcb1", "relative_path": "pcb1/a.png", "split": "train", "label": 0},
        {"product": "pcb1", "relative_path": "pcb1/b.png", "split": "test", "label": 0},
        {"product": "pcb1", "relative_path": "pcb1/c.png", "split": "test", "label": 1},
    ]
    hashed = compute_file_and_pixel_hashes(records, tmp_path)
    res = find_exact_duplicates(hashed)
    assert res["counts"]["exact_unique_pairs"] == 1
    assert res["counts"]["by_split_combo"] == {"test_vs_train": 1}

    # Zero-duplicate case.
    hashed_no_dup = compute_file_and_pixel_hashes([records[0], records[2]], tmp_path)
    res_zero = find_exact_duplicates(hashed_no_dup)
    assert res_zero["counts"]["exact_unique_pairs"] == 0


def test_embedding_candidates_and_pixel_verify(tmp_path: Path) -> None:
    arr1 = np.full((32, 32, 3), 100, dtype=np.uint8)
    arr2 = np.full((32, 32, 3), 101, dtype=np.uint8)
    arr3 = np.full((32, 32, 3), 240, dtype=np.uint8)
    _save_rgb(tmp_path / "pcb1/a.png", arr1)
    _save_rgb(tmp_path / "pcb1/b.png", arr2)
    _save_rgb(tmp_path / "pcb1/c.png", arr3)

    records = [
        {"product": "pcb1", "relative_path": "pcb1/a.png", "split": "train", "label": 0},
        {"product": "pcb1", "relative_path": "pcb1/b.png", "split": "test", "label": 0},
        {"product": "pcb1", "relative_path": "pcb1/c.png", "split": "val", "label": 0},
    ]
    embeddings = np.array(
        [
            [1.0, 0.0],
            [0.99, 0.01],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )
    cands, stats = find_embedding_candidates(embeddings, records, topk=1)
    assert len(cands) >= 1
    assert stats["count"] == 3
    verified = verify_candidate_pairs(cands, tmp_path, mae_threshold=2.0, compare_size=32)
    ab = [c for c in verified if {c["path_a"], c["path_b"]} == {"pcb1/a.png", "pcb1/b.png"}]
    assert len(ab) == 1
    assert ab[0]["verified_duplicate"] is True

    sheets = save_contact_sheets(verified, tmp_path, tmp_path / "sheets", pairs_per_combo=4, product="pcb1")
    assert len(sheets) >= 1
    assert all(p.is_file() for p in sheets)


def test_run_duplicate_audit_with_injected_embeddings(tmp_path: Path) -> None:
    arr1 = np.zeros((32, 32, 3), dtype=np.uint8)
    arr2 = np.zeros((32, 32, 3), dtype=np.uint8)
    arr3 = np.full((32, 32, 3), 255, dtype=np.uint8)
    _save_rgb(tmp_path / "pcb1/t1.png", arr1)
    _save_rgb(tmp_path / "pcb1/e1.png", arr2)
    _save_rgb(tmp_path / "pcb1/v1.png", arr3)

    records = [
        {"product": "pcb1", "relative_path": "pcb1/t1.png", "split": "train", "label": 0},
        {"product": "pcb1", "relative_path": "pcb1/e1.png", "split": "test", "label": 0},
        {"product": "pcb1", "relative_path": "pcb1/v1.png", "split": "val", "label": 0},
    ]

    def _fake_extractor(paths, **_kwargs):
        return np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

    out_dir = tmp_path / "audit_out"
    report = run_duplicate_audit(
        records=records,
        data_root=tmp_path,
        output_dir=out_dir,
        config=_make_config(),
        embedding_extractor=_fake_extractor,
    )
    assert report["counts"]["exact_unique_pairs"] == 1
    assert report["counts"]["cross_split_trainval_test_exact"] == 1
    assert (out_dir / "duplicate_report.json").is_file()
    assert (out_dir / "duplicates_exact.csv").is_file()
    assert (out_dir / "duplicates_near.csv").is_file()
