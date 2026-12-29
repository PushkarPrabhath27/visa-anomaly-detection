"""Unit tests for src/confounders.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from src.confounders import compute_image_stats, plot_confounders, summarize_confounders


def _save_solid(path: Path, size: tuple[int, int], value: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((size[1], size[0], 3), value, dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(path)


def test_confounders_stats_summary_and_plot(tmp_path: Path) -> None:
    _save_solid(tmp_path / "pcb1/good.png", (40, 20), 100)
    _save_solid(tmp_path / "pcb1/def.png", (40, 20), 150)

    records = [
        {"product": "pcb1", "relative_path": "pcb1/good.png", "split": "test", "label": 0},
        {"product": "pcb1", "relative_path": "pcb1/def.png", "split": "test", "label": 1},
    ]
    df = compute_image_stats(records, tmp_path)
    assert len(df) == 2
    assert set(df["aspect_ratio"]) == {2.0}
    assert set(df["border_mean_brightness"]) == {100.0, 150.0}

    summary = summarize_confounders(df)
    diff = summary["pcb1"]["features"]["mean_brightness"]["diff_mean_defective_minus_good"]
    assert diff == 50.0

    out_png = tmp_path / "plots" / "confounders.png"
    saved = plot_confounders(df, out_png)
    assert saved.is_file()
    assert saved.stat().st_size > 0
