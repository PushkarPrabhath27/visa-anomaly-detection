"""Generate self-contained Jupyter notebooks from src/ and config.yaml."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

EMBEDDED_SRC_FILES: tuple[str, ...] = (
    "src/__init__.py",
    "src/utils.py",
    "src/splits.py",
    "src/duplicates.py",
    "src/confounders.py",
    "src/data_check.py",
)


def _lines(source: str) -> list[str]:
    """Convert a text block into notebook source lines preserving trailing newlines."""
    if not source:
        return []
    return source.splitlines(keepends=True)


def _markdown_cell(text: str) -> dict[str, Any]:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": _lines(text),
    }


def _code_cell(code: str) -> dict[str, Any]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _lines(code),
    }


def _embed_file_cell(rel_path: str) -> dict[str, Any]:
    """Create a pure-Python cell that writes a project file into the Kaggle session."""
    content = (PROJECT_ROOT / rel_path).read_text(encoding="utf-8")
    code = (
        "from pathlib import Path\n"
        f"_target = Path({rel_path!r})\n"
        "_target.parent.mkdir(parents=True, exist_ok=True)\n"
        f"_target.write_text({content!r}, encoding='utf-8')\n"
        f"print('Wrote', _target, f'({len(content)} bytes)')\n"
    )
    return _code_cell(code)


def build_phase1_notebook() -> Path:
    """Build ``notebooks/01_data_check.ipynb`` as a self-contained notebook."""
    cells: list[dict[str, Any]] = [
        _markdown_cell(
            "# Phase 1 — VisA Data Check, Fixed Splits, Duplicate Audit & Confounders\n\n"
            "Run this notebook first with `SMOKE_TEST = True` to verify every step on a tiny subset. "
            "Once it completes cleanly, change `SMOKE_TEST = False` and use **Save Version → Save & Run All**.\n\n"
            "- Uses only `pcb1` and `capsules` from `split_csv/1cls.csv`.\n"
            "- Never upgrades Kaggle's preinstalled PyTorch/torchvision.\n"
            "- Smoke outputs go to a separate folder and `phase_1_smoke_outputs.zip`.\n"
        ),
        _code_cell(
            "# === RUN SETTINGS ===\n"
            "SMOKE_TEST = True  # Set to False for the real full Phase 1 run\n"
            "ALLOW_DOWNLOAD = True  # Set False if attaching a Kaggle Dataset with no internet\n"
            "SKIP_EMBEDDINGS = False  # Keep False on Kaggle so DINOv2 NN duplicate audit runs\n"
        ),
        _code_cell(
            "# Install only missing lightweight packages (never upgrade PyTorch/torchvision).\n"
            "import importlib.util\n"
            "import subprocess\n"
            "import sys\n\n"
            "REQUIRED_LIGHT_PACKAGES = [\n"
            "    ('imagehash', 'imagehash==4.3.1'),\n"
            "    ('yaml', 'PyYAML==6.0.2'),\n"
            "    ('timm', 'timm==1.0.12'),\n"
            "]\n"
            "for mod_name, pip_spec in REQUIRED_LIGHT_PACKAGES:\n"
            "    if mod_name == 'timm' and SKIP_EMBEDDINGS:\n"
            "        print('Skipping timm check because SKIP_EMBEDDINGS=True')\n"
            "        continue\n"
            "    if importlib.util.find_spec(mod_name) is None:\n"
            "        print(f'Installing missing package: {pip_spec}')\n"
            "        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', pip_spec])\n"
            "    else:\n"
            "        print(f'Already installed: {mod_name}')\n"
        ),
        _markdown_cell("## Embedded config and source modules\n\nThese cells make the notebook self-contained."),
        _embed_file_cell("config.yaml"),
    ]

    for rel_path in EMBEDDED_SRC_FILES:
        cells.append(_embed_file_cell(rel_path))

    cells.append(
        _code_cell(
            "import json\n"
            "import os\n"
            "import sys\n"
            "import time\n"
            "import urllib.request\n"
            "from pathlib import Path\n\n"
            "if str(Path.cwd()) not in sys.path:\n"
            "    sys.path.insert(0, str(Path.cwd()))\n\n"
            "from src.data_check import run_phase1\n"
            "from src.utils import collect_env_versions, collect_hardware_info, discover_data_root, load_config, safe_extract_visa_tar\n\n"
            "t_start = time.perf_counter()\n"
            "cfg = load_config('config.yaml')\n"
            "products = cfg['project']['products']\n"
            "split_csv_rel = cfg['dataset']['split_csv_relpath']\n"
            "archive_url = cfg['dataset']['archive_url']\n"
            "archive_name = cfg['dataset']['archive_filename']\n\n"
            "print('Environment versions:', json.dumps(collect_env_versions(), indent=2))\n"
            "print('Hardware info:', json.dumps(collect_hardware_info(), indent=2))\n"
            "work_dir = Path.cwd()\n"
            "search_roots = [Path('/kaggle/input'), Path('/kaggle/working'), work_dir]\n"
            "extract_dir = work_dir / 'visa_extracted'\n"
            "archive_path = None\n\n"
            "# 1. Check if already extracted somewhere in input or working roots.\n"
            "data_root = discover_data_root(search_roots, split_csv_rel, products=products)\n\n"
            "# 2. If not extracted, search for a packed .tar archive.\n"
            "if data_root is None:\n"
            "    for root in search_roots:\n"
            "        if not root.exists():\n"
            "            continue\n"
            "        hits = sorted(root.rglob(archive_name))\n"
            "        if hits:\n"
            "            archive_path = hits[0]\n"
            "            print('Found packed archive:', archive_path)\n"
            "            break\n\n"
            "# 3. If still missing, download directly from AWS Open Data S3.\n"
            "if data_root is None and archive_path is None:\n"
            "    if not ALLOW_DOWNLOAD:\n"
            "        raise FileNotFoundError('VisA dataset not found and ALLOW_DOWNLOAD=False.')\n"
            "    archive_path = work_dir / archive_name\n"
            "    print(f'Downloading {archive_url} -> {archive_path} ...')\n"
            "    urllib.request.urlretrieve(archive_url, archive_path)\n"
            "    print(f'Downloaded {archive_path.stat().st_size / (1024**3):.2f} GB')\n\n"
            "if data_root is None and archive_path is not None:\n"
            "    print(f'Extracting {products} + metadata safely from {archive_path} -> {extract_dir} ...')\n"
            "    extracted = safe_extract_visa_tar(archive_path, extract_dir, products)\n"
            "    print(f'Extracted {len(extracted)} files.')\n"
            "    data_root = extract_dir\n\n"
            "assert data_root is not None, 'Failed to locate or extract VisA dataset.'\n\n"
            "# 4. Ensure official split_csv/1cls.csv exists (never write into read-only /kaggle/input).\n"
            "split_csv_path = data_root / Path(*split_csv_rel.split('/'))\n"
            "if not split_csv_path.is_file():\n"
            "    if not ALLOW_DOWNLOAD:\n"
            "        raise FileNotFoundError(f'Missing {split_csv_path} and ALLOW_DOWNLOAD=False.')\n"
            "    commit = cfg['dataset']['repo_commit']\n"
            "    raw_url = f'https://raw.githubusercontent.com/amazon-science/spot-diff/{commit}/{split_csv_rel}'\n"
            "    split_csv_path = work_dir / Path(*split_csv_rel.split('/'))\n"
            "    split_csv_path.parent.mkdir(parents=True, exist_ok=True)\n"
            "    print(f'Downloading official 1cls.csv to writable path {split_csv_path} from {raw_url} ...')\n"
            "    urllib.request.urlretrieve(raw_url, split_csv_path)\n\n"
            "print('Using data_root:', data_root)\n"
            "print('Using split_csv_path:', split_csv_path)\n"
        )
    )

    cells.append(
        _code_cell(
            "run_label = 'smoke' if SMOKE_TEST else 'full'\n"
            "out_subdir = cfg['smoke_test']['output_subdir'] if SMOKE_TEST else 'phase_1'\n"
            "output_dir = work_dir / 'outputs' / out_subdir\n"
            "splits_dir = work_dir / ('splits_smoke' if SMOKE_TEST else 'splits')\n"
            "zip_name = 'phase_1_smoke_outputs.zip' if SMOKE_TEST else 'phase_1_outputs.zip'\n"
            "zip_path = work_dir / zip_name\n\n"
            "summary = run_phase1(\n"
            "    config_path=work_dir / 'config.yaml',\n"
            "    data_root=data_root,\n"
            "    output_dir=output_dir,\n"
            "    splits_dir=splits_dir,\n"
            "    zip_path=zip_path,\n"
            "    smoke_test=SMOKE_TEST,\n"
            "    archive_path=archive_path,\n"
            "    skip_embeddings=SKIP_EMBEDDINGS,\n"
            "    split_csv_path=split_csv_path,\n"
            ")\n\n"
            "elapsed_sec = time.perf_counter() - t_start\n"
            "peak_rss_mb = None\n"
            "try:\n"
            "    import resource\n"
            "    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0\n"
            "except Exception:\n"
            "    pass\n"
            "peak_gpu_mb = None\n"
            "try:\n"
            "    import torch\n"
            "    if torch.cuda.is_available():\n"
            "        peak_gpu_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)\n"
            "except Exception:\n"
            "    pass\n\n"
            "print('\\n=== PHASE 1 SUMMARY ===')\n"
            "print(f'Mode: {run_label.upper()} (smoke_test={SMOKE_TEST})')\n"
            "print(f'Config SHA-256: {summary[\"config_hash\"]}')\n"
            "print(f'Pre-dedup counts: {summary[\"counts_pre_dedup\"]}')\n"
            "print(f'Working image count: {summary[\"working_image_count\"]}')\n"
            "print(f'Split counts (seed 0): {summary[\"split_counts_seed0\"]}')\n"
            "print(f'Duplicate counts: {json.dumps(summary[\"duplicate_counts\"], indent=2)}')\n"
            "print(f'D04 removed train/val duplicates: {len(summary[\"d04_removed_trainval_duplicates\"])}')\n"
            "print(f'Elapsed: {elapsed_sec:.1f} s')\n"
            "if peak_rss_mb is not None:\n"
            "    print(f'Peak RAM (RSS): {peak_rss_mb:.1f} MB')\n"
            "if peak_gpu_mb is not None:\n"
            "    print(f'Peak GPU VRAM: {peak_gpu_mb:.1f} MB')\n"
            "print(f'Hardware: {json.dumps(summary[\"hardware\"])}')\n"
            "print(f'Manifest written: manifest.json inside {zip_path.name}')\n"
            "if SMOKE_TEST:\n"
            "    print('Smoke isolation confirmed: wrote only to smoke_test/ and phase_1_smoke_outputs.zip; no real results overwritten.')\n"
            "print(f'Output archive: {zip_path} ({zip_path.stat().st_size / (1024**2):.2f} MB)')\n"
        )
    )

    for idx, cell in enumerate(cells):
        cell["id"] = f"phase1_cell_{idx:02d}"

    notebook: dict[str, Any] = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = NOTEBOOKS_DIR / "01_data_check.ipynb"
    out_path.write_text(json.dumps(notebook, indent=2), encoding="utf-8")
    return out_path


def main() -> None:
    """Build all configured notebooks."""
    built = build_phase1_notebook()
    print(f"Built {built}")


if __name__ == "__main__":
    main()
