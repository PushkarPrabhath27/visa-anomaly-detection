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

PHASE2_SRC_FILES: tuple[str, ...] = (
    "src/__init__.py",
    "src/utils.py",
    "src/model.py",
    "src/threshold.py",
    "src/baseline.py",
)

PHASE2_SPLIT_FILES: tuple[str, ...] = (
    "splits/pcb1_seed0.csv",
    "splits/pcb1_seed1.csv",
    "splits/pcb1_seed2.csv",
    "splits/capsules_seed0.csv",
    "splits/capsules_seed1.csv",
    "splits/capsules_seed2.csv",
)

PHASE3_SRC_FILES: tuple[str, ...] = (
    "src/__init__.py",
    "src/utils.py",
    "src/model.py",
    "src/threshold.py",
    "src/metrics.py",
    "src/verify_metrics.py",
    "src/evaluate.py",
)

PHASE4_SRC_FILES: tuple[str, ...] = (
    "src/__init__.py",
    "src/utils.py",
    "src/model.py",
    "src/threshold.py",
    "src/metrics.py",
    "src/verify_metrics.py",
    "src/evaluate.py",
    "src/perturbations.py",
    "src/break_it.py",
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
        f"_target.write_text({content!r}, encoding='utf-8', newline='\\n')\n"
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


def build_phase2_notebook() -> Path:
    """Build ``notebooks/02_baseline.ipynb`` as a self-contained notebook."""
    cells: list[dict[str, Any]] = [
        _markdown_cell(
            "# Phase 2 — Frozen DINOv2 Patch-NN Baseline & Conformal Thresholding\n\n"
            "Run this notebook first with `SMOKE_TEST = True` on a Kaggle GPU (`GPU T4 x2`). "
            "Once it completes cleanly, change `SMOKE_TEST = False` and use **Save Version → Save & Run All**.\n\n"
            "- **Test set is strictly sealed**: Phase 2 never opens any test image or reads any test label.\n"
            "- Uses frozen `timm` `vit_small_patch14_dinov2.lvd142m` patch features (`dynamic_img_size=True`).\n"
            "- Embeds all 6 immutable Phase 1 split CSVs (`pcb1`/`capsules`, seeds `0, 1, 2`).\n"
            "- Never upgrades Kaggle's preinstalled PyTorch/torchvision.\n"
            "- Smoke outputs go to a separate folder and `phase_2_smoke_outputs.zip`.\n"
        ),
        _code_cell(
            "# === RUN SETTINGS ===\n"
            "SMOKE_TEST = True  # Set to False for the real full Phase 2 run\n"
            "ALLOW_DOWNLOAD = True  # Set False if attaching a Kaggle Dataset with no internet\n"
        ),
        _code_cell(
            "# Install only missing lightweight packages (never upgrade PyTorch/torchvision).\n"
            "import importlib.util\n"
            "import subprocess\n"
            "import sys\n\n"
            "REQUIRED_LIGHT_PACKAGES = [\n"
            "    ('yaml', 'PyYAML==6.0.2'),\n"
            "    ('timm', 'timm==1.0.12'),\n"
            "]\n"
            "for mod_name, pip_spec in REQUIRED_LIGHT_PACKAGES:\n"
            "    if importlib.util.find_spec(mod_name) is None:\n"
            "        print(f'Installing missing package: {pip_spec}')\n"
            "        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', pip_spec])\n"
            "    else:\n"
            "        print(f'Already installed: {mod_name}')\n"
        ),
        _markdown_cell(
            "## Embedded config, immutable Phase 1 split CSVs, and source modules\n\n"
            "These cells make the notebook self-contained so no extra Phase 1 attachment is needed."
        ),
        _embed_file_cell("config.yaml"),
    ]

    for rel_path in PHASE2_SPLIT_FILES:
        cells.append(_embed_file_cell(rel_path))

    for rel_path in PHASE2_SRC_FILES:
        cells.append(_embed_file_cell(rel_path))

    cells.append(
        _code_cell(
            "import json\n"
            "import sys\n"
            "import urllib.request\n"
            "from pathlib import Path\n\n"
            "if str(Path.cwd()) not in sys.path:\n"
            "    sys.path.insert(0, str(Path.cwd()))\n\n"
            "from src.utils import (\n"
            "    collect_env_versions,\n"
            "    collect_hardware_info,\n"
            "    discover_data_root,\n"
            "    load_config,\n"
            "    safe_extract_visa_tar,\n"
            ")\n\n"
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
            "data_root = discover_data_root(search_roots, split_csv_rel, products=products)\n"
            "if data_root is None:\n"
            "    for root in search_roots:\n"
            "        if not root.exists():\n"
            "            continue\n"
            "        hits = sorted(root.rglob(archive_name))\n"
            "        if hits:\n"
            "            archive_path = hits[0]\n"
            "            print('Found packed archive:', archive_path)\n"
            "            break\n\n"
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
            "assert data_root is not None, 'Failed to locate or extract VisA dataset.'\n"
            "print('Using data_root:', data_root)\n"
        )
    )

    cells.append(
        _code_cell(
            "from src.baseline import run_phase2\n\n"
            "run_label = 'smoke' if SMOKE_TEST else 'full'\n"
            "out_subdir = cfg['smoke_test']['output_subdir'] if SMOKE_TEST else 'phase_2'\n"
            "output_dir = work_dir / 'outputs' / out_subdir\n"
            "splits_dir = work_dir / 'splits'\n"
            "zip_name = 'phase_2_smoke_outputs.zip' if SMOKE_TEST else 'phase_2_outputs.zip'\n"
            "zip_path = work_dir / zip_name\n\n"
            "stats = run_phase2(\n"
            "    config_path=work_dir / 'config.yaml',\n"
            "    data_root=data_root,\n"
            "    splits_dir=splits_dir,\n"
            "    output_dir=output_dir,\n"
            "    zip_path=zip_path,\n"
            "    smoke_test=SMOKE_TEST,\n"
            "    use_torch_gpu=True,\n"
            ")\n\n"
            "print('\\n=== PHASE 2 SUMMARY ===')\n"
            "print(f'Mode: {run_label.upper()} (smoke_test={SMOKE_TEST})')\n"
            "print(f'Test set sealed: {stats[\"test_set_sealed\"]}')\n"
            "print(f'Test rows excluded: {json.dumps(stats[\"test_rows_excluded_counts\"])}')\n"
            "print(f'Source config SHA-256: {stats[\"source_config_sha256\"]}')\n"
            "print(f'Locked config SHA-256: {stats[\"config_locked_sha256\"]}')\n"
            "print(f'Memory bank shapes: {json.dumps(stats[\"memory_bank_shapes\"])}')\n"
            "print(f'Memory bank total size: {stats[\"memory_bank_total_mb\"]:.2f} MB')\n"
            "print(f'Product feature stats: {json.dumps(stats[\"product_feature_stats\"], indent=2)}')\n"
            "for prod, seed_map in stats['thresholds'].items():\n"
            "    for skey, tinfo in seed_map.items():\n"
            "        p = tinfo['primary']\n"
            "        print(f'  Threshold {prod} {skey}: n={p[\"n\"]} k={p[\"k\"]} thr={p[\"threshold\"]:.6f} (clamped={p[\"clamped\"]})')\n"
            "print(f'Elapsed: {stats[\"elapsed_sec\"]:.1f} s')\n"
            "if stats['peak_rss_mb'] is not None:\n"
            "    print(f'Peak RAM (RSS): {stats[\"peak_rss_mb\"]:.1f} MB')\n"
            "if stats['peak_gpu_vram_mb'] is not None:\n"
            "    print(f'Peak GPU VRAM: {stats[\"peak_gpu_vram_mb\"]:.1f} MB')\n"
            "print(f'Config lock written: config_locked.yaml and config_locked.sha256 inside {zip_path.name}')\n"
            "print(f'Manifest written: manifest.json inside {zip_path.name}')\n"
            "if SMOKE_TEST:\n"
            "    print('Smoke isolation confirmed: wrote only to smoke_test/ and phase_2_smoke_outputs.zip; no real results overwritten.')\n"
            "print(f'Output archive: {zip_path} ({zip_path.stat().st_size / (1024**2):.2f} MB)')\n"
        )
    )

    for idx, cell in enumerate(cells):
        cell["id"] = f"phase2_cell_{idx:02d}"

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
    out_path = NOTEBOOKS_DIR / "02_baseline.ipynb"
    out_path.write_text(json.dumps(notebook, indent=2), encoding="utf-8")
    return out_path


def build_phase3_notebook() -> Path:
    """Build ``notebooks/03_evaluate.ipynb`` as a self-contained notebook."""
    cells: list[dict[str, Any]] = [
        _markdown_cell(
            "# Phase 3 — Honest Test-Set Evaluation (Locked Config & Independent Verification)\n\n"
            "Run this notebook first with `SMOKE_TEST = True` on a Kaggle GPU (`GPU T4 x2`). "
            "Once it completes cleanly, change `SMOKE_TEST = False` and use **Save Version → Save & Run All**.\n\n"
            "- Verifies `config_locked.yaml` against `config_locked.sha256` before opening any test image.\n"
            "- In full mode (`SMOKE_TEST = False`), refuses to evaluate against smoke-test Phase 2 memory banks.\n"
            "- Independently recomputes every AUROC and confusion-matrix metric from `per_image_scores.csv` and fails loudly on mismatch.\n"
            "- Never averages `pcb1` and `capsules` together.\n"
            "- Never upgrades Kaggle's preinstalled PyTorch/torchvision.\n"
        ),
        _code_cell(
            "# === RUN SETTINGS ===\n"
            "SMOKE_TEST = True  # Set to False for the real full Phase 3 test evaluation\n"
            "ALLOW_DOWNLOAD = True  # Set False if attaching VisA as a Kaggle Dataset with no internet\n"
        ),
        _code_cell(
            "# Install only missing lightweight packages (never upgrade PyTorch/torchvision).\n"
            "import importlib.util\n"
            "import subprocess\n"
            "import sys\n\n"
            "REQUIRED_LIGHT_PACKAGES = [\n"
            "    ('yaml', 'PyYAML==6.0.2'),\n"
            "    ('timm', 'timm==1.0.12'),\n"
            "]\n"
            "for mod_name, pip_spec in REQUIRED_LIGHT_PACKAGES:\n"
            "    if importlib.util.find_spec(mod_name) is None:\n"
            "        print(f'Installing missing package: {pip_spec}')\n"
            "        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', pip_spec])\n"
            "    else:\n"
            "        print(f'Already installed: {mod_name}')\n"
        ),
        _markdown_cell(
            "## Embedded locked config, SHA-256 lock, immutable Phase 1 split CSVs, and source modules\n\n"
            "These cells make the notebook self-contained. Attach Phase 2 outputs (`phase_2_outputs.zip` or folder) via Kaggle Input."
        ),
        _embed_file_cell("config_locked.yaml"),
        _embed_file_cell("config_locked.sha256"),
    ]

    for rel_path in PHASE2_SPLIT_FILES:
        cells.append(_embed_file_cell(rel_path))

    for rel_path in PHASE3_SRC_FILES:
        cells.append(_embed_file_cell(rel_path))

    cells.append(
        _code_cell(
            "import json\n"
            "import sys\n"
            "import urllib.request\n"
            "from pathlib import Path\n\n"
            "if str(Path.cwd()) not in sys.path:\n"
            "    sys.path.insert(0, str(Path.cwd()))\n\n"
            "from src.evaluate import discover_phase2_dir, verify_locked_config\n"
            "from src.utils import (\n"
            "    collect_env_versions,\n"
            "    collect_hardware_info,\n"
            "    discover_data_root,\n"
            "    load_config,\n"
            "    safe_extract_visa_tar,\n"
            ")\n\n"
            "work_dir = Path.cwd()\n"
            "verified_sha = verify_locked_config(work_dir / 'config_locked.yaml', work_dir / 'config_locked.sha256')\n"
            "print('Verified config_locked.yaml SHA-256:', verified_sha)\n\n"
            "cfg = load_config(work_dir / 'config_locked.yaml')\n"
            "products = cfg['project']['products']\n"
            "seeds = [int(s) for s in cfg['project']['seeds']]\n"
            "required_banks = [f'{p}_seed{s}' for p in products for s in seeds]\n"
            "split_csv_rel = cfg['dataset']['split_csv_relpath']\n"
            "archive_url = cfg['dataset']['archive_url']\n"
            "archive_name = cfg['dataset']['archive_filename']\n\n"
            "print('Environment versions:', json.dumps(collect_env_versions(), indent=2))\n"
            "print('Hardware info:', json.dumps(collect_hardware_info(), indent=2))\n\n"
            "search_roots = [Path('/kaggle/input'), Path('/kaggle/working'), work_dir]\n"
            "phase2_dir = discover_phase2_dir(search_roots, required_banks=required_banks, work_dir=work_dir)\n"
            "if phase2_dir is None:\n"
            "    raise FileNotFoundError(\n"
            "        'Phase 2 memory banks not found. Attach phase_2_outputs.zip (or folder containing '\n"
            "        'memory_banks/*.npz and thresholds.json) to this Kaggle notebook.'\n"
            "    )\n"
            "print('Using phase2_dir:', phase2_dir)\n\n"
            "extract_dir = work_dir / 'visa_extracted'\n"
            "archive_path = None\n"
            "data_root = discover_data_root(search_roots, split_csv_rel, products=products)\n"
            "if data_root is None:\n"
            "    for root in search_roots:\n"
            "        if not root.exists():\n"
            "            continue\n"
            "        hits = sorted(root.rglob(archive_name))\n"
            "        if hits:\n"
            "            archive_path = hits[0]\n"
            "            print('Found packed archive:', archive_path)\n"
            "            break\n\n"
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
            "assert data_root is not None, 'Failed to locate or extract VisA dataset.'\n"
            "print('Using data_root:', data_root)\n"
        )
    )

    cells.append(
        _code_cell(
            "from src.evaluate import run_phase3\n\n"
            "run_label = 'smoke' if SMOKE_TEST else 'full'\n"
            "out_subdir = cfg['smoke_test']['output_subdir'] if SMOKE_TEST else 'phase_3'\n"
            "output_dir = work_dir / 'outputs' / out_subdir\n"
            "splits_dir = work_dir / 'splits'\n"
            "zip_name = 'phase_3_smoke_outputs.zip' if SMOKE_TEST else 'phase_3_outputs.zip'\n"
            "zip_path = work_dir / zip_name\n\n"
            "stats = run_phase3(\n"
            "    config_locked_path=work_dir / 'config_locked.yaml',\n"
            "    expected_sha_path=work_dir / 'config_locked.sha256',\n"
            "    phase2_dir=phase2_dir,\n"
            "    data_root=data_root,\n"
            "    splits_dir=splits_dir,\n"
            "    output_dir=output_dir,\n"
            "    zip_path=zip_path,\n"
            "    smoke_test=SMOKE_TEST,\n"
            "    use_torch_gpu=True,\n"
            ")\n\n"
            "print('\\n=== PHASE 3 HONEST EVALUATION SUMMARY ===')\n"
            "print(f'Mode: {run_label.upper()} (smoke_test={SMOKE_TEST})')\n"
            "print(f'Verified config_locked.yaml SHA-256: {stats[\"config_locked_sha256\"]}')\n"
            "print(f'Independent CSV verification all_matched: {stats[\"verification_all_matched\"]}')\n"
            "print(f'Heatmaps written: {stats[\"heatmaps_written\"]}')\n"
            "print('\\nPer-product summary (NEVER averaged across products):')\n"
            "for row in stats['metrics_summary']:\n"
            "    print(\n"
            "        f\"  {row['product']} (n_seeds={row['n_seeds']}): \"\n"
            "        f\"AUROC={row['auroc_mean']:.4f} +/- {row['auroc_std']:.4f} \"\n"
            "        f\"[min={row['auroc_min']:.4f}, max={row['auroc_max']:.4f}] | \"\n"
            "        f\"missed_defect_rate={row['missed_defect_rate_mean']:.4f} +/- {row['missed_defect_rate_std']:.4f} | \"\n"
            "        f\"false_reject_rate={row['false_reject_rate_mean']:.4f} +/- {row['false_reject_rate_std']:.4f}\"\n"
            "    )\n"
            "print('\\nSanity alarms:')\n"
            "if stats['sanity_alarms']:\n"
            "    for alarm in stats['sanity_alarms']:\n"
            "        print('  WARNING:', alarm)\n"
            "else:\n"
            "    print('  None triggered.')\n"
            "print('\\nInference latency (ms/image):', json.dumps(stats['latency_ms_per_image'], indent=2))\n"
            "print(f'Elapsed: {stats[\"elapsed_sec\"]:.1f} s')\n"
            "if stats['peak_rss_mb'] is not None:\n"
            "    print(f'Peak RAM (RSS): {stats[\"peak_rss_mb\"]:.1f} MB')\n"
            "if stats['peak_gpu_vram_mb'] is not None:\n"
            "    print(f'Peak GPU VRAM: {stats[\"peak_gpu_vram_mb\"]:.1f} MB')\n"
            "print(f'Manifest written: manifest.json inside {zip_path.name}')\n"
            "print(f'Output archive: {zip_path} ({zip_path.stat().st_size / (1024**2):.2f} MB)')\n"
        )
    )

    for idx, cell in enumerate(cells):
        cell["id"] = f"phase3_cell_{idx:02d}"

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
    out_path = NOTEBOOKS_DIR / "03_evaluate.ipynb"
    out_path.write_text(json.dumps(notebook, indent=2), encoding="utf-8")
    return out_path


def build_phase4_notebook() -> Path:
    """Build ``notebooks/04_break_it.ipynb`` as a self-contained notebook."""
    cells: list[dict[str, Any]] = [
        _markdown_cell(
            "# Phase 4 — Try to Break It (Robustness & Systematic Failure Cases)\n\n"
            "Run this notebook first with `SMOKE_TEST = True` on a Kaggle GPU (`GPU T4 x2`). "
            "Once it completes cleanly, change `SMOKE_TEST = False` and use **Save Version → Save & Run All**.\n\n"
            "- Verifies `config_locked.yaml` against `config_locked.sha256` before evaluating.\n"
            "- In full mode (`SMOKE_TEST = False`), refuses to evaluate against smoke-test or hash-mismatched Phase 2 banks.\n"
            "- Applies all 8 fixed perturbations at **original image resolution** before model preprocessing.\n"
            "- Keeps memory banks and locked thresholds **unchanged** across all conditions.\n"
            "- Flags conditions where `AUROC >= 0.90` yet missed-defect or false-reject rate exceeds `0.25`.\n"
            "- Selects failure cases via the fixed pre-locked D14 rule (farthest `|score - threshold|` stratified by product, FN/FP, clean/perturbed) and runs one `post_hoc_diagnosis_only` 896px check per case.\n"
            "- Never upgrades Kaggle's preinstalled PyTorch/torchvision.\n"
        ),
        _code_cell(
            "# === RUN SETTINGS ===\n"
            "SMOKE_TEST = True  # Set to False for the real full Phase 4 robustness run\n"
            "ALLOW_DOWNLOAD = True  # Set False if attaching VisA as a Kaggle Dataset with no internet\n"
        ),
        _code_cell(
            "# Install only missing lightweight packages (never upgrade PyTorch/torchvision).\n"
            "import importlib.util\n"
            "import subprocess\n"
            "import sys\n\n"
            "REQUIRED_LIGHT_PACKAGES = [\n"
            "    ('yaml', 'PyYAML==6.0.2'),\n"
            "    ('timm', 'timm==1.0.12'),\n"
            "]\n"
            "for mod_name, pip_spec in REQUIRED_LIGHT_PACKAGES:\n"
            "    if importlib.util.find_spec(mod_name) is None:\n"
            "        print(f'Installing missing package: {pip_spec}')\n"
            "        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', pip_spec])\n"
            "    else:\n"
            "        print(f'Already installed: {mod_name}')\n"
        ),
        _markdown_cell(
            "## Embedded locked config, SHA-256 lock, immutable Phase 1 split CSVs, and source modules\n\n"
            "These cells make the notebook self-contained. Attach Phase 2 outputs (`phase_2_outputs.zip` or folder) via Kaggle Input."
        ),
        _embed_file_cell("config_locked.yaml"),
        _embed_file_cell("config_locked.sha256"),
    ]

    for rel_path in PHASE2_SPLIT_FILES:
        cells.append(_embed_file_cell(rel_path))

    for rel_path in PHASE4_SRC_FILES:
        cells.append(_embed_file_cell(rel_path))

    cells.append(
        _code_cell(
            "import json\n"
            "import sys\n"
            "import urllib.request\n"
            "from pathlib import Path\n\n"
            "if str(Path.cwd()) not in sys.path:\n"
            "    sys.path.insert(0, str(Path.cwd()))\n\n"
            "from src.evaluate import discover_phase2_dir, verify_locked_config\n"
            "from src.utils import (\n"
            "    collect_env_versions,\n"
            "    collect_hardware_info,\n"
            "    discover_data_root,\n"
            "    load_config,\n"
            "    safe_extract_visa_tar,\n"
            ")\n\n"
            "work_dir = Path.cwd()\n"
            "verified_sha = verify_locked_config(work_dir / 'config_locked.yaml', work_dir / 'config_locked.sha256')\n"
            "print('Verified config_locked.yaml SHA-256:', verified_sha)\n\n"
            "cfg = load_config(work_dir / 'config_locked.yaml')\n"
            "products = cfg['project']['products']\n"
            "seeds = [int(s) for s in cfg['project']['seeds']]\n"
            "required_banks = [f'{p}_seed{s}' for p in products for s in seeds]\n"
            "split_csv_rel = cfg['dataset']['split_csv_relpath']\n"
            "archive_url = cfg['dataset']['archive_url']\n"
            "archive_name = cfg['dataset']['archive_filename']\n\n"
            "print('Environment versions:', json.dumps(collect_env_versions(), indent=2))\n"
            "print('Hardware info:', json.dumps(collect_hardware_info(), indent=2))\n\n"
            "search_roots = [Path('/kaggle/input'), Path('/kaggle/working'), work_dir]\n"
            "phase2_dir = discover_phase2_dir(search_roots, required_banks=required_banks, work_dir=work_dir)\n"
            "if phase2_dir is None:\n"
            "    raise FileNotFoundError(\n"
            "        'Phase 2 memory banks not found. Attach phase_2_outputs.zip (or folder containing '\n"
            "        'memory_banks/*.npz and thresholds.json) to this Kaggle notebook.'\n"
            "    )\n"
            "print('Using phase2_dir:', phase2_dir)\n\n"
            "extract_dir = work_dir / 'visa_extracted'\n"
            "archive_path = None\n"
            "data_root = discover_data_root(search_roots, split_csv_rel, products=products)\n"
            "if data_root is None:\n"
            "    for root in search_roots:\n"
            "        if not root.exists():\n"
            "            continue\n"
            "        hits = sorted(root.rglob(archive_name))\n"
            "        if hits:\n"
            "            archive_path = hits[0]\n"
            "            print('Found packed archive:', archive_path)\n"
            "            break\n\n"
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
            "assert data_root is not None, 'Failed to locate or extract VisA dataset.'\n"
            "print('Using data_root:', data_root)\n"
        )
    )

    cells.append(
        _code_cell(
            "from src.break_it import run_phase4\n\n"
            "run_label = 'smoke' if SMOKE_TEST else 'full'\n"
            "out_subdir = cfg['smoke_test']['output_subdir'] if SMOKE_TEST else 'phase_4'\n"
            "output_dir = work_dir / 'outputs' / out_subdir\n"
            "splits_dir = work_dir / 'splits'\n"
            "zip_name = 'phase_4_smoke_outputs.zip' if SMOKE_TEST else 'phase_4_outputs.zip'\n"
            "zip_path = work_dir / zip_name\n\n"
            "stats = run_phase4(\n"
            "    config_locked_path=work_dir / 'config_locked.yaml',\n"
            "    expected_sha_path=work_dir / 'config_locked.sha256',\n"
            "    phase2_dir=phase2_dir,\n"
            "    data_root=data_root,\n"
            "    splits_dir=splits_dir,\n"
            "    output_dir=output_dir,\n"
            "    zip_path=zip_path,\n"
            "    smoke_test=SMOKE_TEST,\n"
            "    use_torch_gpu=True,\n"
            ")\n\n"
            "print('\\n=== PHASE 4 ROBUSTNESS SUMMARY ===')\n"
            "print(f'Mode: {run_label.upper()} (smoke_test={SMOKE_TEST})')\n"
            "print(f'Verified config_locked.yaml SHA-256: {stats[\"config_locked_sha256\"]}')\n"
            "print(f'Conditions ({len(stats[\"conditions\"])}): {stats[\"conditions\"]}')\n"
            "print('\\nProduct | Condition        | AUROC (mean+/-std) | MissRate | FalseRej | Flag')\n"
            "print('-' * 78)\n"
            "for row in stats['robustness_summary']:\n"
            "    flag = 'AUROC_HOLDS_THR_FAILS' if row['any_auroc_holds_threshold_fails'] else ''\n"
            "    print(\n"
            "        f\"{row['product']:7s} | {row['condition']:16s} | \"\n"
            "        f\"{row['auroc_mean']:.4f} +/- {row['auroc_std']:.4f}  | \"\n"
            "        f\"{row['missed_defect_rate_mean']:.4f}   | \"\n"
            "        f\"{row['false_reject_rate_mean']:.4f}   | {flag}\"\n"
            "    )\n"
            "print('\\nAUROC-holds-threshold-fails (per seed/condition):')\n"
            "if stats['auroc_holds_threshold_fails_flags']:\n"
            "    for item in stats['auroc_holds_threshold_fails_flags']:\n"
            "        print('  FLAG:', item)\n"
            "else:\n"
            "    print('  None triggered.')\n"
            "print(f'\\nFailure cases selected: {stats[\"failure_cases_selected\"]} / total errors={stats[\"failure_cases_total_errors\"]}')\n"
            "print(f'Empty failure buckets: {stats[\"empty_failure_buckets\"]}')\n"
            "print(f'Elapsed: {stats[\"elapsed_sec\"]:.1f} s')\n"
            "if stats['peak_rss_mb'] is not None:\n"
            "    print(f'Peak RAM (RSS): {stats[\"peak_rss_mb\"]:.1f} MB')\n"
            "if stats['peak_gpu_vram_mb'] is not None:\n"
            "    print(f'Peak GPU VRAM: {stats[\"peak_gpu_vram_mb\"]:.1f} MB')\n"
            "print(f'Manifest written: manifest.json inside {zip_path.name}')\n"
            "print(f'Output archive: {zip_path} ({zip_path.stat().st_size / (1024**2):.2f} MB)')\n"
        )
    )

    for idx, cell in enumerate(cells):
        cell["id"] = f"phase4_cell_{idx:02d}"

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
    out_path = NOTEBOOKS_DIR / "04_break_it.ipynb"
    out_path.write_text(json.dumps(notebook, indent=2), encoding="utf-8")
    return out_path


def main() -> None:
    """Build all configured notebooks."""
    built_p1 = build_phase1_notebook()
    print(f"Built {built_p1}")
    built_p2 = build_phase2_notebook()
    print(f"Built {built_p2}")
    built_p3 = build_phase3_notebook()
    print(f"Built {built_p3}")
    built_p4 = build_phase4_notebook()
    print(f"Built {built_p4}")


if __name__ == "__main__":
    main()
